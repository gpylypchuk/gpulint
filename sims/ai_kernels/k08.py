"""Aliev-Panfilov 2D optimizado: CUDA C++ (NVRTC vía cupy) con bloqueo temporal.

Cada bloque carga un tile (RX x RY) de u y v con halo T, avanza hasta T pasos en
memoria compartida/registros (v vive en registros, u en smem doble buffer + registros
por columna) y escribe sólo el interior válido. Neumann exacto (vecino fuera = la celda).
Misma ecuación y mismo esquema Euler explícito, fp32.
"""
import torch
import cupy as cp

_SRC = r'''
extern "C" __global__ void __launch_bounds__(RX*TY)
ap_multi(const float* __restrict__ u_in, const float* __restrict__ v_in,
         float* __restrict__ u_out, float* __restrict__ v_out,
         int N, int nsteps,
         float dt, float D_h2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    const int RY = TY * SEG;
    const int OX = RX - 2*T, OY = RY - 2*T;
    __shared__ float sm[2][RY][RX];
    const int lx = threadIdx.x;
    const int ly0 = threadIdx.y * SEG;
    const int gx = blockIdx.x * OX - T + lx;
    const int gy0 = blockIdx.y * OY - T + ly0;
    const bool xin = (gx >= 0) && (gx < N);
    const bool xupd = xin && lx >= 1 && lx <= RX-2;
    const int lw = (gx == 0 || lx == 0) ? lx : lx - 1;
    const int le = (gx == N-1 || lx == RX-1) ? lx : lx + 1;

    float u[SEG], v[SEG];
    #pragma unroll
    for (int r = 0; r < SEG; ++r) {
        int gy = gy0 + r;
        float uu = 0.f, vv = 0.f;
        if (xin && gy >= 0 && gy < N) {
            uu = u_in[(size_t)gy * N + gx];
            vv = v_in[(size_t)gy * N + gx];
        }
        u[r] = uu; v[r] = vv;
        sm[0][ly0 + r][lx] = uu;
    }
    __syncthreads();

    const float c1 = dt * D_h2;
    #pragma unroll 1
    for (int s = 0; s < nsteps; ++s) {
        const float (*cur)[RX] = sm[s & 1];
        float (*nxt)[RX] = sm[(s + 1) & 1];
        float prev = (ly0 > 0) ? cur[ly0 - 1][lx] : 0.f;
        float below = (ly0 + SEG < RY) ? cur[ly0 + SEG][lx] : 0.f;
        #pragma unroll
        for (int r = 0; r < SEG; ++r) {
            const int ly = ly0 + r;
            const int gy = gy0 + r;
            const float c = u[r];
            const float vv = v[r];
            const bool upd = xupd && gy >= 0 && gy < N && ly >= 1 && ly <= RY-2;
            float nn = (gy == 0) ? c : prev;
            float ss = (r + 1 < SEG) ? u[(r + 1 < SEG) ? r + 1 : r] : below;
            if (gy == N-1) ss = c;
            const float w = cur[ly][lw];
            const float e = cur[ly][le];
            prev = c;
            float lap = (nn + ss) + (w + e) - 4.f * c;
            float du = D_h2 * lap - k * c * (c - a) * (c - 1.f) - c * vv;
            float eps = eps0 + __fdividef(mu1 * vv, c + mu2);
            float dv = eps * (-vv - k * c * (c - b - 1.f));
            float cn = upd ? fmaf(dt, du, c) : c;
            float vn = upd ? fmaf(dt, dv, vv) : vv;
            u[r] = cn; v[r] = vn;
            nxt[ly][lx] = cn;
        }
        __syncthreads();
    }
    if (lx >= T && lx < RX - T && xin) {
        #pragma unroll
        for (int r = 0; r < SEG; ++r) {
            int ly = ly0 + r, gy = gy0 + r;
            if (ly >= T && ly < RY - T && gy >= 0 && gy < N) {
                u_out[(size_t)gy * N + gx] = u[r];
                v_out[(size_t)gy * N + gx] = v[r];
            }
        }
    }
}
'''

_CACHE = {}


def _kernel(RX, TY, SEG, T):
    key = (RX, TY, SEG, T)
    if key not in _CACHE:
        src = f"#define RX {RX}\n#define TY {TY}\n#define SEG {SEG}\n#define T {T}\n" + _SRC
        _CACHE[key] = cp.RawKernel(src, "ap_multi", options=("--use_fast_math", "-std=c++14"))
    return _CACHE[key]


class Stepper:
    CFG = (64, 4, 16, 6)  # RX, TY, SEG, T  (tile 64x64, halo/pasos por lanzamiento 6)

    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cu = [cp.asarray(t) for t in self.u]
        self.cv = [cp.asarray(t) for t in self.v]
        self.cur = 0
        self.set_cfg(*self.CFG)

    def set_cfg(self, RX, TY, SEG, T):
        self.RX, self.TY, self.SEG, self.T = RX, TY, SEG, T
        self.kern = _kernel(RX, TY, SEG, T)
        OX, OY = RX - 2 * T, TY * SEG - 2 * T
        N = self.N
        self.grid = ((N + OX - 1) // OX, (N + OY - 1) // OY)
        self.block = (RX, TY)

    def step(self, n):
        p, N = self.p, self.N
        f = cp.float32
        consts = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                  f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            while n > 0:
                m = min(n, self.T)
                i, o = self.cur, 1 - self.cur
                self.kern(self.grid, self.block,
                          (self.cu[i], self.cv[i], self.cu[o], self.cv[o],
                           cp.int32(N), cp.int32(m)) + consts)
                self.cur = o
                n -= m

    def state(self):
        return self.u[self.cur], self.v[self.cur]
