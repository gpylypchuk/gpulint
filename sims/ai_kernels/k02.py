"""Aliev-Panfilov 2D optimizado: CUDA C++ (NVRTC vía cupy) con bloqueo temporal.

Cada bloque carga un tile con halo de T celdas en memoria compartida, avanza T pasos de Euler
ahí (u en shared doble buffer, v y u propio en registros) y escribe solo el centro. Así el
tráfico a DRAM baja ~T veces. Misma ecuación, mismas condiciones de Neumann, fp32.
"""
import torch
import cupy as cp

_SRC = r"""
extern "C" __global__ void __launch_bounds__(NT)
ap_multi(const float* __restrict__ u_in, const float* __restrict__ v_in,
         float* __restrict__ u_out, float* __restrict__ v_out, int N, int nsteps,
         float dt, float D_h2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    // nsteps <= HALO (halo)
    constexpr int W = BX + 2 * HALO;
    constexpr int H = BY + 2 * HALO;
    constexpr int AREA = W * H;
    constexpr int CPT = (AREA + NT - 1) / NT;
    __shared__ float su[2][AREA];

    const int ox = blockIdx.x * BX - HALO;
    const int oy = blockIdx.y * BY - HALO;
    const int tid = threadIdx.x;

    float vr[CPT], cr[CPT];
    int idx[CPT], in_[CPT], is_[CPT], iw[CPT], ie[CPT];
    #pragma unroll
    for (int q = 0; q < CPT; ++q) {
        int i = tid + q * NT;
        int ii = i < AREA ? i : AREA - 1;
        int ly = ii / W, lx = ii - ly * W;
        int gy = oy + ly, gx = ox + lx;
        int cy = min(max(gy, 0), N - 1), cx = min(max(gx, 0), N - 1);
        float uu = u_in[(size_t)cy * N + cx];
        float vv = v_in[(size_t)cy * N + cx];
        cr[q] = uu; vr[q] = vv;
        if (i < AREA) su[0][i] = uu;
        idx[q] = ii;
        int ym = (gy > 0 && ly > 0) ? ly - 1 : ly;
        int yp = (gy < N - 1 && ly < H - 1) ? ly + 1 : ly;
        int xm = (gx > 0 && lx > 0) ? lx - 1 : lx;
        int xp = (gx < N - 1 && lx < W - 1) ? lx + 1 : lx;
        in_[q] = ym * W + lx; is_[q] = yp * W + lx;
        iw[q] = ly * W + xm;  ie[q] = ly * W + xp;
    }
    __syncthreads();
    int buf = 0;
    for (int s = 0; s < nsteps; ++s) {
        const float* cu = su[buf];
        float* nu = su[buf ^ 1];
        #pragma unroll
        for (int q = 0; q < CPT; ++q) {
            float c = cr[q], v = vr[q];
            float n_ = cu[in_[q]], s_ = cu[is_[q]], w_ = cu[iw[q]], e_ = cu[ie[q]];
            float lap = n_ + s_ + w_ + e_ - 4.0f * c;
            float du = D_h2 * lap - k * c * (c - a) * (c - 1.0f) - c * v;
            float eps = eps0 + mu1 * v / (c + mu2);
            float dv = eps * (-v - k * c * (c - b - 1.0f));
            c = c + dt * du;
            v = v + dt * dv;
            cr[q] = c; vr[q] = v;
            if (tid + q * NT < AREA) nu[idx[q]] = c;
        }
        buf ^= 1;
        __syncthreads();
    }
    #pragma unroll
    for (int q = 0; q < CPT; ++q) {
        int i = tid + q * NT;
        if (i >= AREA) continue;
        int ly = i / W, lx = i - ly * W;
        if (ly < HALO || ly >= HALO + BY || lx < HALO || lx >= HALO + BX) continue;
        int gy = oy + ly, gx = ox + lx;
        if (gy >= N || gx >= N) continue;
        u_out[(size_t)gy * N + gx] = cr[q];
        v_out[(size_t)gy * N + gx] = vr[q];
    }
}
"""

_CACHE = {}


def _get_kernel(BX, BY, T, NT):
    key = (BX, BY, T, NT)
    if key not in _CACHE:
        opts = ('-DBX=%d' % BX, '-DBY=%d' % BY, '-DHALO=%d' % T, '-DNT=%d' % NT, '--std=c++14')
        _CACHE[key] = cp.RawKernel(_SRC, 'ap_multi', options=opts)
    return _CACHE[key]


class Stepper:
    # configuración (ajustable)
    BX, BY, T, NT = 64, 32, 6, 256

    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cu = [cp.asarray(t) for t in self.u]
        self.cv = [cp.asarray(t) for t in self.v]
        self.cur = 0
        self.kern = _get_kernel(self.BX, self.BY, self.T, self.NT)
        N = self.N
        self.grid = ((N + self.BX - 1) // self.BX, (N + self.BY - 1) // self.BY)
        f = cp.float32
        self.pargs = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                      f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))

    def step(self, n):
        N = self.N
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            while n > 0:
                m = min(n, self.T)
                i, o = self.cur, 1 - self.cur
                self.kern(self.grid, (self.NT,),
                          (self.cu[i], self.cv[i], self.cu[o], self.cv[o], cp.int32(N), cp.int32(m))
                          + self.pargs)
                self.cur = o
                n -= m

    def state(self):
        return self.u[self.cur], self.v[self.cur]
