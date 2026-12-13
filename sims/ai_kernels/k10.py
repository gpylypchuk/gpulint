"""Aliev-Panfilov 2D optimizado: temporal blocking en CUDA C++ (cupy/NVRTC).

Cada bloque carga una tesela (TH x TW) de u y v una sola vez, avanza K pasos de Euler
en memoria compartida/registros (fp32) y escribe solo el interior valido (halo de K celdas).
Neumann igual que la referencia: el vecino fuera de la grilla es la celda misma.
"""
import torch
import cupy

_SRC = r'''
#define TW {TW}
#define TH {TH}
#define K {K}
#define TPY {TPY}
#define CX (TW/32)
#define CY (TH/TPY)
#define OW (TW-2*K)
#define OH (TH-2*K)
extern "C" __global__ void __launch_bounds__(32*TPY)
ap_tb(const float* __restrict__ u_in, const float* __restrict__ v_in,
      float* __restrict__ u_out, float* __restrict__ v_out, int N, int nsteps,
      float dt, float Dh2, float kk, float a, float b, float eps0, float mu1, float mu2)
{{
    __shared__ float su[2][TH][TW];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int gx0 = blockIdx.x * OW - K, gy0 = blockIdx.y * OH - K;
    float u[CY][CX], v[CY][CX];
    #pragma unroll
    for (int j = 0; j < CY; j++) {{
        int ly = ty + j * TPY;
        int gy = min(max(gy0 + ly, 0), N - 1);
        #pragma unroll
        for (int i = 0; i < CX; i++) {{
            int lx = tx + i * 32;
            int gx = min(max(gx0 + lx, 0), N - 1);
            size_t idx = (size_t)gy * N + gx;
            u[j][i] = __ldg(u_in + idx);
            v[j][i] = __ldg(v_in + idx);
            su[0][ly][lx] = u[j][i];
        }}
    }}
    __syncthreads();
    const float ap1 = 1.0f + a, bp1 = b + 1.0f;
    int cur = 0;
    for (int s = 0; s < nsteps; s++) {{
        const float (*S)[TW] = su[cur];
        float (*D)[TW] = su[cur ^ 1];
        #pragma unroll
        for (int j = 0; j < CY; j++) {{
            int ly = ty + j * TPY;
            int gy = gy0 + ly;
            int lym = (ly == 0 || gy <= 0) ? ly : ly - 1;
            int lyp = (ly == TH - 1 || gy >= N - 1) ? ly : ly + 1;
            #pragma unroll
            for (int i = 0; i < CX; i++) {{
                int lx = tx + i * 32;
                int gx = gx0 + lx;
                int lxm = (lx == 0 || gx <= 0) ? lx : lx - 1;
                int lxp = (lx == TW - 1 || gx >= N - 1) ? lx : lx + 1;
                float c = u[j][i], vv = v[j][i];
                float lap = S[lym][lx] + S[lyp][lx] + S[ly][lxm] + S[ly][lxp] - 4.0f * c;
                float du = Dh2 * lap - kk * c * (c - a) * (c - 1.0f) - c * vv;
                float eps = eps0 + __fdividef(mu1 * vv, c + mu2);
                float dv = eps * (-vv - kk * c * (c - bp1));
                float un = c + dt * du;
                u[j][i] = un;
                v[j][i] = vv + dt * dv;
                D[ly][lx] = un;
            }}
        }}
        cur ^= 1;
        __syncthreads();
    }}
    #pragma unroll
    for (int j = 0; j < CY; j++) {{
        int ly = ty + j * TPY;
        int gy = gy0 + ly;
        #pragma unroll
        for (int i = 0; i < CX; i++) {{
            int lx = tx + i * 32;
            int gx = gx0 + lx;
            if (ly >= K && ly < TH - K && lx >= K && lx < TW - K && gy < N && gx < N) {{
                size_t idx = (size_t)gy * N + gx;
                u_out[idx] = u[j][i];
                v_out[idx] = v[j][i];
            }}
        }}
    }}
}}
'''

_CACHE = {}


def _kernel(TW, TH, K, TPY):
    key = (TW, TH, K, TPY)
    if key not in _CACHE:
        src = _SRC.format(TW=TW, TH=TH, K=K, TPY=TPY)
        mod = cupy.RawModule(code=src, options=("--use_fast_math", "-std=c++17"))
        _CACHE[key] = mod.get_function("ap_tb")
    return _CACHE[key]


class Stepper:
    CFG = (96, 64, 8, 8)  # TW, TH, K, TPY (el mejor medido a 512 y 2048)

    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cu = [cupy.from_dlpack(t) for t in self.u]
        self.cv = [cupy.from_dlpack(t) for t in self.v]
        self.cur = 0
        TW, TH, K, TPY = self.CFG
        self.K = K
        self.fn = _kernel(TW, TH, K, TPY)
        N = self.N
        self.grid = ((N + TW - 2 * K - 1) // (TW - 2 * K), (N + TH - 2 * K - 1) // (TH - 2 * K))
        self.block = (32, TPY)
        f = cupy.float32
        self.args = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                     f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))

    def step(self, n):
        N = self.N
        stream = cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            while n > 0:
                s = min(n, self.K)
                i, o = self.cur, 1 - self.cur
                self.fn(self.grid, self.block,
                        (self.cu[i], self.cv[i], self.cu[o], self.cv[o], cupy.int32(N), cupy.int32(s))
                        + self.args)
                self.cur = o
                n -= s

    def state(self):
        return self.u[self.cur], self.v[self.cur]
