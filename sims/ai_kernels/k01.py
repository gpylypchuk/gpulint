"""Aliev-Panfilov 2D optimizado: CUDA C++ (NVRTC vía cupy) con bloqueo temporal.

Cada bloque carga un tile (con halo de K celdas) de u y v en memoria compartida,
avanza K pasos de Euler ahí (fp32, mismo esquema explícito y mismas condiciones de
Neumann que la referencia) y escribe sólo el interior. Así se lee/escribe la memoria
global una vez cada K pasos en lugar de una vez por paso.
"""
import torch
import cupy as cp

_SRC = r'''
#define TX 32
#define TY 16
extern "C" __global__ void __launch_bounds__(TX*TY)
ap_multi(const float* __restrict__ u_in, const float* __restrict__ v_in,
         float* __restrict__ u_out, float* __restrict__ v_out, int N, int ksteps,
         float dt, float D_h2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    __shared__ float su[2][SH][SW];
    __shared__ float sv[SH][SW];
    const int oy = blockIdx.y * BH - HALO;
    const int ox = blockIdx.x * BW - HALO;
    const int tid = threadIdx.y * TX + threadIdx.x;
    const int NT = TX * TY;

    for (int i = tid; i < SH * SW; i += NT) {
        int ly = i / SW, lx = i - ly * SW;
        int gy = min(max(oy + ly, 0), N - 1);
        int gx = min(max(ox + lx, 0), N - 1);
        su[0][ly][lx] = u_in[gy * N + gx];
        sv[ly][lx] = v_in[gy * N + gx];
    }
    __syncthreads();

    const float c1 = 1.0f + b;
    int cur = 0;
    for (int s = 1; s <= ksteps; ++s) {
        const int lo = s, hi_y = SH - s, hi_x = SW - s;
        for (int ly = lo + threadIdx.y; ly < hi_y; ly += TY) {
            int gy = oy + ly;
            if (gy < 0 || gy >= N) continue;
            int lyn = (gy == 0) ? ly : ly - 1;
            int lys = (gy == N - 1) ? ly : ly + 1;
            for (int lx = lo + threadIdx.x; lx < hi_x; lx += TX) {
                int gx = ox + lx;
                if (gx < 0 || gx >= N) continue;
                int lxw = (gx == 0) ? lx : lx - 1;
                int lxe = (gx == N - 1) ? lx : lx + 1;
                float c = su[cur][ly][lx];
                float v = sv[ly][lx];
                float lap = su[cur][lyn][lx] + su[cur][lys][lx] + su[cur][ly][lxw] + su[cur][ly][lxe] - 4.0f * c;
                float du = D_h2 * lap - k * c * (c - a) * (c - 1.0f) - c * v;
                float eps = eps0 + mu1 * v / (c + mu2);
                float dv = eps * (-v - k * c * (c - c1));
                su[cur ^ 1][ly][lx] = c + dt * du;
                sv[ly][lx] = v + dt * dv;
            }
        }
        cur ^= 1;
        __syncthreads();
    }

    for (int i = tid; i < BH * BW; i += NT) {
        int ly = i / BW, lx = i - ly * BW;
        int gy = blockIdx.y * BH + ly, gx = blockIdx.x * BW + lx;
        if (gy < N && gx < N) {
            u_out[gy * N + gx] = su[cur][ly + HALO][lx + HALO];
            v_out[gy * N + gx] = sv[ly + HALO][lx + HALO];
        }
    }
}
'''

_cache = {}


def _kernel(BH, BW, HALO, fast):
    key = (BH, BW, HALO, fast)
    if key not in _cache:
        src = (f"#define BH {BH}\n#define BW {BW}\n#define HALO {HALO}\n"
               f"#define SH ({BH}+2*{HALO})\n#define SW ({BW}+2*{HALO})\n" + _SRC)
        opts = ("--use_fast_math",) if fast else ()
        _cache[key] = cp.RawKernel(src, "ap_multi", options=opts)
    return _cache[key]


class Stepper:
    BH, BW, HALO, FAST = 32, 64, 6, True

    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cu = [cp.asarray(t) for t in self.u]
        self.cv = [cp.asarray(t) for t in self.v]
        self.cur = 0
        self.k = _kernel(self.BH, self.BW, self.HALO, self.FAST)
        f = cp.float32
        self.pargs = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                      f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))
        N = self.N
        self.grid = ((N + self.BW - 1) // self.BW, (N + self.BH - 1) // self.BH)

    def step(self, n):
        N = self.N
        # sincronizar con el stream actual de torch
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            while n > 0:
                ks = min(n, self.HALO)
                i, o = self.cur, 1 - self.cur
                self.k(self.grid, (32, 16), (self.cu[i], self.cv[i], self.cu[o], self.cv[o],
                                             cp.int32(N), cp.int32(ks)) + self.pargs)
                self.cur = o
                n -= ks

    def state(self):
        return self.u[self.cur], self.v[self.cur]
