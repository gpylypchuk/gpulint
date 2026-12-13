"""Aliev-Panfilov 2D, fp32, Euler explícito + Neumann -- versión optimizada.

Mismo esquema numérico que ref_kernel.py, pero con *temporal blocking*: cada bloque CUDA carga
un tile (con halo) en memoria compartida y avanza hasta HALO pasos dentro del chip antes de
escribir a memoria global. Así el tráfico DRAM por paso cae ~HALO/1.8 veces y se lanzan
~n/HALO kernels en vez de n. Kernel en CUDA C++ compilado con NVRTC vía cupy.
"""
import torch
import cupy as cp

_SRC = r'''
#ifndef TSX
#define TSX 64
#endif
#ifndef R
#define R 8
#endif
#ifndef BY
#define BY 8
#endif
#define TSY (BY*R)

extern "C" __global__ void __launch_bounds__(TSX*BY)
ap_tb(const float* __restrict__ u, const float* __restrict__ v,
      float* __restrict__ uo, float* __restrict__ vo,
      const int N, const int nsteps, const int HALO,
      const float dt, const float Dh2, const float k, const float a, const float b,
      const float eps0, const float mu1, const float mu2)
{
    __shared__ float su[TSY][TSX];
    __shared__ float sv[TSY][TSX];
    const int OTX = TSX - 2*HALO, OTY = TSY - 2*HALO;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int oy = blockIdx.y*OTY - HALO, ox = blockIdx.x*OTX - HALO;
    const int gx = ox + tx;
    const int y0 = ty*R;
    const int cx = min(max(gx, 0), N-1);

    #pragma unroll
    for (int j = 0; j < R; ++j) {
        const int ly = y0 + j;
        const int cy = min(max(oy + ly, 0), N-1);
        su[ly][tx] = u[(size_t)cy*N + cx];
        sv[ly][tx] = v[(size_t)cy*N + cx];
    }
    // vecinos en x (Neumann en el borde del dominio; en el borde del tile da basura que no llega a la salida)
    const int xl = (gx > 0 && tx > 0) ? tx-1 : tx;
    const int xr = (gx < N-1 && tx < TSX-1) ? tx+1 : tx;
    const float kk = k, c1 = 1.0f, ab = b + 1.0f;
    __syncthreads();

    float un[R], vn[R];
    for (int s = 0; s < nsteps; ++s) {
        const int gy0 = oy + y0;
        float cprev = (y0 > 0) ? su[y0-1][tx] : su[y0][tx];
        float c = su[y0][tx];
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            const int ly = y0 + j, gy = gy0 + j;
            const float n = (gy > 0) ? cprev : c;
            const float sd = (ly < TSY-1 && gy < N-1) ? su[ly+1][tx] : c;
            const float w = su[ly][xl], e = su[ly][xr];
            const float vv = sv[ly][tx];
            const float lap = n + sd + w + e - 4.0f*c;
            const float du = Dh2*lap - kk*c*(c - a)*(c - c1) - c*vv;
            const float eps = eps0 + mu1*vv/(c + mu2);
            const float dv = eps*(-vv - kk*c*(c - ab));
            un[j] = c + dt*du;
            vn[j] = vv + dt*dv;
            cprev = c;
            c = sd;  // si sd se recortó, la fila siguiente está fuera del dominio (basura inofensiva)
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < R; ++j) { su[y0+j][tx] = un[j]; sv[y0+j][tx] = vn[j]; }
        __syncthreads();
    }

    if (tx >= HALO && tx < HALO + OTX && gx < N) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            const int ly = y0 + j, gy = oy + ly;
            if (ly >= HALO && ly < HALO + OTY && gy < N) {
                uo[(size_t)gy*N + gx] = su[ly][tx];
                vo[(size_t)gy*N + gx] = sv[ly][tx];
            }
        }
    }
}
'''

_CACHE = {}


def _get_kernel(tsx, r, by):
    key = (tsx, r, by)
    if key not in _CACHE:
        mod = cp.RawModule(code=_SRC, options=('-std=c++14', f'-DTSX={tsx}', f'-DR={r}', f'-DBY={by}'))
        _CACHE[key] = mod.get_function('ap_tb')
    return _CACHE[key]


class Stepper:
    def __init__(self, u0, v0, p, halo=8, tsx=64, r=8, by=8):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cu = [cp.asarray(t) for t in self.u]
        self.cv = [cp.asarray(t) for t in self.v]
        self.cur = 0
        self.halo, self.tsx, self.r, self.by = halo, tsx, r, by
        tsy = by * r
        self.kern = _get_kernel(tsx, r, by)
        otx, oty = tsx - 2 * halo, tsy - 2 * halo
        self.grid = ((self.N + otx - 1) // otx, (self.N + oty - 1) // oty)
        self.block = (tsx, by)
        f = cp.float32
        self.fargs = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                      f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))
        self.dev = u0.device

    def step(self, n):
        N = self.N
        with torch.cuda.device(self.dev):
            stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
            with stream:
                while n > 0:
                    m = min(n, self.halo)
                    i, o = self.cur, 1 - self.cur
                    self.kern(self.grid, self.block,
                              (self.cu[i], self.cv[i], self.cu[o], self.cv[o],
                               cp.int32(N), cp.int32(m), cp.int32(self.halo)) + self.fargs)
                    self.cur = o
                    n -= m

    def state(self):
        return self.u[self.cur], self.v[self.cur]
