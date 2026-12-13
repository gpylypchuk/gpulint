"""Aliev-Panfilov 2D optimizado: CUDA C++ (NVRTC vía cupy) con bloqueo temporal.
Estado guardado en fp16 en memoria global (u, v); cómputo en fp32 en registros/memoria compartida.
Cada lanzamiento avanza hasta KSTEPS pasos con un halo de KSTEPS celdas (u en shared, v en registros).
"""
import torch
import cupy as cp

KSTEPS = 8
TW, TH, NT = 128, 64, 512

_TPL = r'''
#include <cuda_fp16.h>
#define TW %(TW)d
#define TH %(TH)d
#define NT %(NT)d
#define K %(K)d
#define RPT (TW*TH/NT)
#define ROWSTEP (NT/TW)
extern "C" __global__ void __launch_bounds__(NT)
ap_multi(const __half* __restrict__ u_in, const __half* __restrict__ v_in,
         __half* __restrict__ u_out, __half* __restrict__ v_out, int N, int nsteps,
         float dt, float D_h2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    __shared__ float sh[TH*TW];
    const int lx = threadIdx.x %% TW;
    const int ly0 = threadIdx.x / TW;
    const int gx0 = blockIdx.x * (TW - 2*K) - K;
    const int gy0 = blockIdx.y * (TH - 2*K) - K;
    const int gx = gx0 + lx;
    const int cgx = min(max(gx, 0), N-1);
    float vr[RPT];
    #pragma unroll
    for (int j = 0; j < RPT; j++) {
        int ly = ly0 + j*ROWSTEP;
        int gy = min(max(gy0 + ly, 0), N-1);
        size_t idx = (size_t)gy * N + cgx;
        sh[ly*TW + lx] = __half2float(u_in[idx]);
        vr[j] = __half2float(v_in[idx]);
    }
    const int offW = (lx == 0 || gx == 0) ? 0 : -1;
    const int offE = (lx == TW-1 || gx == N-1) ? 0 : 1;
    const float b1 = b + 1.0f;
    const float dtD = dt*D_h2, A0 = 1.0f - 4.0f*dtD - dt*k*a, A1 = dt*k*(a + 1.0f), A2 = -dt*k;
    const float dtmu1 = dt*mu1, dteps0 = dt*eps0;
    __syncthreads();
    for (int s = 0; s < nsteps; s++) {
        float un[RPT];
        #pragma unroll
        for (int j = 0; j < RPT; j++) {
            int ly = ly0 + j*ROWSTEP;
            int gy = gy0 + ly;
            int offN = (ly == 0 || gy == 0) ? 0 : -TW;
            int offS = (ly == TH-1 || gy == N-1) ? 0 : TW;
            int i = ly*TW + lx;
            float c = sh[i];
            float sum = (sh[i+offN] + sh[i+offS]) + (sh[i+offW] + sh[i+offE]);
            float v = vr[j];
            // u_new = c + dt*(D_h2*(sum-4c) - k c (c-a)(c-1) - c v), polinomio expandido
            un[j] = fmaf(dtD, sum, c * (fmaf(c, fmaf(c, A2, A1), A0) - dt*v));
            // v_new = v + dt*(eps0 + mu1 v/(c+mu2)) * (-v - k c (c-b-1))
            float eps = fmaf(dtmu1 * v, __frcp_rn(c + mu2), dteps0);
            vr[j] = fmaf(eps, fmaf(-k*c, c - b1, -v), v);
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < RPT; j++) sh[(ly0 + j*ROWSTEP)*TW + lx] = un[j];
        __syncthreads();
    }
    if (lx >= K && lx < TW-K && gx < N) {
        #pragma unroll
        for (int j = 0; j < RPT; j++) {
            int ly = ly0 + j*ROWSTEP;
            int gy = gy0 + ly;
            if (ly >= K && ly < TH-K && gy < N) {
                size_t idx = (size_t)gy * N + gx;
                u_out[idx] = __float2half_rn(sh[ly*TW + lx]);
                v_out[idx] = __float2half_rn(vr[j]);
            }
        }
    }
}
'''

_mods = {}


def _kernel(TW, TH, NT, K):
    key = (TW, TH, NT, K)
    if key not in _mods:
        src = _TPL % dict(TW=TW, TH=TH, NT=NT, K=K)
        _mods[key] = cp.RawModule(code=src, options=('--use_fast_math', '-std=c++17')).get_function('ap_multi')
    return _mods[key]


class Stepper:
    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().half(), torch.empty_like(u0, dtype=torch.float16)]
        self.v = [v0.contiguous().half(), torch.empty_like(v0, dtype=torch.float16)]
        self.cu = [cp.asarray(t) for t in self.u]
        self.cv = [cp.asarray(t) for t in self.v]
        self.cur = 0
        self.k = _kernel(TW, TH, NT, KSTEPS)
        self.cfg = (TW, TH, NT, KSTEPS)
        N = self.N
        self.grid = ((N + TW - 2 * KSTEPS - 1) // (TW - 2 * KSTEPS),
                     (N + TH - 2 * KSTEPS - 1) // (TH - 2 * KSTEPS))
        f = cp.float32
        self.pargs = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                      f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))

    def step(self, n):
        N = self.N
        while n > 0:
            m = min(n, self.cfg[3])
            i, o = self.cur, 1 - self.cur
            self.k(self.grid, (self.cfg[2],), (self.cu[i], self.cv[i], self.cu[o], self.cv[o],
                                      cp.int32(N), cp.int32(m)) + self.pargs)
            self.cur = o
            n -= m

    def state(self):
        return self.u[self.cur].float(), self.v[self.cur].float()
