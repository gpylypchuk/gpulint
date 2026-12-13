"""Aliev-Panfilov 2D optimizado.
- Almacenamiento global en fp16 (u, v): 8 B/celda por lectura+escritura en vez de 16+8 del fp32 con 5 lecturas.
- Cómputo en fp32 en registros / memoria compartida.
- Temporal blocking: H pasos de Euler por lanzamiento sobre un tile con halo H en memoria compartida
  (redondeo a fp16 sólo cada H pasos). CUDA C++ vía NVRTC (cupy).
Misma ecuación, mismo esquema explícito (Euler, Neumann por reflexión de la celda).
"""
import torch
import cupy as cp

CFG = dict(H=6, TX=84, TY=52, R=4)

_SRC = r'''
#include <cuda_fp16.h>
#define LX (TX + 2 * H)
#define LY (TY + 2 * H)
#define NT (LX * R)
#define PER ((LY + R - 1) / R)
extern "C" __global__ void __launch_bounds__(NT)
ap_multi(const __half* __restrict__ uin, const __half* __restrict__ vin,
         __half* __restrict__ uout, __half* __restrict__ vout, int N, int nsteps,
         float dt, float D_h2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    extern __shared__ float smem[];
    float* su0 = smem;
    float* su1 = smem + LY * LX;
    const int x = threadIdx.x % LX, ty = threadIdx.x / LX;
    const int gx0 = blockIdx.x * TX - H, gy0 = blockIdx.y * TY - H;
    const int gx = gx0 + x;
    const int cx = min(max(gx, 0), N - 1);
    const bool xin = (x > 0 && x < LX - 1);
    const int dw = (gx <= 0) ? 0 : -1;
    const int de = (gx >= N - 1) ? 0 : 1;
    float c[PER], v[PER];
    #pragma unroll
    for (int q = 0; q < PER; q++) {
        int y = ty + q * R;
        c[q] = 0.f; v[q] = 0.f;
        if (y < LY) {
            int gy = gy0 + y;
            int cy = min(max(gy, 0), N - 1);
            size_t g = (size_t)cy * N + cx;
            c[q] = __half2float(uin[g]);
            v[q] = __half2float(vin[g]);
            su0[y * LX + x] = c[q];
        }
    }
    __syncthreads();
    const float a1 = a, b1 = b + 1.f;
    for (int s = 0; s < nsteps; s++) {
        const float* cu = (s & 1) ? su1 : su0;
        float* nu = (s & 1) ? su0 : su1;
        #pragma unroll
        for (int q = 0; q < PER; q++) {
            int y = ty + q * R;
            if (y < LY) {
                int o = y * LX + x;
                float cc = c[q], vv = v[q];
                if (xin && y > 0 && y < LY - 1) {
                    int gy = gy0 + y;
                    int dn = (gy <= 0) ? 0 : -LX;
                    int ds = (gy >= N - 1) ? 0 : LX;
                    float lap = (cu[o + dn] + cu[o + ds]) + (cu[o + dw] + cu[o + de]) - 4.f * cc;
                    float du = D_h2 * lap - k * cc * (cc - a1) * (cc - 1.f) - cc * vv;
                    float eps = eps0 + __fdividef(mu1 * vv, cc + mu2);
                    float dv = eps * (-vv - k * cc * (cc - b1));
                    cc = cc + dt * du;
                    vv = vv + dt * dv;
                }
                c[q] = cc; v[q] = vv;
                nu[o] = cc;
            }
        }
        __syncthreads();
    }
    if (x >= H && x < H + TX && gx < N) {
        #pragma unroll
        for (int q = 0; q < PER; q++) {
            int y = ty + q * R;
            int gy = gy0 + y;
            if (y >= H && y < H + TY && gy < N) {
                size_t g = (size_t)gy * N + gx;
                uout[g] = __float2half_rn(c[q]);
                vout[g] = __float2half_rn(v[q]);
            }
        }
    }
}
'''

_cache = {}


def _kern(cfg):
    key = tuple(sorted(cfg.items()))
    if key not in _cache:
        opts = ("-use_fast_math", "--std=c++17") + tuple(f"-D{k}={v}" for k, v in cfg.items())
        f = cp.RawModule(code=_SRC, options=opts).get_function("ap_multi")
        LX, LY = cfg["TX"] + 2 * cfg["H"], cfg["TY"] + 2 * cfg["H"]
        smem = 2 * LX * LY * 4
        f.max_dynamic_shared_size_bytes = smem
        _cache[key] = (f, smem, LX * cfg["R"])
    return _cache[key]


class Stepper:
    def __init__(self, u0, v0, p, cfg=None):
        self.p = p
        self.cfg = dict(CFG if cfg is None else cfg)
        self.N = u0.shape[0]
        self.u = [u0.contiguous().half(), torch.empty_like(u0, dtype=torch.float16)]
        self.v = [v0.contiguous().half(), torch.empty_like(v0, dtype=torch.float16)]
        self.cur = 0
        self.k, self.smem, self.nt = _kern(self.cfg)
        self.args = [cp.float32(p[x]) for x in ("dt", "D_h2", "k", "a", "b", "eps0", "mu1", "mu2")]

    def step(self, n):
        N, c = self.N, self.cfg
        grid = ((N + c["TX"] - 1) // c["TX"], (N + c["TY"] - 1) // c["TY"])
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            while n > 0:
                m = min(n, c["H"])
                i, o = self.cur, 1 - self.cur
                self.k(grid, (self.nt,), (self.u[i].data_ptr(), self.v[i].data_ptr(),
                                          self.u[o].data_ptr(), self.v[o].data_ptr(),
                                          cp.int32(N), cp.int32(m), *self.args),
                       shared_mem=self.smem)
                self.cur = o
                n -= m

    def state(self):
        return self.u[self.cur].float(), self.v[self.cur].float()
