"""Aliev-Panfilov 2D optimizado: CUDA C (NVRTC via cupy).

- Estado en memoria global como half2 intercalado (u, v) en fp16: 4 bytes/celda en vez de 8.
- Fusión temporal: cada lanzamiento hace hasta H pasos dentro de un tile 64x64 en memoria
  compartida (fp32), con un halo de H celdas; solo se redondea a fp16 cada H pasos.
- Cómputo en fp32 (registros/shared). Neumann igual que la referencia (vecino fuera = la celda).
"""
import numpy as np
import torch
import cupy as cp

_SRC = r'''
#include <cuda_fp16.h>
#define T 64
#define H HALO
#define O (T - 2*H)
extern "C" __global__ void __launch_bounds__(256)
ap_fused(const __half2* __restrict__ in, __half2* __restrict__ out, int N, int K,
         float dt, float D, float k, float a, float b, float eps0, float mu1, float mu2)
{
    __shared__ float su[2][T][T];
    const int tid = threadIdx.x;
    const int lx = tid & 63;
    const int ly0 = tid >> 6;
    const int gx = blockIdx.x * O - H + lx;
    const int gy0 = blockIdx.y * O - H + ly0;
    const int gxc = min(max(gx, 0), N - 1);
    const int xm = (gx <= 0) ? lx : max(lx - 1, 0);
    const int xp = (gx >= N - 1) ? lx : min(lx + 1, T - 1);
    float vr[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        int ly = ly0 + 4 * j;
        int gy = gy0 + 4 * j;
        int gyc = min(max(gy, 0), N - 1);
        float2 f = __half22float2(in[(size_t)gyc * N + gxc]);
        su[0][ly][lx] = f.x;
        vr[j] = f.y;
    }
    __syncthreads();
    const float b1 = b + 1.0f;
    int cur = 0;
    for (int s = 0; s < K; s++) {
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int ly = ly0 + 4 * j;
            int gy = gy0 + 4 * j;
            int ym = (gy <= 0) ? ly : max(ly - 1, 0);
            int yp = (gy >= N - 1) ? ly : min(ly + 1, T - 1);
            float c = su[cur][ly][lx];
            float lap = su[cur][ym][lx] + su[cur][yp][lx] + su[cur][ly][xm] + su[cur][ly][xp] - 4.0f * c;
            float v = vr[j];
            float du = D * lap - k * c * (c - a) * (c - 1.0f) - c * v;
            float eps = eps0 + mu1 * v * __frcp_rn(c + mu2);
            float dv = eps * (-v - k * c * (c - b1));
            su[cur ^ 1][ly][lx] = c + dt * du;
            vr[j] = v + dt * dv;
        }
        __syncthreads();
        cur ^= 1;
    }
    if (lx >= H && lx < T - H && gx < N) {
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int ly = ly0 + 4 * j;
            int gy = gy0 + 4 * j;
            if (ly >= H && ly < T - H && gy < N)
                out[(size_t)gy * N + gx] = __floats2half2_rn(su[cur][ly][lx], vr[j]);
        }
    }
}
'''

HALO = 4
_mods = {}


def _kernel(h):
    if h not in _mods:
        m = cp.RawModule(code=_SRC.replace('HALO', str(h)), options=('--use_fast_math', '-std=c++17'))
        _mods[h] = m.get_function('ap_fused')
    return _mods[h]


class Stepper:
    def __init__(self, u0, v0, p, halo=HALO):
        self.p = p
        self.N = u0.shape[0]
        self.h = halo
        st = torch.stack([u0.float(), v0.float()], dim=-1).half().contiguous()
        self.buf = [st, torch.empty_like(st)]
        self.cp = [cp.from_dlpack(b.view(torch.int32)) for b in self.buf]
        self.cur = 0
        self.k = _kernel(halo)
        o = 64 - 2 * halo
        self.grid = ((self.N + o - 1) // o, (self.N + o - 1) // o)
        f = np.float32
        self.args = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                     f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))

    def step(self, n):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            while n > 0:
                K = min(n, self.h)
                i, o = self.cur, 1 - self.cur
                self.k(self.grid, (256,), (self.cp[i], self.cp[o], np.int32(self.N), np.int32(K)) + self.args)
                self.cur = o
                n -= K

    def state(self):
        s = self.buf[self.cur].float()
        return s[..., 0].contiguous(), s[..., 1].contiguous()
