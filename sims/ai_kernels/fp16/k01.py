"""Aliev-Panfilov 2D: temporal blocking (K pasos por lanzamiento) en memoria compartida.
Almacenamiento global de u, v en fp16 (half); cómputo en fp32 dentro del bloque.
Neumann (vecino fuera = celda misma) equivale a reflexión simétrica, que se conserva
en el tiempo, por lo que el halo se carga reflejado.
"""
import torch
import cupy as cp

_SRC = r'''
#include <cuda_fp16.h>
// Tile en smem de SX x SY = 128 x 64; cada hilo (32x8 hilos) es dueño de 4 columnas x 8 filas,
// u y v viven en registros; u también se publica en smem para el laplaciano.
template<int K>
__global__ void __launch_bounds__(256, 2) ap_multi(const __half* __restrict__ ui, const __half* __restrict__ vi,
                         __half* __restrict__ uo, __half* __restrict__ vo, int N,
                         float dt, float D_h2, float k, float a, float b,
                         float eps0, float mu1, float mu2)
{
    constexpr int SX = 128, SY = 64, TX = SX - 2*K, TY = SY - 2*K;
    __shared__ float sbuf[SY+2][SX+2];  // borde de 1 celda sin usar (solo afecta la zona inválida)
    float (*su)[SX+2] = (float (*)[SX+2])&sbuf[1][1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x * TX - K, y0 = blockIdx.y * TY - K;
    float U[8][4], V[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int gy = y0 + ty + 8*j;
        gy = gy < 0 ? -1 - gy : (gy >= N ? 2*N - 1 - gy : gy);
        gy = min(max(gy, 0), N-1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gx = x0 + tx + 32*i;
            gx = gx < 0 ? -1 - gx : (gx >= N ? 2*N - 1 - gx : gx);
            gx = min(max(gx, 0), N-1);
            size_t g = (size_t)gy * N + gx;
            U[j][i] = __half2float(ui[g]);
            V[j][i] = __half2float(vi[g]);
            su[ty + 8*j][tx + 32*i] = U[j][i];
        }
    }
    __syncthreads();
    const float dtD = dt * D_h2, dtk = dt * k;
    const float am1 = a, b1 = b + 1.0f;
    #pragma unroll 1
    for (int s = 0; s < K; ++s) {
        float L[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = ty + 8*j;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = tx + 32*i;
                L[j][i] = su[r-1][c] + su[r+1][c] + su[r][c-1] + su[r][c+1];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float c = U[j][i], v = V[j][i];
                const float lap = L[j][i] - 4.0f * c;
                const float un = c + dtD * lap - dtk * c * (c - am1) * (c - 1.0f) - dt * c * v;
                const float eps = eps0 + __fdividef(mu1 * v, c + mu2);
                const float vn = v - dt * eps * (v + k * c * (c - b1));
                U[j][i] = un; V[j][i] = vn;
                su[ty + 8*j][tx + 32*i] = un;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = ty + 8*j, gy = y0 + r;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tx + 32*i, gx = x0 + c;
            if (r >= K && r < K + TY && c >= K && c < K + TX && gy < N && gx < N) {
                size_t g = (size_t)gy * N + gx;
                uo[g] = __float2half_rn(U[j][i]);
                vo[g] = __float2half_rn(V[j][i]);
            }
        }
    }
}
'''

import os
KMAX = int(os.environ.get('AP_KMAX', '6'))
_mod = None


def _get_mod():
    global _mod
    if _mod is None:
        names = [f"ap_multi<{k}>" for k in range(1, KMAX + 1)]
        m = cp.RawModule(code=_SRC, options=("-std=c++17", "--use_fast_math"), name_expressions=names)
        _mod = {k: m.get_function(f"ap_multi<{k}>") for k in range(1, KMAX + 1)}
    return _mod


class Stepper:
    def __init__(self, u0, v0, p):
        self.p = p
        self.N = N = u0.shape[0]
        self.u = [u0.contiguous().half(), torch.empty((N, N), dtype=torch.float16, device=u0.device)]
        self.v = [v0.contiguous().half(), torch.empty((N, N), dtype=torch.float16, device=u0.device)]
        self.cu = [cp.from_dlpack(t) for t in self.u]
        self.cv = [cp.from_dlpack(t) for t in self.v]
        self.cur = 0
        self.mod = _get_mod()
        self.K = min(KMAX, N)
        self.args_p = tuple(cp.float32(p[x]) for x in ("dt", "D_h2", "k", "a", "b", "eps0", "mu1", "mu2"))

    def step(self, n):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            while n > 0:
                kk = min(self.K, n)
                i, o = self.cur, 1 - self.cur
                self.mod[kk](((self.N + 127 - 2*kk) // (128 - 2*kk), (self.N + 63 - 2*kk) // (64 - 2*kk)), (32, 8),
                                  (self.cu[i], self.cv[i], self.cu[o], self.cv[o], cp.int32(self.N)) + self.args_p)
                self.cur = o
                n -= kk

    def state(self):
        return self.u[self.cur].float(), self.v[self.cur].float()
