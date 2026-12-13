"""Aliev-Panfilov 2D optimizado: CUDA C++ (NVRTC vía cupy) con temporal blocking.

Cada bloque carga una región (con halo de T celdas) de u y v, avanza T pasos de Euler
en memoria compartida/registros (fp32, misma discretización y Neumann por clamp que la
referencia) y escribe solo el interior válido. Tráfico DRAM ~T veces menor.
"""
import torch
import cupy as cp

_SRC = r'''
template<int J, int T>
__global__ void __launch_bounds__(256)
ap_multi(const float* __restrict__ u_in, const float* __restrict__ v_in,
         float* __restrict__ u_out, float* __restrict__ v_out,
         int N, int nsteps,
         float dt, float D_h2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    constexpr int RW = 128;          // ancho región (32 hilos x 4)
    constexpr int RH = 8 * J;        // alto región (8 hilos x J)
    constexpr int OW = RW - 2 * T;
    constexpr int OH = RH - 2 * T;
    __shared__ float su[RH * RW];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int gx0 = blockIdx.x * OW - T;
    const int gy0 = blockIdx.y * OH - T;

    float v[J][4];
    float un[J][4];
    // offsets de vecinos (en índices de smem) con clamp Neumann global y clamp local
    int offN[J], offS[J], offW[4], offE[4];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        int ly = ty + 8 * j, gy = gy0 + ly;
        offN[j] = (gy <= 0 || ly == 0) ? 0 : -RW;
        offS[j] = (gy >= N - 1 || ly == RH - 1) ? 0 : RW;
        int gyc = min(max(gy, 0), N - 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int lx = tx + 32 * i, gx = gx0 + lx;
            int gxc = min(max(gx, 0), N - 1);
            size_t g = (size_t)gyc * N + gxc;
            su[ly * RW + lx] = u_in[g];
            v[j][i] = v_in[g];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int lx = tx + 32 * i, gx = gx0 + lx;
        offW[i] = (gx <= 0 || lx == 0) ? 0 : -1;
        offE[i] = (gx >= N - 1 || lx == RW - 1) ? 0 : 1;
    }
    __syncthreads();

    for (int s = 0; s < nsteps; ++s) {
#pragma unroll
        for (int j = 0; j < J; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = (ty + 8 * j) * RW + tx + 32 * i;
                float c = su[idx];
                float lap = su[idx + offN[j]] + su[idx + offS[j]] + su[idx + offW[i]] + su[idx + offE[i]] - 4.0f * c;
                float vv = v[j][i];
                float du = D_h2 * lap - k * c * (c - a) * (c - 1.0f) - c * vv;
                float eps = eps0 + __fdividef(mu1 * vv, c + mu2);
                float dv = eps * (-vv - k * c * (c - b - 1.0f));
                un[j][i] = c + dt * du;
                v[j][i] = vv + dt * dv;
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < J; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                su[(ty + 8 * j) * RW + tx + 32 * i] = un[j][i];
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < J; ++j) {
        int ly = ty + 8 * j, gy = gy0 + ly;
        if (ly < T || ly >= RH - T || gy >= N) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int lx = tx + 32 * i, gx = gx0 + lx;
            if (lx < T || lx >= RW - T || gx >= N) continue;
            size_t g = (size_t)gy * N + gx;
            u_out[g] = su[ly * RW + lx];
            v_out[g] = v[j][i];
        }
    }
}
'''

_CACHE = {}


def _kernel(J, T):
    key = (J, T)
    if key not in _CACHE:
        name = f"ap_multi<{J},{T}>"
        mod = cp.RawModule(code=_SRC, options=("-std=c++17", "--use_fast_math"),
                           name_expressions=[name])
        _CACHE[key] = mod.get_function(name)
    return _CACHE[key]


class Stepper:
    J = 8      # región 128 x 64
    T = 8      # pasos fusionados por lanzamiento

    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cu = [cp.asarray(t) for t in self.u]
        self.cv = [cp.asarray(t) for t in self.v]
        self.cur = 0
        self.fn = _kernel(self.J, self.T)
        f = cp.float32
        self.sc = (cp.int32(self.N),) , tuple(f(p[k]) for k in ("dt", "D_h2", "k", "a", "b", "eps0", "mu1", "mu2"))
        OW, OH = 128 - 2 * self.T, 8 * self.J - 2 * self.T
        self.grid = ((self.N + OW - 1) // OW, (self.N + OH - 1) // OH)

    def step(self, n):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        Nt, params = self.sc
        with stream:
            while n > 0:
                s = min(n, self.T)
                i, o = self.cur, 1 - self.cur
                self.fn(self.grid, (32, 8, 1),
                        (self.cu[i], self.cv[i], self.cu[o], self.cv[o], Nt[0], cp.int32(s)) + params)
                self.cur = o
                n -= s

    def state(self):
        return self.u[self.cur], self.v[self.cur]
