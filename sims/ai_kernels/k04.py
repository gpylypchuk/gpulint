"""Aliev-Panfilov 2D optimizado: CUDA C++ (NVRTC vía cupy) con bloqueo temporal.

Cada bloque carga un tile (EY x EX) de u en memoria compartida (v queda en registros, porque
su actualización es local), avanza T pasos de Euler dentro del chip con un halo de T celdas que
se va invalidando de a una por paso, y escribe sólo el interior. Así el tráfico a DRAM baja ~T
veces. Misma ecuación, mismo esquema explícito y mismas condiciones de Neumann (vecino fuera de
la grilla = la celda misma), en fp32.
"""
import numpy as np
import torch
import cupy as cp

_SRC = r"""
template<int T, int EX, int EY>
__global__ void __launch_bounds__(512)
ap_tb(const float* __restrict__ u_in, const float* __restrict__ v_in,
      float* __restrict__ u_out, float* __restrict__ v_out, int N,
      float dt, float Dh2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    constexpr int CX = EX / 32, CY = EY / 16;
    constexpr int OX = EX - 2 * T, OY = EY - 2 * T;
    __shared__ float s[EY][EX];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int gx0 = blockIdx.x * OX - T, gy0 = blockIdx.y * OY - T;
    float u[CY][CX], v[CY][CX];
    #pragma unroll
    for (int j = 0; j < CY; ++j) {
        const int r = ty + 16 * j;
        const int gy = min(max(gy0 + r, 0), N - 1);
        #pragma unroll
        for (int i = 0; i < CX; ++i) {
            const int c = tx + 32 * i;
            const int gx = min(max(gx0 + c, 0), N - 1);
            const size_t idx = (size_t)gy * N + gx;
            u[j][i] = __ldg(u_in + idx);
            v[j][i] = __ldg(v_in + idx);
            s[r][c] = u[j][i];
        }
    }
    __syncthreads();
    const float b1 = b + 1.0f;
    #pragma unroll 1
    for (int st = 0; st < T; ++st) {
        float nu[CY][CX];
        #pragma unroll
        for (int j = 0; j < CY; ++j) {
            const int r = ty + 16 * j;
            const int gy = gy0 + r;
            const int rn = (gy <= 0 || r == 0) ? r : r - 1;
            const int rs = (gy >= N - 1 || r == EY - 1) ? r : r + 1;
            #pragma unroll
            for (int i = 0; i < CX; ++i) {
                const int c = tx + 32 * i;
                const int gx = gx0 + c;
                const int cw = (gx <= 0 || c == 0) ? c : c - 1;
                const int ce = (gx >= N - 1 || c == EX - 1) ? c : c + 1;
                const float cc = u[j][i], vv = v[j][i];
                const float lap = s[rn][c] + s[rs][c] + s[r][cw] + s[r][ce] - 4.0f * cc;
                const float du = Dh2 * lap - k * cc * (cc - a) * (cc - 1.0f) - cc * vv;
                const float eps = eps0 + __fdividef(mu1 * vv, cc + mu2);
                const float dv = eps * (-vv - k * cc * (cc - b1));
                nu[j][i] = cc + dt * du;
                v[j][i] = vv + dt * dv;
            }
        }
        if (st + 1 < T) {
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < CY; ++j)
                #pragma unroll
                for (int i = 0; i < CX; ++i) {
                    u[j][i] = nu[j][i];
                    s[ty + 16 * j][tx + 32 * i] = nu[j][i];
                }
            __syncthreads();
        } else {
            #pragma unroll
            for (int j = 0; j < CY; ++j)
                #pragma unroll
                for (int i = 0; i < CX; ++i) u[j][i] = nu[j][i];
        }
    }
    #pragma unroll
    for (int j = 0; j < CY; ++j) {
        const int r = ty + 16 * j;
        const int gy = gy0 + r;
        if (r < T || r >= EY - T || gy >= N) continue;
        #pragma unroll
        for (int i = 0; i < CX; ++i) {
            const int c = tx + 32 * i;
            const int gx = gx0 + c;
            if (c < T || c >= EX - T || gx >= N) continue;
            const size_t idx = (size_t)gy * N + gx;
            u_out[idx] = u[j][i];
            v_out[idx] = v[j][i];
        }
    }
}
"""

TMAX = 8
EX, EY = 128, 64
_mod_cache = {}


def _get_module():
    key = (TMAX, EX, EY)
    if key not in _mod_cache:
        names = [f"ap_tb<{t},{EX},{EY}>" for t in range(1, TMAX + 1)]
        mod = cp.RawModule(code=_SRC, options=("-std=c++17", "--use_fast_math"),
                           name_expressions=names)
        _mod_cache[key] = (mod, {t: mod.get_function(f"ap_tb<{t},{EX},{EY}>")
                                 for t in range(1, TMAX + 1)})
    return _mod_cache[key][1]


class Stepper:
    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().float().clone(), torch.empty_like(u0, dtype=torch.float32)]
        self.v = [v0.contiguous().float().clone(), torch.empty_like(v0, dtype=torch.float32)]
        self.cur = 0
        self.fns = _get_module()
        f = np.float32
        self.sc = (np.int32(self.N), f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                   f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))
        self.ptr_u = [np.uint64(t.data_ptr()) for t in self.u]
        self.ptr_v = [np.uint64(t.data_ptr()) for t in self.v]

    def _launch(self, T):
        N = self.N
        ox, oy = EX - 2 * T, EY - 2 * T
        grid = ((N + ox - 1) // ox, (N + oy - 1) // oy)
        i, o = self.cur, 1 - self.cur
        self.fns[T](grid, (32, 16, 1),
                    (self.ptr_u[i], self.ptr_v[i], self.ptr_u[o], self.ptr_v[o]) + self.sc)
        self.cur = o

    def step(self, n):
        stream = torch.cuda.current_stream()
        with cp.cuda.ExternalStream(stream.cuda_stream):
            full, rem = divmod(int(n), TMAX)
            for _ in range(full):
                self._launch(TMAX)
            if rem:
                self._launch(rem)

    def state(self):
        return self.u[self.cur], self.v[self.cur]
