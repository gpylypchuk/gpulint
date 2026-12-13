"""Aliev-Panfilov 2D, fp32, con blocking temporal: cada bloque CUDA carga un tile con halo T
en registros/shared y avanza T pasos de Euler sin volver a memoria global (misma ecuación,
mismo esquema explícito y mismas condiciones de Neumann que la referencia)."""
import torch
import cupy as cp

_SRC = r"""
#define BX 32
extern "C" __global__ void __launch_bounds__(BX*BY)
ap_multi(const float* __restrict__ u_in, const float* __restrict__ v_in,
         float* __restrict__ u_out, float* __restrict__ v_out, int N, int steps,
         float dt, float Dh2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    const int RX = BX*PX, RY = BY*PY, OX = RX - 2*T, OY = RY - 2*T;
    __shared__ float su[RY][RX + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int ox0 = blockIdx.x*OX - T, oy0 = blockIdx.y*OY - T;
    float u[PY][PX], v[PY][PX];
    #pragma unroll
    for (int i = 0; i < PY; i++) {
        int gy = min(max(oy0 + ty + BY*i, 0), N-1);
        #pragma unroll
        for (int j = 0; j < PX; j++) {
            int gx = min(max(ox0 + tx + BX*j, 0), N-1);
            u[i][j] = u_in[(size_t)gy*N + gx];
            v[i][j] = v_in[(size_t)gy*N + gx];
        }
    }
    const float km = k;
    for (int s = 0; s < steps; s++) {
        #pragma unroll
        for (int i = 0; i < PY; i++)
            #pragma unroll
            for (int j = 0; j < PX; j++) su[ty + BY*i][tx + BX*j] = u[i][j];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < PY; i++) {
            int ly = ty + BY*i, gy = oy0 + ly;
            bool top = (gy <= 0) || (ly == 0);
            bool bot = (gy >= N-1) || (ly == RY-1);
            #pragma unroll
            for (int j = 0; j < PX; j++) {
                int lx = tx + BX*j, gx = ox0 + lx;
                float c = u[i][j], vv = v[i][j];
                float n = top ? c : su[ly-1][lx];
                float so = bot ? c : su[ly+1][lx];
                float w = ((gx <= 0) || (lx == 0)) ? c : su[ly][lx-1];
                float e = ((gx >= N-1) || (lx == RX-1)) ? c : su[ly][lx+1];
                float lap = n + so + w + e - 4.0f*c;
                float du = Dh2*lap - km*c*(c - a)*(c - 1.0f) - c*vv;
                float eps = eps0 + mu1*vv / (c + mu2);
                float dv = eps*(-vv - km*c*(c - b - 1.0f));
                u[i][j] = c + dt*du;
                v[i][j] = vv + dt*dv;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < PY; i++) {
        int ly = ty + BY*i, gy = oy0 + ly;
        if (ly < T || ly >= T + OY || gy >= N) continue;
        #pragma unroll
        for (int j = 0; j < PX; j++) {
            int lx = tx + BX*j, gx = ox0 + lx;
            if (lx < T || lx >= T + OX || gx >= N) continue;
            u_out[(size_t)gy*N + gx] = u[i][j];
            v_out[(size_t)gy*N + gx] = v[i][j];
        }
    }
}
"""

_cache = {}


def _get_kernel(PX, PY, BY, T):
    key = (PX, PY, BY, T)
    if key not in _cache:
        src = f"#define PX {PX}\n#define PY {PY}\n#define BY {BY}\n#define T {T}\n" + _SRC
        mod = cp.RawModule(code=src, options=("-std=c++14",))
        _cache[key] = mod.get_function("ap_multi")
    return _cache[key]


class Stepper:
    CONFIG = (4, 8, 8, 8)  # PX, PY, BY, T

    def __init__(self, u0, v0, p, config=None):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cur = 0
        self.cfg = config or self.CONFIG
        PX, PY, BY, T = self.cfg
        self.kern = _get_kernel(PX, PY, BY, T)
        OX, OY = 32 * PX - 2 * T, BY * PY - 2 * T
        N = self.N
        self.grid = ((N + OX - 1) // OX, (N + OY - 1) // OY, 1)
        self.block = (32, BY, 1)
        self.T = T
        f = cp.float32
        self.pargs = tuple(f(p[x]) for x in ("dt", "D_h2", "k", "a", "b", "eps0", "mu1", "mu2"))

    def step(self, n):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        N = cp.int32(self.N)
        with stream:
            while n > 0:
                s = min(n, self.T)
                i, o = self.cur, 1 - self.cur
                self.kern(self.grid, self.block,
                          (self.u[i].data_ptr(), self.v[i].data_ptr(),
                           self.u[o].data_ptr(), self.v[o].data_ptr(), N, cp.int32(s)) + self.pargs)
                self.cur = o
                n -= s

    def state(self):
        return self.u[self.cur], self.v[self.cur]
