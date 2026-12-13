"""Aliev-Panfilov 2D optimizado: bloqueo temporal (varios pasos Euler por kernel) en CUDA C++ (NVRTC vía cupy).

Cada bloque carga un tile (con halo de T celdas) de u y v, avanza T pasos completos en memoria
compartida/registros (u en smem para los vecinos, v solo en registros) y escribe el interior válido.
Así el tráfico a DRAM baja ~T veces. Misma ecuación, mismo esquema (Euler explícito, Neumann), fp32.
"""
import torch
import cupy as cp

_SRC = r"""
#define TW %(TW)d
#define TH %(TH)d
#define R  %(R)d
#define T  %(T)d
extern "C" __global__ void __launch_bounds__(TW * (TH / R))
ap_multi(const float* __restrict__ u_in, const float* __restrict__ v_in,
         float* __restrict__ u_out, float* __restrict__ v_out, int N, int nsteps,
         float dt, float D_h2, float k, float a, float b, float eps0, float mu1, float mu2)
{
    __shared__ float su[TH][TW];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int ox = blockIdx.x * (TW - 2 * T) - T;
    const int oy = blockIdx.y * (TH - 2 * T) - T;
    const int gx = ox + tx;
    const int gxc = min(max(gx, 0), N - 1);
    const int y0 = ty * R;
    float u[R], v[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int gy = oy + y0 + r;
        int gyc = min(max(gy, 0), N - 1);
        u[r] = __ldg(u_in + (size_t)gyc * N + gxc);
        v[r] = __ldg(v_in + (size_t)gyc * N + gxc);
    }
    const int xm = (gx <= 0 || tx == 0) ? tx : tx - 1;
    const int xp = (gx >= N - 1 || tx == TW - 1) ? tx : tx + 1;
    const int gy0 = oy + y0;

    for (int s = 0; s < nsteps; ++s) {
        #pragma unroll
        for (int r = 0; r < R; ++r) su[y0 + r][tx] = u[r];
        __syncthreads();
        float north = (y0 == 0) ? u[0] : su[y0 - 1][tx];
        float south = (y0 + R == TH) ? u[R - 1] : su[y0 + R][tx];
        float prev_u = north;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int gy = gy0 + r;
            const float c = u[r], vv = v[r];
            const float next_u = (r == R - 1) ? south : u[r + 1];
            float nn = (gy <= 0) ? c : prev_u;
            float ss = (gy >= N - 1) ? c : next_u;
            prev_u = c;
            const float w = su[y0 + r][xm], e = su[y0 + r][xp];
            const float lap = (nn + ss) + (w + e) - 4.0f * c;
            const float du = D_h2 * lap - k * c * (c - a) * (c - 1.0f) - c * vv;
            const float eps = eps0 + __fdividef(mu1 * vv, c + mu2);
            const float dv = eps * (-vv - k * c * (c - b - 1.0f));
            u[r] = c + dt * du;
            v[r] = vv + dt * dv;
        }
        if (s + 1 < nsteps) __syncthreads();
    }
    if (tx >= T && tx < TW - T && gx < N) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int ly = y0 + r;
            int gy = oy + ly;
            if (ly >= T && ly < TH - T && gy < N) {
                u_out[(size_t)gy * N + gx] = u[r];
                v_out[(size_t)gy * N + gx] = v[r];
            }
        }
    }
}
"""

_cache = {}


def _get_kernel(TW, TH, R, T):
    key = (TW, TH, R, T)
    if key not in _cache:
        mod = cp.RawModule(code=_SRC % dict(TW=TW, TH=TH, R=R, T=T), options=("-std=c++14",))
        _cache[key] = mod.get_function("ap_multi")
    return _cache[key]


class Stepper:
    CFG = (128, 64, 16, 8)  # TW, TH, R (filas por hilo), T (pasos por lanzamiento)

    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone().float(), torch.empty_like(u0, dtype=torch.float32)]
        self.v = [v0.contiguous().clone().float(), torch.empty_like(v0, dtype=torch.float32)]
        self.cur = 0
        TW, TH, R, T = self.CFG
        self.kern = _get_kernel(TW, TH, R, T)
        N = self.N
        self.grid = ((N + TW - 2 * T - 1) // (TW - 2 * T), (N + TH - 2 * T - 1) // (TH - 2 * T), 1)
        self.block = (TW, TH // R, 1)
        self.T = T
        self.pargs = tuple(cp.float32(p[k]) for k in ("dt", "D_h2", "k", "a", "b", "eps0", "mu1", "mu2"))
        u0p, u1p = cp.uint64(self.u[0].data_ptr()), cp.uint64(self.u[1].data_ptr())
        v0p, v1p = cp.uint64(self.v[0].data_ptr()), cp.uint64(self.v[1].data_ptr())
        n_arg = cp.int32(N)
        self._ptrs_n = ((u0p, v0p, u1p, v1p, n_arg), (u1p, v1p, u0p, v0p, n_arg))
        self._s_args = tuple(cp.int32(s) for s in range(T + 1))
        self._full_args = (self._ptrs_n[0] + (self._s_args[T],) + self.pargs,
                           self._ptrs_n[1] + (self._s_args[T],) + self.pargs)
        self._stream_ptr = None
        self._stream = None

    def step(self, n):
        if n <= 0:
            return
        sp = torch.cuda.current_stream().cuda_stream
        if sp != self._stream_ptr:
            self._stream_ptr = sp
            self._stream = cp.cuda.ExternalStream(sp)
        kern = self.kern
        grid = self.grid
        block = self.block
        T = self.T
        stream = self._stream
        full_args = self._full_args
        cur = self.cur
        while n >= T:
            kern(grid, block, full_args[cur], stream=stream)
            cur ^= 1
            n -= T
        if n > 0:
            kern(grid, block, self._ptrs_n[cur] + (self._s_args[n],) + self.pargs, stream=stream)
            cur ^= 1
        self.cur = cur

    def state(self):
        return self.u[self.cur], self.v[self.cur]
