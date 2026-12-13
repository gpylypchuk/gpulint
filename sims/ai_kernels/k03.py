"""Aliev-Panfilov 2D, Euler explícito, Neumann (clamp). Versión optimizada:
temporal blocking en CUDA C++ (NVRTC vía cupy): cada bloque carga un tile con halo H
en memoria compartida y avanza hasta H pasos sin volver a memoria global. fp32 en todo.
"""
import torch
import cupy as cp

_SRC = r'''
#if FASTDIV
#define DIV(x,y) __fdividef(x,y)
#else
#define DIV(x,y) ((x)/(y))
#endif
extern "C" __global__ void __launch_bounds__(BX*BY)
ap_multi(const float* __restrict__ u, const float* __restrict__ v,
         float* __restrict__ uo, float* __restrict__ vo, const int N, const int nsteps,
         const float dt, const float D_h2, const float k, const float a, const float b,
         const float eps0, const float mu1, const float mu2)
{
    constexpr int WX = TX + 2*H, WY = TY + 2*H;
    __shared__ float su[2][WY][WX];
    __shared__ float sv[WY][WX];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x*TX - H, y0 = blockIdx.y*TY - H;
    for (int ly = ty; ly < WY; ly += BY) {
        int gy = min(max(y0 + ly, 0), N - 1);
        for (int lx = tx; lx < WX; lx += BX) {
            int gx = min(max(x0 + lx, 0), N - 1);
            su[0][ly][lx] = u[(size_t)gy*N + gx];
            sv[ly][lx] = v[(size_t)gy*N + gx];
        }
    }
    __syncthreads();
    const float b1 = b + 1.0f;
#if VAR == 0
    for (int s = 1; s <= nsteps; ++s) {
        const int ci = (s - 1) & 1;
        for (int ly = s + ty; ly < WY - s; ly += BY) {
            const int gy = y0 + ly;
            if (gy < 0 || gy >= N) continue;
            const int lyn = (gy == 0) ? ly : ly - 1;
            const int lys = (gy == N - 1) ? ly : ly + 1;
            for (int lx = s + tx; lx < WX - s; lx += BX) {
                const int gx = x0 + lx;
                if (gx < 0 || gx >= N) continue;
                const int lxw = (gx == 0) ? lx : lx - 1;
                const int lxe = (gx == N - 1) ? lx : lx + 1;
                const float c = su[ci][ly][lx];
                const float vv = sv[ly][lx];
                const float lap = su[ci][lyn][lx] + su[ci][lys][lx] + su[ci][ly][lxw] + su[ci][ly][lxe] - 4.0f*c;
                const float du = D_h2*lap - k*c*(c - a)*(c - 1.0f) - c*vv;
                const float eps = eps0 + mu1*DIV(vv, c + mu2);
                const float dv = eps*(-vv - k*c*(c - b1));
                su[ci ^ 1][ly][lx] = c + dt*du;
                sv[ly][lx] = vv + dt*dv;
            }
        }
        __syncthreads();
    }
#else
    // cada thread recorre una franja vertical contigua de filas, con n y c en registros
    constexpr int RCH = (WY + BY - 1) / BY;
    for (int s = 1; s <= nsteps; ++s) {
        const int ci = (s - 1) & 1;
        const int r0 = max(s + ty*RCH, s), r1 = min(s + (ty+1)*RCH, WY - s);
        for (int lx = s + tx; lx < WX - s; lx += BX) {
            const int gx = x0 + lx;
            if (gx < 0 || gx >= N || r0 >= r1) continue;
            const int lxw = (gx == 0) ? lx : lx - 1;
            const int lxe = (gx == N - 1) ? lx : lx + 1;
            float up = su[ci][r0 - 1][lx];
            float c = su[ci][r0][lx];
            for (int ly = r0; ly < r1; ++ly) {
                const float dn = su[ci][ly + 1][lx];
                const int gy = y0 + ly;
                if (gy >= 0 && gy < N) {
                    const float nn = (gy == 0) ? c : up;
                    const float ss = (gy == N - 1) ? c : dn;
                    const float vv = sv[ly][lx];
                    const float lap = nn + ss + su[ci][ly][lxw] + su[ci][ly][lxe] - 4.0f*c;
                    const float du = D_h2*lap - k*c*(c - a)*(c - 1.0f) - c*vv;
                    const float eps = eps0 + mu1*DIV(vv, c + mu2);
                    const float dv = eps*(-vv - k*c*(c - b1));
                    su[ci ^ 1][ly][lx] = c + dt*du;
                    sv[ly][lx] = vv + dt*dv;
                }
                up = c; c = dn;
            }
        }
        __syncthreads();
    }
#endif
    const int co = nsteps & 1;
    for (int ly = H + ty; ly < H + TY; ly += BY) {
        const int gy = y0 + ly;
        if (gy >= N) break;
        for (int lx = H + tx; lx < H + TX; lx += BX) {
            const int gx = x0 + lx;
            if (gx >= N) break;
            uo[(size_t)gy*N + gx] = su[co][ly][lx];
            vo[(size_t)gy*N + gx] = sv[ly][lx];
        }
    }
}
'''

_cache = {}


def _get_kernel(TX, TY, H, BX, BY, VAR=0, FASTDIV=0):
    key = (TX, TY, H, BX, BY, VAR, FASTDIV)
    if key not in _cache:
        opts = ('-std=c++17', f'-DTX={TX}', f'-DTY={TY}', f'-DH={H}', f'-DBX={BX}', f'-DBY={BY}', f'-DVAR={VAR}', f'-DFASTDIV={FASTDIV}')
        mod = cp.RawModule(code=_SRC, options=opts)
        _cache[key] = mod.get_function('ap_multi')
    return _cache[key]


class Stepper:
    CFG = dict(TX=32, TY=32, H=8, BX=32, BY=8)

    def __init__(self, u0, v0, p, cfg=None):
        self.p = p
        self.N = u0.shape[0]
        self.cfg = dict(self.CFG if cfg is None else cfg)
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cur = 0
        c = self.cfg
        self.kern = _get_kernel(c['TX'], c['TY'], c['H'], c['BX'], c['BY'], c.get('VAR', 0), c.get('FASTDIV', 0))
        self.grid = ((self.N + c['TX'] - 1) // c['TX'], (self.N + c['TY'] - 1) // c['TY'], 1)
        self.block = (c['BX'], c['BY'], 1)
        f = cp.float32
        self.scal = (f(p["dt"]), f(p["D_h2"]), f(p["k"]), f(p["a"]), f(p["b"]),
                     f(p["eps0"]), f(p["mu1"]), f(p["mu2"]))
        self.ptrs = [(self.u[i].data_ptr(), self.v[i].data_ptr()) for i in range(2)]

    def step(self, n):
        H = self.cfg['H']
        N = cp.int32(self.N)
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            while n > 0:
                m = min(n, H)
                i, o = self.cur, 1 - self.cur
                self.kern(self.grid, self.block,
                          (self.ptrs[i][0], self.ptrs[i][1], self.ptrs[o][0], self.ptrs[o][1],
                           N, cp.int32(m)) + self.scal)
                self.cur = o
                n -= m

    def state(self):
        return self.u[self.cur], self.v[self.cur]
