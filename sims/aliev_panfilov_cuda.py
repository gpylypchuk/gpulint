"""Backend CUDA C++ del paso de Aliev–Panfilov (CuPy RawModule, compilado con NVRTC para sm_75).

Misma discretización que el kernel Triton (sims/aliev_panfilov.py): Euler explícito, Laplaciano de 5 puntos, bordes
Neumann (el vecino fuera de la grilla es la celda misma), mismo orden de operaciones. Templates:
  TU, TV: tipo de almacenamiento de u y v (float / __half);  TC: tipo de cómputo (float / __half).
Los escalares llegan como float y se convierten a TC dentro del kernel (como hace el kernel Triton).
Variantes (para el barrido de optimizaciones):
  "naive":  un hilo por celda, bloque 2D (BX, BY).
  "vec2":   un hilo por par de celdas contiguas en x, loads/stores de 2 elementos (float2 / __half2). Requiere N par.
  "smem":   tile de u en memoria compartida con halo de 1 celda; v se lee directo.
Intercambio con torch por DLPack (sin copias); los lanzamientos van al stream actual de torch, así que se pueden
capturar en un CUDA Graph de torch.
"""
from __future__ import annotations

import cupy
import numpy as np
import torch

from sims.aliev_panfilov import APParams, PrecisionConfig, FP32

_SRC = r"""
#include <cuda_fp16.h>

template <typename TO, typename TI> __device__ __forceinline__ TO cv(TI x);
template <> __device__ __forceinline__ float  cv<float, float>(float x)   { return x; }
template <> __device__ __forceinline__ float  cv<float, __half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ __half cv<__half, float>(float x)  { return __float2half_rn(x); }
template <> __device__ __forceinline__ __half cv<__half, __half>(__half x){ return x; }

template <typename TC>
__device__ __forceinline__ void ap_cell(TC c, TC n, TC s, TC w, TC e, TC v,
                                        TC dt, TC D_h2, TC k, TC a, TC b, TC eps0, TC mu1, TC mu2,
                                        TC &u_new, TC &v_new) {
    const TC one = cv<TC, float>(1.0f), four = cv<TC, float>(4.0f);
    TC lap = n + s + w + e - four * c;
    TC du = D_h2 * lap - k * c * (c - a) * (c - one) - c * v;
    TC eps = eps0 + mu1 * v / (c + mu2);
    TC dv = eps * (-v - k * c * (c - b - one));
    u_new = c + dt * du;
    v_new = v + dt * dv;
}

#define AP_SCALARS float dt_, float D_h2_, float k_, float a_, float b_, float eps0_, float mu1_, float mu2_
#define AP_CAST TC dt = cv<TC, float>(dt_), D_h2 = cv<TC, float>(D_h2_), k = cv<TC, float>(k_), a = cv<TC, float>(a_), \
                   b = cv<TC, float>(b_), eps0 = cv<TC, float>(eps0_), mu1 = cv<TC, float>(mu1_), mu2 = cv<TC, float>(mu2_);

template <typename TU, typename TV, typename TC>
__global__ void ap_naive(const TU* __restrict__ u, const TV* __restrict__ vv, TU* __restrict__ uo, TV* __restrict__ vo,
                         int N, AP_SCALARS) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N) return;
    AP_CAST
    int ym = max(y - 1, 0), yp = min(y + 1, N - 1), xm = max(x - 1, 0), xp = min(x + 1, N - 1);
    TC c = cv<TC, TU>(u[y * N + x]), n = cv<TC, TU>(u[ym * N + x]), s = cv<TC, TU>(u[yp * N + x]);
    TC w = cv<TC, TU>(u[y * N + xm]), e = cv<TC, TU>(u[y * N + xp]), v = cv<TC, TV>(vv[y * N + x]);
    TC un, vn;
    ap_cell<TC>(c, n, s, w, e, v, dt, D_h2, k, a, b, eps0, mu1, mu2, un, vn);
    uo[y * N + x] = cv<TU, TC>(un);
    vo[y * N + x] = cv<TV, TC>(vn);
}

template <typename T> struct Vec2;
template <> struct Vec2<float>  { typedef float2  t; };
template <> struct Vec2<__half> { typedef __half2 t; };
template <typename T> __device__ __forceinline__ void ld2(const T* p, T& a, T& b);
template <> __device__ __forceinline__ void ld2<float>(const float* p, float& a, float& b) {
    float2 q = *reinterpret_cast<const float2*>(p); a = q.x; b = q.y; }
template <> __device__ __forceinline__ void ld2<__half>(const __half* p, __half& a, __half& b) {
    __half2 q = *reinterpret_cast<const __half2*>(p); a = __low2half(q); b = __high2half(q); }
template <typename T> __device__ __forceinline__ void st2(T* p, T a, T b);
template <> __device__ __forceinline__ void st2<float>(float* p, float a, float b) {
    *reinterpret_cast<float2*>(p) = make_float2(a, b); }
template <> __device__ __forceinline__ void st2<__half>(__half* p, __half a, __half b) {
    *reinterpret_cast<__half2*>(p) = __halves2half2(a, b); }

template <typename TU, typename TV, typename TC>
__global__ void ap_vec2(const TU* __restrict__ u, const TV* __restrict__ vv, TU* __restrict__ uo, TV* __restrict__ vo,
                        int N, AP_SCALARS) {
    int x0 = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x0 >= N || y >= N) return;
    AP_CAST
    int ym = max(y - 1, 0), yp = min(y + 1, N - 1), xm = max(x0 - 1, 0), xp = min(x0 + 2, N - 1);
    TU c0, c1, n0, n1, s0, s1; TV v0, v1;
    ld2<TU>(u + y * N + x0, c0, c1); ld2<TU>(u + ym * N + x0, n0, n1); ld2<TU>(u + yp * N + x0, s0, s1);
    ld2<TV>(vv + y * N + x0, v0, v1);
    TU wv = u[y * N + xm], ev = u[y * N + xp];
    TC C0 = cv<TC, TU>(c0), C1 = cv<TC, TU>(c1);
    TC un0, vn0, un1, vn1;
    ap_cell<TC>(C0, cv<TC, TU>(n0), cv<TC, TU>(s0), cv<TC, TU>(wv), C1, cv<TC, TV>(v0),
                dt, D_h2, k, a, b, eps0, mu1, mu2, un0, vn0);
    ap_cell<TC>(C1, cv<TC, TU>(n1), cv<TC, TU>(s1), C0, cv<TC, TU>(ev), cv<TC, TV>(v1),
                dt, D_h2, k, a, b, eps0, mu1, mu2, un1, vn1);
    st2<TU>(uo + y * N + x0, cv<TU, TC>(un0), cv<TU, TC>(un1));
    st2<TV>(vo + y * N + x0, cv<TV, TC>(vn0), cv<TV, TC>(vn1));
}

template <typename TU, typename TV, typename TC>
__global__ void ap_smem(const TU* __restrict__ u, const TV* __restrict__ vv, TU* __restrict__ uo, TV* __restrict__ vo,
                        int N, AP_SCALARS) {
    extern __shared__ unsigned char smem_raw[];
    TU* tile = reinterpret_cast<TU*>(smem_raw);
    const int BX = blockDim.x, BY = blockDim.y, TW = BX + 2;
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * BX + tx, y = blockIdx.y * BY + ty;
    int gx0 = blockIdx.x * BX - 1, gy0 = blockIdx.y * BY - 1;
    for (int i = ty * BX + tx; i < (BY + 2) * TW; i += BX * BY) {   // tile with 1-cell halo, clamped indices (Neumann)
        int ly = i / TW, lx = i % TW;
        int gy = min(max(gy0 + ly, 0), N - 1), gx = min(max(gx0 + lx, 0), N - 1);
        tile[i] = u[gy * N + gx];
    }
    __syncthreads();
    if (x >= N || y >= N) return;
    AP_CAST
    // at the grid edge the clamped neighbour is the cell itself
    int ly = ty + 1, lx = tx + 1;
    TC c = cv<TC, TU>(tile[ly * TW + lx]);
    TC n = cv<TC, TU>(tile[(ly - 1) * TW + lx]), s = cv<TC, TU>(tile[(ly + 1) * TW + lx]);
    TC w = cv<TC, TU>(tile[ly * TW + lx - 1]), e = cv<TC, TU>(tile[ly * TW + lx + 1]);
    if (y == 0) n = c;  if (y == N - 1) s = c;  if (x == 0) w = c;  if (x == N - 1) e = c;
    TC v = cv<TC, TV>(vv[y * N + x]);
    TC un, vn;
    ap_cell<TC>(c, n, s, w, e, v, dt, D_h2, k, a, b, eps0, mu1, mu2, un, vn);
    uo[y * N + x] = cv<TU, TC>(un);
    vo[y * N + x] = cv<TV, TC>(vn);
}
// ---------------------------------------------------------------- section 9: u fp16 + encoded v, compute fp32, vec2
// MODE 0: v fp16 round-to-nearest; 1: v fp16 stochastic rounding; 2: kahan8 (v = hi fp16 + int8 residual * unit)
__device__ __forceinline__ __half sr_f16(float x, unsigned idx) {
    unsigned h = __float_as_uint(x) ^ (idx * 0x9E3779B1u);
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    float rnd = (float)(h >> 8) * (1.0f / 16777216.0f);
    float ax = fabsf(x);
    __half r = __float2half_rn(ax);
    short rb = __half_as_short(r);
    short lo_b = (__half2float(r) > ax) ? (short)(rb - 1) : rb;
    short hi_b = (short)(lo_b + 1);
    float lo = __half2float(__short_as_half(lo_b)), hi = __half2float(__short_as_half(hi_b));
    float pr = (ax - lo) / (hi - lo);
    short pick = (rnd < pr) ? hi_b : lo_b;
    if (x < 0.0f) pick = (short)(pick | (short)0x8000);
    return __short_as_half(pick);
}
__device__ __forceinline__ float k8_unit(float hf) { return fmaxf(fabsf(hf), 6.103515625e-05f) * 3.814697265625e-06f; }

template <int MODE>
__global__ void ap_trick_vec2(const __half* __restrict__ u, const __half* __restrict__ vv, const signed char* __restrict__ va,
                              __half* __restrict__ uo, __half* __restrict__ vo, signed char* __restrict__ vao,
                              int N, AP_SCALARS) {
    typedef float TC;
    int x0 = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x0 >= N || y >= N) return;
    AP_CAST
    int ym = max(y - 1, 0), yp = min(y + 1, N - 1), xm = max(x0 - 1, 0), xp = min(x0 + 2, N - 1);
    __half c0, c1, n0, n1, s0, s1, h0, h1;
    ld2<__half>(u + y * N + x0, c0, c1); ld2<__half>(u + ym * N + x0, n0, n1); ld2<__half>(u + yp * N + x0, s0, s1);
    ld2<__half>(vv + y * N + x0, h0, h1);
    float V0 = __half2float(h0), V1 = __half2float(h1);
    if (MODE == 2) {
        char2 r = *reinterpret_cast<const char2*>(va + y * N + x0);
        V0 += (float)r.x * k8_unit(V0); V1 += (float)r.y * k8_unit(V1);
    }
    float C0 = __half2float(c0), C1 = __half2float(c1);
    float un0, vn0, un1, vn1;
    ap_cell<float>(C0, __half2float(n0), __half2float(s0), __half2float(u[y * N + xm]), C1, V0,
                   dt, D_h2, k, a, b, eps0, mu1, mu2, un0, vn0);
    ap_cell<float>(C1, __half2float(n1), __half2float(s1), C0, __half2float(u[y * N + xp]), V1,
                   dt, D_h2, k, a, b, eps0, mu1, mu2, un1, vn1);
    st2<__half>(uo + y * N + x0, __float2half_rn(un0), __float2half_rn(un1));
    int i0 = y * N + x0;
    if (MODE == 1) {
        st2<__half>(vo + i0, sr_f16(vn0, (unsigned)i0), sr_f16(vn1, (unsigned)(i0 + 1)));
    } else if (MODE == 2) {
        __half q0 = __float2half_rn(vn0), q1 = __float2half_rn(vn1);
        float f0 = __half2float(q0), f1 = __half2float(q1);
        float r0 = fminf(fmaxf((vn0 - f0) / k8_unit(f0), -127.0f), 127.0f);
        float r1 = fminf(fmaxf((vn1 - f1) / k8_unit(f1), -127.0f), 127.0f);
        st2<__half>(vo + i0, q0, q1);
        char2 rr; rr.x = (signed char)(r0 >= 0.0f ? r0 + 0.5f : r0 - 0.5f); rr.y = (signed char)(r1 >= 0.0f ? r1 + 0.5f : r1 - 0.5f);
        *reinterpret_cast<char2*>(vao + i0) = rr;
    } else {
        st2<__half>(vo + i0, __float2half_rn(vn0), __float2half_rn(vn1));
    }
}"""

_T = {torch.float32: "float", torch.float16: "__half"}
VARIANTS = ("naive", "vec2", "smem")
DEFAULT_VARIANT, DEFAULT_CUDA_BLOCK = "naive", (32, 8)
_names = [f"ap_{var}<{tu},{tv},{tc}>" for var in VARIANTS for tu in ("float", "__half")
          for tv in ("float", "__half") for tc in ("float", "__half")] + [f"ap_trick_vec2<{m}>" for m in (0, 1, 2)]
TRICK_MODES = {"rn": 0, "sr": 1, "kahan8": 2}
_module = None


def _mod():
    global _module
    if _module is None:
        _module = cupy.RawModule(code=_SRC, options=("-std=c++14",),  # CuPy agrega -arch del dispositivo (sm_75 en la 2060)
                                 name_expressions=_names)
    return _module


_views: dict = {}


def _view(t: torch.Tensor):
    """Vista CuPy del tensor por DLPack (sin copia), cacheada por puntero/dtype/forma."""
    key = (t.data_ptr(), t.dtype, tuple(t.shape))
    v = _views.get(key)
    if v is None:
        if torch.cuda.is_current_stream_capturing():
            # durante la captura de un CUDA Graph, __dlpack__ de torch sincroniza streams (prohibido): vista por
            # puntero, también sin copia. El tensor sigue siendo dueño de la memoria.
            mem = cupy.cuda.UnownedMemory(t.data_ptr(), t.numel() * t.element_size(), t)
            v = cupy.ndarray(tuple(t.shape), dtype=_CP[t.dtype], memptr=cupy.cuda.MemoryPointer(mem, 0))
        else:
            v = cupy.from_dlpack(t)
        _views[key] = v
    return v


_CP = {torch.float32: cupy.float32, torch.float16: cupy.float16, torch.int8: cupy.int8}


def cuda_trick_step(u, v, a, uo, vo, ao, p: APParams, mode: str, block=(32, 8)) -> None:
    """Sección 9 en CUDA vec2: u fp16, v fp16 (rn / sr) o fp16 + residuo int8 (kahan8), cómputo fp32."""
    N = u.shape[0]
    assert N % 2 == 0 and u.dtype == torch.float16 and v.dtype == torch.float16
    a = v if a is None else a
    ao = vo if ao is None else ao
    k = _mod().get_function(f"ap_trick_vec2<{TRICK_MODES[mode]}>")
    bx, by = block
    f32 = np.float32
    stream = cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    k(((N // 2 + bx - 1) // bx, (N + by - 1) // by), (bx, by),
      (_view(u), _view(v), _view(a), _view(uo), _view(vo), _view(ao), np.int32(N), f32(p.dt), f32(p.D_h2), f32(p.k),
       f32(p.a), f32(p.b), f32(p.eps0), f32(p.mu1), f32(p.mu2)), stream=stream)


def cuda_step(u, v, u_out, v_out, p: APParams, cfg: PrecisionConfig = FP32, variant: str = DEFAULT_VARIANT,
              block=DEFAULT_CUDA_BLOCK) -> None:
    if cfg.compute_f64 or u.dtype == torch.float64:
        raise ValueError("el backend CUDA no implementa fp64 (el árbitro usa el kernel Triton)")
    assert u.is_contiguous() and v.is_contiguous() and u_out.is_contiguous() and v_out.is_contiguous()
    N = u.shape[0]
    tc = "float" if cfg.compute_f32 else "__half"
    k = _mod().get_function(f"ap_{variant}<{_T[u.dtype]},{_T[v.dtype]},{tc}>")
    bx, by = block
    if variant == "vec2":
        assert N % 2 == 0, "vec2 requiere N par"
        grid = ((N // 2 + bx - 1) // bx, (N + by - 1) // by)
    else:
        grid = ((N + bx - 1) // bx, (N + by - 1) // by)
    shmem = (bx + 2) * (by + 2) * u.element_size() if variant == "smem" else 0
    f32 = np.float32
    stream = cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    k(grid, (bx, by), (_view(u), _view(v), _view(u_out), _view(v_out), np.int32(N),
                       f32(p.dt * cfg.dt_mult), f32(p.D_h2), f32(p.k), f32(p.a), f32(p.b), f32(p.eps0), f32(p.mu1),
                       f32(p.mu2)), shared_mem=shmem, stream=stream)
