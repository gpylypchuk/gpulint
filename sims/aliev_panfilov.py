"""Aliev-Panfilov 2D simulation: PyTorch fp32 reference + parametrized Triton kernel (SPEC 3.1-3.4, 3.8).

Block: `block` may be an int (square tile) or a (BLOCK_Y, BLOCK_X) tuple. Default DEFAULT_BLOCK=(4, 64)
with DEFAULT_WARPS=2 (fastest measured at 512^2 and 2048^2). All block sizes give bitwise-identical results.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch

from sims._triton import triton, tl

DEFAULT_BLOCK = (4, 64)
DEFAULT_WARPS = 2


@dataclass
class APParams:
    k: float = 8.0
    a: float = 0.15
    b: float = 0.1
    eps0: float = 0.01
    mu1: float = 0.11
    mu2: float = 0.3
    D: float = 1.0
    h: float = 1.0
    dt: float = 0.02  # to be calibrated

    @property
    def D_h2(self) -> float:
        return self.D / self.h ** 2


@dataclass(frozen=True)
class PrecisionConfig:
    u_dtype: torch.dtype = torch.float32
    v_dtype: torch.dtype = torch.float32
    compute_f32: bool = True
    dt_mult: int = 1
    compute_f64: bool = False  # árbitro: cómputo fp64 (tiene prioridad sobre compute_f32)

    def name(self) -> str:
        bits = lambda d: {torch.float16: "16", torch.float64: "64"}.get(d, "32")
        c = "64" if self.compute_f64 else ("32" if self.compute_f32 else "16")
        return f"u{bits(self.u_dtype)}-v{bits(self.v_dtype)}-c{c}-dt{self.dt_mult}"


ALL_CONFIGS = [
    PrecisionConfig(u, v, c, m)
    for u, v, c, m in itertools.product(
        (torch.float32, torch.float16), (torch.float32, torch.float16), (True, False), (1, 2))
]
FP32 = PrecisionConfig()
FP64 = PrecisionConfig(torch.float64, torch.float64, True, 1, compute_f64=True)


# ----------------------------------------------------------------------------- torch reference
def torch_step(u, v, p: APParams, dt=None):
    """fp32 reference step, Neumann BCs via replicate padding (unfused)."""
    dt = p.dt if dt is None else dt
    u = u.float(); v = v.float()
    up = torch.nn.functional.pad(u[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    lap = up[:-2, 1:-1] + up[2:, 1:-1] + up[1:-1, :-2] + up[1:-1, 2:] - 4.0 * u
    du = p.D_h2 * lap - p.k * u * (u - p.a) * (u - 1.0) - u * v
    eps = p.eps0 + p.mu1 * v / (u + p.mu2)
    dv = eps * (-v - p.k * u * (u - p.b - 1.0))
    return u + dt * du, v + dt * dv


# ----------------------------------------------------------------------------- triton kernel
@triton.jit
def ap_step(u_ptr, v_ptr, u_out_ptr, v_out_ptr, N,
            dt, D_h2, k, a, b, eps0, mu1, mu2,
            BLOCK_Y: tl.constexpr, BLOCK_X: tl.constexpr, COMPUTE_F32: tl.constexpr,
            COMPUTE_F64: tl.constexpr):
    py = tl.program_id(0)
    px = tl.program_id(1)
    ys = py * BLOCK_Y + tl.arange(0, BLOCK_Y)[:, None]
    xs = px * BLOCK_X + tl.arange(0, BLOCK_X)[None, :]
    mask = (ys < N) & (xs < N)

    # Neumann: neighbour outside the grid is the cell itself
    ym = tl.maximum(ys - 1, 0)
    yp = tl.minimum(ys + 1, N - 1)
    xm = tl.maximum(xs - 1, 0)
    xp = tl.minimum(xs + 1, N - 1)

    c = tl.load(u_ptr + ys * N + xs, mask=mask, other=0.0)
    n = tl.load(u_ptr + ym * N + xs, mask=mask, other=0.0)
    s = tl.load(u_ptr + yp * N + xs, mask=mask, other=0.0)
    w = tl.load(u_ptr + ys * N + xm, mask=mask, other=0.0)
    e = tl.load(u_ptr + ys * N + xp, mask=mask, other=0.0)
    v = tl.load(v_ptr + ys * N + xs, mask=mask, other=0.0)

    # Force the compute dtype explicitly: loaded values AND scalar args, otherwise
    # fp32 scalars silently promote fp16 math to fp32.
    if COMPUTE_F64:
        CT: tl.constexpr = tl.float64
    elif COMPUTE_F32:
        CT: tl.constexpr = tl.float32
    else:
        CT: tl.constexpr = tl.float16
    c = c.to(CT); n = n.to(CT); s = s.to(CT); w = w.to(CT); e = e.to(CT); v = v.to(CT)
    dt = dt.to(CT); D_h2 = D_h2.to(CT); k = k.to(CT); a = a.to(CT); b = b.to(CT)
    eps0 = eps0.to(CT); mu1 = mu1.to(CT); mu2 = mu2.to(CT)

    lap = n + s + w + e - 4.0 * c
    du = D_h2 * lap - k * c * (c - a) * (c - 1.0) - c * v
    eps = eps0 + mu1 * v / (c + mu2)
    dv = eps * (-v - k * c * (c - b - 1.0))

    u_new = c + dt * du
    v_new = v + dt * dv
    tl.store(u_out_ptr + ys * N + xs, u_new.to(u_out_ptr.dtype.element_ty), mask=mask)
    tl.store(v_out_ptr + ys * N + xs, v_new.to(v_out_ptr.dtype.element_ty), mask=mask)


def _block_xy(block):
    return (block, block) if isinstance(block, int) else tuple(block)


def triton_step(u, v, u_out, v_out, p: APParams, cfg: PrecisionConfig = FP32,
                block=DEFAULT_BLOCK, num_warps: int = DEFAULT_WARPS) -> None:
    N = u.shape[0]
    by, bx = _block_xy(block)
    grid = (triton.cdiv(N, by), triton.cdiv(N, bx))
    # scalars are passed as 0-d fp32 values; kernel casts them to the compute dtype
    ap_step[grid](u, v, u_out, v_out, N,
                  float(p.dt * cfg.dt_mult), float(p.D_h2), float(p.k), float(p.a), float(p.b),
                  float(p.eps0), float(p.mu1), float(p.mu2),
                  BLOCK_Y=by, BLOCK_X=bx, COMPUTE_F32=cfg.compute_f32,
                  COMPUTE_F64=cfg.compute_f64, num_warps=num_warps)


class Sim:
    """Double-buffered simulation state on GPU for one config."""

    def __init__(self, u0, v0, p: APParams, cfg: PrecisionConfig = FP32, block=DEFAULT_BLOCK,
                 backend: str = "triton", chunk: int = 20, num_warps: int = DEFAULT_WARPS,
                 cuda_variant: str = "naive", cuda_block=(32, 8)):
        """backend: "triton" (kernel Triton), "cuda" (CUDA C++ vía CuPy, sims/aliev_panfilov_cuda.py) o "torch"."""
        assert chunk % 2 == 0
        self.p, self.cfg, self.block, self.backend = p, cfg, block, backend
        self.cuda_variant, self.cuda_block = cuda_variant, tuple(cuda_block)
        self.num_warps, self.chunk = num_warps, chunk
        self._bu = [u0.to(cfg.u_dtype).contiguous().clone(), torch.empty_like(u0, dtype=cfg.u_dtype)]
        self._bv = [v0.to(cfg.v_dtype).contiguous().clone(), torch.empty_like(v0, dtype=cfg.v_dtype)]
        self._bu[1].copy_(self._bu[0]); self._bv[1].copy_(self._bv[0])
        self._cur = 0
        self._graph = None

    @property
    def u(self):
        return self._bu[self._cur]

    @property
    def v(self):
        return self._bv[self._cur]

    def _step_once(self):
        i, o = self._cur, 1 - self._cur
        if self.backend == "triton":
            triton_step(self._bu[i], self._bv[i], self._bu[o], self._bv[o], self.p, self.cfg,
                        self.block, self.num_warps)
        elif self.backend == "cuda":
            from sims.aliev_panfilov_cuda import cuda_step
            cuda_step(self._bu[i], self._bv[i], self._bu[o], self._bv[o], self.p, self.cfg,
                      self.cuda_variant, self.cuda_block)
        else:
            dt = self.p.dt * self.cfg.dt_mult
            un, vn = torch_step(self._bu[i], self._bv[i], self.p, dt)
            self._bu[o].copy_(un); self._bv[o].copy_(vn)
        self._cur = o

    def _capture(self):
        assert self._cur == 0
        # warmup/compile outside the graph; the state is restored after capture
        su, sv = self._bu[0].clone(), self._bv[0].clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._step_once(); self._step_once()  # compile
        torch.cuda.current_stream().wait_stream(s)
        self._cur = 0
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(self.chunk):
                self._step_once()
        self._cur = 0
        self._bu[0].copy_(su); self._bv[0].copy_(sv)
        self._graph = g

    def step(self, n: int):
        if self.backend not in ("triton", "cuda") or n < self.chunk + 1:
            for _ in range(n):
                self._step_once()
            return
        if self._cur == 1:  # graph runs buffer 0 -> 1 -> ... -> 0
            self._step_once(); n -= 1
        if self._graph is None:
            self._capture()
        for _ in range(n // self.chunk):
            self._graph.replay()
        for _ in range(n % self.chunk):
            self._step_once()


# ----------------------------------------------------------------------------- initial condition
def initial_condition(N, kind="broken_front", device="cuda", seed=None, noise=0.0):
    """Initial condition on an N x N grid. Sizes are fractions of N.

    - "broken_front" (used for all results): half front u=1 for x in [0.50N, 0.53N), top half only, with
      refractory tissue v=2 behind it (x in [0.40N, 0.50N)). The free end at y=N/2 curls into a spiral near the
      centre.
    - "legacy_front": u=1 for x in [0.05N, 0.10N) on the full height, v=0.8 for x in [0.10N, 0.40N), top half.
    - "spot": u=1 in a centred square [0.45N, 0.55N)^2.

    noise > 0 adds noise * N(0, 1) to u (reproducible with `seed`).
    """
    u = torch.zeros(N, N, device=device, dtype=torch.float32)
    v = torch.zeros(N, N, device=device, dtype=torch.float32)
    f = lambda x: int(round(x * N))
    if kind == "broken_front":
        # Medio frente centrado: u=1 en una franja vertical en x in [0.5N, 0.53N], solo en la mitad superior;
        # detrás (izquierda) tejido refractario (v alto), para que se propague solo hacia la derecha.
        # El extremo libre en y=N/2 se enrolla y forma una espiral cerca del centro.
        u[:f(0.5), f(0.50):f(0.53)] = 1.0
        v[:f(0.5), f(0.40):f(0.50)] = 2.0
    elif kind == "legacy_front":
        u[:, f(0.05):f(0.10)] = 1.0
        v[f(0.0):f(0.5), f(0.10):f(0.40)] = 0.8
    elif kind == "spot":
        u[f(0.45):f(0.55), f(0.45):f(0.55)] = 1.0
    else:
        raise ValueError(kind)
    if noise > 0:
        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)
        u += noise * torch.randn(N, N, device=device, generator=g)
    return u, v
