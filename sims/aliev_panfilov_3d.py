"""Aliev–Panfilov 3D (exploratorio): referencia PyTorch fp32 + kernel Triton, stencil de 7 puntos, bordes Neumann.

Mismos parámetros y discretización que el 2D (sims/aliev_panfilov.py, ect.params): h=0.5, dt=0.02, D=1,
así que D·dt/h² = 0.08 ≤ 1/6 (límite de estabilidad del Euler explícito en 3D).
Estado: tensores contiguos (N, N, N) indexados [z, y, x].
"""
from __future__ import annotations

import torch

from sims._triton import triton, tl
from sims.aliev_panfilov import APParams, PrecisionConfig, FP32, initial_condition

BLOCK = 512
WARPS = 4


# ----------------------------------------------------------------------------- referencia torch
def torch_step_3d(u, v, p: APParams, dt=None):
    """Paso fp32 de referencia, Neumann vía padding replicate (sin fusionar)."""
    dt = p.dt if dt is None else dt
    u = u.float(); v = v.float()
    up = torch.nn.functional.pad(u[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    lap = (up[:-2, 1:-1, 1:-1] + up[2:, 1:-1, 1:-1] + up[1:-1, :-2, 1:-1] + up[1:-1, 2:, 1:-1]
           + up[1:-1, 1:-1, :-2] + up[1:-1, 1:-1, 2:] - 6.0 * u)
    du = p.D_h2 * lap - p.k * u * (u - p.a) * (u - 1.0) - u * v
    eps = p.eps0 + p.mu1 * v / (u + p.mu2)
    dv = eps * (-v - p.k * u * (u - p.b - 1.0))
    return u + dt * du, v + dt * dv


# ----------------------------------------------------------------------------- kernel triton
@triton.jit
def ap_step_3d(u_ptr, v_ptr, u_out_ptr, v_out_ptr, N,
               dt, D_h2, k, a, b, eps0, mu1, mu2,
               BLOCK: tl.constexpr, COMPUTE_F32: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    NN = N * N
    mask = idx < NN * N
    z = idx // NN
    y = (idx // N) % N
    x = idx % N
    # Neumann: el vecino fuera de la grilla es la propia celda
    zm = tl.maximum(z - 1, 0); zp = tl.minimum(z + 1, N - 1)
    ym = tl.maximum(y - 1, 0); yp = tl.minimum(y + 1, N - 1)
    xm = tl.maximum(x - 1, 0); xp = tl.minimum(x + 1, N - 1)
    base_zy = z * NN + y * N

    c = tl.load(u_ptr + idx, mask=mask, other=0.0)
    n1 = tl.load(u_ptr + zm * NN + y * N + x, mask=mask, other=0.0)
    n2 = tl.load(u_ptr + zp * NN + y * N + x, mask=mask, other=0.0)
    n3 = tl.load(u_ptr + z * NN + ym * N + x, mask=mask, other=0.0)
    n4 = tl.load(u_ptr + z * NN + yp * N + x, mask=mask, other=0.0)
    n5 = tl.load(u_ptr + base_zy + xm, mask=mask, other=0.0)
    n6 = tl.load(u_ptr + base_zy + xp, mask=mask, other=0.0)
    v = tl.load(v_ptr + idx, mask=mask, other=0.0)

    if COMPUTE_F32:
        CT: tl.constexpr = tl.float32
    else:
        CT: tl.constexpr = tl.float16
    c = c.to(CT); n1 = n1.to(CT); n2 = n2.to(CT); n3 = n3.to(CT); n4 = n4.to(CT)
    n5 = n5.to(CT); n6 = n6.to(CT); v = v.to(CT)
    dt = dt.to(CT); D_h2 = D_h2.to(CT); k = k.to(CT); a = a.to(CT); b = b.to(CT)
    eps0 = eps0.to(CT); mu1 = mu1.to(CT); mu2 = mu2.to(CT)

    lap = n1 + n2 + n3 + n4 + n5 + n6 - 6.0 * c
    du = D_h2 * lap - k * c * (c - a) * (c - 1.0) - c * v
    eps = eps0 + mu1 * v / (c + mu2)
    dv = eps * (-v - k * c * (c - b - 1.0))
    tl.store(u_out_ptr + idx, (c + dt * du).to(u_out_ptr.dtype.element_ty), mask=mask)
    tl.store(v_out_ptr + idx, (v + dt * dv).to(v_out_ptr.dtype.element_ty), mask=mask)


def triton_step_3d(u, v, u_out, v_out, p: APParams, cfg: PrecisionConfig = FP32) -> None:
    assert not cfg.compute_f64 and cfg.dt_mult == 1
    N = u.shape[0]
    grid = (triton.cdiv(N * N * N, BLOCK),)
    ap_step_3d[grid](u, v, u_out, v_out, N,
                     float(p.dt), float(p.D_h2), float(p.k), float(p.a), float(p.b),
                     float(p.eps0), float(p.mu1), float(p.mu2),
                     BLOCK=BLOCK, COMPUTE_F32=cfg.compute_f32, num_warps=WARPS)


class Sim3D:
    """Estado con doble buffer en GPU; pasos agrupados en un CUDA Graph de `chunk` pasos (par)."""

    def __init__(self, u0, v0, p: APParams, cfg: PrecisionConfig = FP32, chunk: int = 50):
        assert chunk % 2 == 0
        self.p, self.cfg, self.chunk = p, cfg, chunk
        self._bu = [u0.to(cfg.u_dtype).contiguous().clone(), torch.empty_like(u0, dtype=cfg.u_dtype)]
        self._bv = [v0.to(cfg.v_dtype).contiguous().clone(), torch.empty_like(v0, dtype=cfg.v_dtype)]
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
        triton_step_3d(self._bu[i], self._bv[i], self._bu[o], self._bv[o], self.p, self.cfg)
        self._cur = o

    def _capture(self):
        su, sv = self._bu[0].clone(), self._bv[0].clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._step_once(); self._step_once()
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
        if n < self.chunk + 1:
            for _ in range(n):
                self._step_once()
            return
        if self._cur == 1:
            self._step_once(); n -= 1
        if self._graph is None:
            self._capture()
        for _ in range(n // self.chunk):
            self._graph.replay()
        for _ in range(n % self.chunk):
            self._step_once()


# ----------------------------------------------------------------------------- condición inicial
N_REF_2D = 512  # grilla de la CI 2D calibrada


def broken_front_phys(N, device="cuda"):
    """"broken_front" con los anchos en celdas de la CI 2D a N=512 (frente de 15 celdas, refractario de 51 detrás),
    centrado: frente en x∈[N/2, N/2+15), v=2 en x∈[N/2-51, N/2), solo y < N/2. A N=512 coincide con la CI 2D."""
    f = lambda x: int(round(x * N_REF_2D))
    c = N // 2
    u = torch.zeros(N, N, device=device); v = torch.zeros(N, N, device=device)
    u[:c, c:c + f(0.53) - f(0.50)] = 1.0
    v[:c, max(c - (f(0.50) - f(0.40)), 0):c] = 2.0
    return u, v


def initial_condition_3d(N, device="cuda", seed=None, noise=0.0, kind="phys"):
    """CI 2D extendida en z (onda de rollo con filamento recto paralelo a z) + noise·N(0,1) en u.

    kind="frac": la CI 2D tal cual (tamaños como fracción de N). A N=128 el frente queda de 4 celdas y no propaga.
    kind="phys": mismos anchos en celdas que la CI 2D a N=512 (broken_front_phys). Es la que usa el exploratorio.
    """
    if kind == "frac":
        u2, v2 = initial_condition(N, "broken_front", device=device)
    else:
        u2, v2 = broken_front_phys(N, device)
    u = u2[None].expand(N, N, N).contiguous()
    v = v2[None].expand(N, N, N).contiguous()
    if noise > 0:
        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)
        u += noise * torch.randn(N, N, N, device=device, generator=g)
    return u, v
