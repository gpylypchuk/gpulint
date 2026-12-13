"""Demo visual: Aliev–Panfilov 3D en ventrículos idealizados (máscara de tejido en una grilla cartesiana).

Mismo modelo y parámetros que el 3D exploratorio (sims/aliev_panfilov_3d.py). Solo se actualizan las celdas de tejido;
en el Laplaciano, un vecino fuera del tejido (o fuera de la grilla) cuenta como la propia celda: sin flujo en la
superficie. Fuera del tejido u = v = 0 siempre.

Geometría (en unidades del modelo; celdas = unidades / h), eje largo = z, punta abajo, base cortada en z = Z_BASE:
- VI: elipsoide prolato truncado de pared gruesa. Endocardio semiejes (R_LV, R_LV, L_LV), epicardio (+T_LV).
- VD: cáscara en media luna pegada al costado +x del VI. Su cavidad es el elipsoide VD_endo menos el epicardio del VI
  (el septo es la pared del VI); su pared libre es VD_epi menos VD_endo, fuera del VI.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sims._triton import triton, tl
from sims.aliev_panfilov import APParams, PrecisionConfig, FP32

BLOCK = 512
WARPS = 4


@dataclass(frozen=True)
class HeartGeom:
    N: int = 256          # celdas por lado
    h: float = 0.5        # unidades por celda -> dominio de N*h unidades
    z_base: float = 120.0
    lv_c: tuple = (50.0, 64.0)   # centro (x, y) del VI
    R_LV: float = 30.0    # radio endocardio VI
    L_LV: float = 98.0    # semieje largo endocardio VI (desde la base hacia la punta)
    T_LV: float = 13.0    # espesor de pared VI
    rv_c: tuple = (64.0, 64.0)   # centro (x, y) del VD
    RV_ax: tuple = (52.0, 38.0, 82.0)  # semiejes endocardio VD (x, y, z)
    T_RV: float = 7.0     # espesor de pared libre VD


def coords(g: HeartGeom, device="cuda"):
    c = (torch.arange(g.N, device=device, dtype=torch.float32) + 0.5) * g.h
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return x, y, z


def heart_mask(g: HeartGeom = HeartGeom(), device="cuda") -> torch.Tensor:
    """Máscara bool (N, N, N) indexada [z, y, x]."""
    x, y, z = coords(g, device)
    dz = z - g.z_base
    below = dz <= 0

    def ell(cx, cy, ax, ay, az):
        return ((x - cx) / ax) ** 2 + ((y - cy) / ay) ** 2 + (dz / az) ** 2 <= 1.0

    lv_endo = ell(*g.lv_c, g.R_LV, g.R_LV, g.L_LV)
    lv_epi = ell(*g.lv_c, g.R_LV + g.T_LV, g.R_LV + g.T_LV, g.L_LV + g.T_LV)
    ax, ay, az = g.RV_ax
    rv_endo = ell(*g.rv_c, ax, ay, az)
    rv_epi = ell(*g.rv_c, ax + g.T_RV, ay + g.T_RV, az + g.T_RV)
    lv = lv_epi & ~lv_endo
    rv_wall = rv_epi & ~rv_endo & ~lv_epi
    m = (lv | rv_wall) & below
    # descartar la cara de la base que quede en el borde de la grilla
    m[:, :, :1] = False; m[:, :, -1:] = False; m[:, :1] = False; m[:, -1:] = False; m[:1] = False; m[-1:] = False
    return m


def sphere(g: HeartGeom, center, radius, device="cuda"):
    x, y, z = coords(g, device)
    return (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2 <= radius ** 2


# ----------------------------------------------------------------------------- referencia torch
def torch_step_masked(u, v, mask, p: APParams, dt=None):
    dt = p.dt if dt is None else dt
    u = u.float(); v = v.float()
    pad = lambda t: torch.nn.functional.pad(t[None, None].float(), (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    up, mp = pad(u), pad(mask)
    nb = [(slice(0, -2), slice(1, -1), slice(1, -1)), (slice(2, None), slice(1, -1), slice(1, -1)),
          (slice(1, -1), slice(0, -2), slice(1, -1)), (slice(1, -1), slice(2, None), slice(1, -1)),
          (slice(1, -1), slice(1, -1), slice(0, -2)), (slice(1, -1), slice(1, -1), slice(2, None))]
    lap = sum(torch.where(mp[s] > 0, up[s], u) for s in nb) - 6.0 * u
    du = p.D_h2 * lap - p.k * u * (u - p.a) * (u - 1.0) - u * v
    eps = p.eps0 + p.mu1 * v / (u + p.mu2)
    dv = eps * (-v - p.k * u * (u - p.b - 1.0))
    z = torch.zeros_like(u)
    return torch.where(mask, u + dt * du, z), torch.where(mask, v + dt * dv, z)


# ----------------------------------------------------------------------------- kernel triton
@triton.jit
def ap_step_masked(u_ptr, v_ptr, m_ptr, u_out_ptr, v_out_ptr, N,
                   dt, D_h2, k, a, b, eps0, mu1, mu2,
                   BLOCK: tl.constexpr, COMPUTE_F32: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    NN = N * N
    inb = idx < NN * N
    m = tl.load(m_ptr + idx, mask=inb, other=0) != 0
    act = inb & m
    z = idx // NN
    y = (idx // N) % N
    x = idx % N
    i1 = tl.maximum(z - 1, 0) * NN + y * N + x
    i2 = tl.minimum(z + 1, N - 1) * NN + y * N + x
    i3 = z * NN + tl.maximum(y - 1, 0) * N + x
    i4 = z * NN + tl.minimum(y + 1, N - 1) * N + x
    i5 = z * NN + y * N + tl.maximum(x - 1, 0)
    i6 = z * NN + y * N + tl.minimum(x + 1, N - 1)

    if COMPUTE_F32:
        CT: tl.constexpr = tl.float32
    else:
        CT: tl.constexpr = tl.float16
    c = tl.load(u_ptr + idx, mask=act, other=0.0).to(CT)
    v = tl.load(v_ptr + idx, mask=act, other=0.0).to(CT)
    lap = -6.0 * c
    s = tl.zeros_like(c)
    mn = tl.load(m_ptr + i1, mask=act, other=0) != 0
    s += tl.where(mn, tl.load(u_ptr + i1, mask=act & mn, other=0.0).to(CT), c)
    mn = tl.load(m_ptr + i2, mask=act, other=0) != 0
    s += tl.where(mn, tl.load(u_ptr + i2, mask=act & mn, other=0.0).to(CT), c)
    mn = tl.load(m_ptr + i3, mask=act, other=0) != 0
    s += tl.where(mn, tl.load(u_ptr + i3, mask=act & mn, other=0.0).to(CT), c)
    mn = tl.load(m_ptr + i4, mask=act, other=0) != 0
    s += tl.where(mn, tl.load(u_ptr + i4, mask=act & mn, other=0.0).to(CT), c)
    mn = tl.load(m_ptr + i5, mask=act, other=0) != 0
    s += tl.where(mn, tl.load(u_ptr + i5, mask=act & mn, other=0.0).to(CT), c)
    mn = tl.load(m_ptr + i6, mask=act, other=0) != 0
    s += tl.where(mn, tl.load(u_ptr + i6, mask=act & mn, other=0.0).to(CT), c)

    dt = dt.to(CT); D_h2 = D_h2.to(CT); k = k.to(CT); a = a.to(CT); b = b.to(CT)
    eps0 = eps0.to(CT); mu1 = mu1.to(CT); mu2 = mu2.to(CT)
    lap = s + lap
    du = D_h2 * lap - k * c * (c - a) * (c - 1.0) - c * v
    eps = eps0 + mu1 * v / (c + mu2)
    dv = eps * (-v - k * c * (c - b - 1.0))
    tl.store(u_out_ptr + idx, (c + dt * du).to(u_out_ptr.dtype.element_ty), mask=act)
    tl.store(v_out_ptr + idx, (v + dt * dv).to(v_out_ptr.dtype.element_ty), mask=act)


def triton_step_masked(u, v, m_u8, u_out, v_out, p: APParams, cfg: PrecisionConfig = FP32) -> None:
    assert not cfg.compute_f64 and cfg.dt_mult == 1
    N = u.shape[0]
    grid = (triton.cdiv(N * N * N, BLOCK),)
    ap_step_masked[grid](u, v, m_u8, u_out, v_out, N,
                         float(p.dt), float(p.D_h2), float(p.k), float(p.a), float(p.b),
                         float(p.eps0), float(p.mu1), float(p.mu2),
                         BLOCK=BLOCK, COMPUTE_F32=cfg.compute_f32, num_warps=WARPS)


class HeartSim:
    """Doble buffer + CUDA Graph de `chunk` pasos. Ambos buffers arrancan en cero fuera del tejido y el kernel nunca
    escribe ahí, así que u = v = 0 fuera del tejido siempre."""

    def __init__(self, mask, p: APParams, cfg: PrecisionConfig = FP32, chunk: int = 50):
        assert chunk % 2 == 0
        self.p, self.cfg, self.chunk = p, cfg, chunk
        self.mask = mask
        self.m8 = mask.to(torch.uint8).contiguous()
        z = lambda dt: torch.zeros(mask.shape, device=mask.device, dtype=dt)
        self._bu = [z(cfg.u_dtype), z(cfg.u_dtype)]
        self._bv = [z(cfg.v_dtype), z(cfg.v_dtype)]
        self._cur = 0
        self._graph = None

    @property
    def u(self):
        return self._bu[self._cur]

    @property
    def v(self):
        return self._bv[self._cur]

    def stimulate(self, region):
        """u = 1 en region ∩ tejido (en el buffer actual)."""
        self.u.masked_fill_(region & self.mask, 1.0)

    def state(self):
        return self.u.clone(), self.v.clone(), self._cur

    def load_state(self, st):
        u, v, cur = st
        self._cur = cur
        self._bu[cur].copy_(u); self._bv[cur].copy_(v)

    def _step_once(self):
        i, o = self._cur, 1 - self._cur
        triton_step_masked(self._bu[i], self._bv[i], self.m8, self._bu[o], self._bv[o], self.p, self.cfg)
        self._cur = o

    def _capture(self):
        cur0 = self._cur
        su = [t.clone() for t in self._bu]; sv = [t.clone() for t in self._bv]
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
        for t, b in zip(self._bu, su): t.copy_(b)
        for t, b in zip(self._bv, sv): t.copy_(b)
        self._cur = cur0
        self._graph = g

    def step(self, n: int):
        if self._graph is None and n >= self.chunk:
            self._capture()
        if self._cur == 1 and n > 0:
            self._step_once(); n -= 1
        if self._graph is not None:
            for _ in range(n // self.chunk):
                self._graph.replay()
            n %= self.chunk
        for _ in range(n):
            self._step_once()

    def excited_fraction(self):
        return float((self.u.float() > 0.5).sum() / self.mask.sum())
