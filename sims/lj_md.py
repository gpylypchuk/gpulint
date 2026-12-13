"""Fluido de Lennard-Jones 3D en GPU (PyTorch), unidades reducidas (σ = m = k_B = 1).

N = 4000 partículas (red FCC 10×10×10 de partida), ρ = 0.8, caja periódica, corte rc = 2.5 con potencial
desplazado, velocity Verlet + termostato de Berendsen. Fuerzas por pares densos (N×N) con imagen mínima.

Candidatos (ver gpulint/md.py):
  fp32       referencia
  fp64       árbitro
  fp16       posiciones y fuerzas guardadas en fp16 (cálculo de fuerzas en fp32, velocidades fp32)
  bug:eps    ε de Lennard-Jones mal copiado (EPS_BUG en vez de 1.0), todo lo demás fp32
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

N_SIDE = 10                    # 4·10³ = 4000 partículas
RHO = 0.8
T0 = 1.0
RC = 2.5
DT = 0.005
TAU_T = 0.1                    # Berendsen
STEPS_MELT = 400               # a T = 3 para fundir la FCC
STEPS_EQ = 800
STEPS_PROD = 2000
SNAP_EVERY = 100
R_MAX = 3.5                    # g(r) y muestra de distancias para W1
NBINS = 140
EPS_BUG = 0.995                # "1.0" mal copiado


@dataclass
class MDConfig:
    name: str = "fp32"
    dtype: torch.dtype = torch.float32
    store16: bool = False      # posiciones y fuerzas guardadas en fp16
    eps: float = 1.0


CONFIGS = {
    "fp32": MDConfig("fp32"),
    "fp64": MDConfig("fp64", dtype=torch.float64),
    "fp16": MDConfig("fp16", store16=True),
    "bug:eps": MDConfig("bug:eps", eps=EPS_BUG),
}


def box_length(n=4 * N_SIDE ** 3, rho=RHO):
    return (n / rho) ** (1 / 3)


def fcc(n_side=N_SIDE, L=None, device="cuda", dtype=torch.float64):
    L = L or box_length(4 * n_side ** 3)
    a = L / n_side
    base = torch.tensor([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]], dtype=dtype, device=device)
    g = torch.stack(torch.meshgrid(*[torch.arange(n_side, dtype=dtype, device=device)] * 3, indexing="ij"), -1)
    return ((g.reshape(-1, 1, 3) + base) * a).reshape(-1, 3) + 0.25 * a


def forces(x, L, eps=1.0, rc=RC):
    """Fuerzas y energía potencial total (LJ truncado y desplazado). x: (N,3) en el dtype de cómputo."""
    dx = x[:, None, :] - x[None, :, :]
    dx -= L * torch.round(dx / L)
    r2 = (dx * dx).sum(-1)
    r2.fill_diagonal_(4 * rc * rc)
    m = r2 < rc * rc
    inv2 = torch.where(m, 1.0 / r2, torch.zeros_like(r2))
    inv6 = inv2 * inv2 * inv2
    fmag = 24 * eps * inv2 * inv6 * (2 * inv6 - 1)
    f = (fmag[..., None] * dx).sum(1)
    shift = 4 * eps * (rc ** -12 - rc ** -6)
    U = 0.5 * torch.where(m, 4 * eps * inv6 * (inv6 - 1) - shift, torch.zeros_like(r2)).sum()
    return f, U


SKIN = 0.5
REBUILD = 10
K_NB = 128


def neighbor_list(x, L, rc=RC, skin=SKIN, k=K_NB):
    """Lista de Verlet: los k vecinos más cercanos (radio rc+skin) de cada partícula, -1 = vacío."""
    dx = x[:, None, :] - x[None, :, :]
    dx -= L * torch.round(dx / L)
    r2 = (dx * dx).sum(-1)
    r2.fill_diagonal_(float("inf"))
    d, idx = torch.topk(r2, k, dim=1, largest=False)
    assert bool((d[:, -1] > (rc + skin) ** 2).all()), "lista de vecinos llena: subir K_NB"
    return torch.where(d < (rc + skin) ** 2, idx, torch.full_like(idx, -1))


def forces_nb(x, L, nb, eps=1.0, rc=RC):
    """Como forces(), pero sobre la lista de vecinos (N,K)."""
    valid = nb >= 0
    dx = x[:, None, :] - x[nb.clamp_min(0)]
    dx -= L * torch.round(dx / L)
    r2 = (dx * dx).sum(-1)
    m = valid & (r2 < rc * rc)
    inv2 = torch.where(m, 1.0 / r2, torch.zeros_like(r2))
    inv6 = inv2 * inv2 * inv2
    fmag = 24 * eps * inv2 * inv6 * (2 * inv6 - 1)
    f = (fmag[..., None] * dx).sum(1)
    shift = 4 * eps * (rc ** -12 - rc ** -6)
    U = 0.5 * torch.where(m, 4 * eps * inv6 * (inv6 - 1) - shift, torch.zeros_like(r2)).sum()
    return f, U


def _store(t, cfg):
    return t.half().to(cfg.dtype) if cfg.store16 else t


def run(cfg: MDConfig, seed: int, keep_final=False, device="cuda") -> dict:
    """Una corrida: FCC + velocidades aleatorias (semilla) → fusión → equilibrado → producción.

    Devuelve los invariantes: T_mean, U_mean (por partícula), D (difusión, pendiente MSD/6) y la muestra de
    distancias de pares (_usample, para W1 vía ect.add_w1) y el histograma g(r) (_gr)."""
    dt_ = cfg.dtype
    L = box_length()
    n = 4 * N_SIDE ** 3
    g = torch.Generator(device=device).manual_seed(1000 + seed)
    x = fcc(L=L, device=device, dtype=dt_)
    v = torch.randn(n, 3, generator=g, device=device, dtype=torch.float64).to(dt_)
    v -= v.mean(0)
    x = _store(x, cfg)
    nb = neighbor_list(x, L)
    f, U = forces_nb(x, L, nb, cfg.eps)
    f = _store(f, cfg)
    disp = torch.zeros_like(x)
    T_s, U_s, msd_t, msd = [], [], [], []
    dists, hist = [], torch.zeros(NBINS, device=device, dtype=torch.float64)
    ndof = 3 * n - 3
    total = STEPS_MELT + STEPS_EQ + STEPS_PROD
    for step in range(total):
        Tt = 3.0 if step < STEPS_MELT else T0
        v = v + 0.5 * DT * f
        xn = x + DT * v
        xn = xn - L * torch.floor(xn / L)
        xn = _store(xn, cfg)
        d = xn - x
        d -= L * torch.round(d / L)
        disp += d
        x = xn
        if step % REBUILD == REBUILD - 1:
            nb = neighbor_list(x, L)
        f, U = forces_nb(x, L, nb, cfg.eps)
        f = _store(f, cfg)
        v = v + 0.5 * DT * f
        K = (v * v).sum()
        T = K / ndof
        lam = torch.sqrt(1 + DT / TAU_T * (Tt / T - 1))
        v = v * lam
        p = step - STEPS_MELT - STEPS_EQ
        if p == 0:
            disp.zero_()
        if p >= 0:
            if p % 10 == 0:
                T_s.append(T); U_s.append(U / n)
            if p % SNAP_EVERY == SNAP_EVERY - 1:
                msd_t.append((p + 1) * DT); msd.append((disp.double() ** 2).sum(1).mean())
                ds = pair_distances(x.double(), L, g)
                dists.append(ds[torch.randperm(ds.numel(), generator=g, device=device)[:5000]].float())
                hist += torch.histc(ds, NBINS, 0, R_MAX)
    T_mean = float(torch.stack(T_s).double().mean())
    U_mean = float(torch.stack(U_s).double().mean())
    tt = torch.tensor(msd_t, dtype=torch.float64)
    mm = torch.stack(msd).cpu()
    half = len(tt) // 2
    slope = float(torch.linalg.lstsq(torch.stack([tt[half:], torch.ones_like(tt[half:])], 1),
                                     mm[half:, None]).solution[0, 0])
    out = dict(label=cfg.name, seed=seed, T_mean=T_mean, U_mean=U_mean, D=slope / 6,
               _usample=torch.cat(dists).cpu(), _gr=gr_from_hist(hist.cpu(), len(msd_t), n, L))
    if keep_final:
        out["_x"] = x.double().cpu()
    return out


def pair_distances(x, L, g, n_src=400):
    """Distancias (< R_MAX) desde n_src partículas al azar a todas las demás."""
    idx = torch.randperm(x.shape[0], generator=g, device=x.device)[:n_src]
    dx = x[idx, None, :] - x[None, :, :]
    dx -= L * torch.round(dx / L)
    r = dx.norm(dim=-1).reshape(-1)
    return r[(r > 1e-9) & (r < R_MAX)]


def gr_from_hist(hist, n_snap, n, L, n_src=400):
    edges = torch.linspace(0, R_MAX, NBINS + 1, dtype=torch.float64)
    shell = 4 / 3 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal = n_snap * n_src * (n - 1) / L ** 3 * shell
    return dict(r=((edges[1:] + edges[:-1]) / 2).numpy(), g=(hist / ideal).numpy())


def one_step_forces(cfg: MDConfig, x64, L=None):
    """Test clásico: fuerzas de 1 paso del candidato sobre una configuración dada."""
    L = L or box_length()
    x = _store(x64.to(cfg.dtype), cfg)
    f, _ = forces(x, L, cfg.eps)
    return _store(f, cfg).float()
