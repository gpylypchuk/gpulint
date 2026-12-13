"""Ensemble Consistency Test (SPEC 3.7) para Aliev–Panfilov.

Una corrida = condición inicial calibrada + ruido en u (semilla; NOISE=1e-7 por defecto, la sección 6 de
RESULTS.md usa 1e-3) -> transitorio -> ventana estacionaria,
midiendo los invariantes de SPEC 3.6:
  ps_mean, ps_max : singularidades de fase (Iyer–Gray, u*=0.5, v*=1.0) en snapshots de la ventana
  f_dom           : frecuencia dominante (mediana de 16 sondas, muestreo cada SAMPLE_T)
  w1              : W1 entre la muestra de u de la corrida y el pool de las corridas de referencia
Todo se mide en tiempo simulado, así que una variante con dt×2 hace la mitad de pasos.

Bandas: por invariante, [min(q_lo, mean-3σ), max(q_hi, mean+3σ)] sobre R corridas de referencia,
opcionalmente ensanchadas hasta un semiancho mínimo `floor_rel*|mean|` (+ `floor_abs`). Los resultados usan
floor_rel=0: en el régimen estable las corridas honestas son casi idénticas, σ ≈ 0 y la banda queda degenerada
(ver RESULTS.md, sección 2.2).
Una corrida falla si algún invariante cae fuera; un candidato falla si fallan >= FAIL_RUNS de M=5.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from sims.aliev_panfilov import APParams, PrecisionConfig, FP32, Sim, initial_condition, DEFAULT_BLOCK
from invariants import phase_singularities, probe_points, ProbeRecorder, dominant_frequency, w1, subsample

# ---- calibración (ver experiments/calib_*.py y RESULTS.md)
N_DEMO = 512
H = 0.5
DT0 = 0.02
U_STAR, V_STAR = 0.5, 1.0
T_TRANSIENT = 2000.0   # unidades de tiempo del modelo
T_WINDOW = 1000.0
SAMPLE_T = 1.0         # sondas
PS_EVERY_T = 10.0      # snapshots de singularidades y de la distribución de u
NOISE = 1e-7
W1_PER_SNAP = 1000     # valores de u por snapshot para la distribución
INVARIANTS = ("ps_mean", "ps_max", "f_dom", "w1")
FAIL_RUNS = 2
M_CAND = 5


def params(a: float) -> APParams:
    return APParams(a=a, h=H, dt=DT0)


@dataclass
class RunSpec:
    a: float
    cfg: PrecisionConfig = FP32
    backend: str = "triton"
    block: tuple = DEFAULT_BLOCK
    num_warps: int = 2
    seed: int = 0
    label: str = ""
    noise: float = NOISE  # amplitud del ruido en u de la CI
    cuda_variant: str = "naive"  # solo backend="cuda": naive | vec2 | smem
    cuda_block: tuple = (32, 8)
    bug: str = ""  # "" = honesto; "eps0" = bug plantado (ver BUGS)


# Bugs plantados: el kernel usa parámetros mal copiados; la referencia sigue usando params(a).
BUGS = {"eps0": dict(eps0=0.002)}  # ε0 = 0.002 en vez de 0.01 (constante de recuperación mal copiada)


def cand_params(a: float, bug: str = "") -> APParams:
    p = params(a)
    for k, v in BUGS.get(bug, {}).items():
        setattr(p, k, v)
    return p


def run(spec: RunSpec, N: int = N_DEMO, keep_final: bool = False) -> dict:
    """Corre una simulación y devuelve sus invariantes (sin w1, que necesita el pool) + la muestra de u."""
    p = cand_params(spec.a, spec.bug)
    dt = p.dt * spec.cfg.dt_mult
    steps_per = lambda T: int(round(T / dt))
    u0, v0 = initial_condition(N, seed=spec.seed, noise=spec.noise)
    if spec.backend.startswith(("trick:", "cudatrick:")):   # sección 9: u fp16 + v codificado (sims/fp16_tricks.py)
        from sims.fp16_tricks import TrickSim
        assert spec.cfg.dt_mult == 1
        kind, mode = spec.backend.split(":", 1)
        sim = TrickSim(u0, v0, p, mode, chunk=10, backend="cuda" if kind == "cudatrick" else "triton")
    elif spec.backend.startswith(("ai:", "ai16:")):   # secciones 11 y 11.1: kernel escrito por IA (sims/ai_kernels)
        from sims.ai_kernels import AISim, backend_name
        sim = AISim(backend_name(spec.backend), u0, v0, p)
    else:
        sim = Sim(u0, v0, p, spec.cfg, block=spec.block, backend=spec.backend, chunk=10, num_warps=spec.num_warps,
                  cuda_variant=spec.cuda_variant, cuda_block=spec.cuda_block)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    sim.step(steps_per(T_TRANSIENT))
    ys, xs = probe_points(N)
    rec = ProbeRecorder(ys, xs)
    n_samples = int(round(T_WINDOW / SAMPLE_T))
    every = int(round(PS_EVERY_T / SAMPLE_T))
    counts, usamp = [], []
    for i in range(n_samples):
        sim.step(steps_per(SAMPLE_T))
        rec.record(sim.u)
        if (i + 1) % every == 0:
            n, _ = phase_singularities(sim.u, sim.v, U_STAR, V_STAR)
            counts.append(n)
            usamp.append(subsample(sim.u, W1_PER_SNAP, seed=1000 * spec.seed + i))
    series = rec.series()
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    u_end, v_end = sim.u.float(), sim.v.float()
    finite = bool(torch.isfinite(u_end).all() and torch.isfinite(v_end).all())
    out = dict(
        label=spec.label, bug=spec.bug, noise=spec.noise, a=spec.a, cfg=spec.cfg.name(), backend=spec.backend, block=list(spec.block),
        num_warps=spec.num_warps, seed=spec.seed, wall_s=wall, finite=finite,
        steps=steps_per(T_TRANSIENT) + n_samples * steps_per(SAMPLE_T),
        ps_counts=counts, ps_mean=float(np.mean(counts)), ps_max=float(np.max(counts)),
        f_dom=float(dominant_frequency(series.cpu(), SAMPLE_T)) if finite else float("nan"),
        u_mean=float(u_end.mean()), v_mean=float(v_end.mean()),
    )
    out["_usample"] = torch.cat(usamp).float().cpu() if finite else None
    if keep_final:
        out["_final"] = (u_end.cpu(), v_end.cpu())
    return out


# ----------------------------------------------------------------------------- bandas y decisión
def add_w1(runs: list[dict], ref_runs: list[dict]) -> None:
    """W1 contra el pool de referencia; para una corrida de referencia, pool sin ella (leave-one-out)."""
    ref_ids = {id(r) for r in ref_runs}
    full = torch.cat([r["_usample"] for r in ref_runs])
    for r in runs:
        if r["_usample"] is None:
            r["w1"] = float("nan"); continue
        if id(r) in ref_ids:
            pool = torch.cat([q["_usample"] for q in ref_runs if q is not r])
        else:
            pool = full
        r["w1"] = float(w1(r["_usample"], pool))


@dataclass
class Bands:
    lo: dict
    hi: dict
    stats: dict = field(default_factory=dict)
    keys: tuple = INVARIANTS

    def check(self, r: dict) -> list[str]:
        """Lista de invariantes fuera de banda (vacía = la corrida pasa)."""
        bad = []
        for k in self.keys:
            x = r.get(k, float("nan"))
            if not np.isfinite(x) or x < self.lo[k] or x > self.hi[k]:
                bad.append(k)
        return bad


def make_bands(ref_runs: list[dict], floor_rel: float = 0.0, floor_abs: dict | None = None,
               keys: tuple = INVARIANTS) -> Bands:
    floor_abs = floor_abs or {}
    lo, hi, st = {}, {}, {}
    for k in keys:
        x = np.array([r[k] for r in ref_runs], dtype=float)
        m, s = x.mean(), x.std(ddof=1)
        l = min(np.quantile(x, 0.005), m - 3 * s)
        h = max(np.quantile(x, 0.995), m + 3 * s)
        half = max((h - l) / 2, floor_rel * abs(m) + floor_abs.get(k, 0.0))
        c = (h + l) / 2
        lo[k], hi[k] = c - half, c + half
        st[k] = dict(mean=m, std=s, min=x.min(), max=x.max())
    return Bands(lo, hi, st, tuple(keys))


def verdict(runs: list[dict], bands: Bands) -> dict:
    fails = [bands.check(r) for r in runs]
    n_fail = sum(1 for f in fails if f)
    reasons = sorted({k for f in fails for k in f})
    return dict(n_runs=len(runs), n_fail=n_fail, passed=n_fail < FAIL_RUNS, reasons=reasons)


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}
