"""Dominio dinámica molecular (fluido de Lennard-Jones 3D): check y referencia cacheada."""
from __future__ import annotations

import copy
import os
import time

import torch

import ect
from harness.classic import classic_check
from sims import lj_md
from . import ui

KEYS = ("T_mean", "U_mean", "w1", "D")
INV_NAMES = {"T_mean": "temperatura media", "U_mean": "energía potencial media", "w1": "g(r) (W1)",
             "D": "coef. de difusión"}
N_REF, N_ARB = 30, 10
CACHE = f"results/cache/md_r{N_REF}_f{N_ARB}.pt"


def _keep(r):
    return {k: v for k, v in r.items() if k != "_x"}


def load_reference(verbose=True):
    if os.path.exists(CACHE):
        return torch.load(CACHE, weights_only=False)
    if verbose:
        print(ui.yellow(f"  no hay referencia guardada: corriendo {N_REF} corridas fp32 y {N_ARB} fp64 (~5 min)"))
    t = time.time()
    ref = []
    for s in range(N_REF):
        ref.append(lj_md.run(lj_md.CONFIGS["fp32"], s, keep_final=(s == 0)))
        print(f"    fp32 {s + 1}/{N_REF}  {time.time() - t:.0f} s", flush=True)
    arb = []
    for s in range(N_ARB):
        arb.append(lj_md.run(lj_md.CONFIGS["fp64"], 100 + s))
        print(f"    fp64 {s + 1}/{N_ARB}  {time.time() - t:.0f} s", flush=True)
    data = dict(ref=ref, arb=arb, x_final=ref[0]["_x"])
    data["ref"] = [_keep(r) for r in ref]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    torch.save(data, CACHE)
    return data


def parse(cand):
    c = cand.strip().lower()
    c = {"bug": "bug:eps", "bug:epsilon": "bug:eps"}.get(c, c)
    if c not in lj_md.CONFIGS:
        raise SystemExit(f"candidato desconocido: {cand}\n  válidos: {', '.join(lj_md.CONFIGS)}")
    return lj_md.CONFIGS[c]


def judge(runs, data):
    ref = copy.copy(data["ref"]); arb = copy.copy(data["arb"])
    c1 = [dict(r) for r in runs]
    ect.add_w1(c1 + ref, ref)
    bands = ect.make_bands(ref, keys=KEYS)
    v = ect.verdict(c1, bands)
    c2 = [dict(r) for r in runs]
    ect.add_w1(c2 + arb, arb)
    abands = ect.make_bands(arb, keys=KEYS)
    va = ect.verdict(c2, abands)
    return c1, bands, v, c2, abands, va


def classic(cfg, data):
    x = data["x_final"].cuda()
    ref = lj_md.one_step_forces(lj_md.CONFIGS["fp64"], x)
    return classic_check(lj_md.one_step_forces(cfg, x), ref, rtol=1e-2, atol=1e-2)


def check(cand: str, m: int = 5):
    cfg = parse(cand)
    ui.header(f"GPULint · fluido de Lennard-Jones 3D · candidato: {cfg.name}")
    print(f"  N={4 * lj_md.N_SIDE ** 3}, ρ={lj_md.RHO}, T={lj_md.T0}, rc={lj_md.RC}, dt={lj_md.DT}, "
          f"{lj_md.STEPS_MELT}+{lj_md.STEPS_EQ}+{lj_md.STEPS_PROD} pasos, Berendsen τ={lj_md.TAU_T}")
    data = load_reference()
    c = classic(cfg, data)
    ui.header("1. Test clásico (fuerzas de 1 paso vs fp64, allclose rtol=atol=1e-2)")
    pt = c["per_tensor"][0]
    print(f"  error máximo {pt['max_abs_err']:.2e} (relativo {pt['max_rel_err']:.2e})  →  {ui.ok(c['passed'])}")
    t = time.time()
    runs = [lj_md.run(cfg, 500 + s) for s in range(m)]
    print(ui.dim(f"  {m} corridas del candidato en {time.time() - t:.0f} s"))
    c1, bands, v, c2, abands, va = judge(runs, data)
    for title, cs, b, vv in ((f"2. GPULint: invariantes vs. bandas de {N_REF} corridas fp32", c1, bands, v),
                             (f"3. Árbitro: bandas de {N_ARB} corridas fp64 (misma regla)", c2, abands, va)):
        ui.header(title)
        rows = []
        for k in KEYS:
            vals = [r[k] for r in cs]
            inside = [b.lo[k] <= q <= b.hi[k] for q in vals]
            rows.append([INV_NAMES[k], f"[{b.lo[k]:.5g}, {b.hi[k]:.5g}]",
                         " ".join(f"{q:.5g}{ui.mark(i)}" for q, i in zip(vals, inside)),
                         f"{sum(not i for i in inside)}/{len(vals)} fuera"])
        ui.table(rows, ["invariante", "banda", "corridas", ""])
        print(f"\n  {ui.ok(vv['passed'])}  ({vv['n_fail']}/{vv['n_runs']} corridas fuera; falla si ≥ {ect.FAIL_RUNS})")
    ui.header("Veredicto")
    print(f"  test clásico {ui.ok(c['passed'])}   GPULint {ui.ok(v['passed'])}   árbitro {ui.ok(va['passed'])}")
    return dict(candidate=cfg.name, classic=c["passed"], classic_max_abs=pt["max_abs_err"],
                classic_max_rel=pt["max_rel_err"], gpulint=v["passed"], gpulint_detail=v, arbiter=va["passed"],
                arbiter_detail=va, runs=[ect.strip(r) for r in c1], arb_runs=[ect.strip(r) for r in c2],
                bands=dict(lo=bands.lo, hi=bands.hi), arb_bands=dict(lo=abands.lo, hi=abands.hi),
                _gr=[r["_gr"] for r in runs])
