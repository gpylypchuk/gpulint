"""Dominio Monte Carlo (opción barrera down-and-out): check y search."""
from __future__ import annotations

import math
import random
import statistics

import torch

import ect
from harness.bench import bench
from harness.classic import classic_check
from sims.barrier_mc import (MCParams, MCConfig, MC_CONFIGS, MC_FP32, MCRunner, run_mc, path_step,
                             path_step_reference, analytic_bgk)
from . import ui

KEYS = ("price", "ko_prob")
INV_NAMES = {"price": "precio", "ko_prob": "prob. de knock-out"}
NAMES = {"path32-acc32": "fp32", "path16-acc32": "camino fp16", "path32-acc16": "acumulador fp16",
         "path16-acc16": "todo fp16"}
ALIASES = {"fp32": "path32-acc32", "camino-fp16": "path16-acc32", "acumulador-fp16": "path32-acc16",
           "todo-fp16": "path16-acc16"}
Z99 = 2.576


def parse(cand: str) -> MCConfig:
    c = cand.strip().lower()
    if c.startswith("bug"):
        bug = c.split(":", 1)[1] if ":" in c else "ito"
        if bug != "ito":
            raise SystemExit("bug desconocido (hay: ito)")
        return MCConfig(bug="ito")
    c = ALIASES.get(c, c)
    for cfg in MC_CONFIGS:
        if cfg.name() == c:
            return cfg
    raise SystemExit(f"candidato desconocido: {cand}\n  válidos: bug:ito, {', '.join(ALIASES)}, "
                     f"{', '.join(c.name() for c in MC_CONFIGS)}")


def label(cfg):
    return "bug: drift r sin Itô (fp32)" if cfg.bug else f"{NAMES[cfg.name()]} [{cfg.name()}]"


def reference(p):
    return [run_mc(p, MC_FP32, s) for s in range(30)]


def arb_fail(r, A):
    return [k for k, se in (("price", "price_se"), ("ko_prob", "ko_se")) if abs(r[k] - A[k]) > Z99 * r[se]]


def evaluate(cfg, p, ref, A, m):
    runs = [run_mc(p, cfg, s) for s in (range(500, 500 + m) if cfg.bug else range(400, 400 + m))]
    bands = ect.make_bands(ref, keys=KEYS)
    v = ect.verdict(runs, bands)
    fails = [arb_fail(r, A) for r in runs]
    n = sum(1 for f in fails if f)
    va = dict(n_runs=len(runs), n_fail=n, passed=n < ect.FAIL_RUNS, reasons=sorted({k for f in fails for k in f}))
    return runs, bands, v, va


def speed(cfgs, p, rounds=3):
    allc = [MC_FP32] + [c for c in cfgs if c != MC_FP32]
    rs = []
    for i, c in enumerate(allc):
        r = MCRunner(p, c, 9000 + i); r.launch(); rs.append(r)
    ms = [[] for _ in allc]
    rng = random.Random(0)
    for _ in range(rounds):
        order = list(range(len(allc))); rng.shuffle(order)
        for i in order:
            ms[i].append(bench(rs[i].launch, warmup=3, reps=20)["median_ms"])
    base = statistics.median(ms[0])
    return {c.name(): (statistics.median(m), base / statistics.median(m)) for c, m in zip(allc, ms)}


def check(cand: str, m: int, with_speed: bool):
    cfg = parse(cand)
    p = MCParams()
    A = analytic_bgk(p)
    ui.header(f"KernelCop · Monte Carlo opción barrera · candidato: {label(cfg)}")
    print(f"  S0={p.S0:g} K={p.K:g} H={p.H:g} r={p.r} σ={p.sigma} T={p.T:g}, {p.m} fechas, {p.n_paths} caminos por corrida")

    g = torch.Generator(device="cuda").manual_seed(7)
    x = math.log(p.S0) + 0.05 * torch.randn(p.n_paths, device="cuda", generator=g)
    c = classic_check(path_step(x, p, cfg, seed=7), path_step_reference(x, p, seed=7), rtol=1e-2, atol=1e-2)
    ui.header("1. Test clásico (1 paso del camino, allclose rtol=atol=1e-2)")
    print(f"  error máximo {c['per_tensor'][0]['max_abs_err']:.2e}  →  {ui.ok(c['passed'])}")

    ref = reference(p)
    runs, bands, v, va = evaluate(cfg, p, ref, A, m)
    ui.header("2. KernelCop: invariantes vs. bandas de 30 corridas fp32")
    rows = []
    for k in KEYS:
        vals = [r[k] for r in runs]
        inside = [bands.lo[k] <= q <= bands.hi[k] for q in vals]
        rows.append([INV_NAMES[k], f"[{bands.lo[k]:.5g}, {bands.hi[k]:.5g}]",
                     " ".join(f"{q:.5g}{ui.mark(b)}" for q, b in zip(vals, inside)),
                     f"{sum(not b for b in inside)}/{len(vals)} fuera"])
    ui.table(rows, ["invariante", "banda", "corridas", ""])
    print(f"\n  KernelCop: {ui.ok(v['passed'])}  ({v['n_fail']}/{v['n_runs']} corridas fuera; falla si ≥ {ect.FAIL_RUNS})")
    ui.header("3. Árbitro: fórmula analítica con corrección BGK")
    print(f"  precio {A['price']:.4f}, prob. de knock-out {A['ko_prob']:.5f}; una corrida falla si quedan fuera de su IC 99 %")
    print(f"  corridas fuera: {va['n_fail']}/{va['n_runs']}"
          + (f" ({', '.join(INV_NAMES[k] for k in va['reasons'])})" if va["reasons"] else ""))
    print(f"  Árbitro: {ui.ok(va['passed'])}")
    if with_speed:
        ui.header("4. Velocidad (contra fp32, 2^20 caminos × 252 pasos)")
        ms, x = speed([cfg], p)[cfg.name()]
        print(f"  {ms:.2f} ms por corrida  ·  speedup {ui.bold(f'{x:.2f}×')}  (3 rondas, medición rápida)")
    ui.header("Veredicto")
    print(f"  test clásico {ui.ok(c['passed'])}   KernelCop {ui.ok(v['passed'])}   árbitro {ui.ok(va['passed'])}")
    return dict(classic=c["passed"], kernelcop=v["passed"], arbiter=va["passed"])


def search(m: int):
    ui.header("KernelCop search · Monte Carlo: configuraciones de precisión")
    p = MCParams()
    A = analytic_bgk(p)
    ref = reference(p)
    res = {c.name(): evaluate(c, p, ref, A, m) for c in MC_CONFIGS}
    sp = speed(MC_CONFIGS, p)
    rows, best = [], None
    for cfg in sorted(MC_CONFIGS, key=lambda c: -sp[c.name()][1]):
        n = cfg.name(); _, _, v, va = res[n]; ms, x = sp[n]
        if v["passed"] and va["passed"] and best is None:
            best = (n, x)
        rows.append([f"{NAMES[n]} [{n}]", f"{ms:.2f}", f"{x:.2f}×", ui.ok(v["passed"]), ui.ok(va["passed"]),
                     "—" if v["passed"] else ", ".join(INV_NAMES[k] for k in v["reasons"])])
    ui.table(rows, ["configuración", "ms/corrida", "speedup", "KernelCop", "árbitro BGK", "motivo"])
    ui.header("Recomendación")
    if best:
        print(f"  {ui.bold(ui.green(f'{NAMES[best[0]]} [{best[0]}]'))}: {best[1]:.2f}× "
              "(la más rápida que pasa KernelCop y el árbitro)")
    else:
        print(ui.red("  ninguna configuración pasa los dos chequeos"))
    return best
