"""Dominio cardíaco (Aliev–Panfilov): check y search."""
from __future__ import annotations

import copy
import os
import random
import statistics
import time

import torch

import ect
from harness.bench import GraphRunner, bench
from harness.classic import classic_check
from sims.aliev_panfilov import ALL_CONFIGS, FP32, FP64, PrecisionConfig, Sim, initial_condition, torch_step, triton_step
from . import ui

ALIASES = {"fp32": "u32-v32-c32-dt1", "u-fp16": "u16-v32-c32-dt1", "v-fp16": "u32-v16-c32-dt1",
           "todo-fp16": "u16-v16-c16-dt1", "dt2": "u32-v32-c32-dt2"}
NAMES = {"u32-v32-c32-dt1": "fp32", "u16-v32-c32-dt1": "u fp16 + v fp32", "u32-v16-c32-dt1": "v fp16",
         "u16-v16-c32-dt1": "u, v fp16 (cómputo fp32)", "u16-v16-c16-dt1": "todo fp16"}
INV_NAMES = {"ps_mean": "singularidades (media)", "ps_max": "singularidades (máx.)",
             "f_dom": "frecuencia dominante", "w1": "W1 de u"}
SEEDS = range(400, 405)
NONNEG = ("ps_mean", "ps_max", "w1")   # no pueden ser negativos: la banda se muestra desde 0


def band_text(bands, k):
    """Banda para mostrar. Solo presentación: el veredicto usa bands.lo/hi sin recortar."""
    lo = max(bands.lo[k], 0.0) if k in NONNEG else bands.lo[k]
    return f"[{lo:.4g}, {bands.hi[k]:.4g}]"


def parse(cand: str):
    """-> (spec_kwargs, nombre). spec_kwargs para ect.RunSpec (cfg, backend, bug)."""
    c = cand.strip().lower()
    bug = ""
    if c.startswith("bug"):
        bug = c.split(":", 1)[1] if ":" in c else "eps0"
        if bug not in ect.BUGS:
            raise SystemExit(f"bug desconocido: {bug} (hay: {', '.join(ect.BUGS)})")
        return dict(cfg=FP32, bug=bug, backend="triton"), f"bug {bug} (fp32)"
    if c.startswith(("ai:", "ai16:")):  # kernel escrito por IA (sims/ai_kernels/kNN.py, fp16/kNN.py)
        from sims.ai_kernels import NAMES as AI_NAMES, NAMES16 as AI16_NAMES
        pre, name = c.split(":", 1)
        valid = AI_NAMES if pre == "ai" else AI16_NAMES
        if name not in valid:
            raise SystemExit(f"kernel IA desconocido: {c} (hay: {', '.join(f'{pre}:' + n for n in valid)})")
        return dict(cfg=FP32, backend=c), f"kernel escrito por IA {c}"
    if c in ("torch", "pytorch", "pytorch-fp32"):
        return dict(cfg=FP32, backend="torch"), "PyTorch fp32 sin fusionar"
    c = ALIASES.get(c, c)
    for cfg in ALL_CONFIGS:
        if cfg.name() == c:
            return dict(cfg=cfg, backend="triton"), f"{NAMES.get(c, c)} [{c}]"
    raise SystemExit(f"candidato desconocido: {cand}\n  válidos: fp32, torch, bug:eps0, "
                     f"{', '.join(ALIASES)}, o un nombre de config ({', '.join(c.name() for c in ALL_CONFIGS)})")


# ----------------------------------------------------------------------------- referencia (cacheada)
def load_reference(a: float, noise: float, n_ref: int = 30, n_arb: int = 30) -> dict:
    path = f"results/cache/cardiac_a{a:.2f}_n{noise:g}_r{n_ref}_f{n_arb}.pt"
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    os.makedirs("results/cache", exist_ok=True)
    saved = f"results/runs_noise{noise:g}_a{a:.2f}.pt"
    if os.path.exists(saved) and n_ref == 30 and n_arb == 30:
        print(ui.dim(f"  construyendo caché de referencia desde {saved}"))
        runs = torch.load(saved, weights_only=False)
        ref = [r for r in runs if r["label"] == "ref"]
        arb = [r for r in runs if r["label"] == "fp64"]
    else:
        print(ui.yellow(f"  no hay referencia guardada: corriendo {n_ref} corridas fp32 y {n_arb} fp64 "
                        f"(a={a}, ruido {noise:g}); tarda unos minutos y queda en caché"))
        ref = [_run(ect.RunSpec(a, seed=s, noise=noise, label="ref"), f"ref {s + 1}/{n_ref}") for s in range(n_ref)]
        arb = [_run(ect.RunSpec(a, cfg=FP64, seed=s, noise=noise, label="fp64"), f"fp64 {s + 1}/{n_arb}")
               for s in range(n_arb)]
    keep = lambda r: {k: v for k, v in r.items() if k != "_final"}
    data = dict(ref=[keep(r) for r in ref], arb=[keep(r) for r in arb])
    torch.save(data, path)
    return data


def _run(spec, msg=""):
    if msg and ui._ON:
        print(ui.dim(f"  corriendo {msg}...") + " " * 10, end="\r", flush=True)
    return ect.run(spec)


# ----------------------------------------------------------------------------- piezas
def classic(spec_kw: dict, a: float, noise: float) -> dict:
    """Test clásico: 1 paso sobre un estado desarrollado (t=2000) contra PyTorch fp32; allclose 1e-2."""
    p = ect.params(a)
    s = Sim(*initial_condition(ect.N_DEMO, seed=7, noise=noise), p, chunk=10)
    s.step(int(ect.T_TRANSIENT / ect.DT0))
    u, v = s.u.float().clone(), s.v.float().clone()
    cfg = spec_kw["cfg"]
    ur, vr = torch_step(u, v, p)
    if cfg.dt_mult == 2:
        ur, vr = torch_step(ur, vr, p)
    if spec_kw.get("backend") == "torch":
        uc, vc = torch_step(u, v, p, p.dt * cfg.dt_mult)
    elif spec_kw.get("backend", "").startswith(("ai:", "ai16:")):
        from sims.ai_kernels import AISim, backend_name
        sim = AISim(backend_name(spec_kw["backend"]), u, v, p)
        sim.step(1)
        uc, vc = sim.u, sim.v
    else:
        ui_, vi_ = u.to(cfg.u_dtype).contiguous(), v.to(cfg.v_dtype).contiguous()
        uc, vc = torch.empty_like(ui_), torch.empty_like(vi_)
        triton_step(ui_, vi_, uc, vc, ect.cand_params(a, spec_kw.get("bug", "")), cfg)
    r = classic_check((uc, vc), (ur, vr), rtol=1e-2, atol=1e-2)
    return dict(passed=r["passed"], max_abs_err=max(t["max_abs_err"] for t in r["per_tensor"]))


def judge(cands: list[dict], ref_data: dict) -> tuple[dict, dict, object, object]:
    """Veredicto GPULint (bandas fp32) y árbitro (bandas fp64) para las corridas de un candidato."""
    ref = copy.copy(ref_data["ref"])
    c1 = [dict(r) for r in cands]
    ect.add_w1(c1 + ref, ref)
    bands = ect.make_bands(ref)
    arb = copy.copy(ref_data["arb"])
    c2 = [dict(r) for r in cands]
    ect.add_w1(c2 + arb, arb)
    abands = ect.make_bands(arb)
    return ect.verdict(c1, bands) | dict(runs=c1), ect.verdict(c2, abands) | dict(runs=c2), bands, abands


def speed(cfgs: list[PrecisionConfig], rounds: int = 3, N: int = 2048, n_steps: int = 200) -> dict:
    """µs/paso a N² (CUDA Graph de n_steps, eventos, mediana de 20 por ronda, rondas intercaladas al azar).
    Incluye siempre la base fp32. Devuelve {nombre: (us_med, speedup_por_tiempo_simulado)}."""
    p = ect.params(0.15)
    allc = [FP32] + [c for c in cfgs if c != FP32]
    graphs = []
    for cfg in allc:
        u0, v0 = initial_condition(N, seed=1, noise=ect.NOISE)
        st = dict(cur=0, bu=[u0.to(cfg.u_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.u_dtype)],
                  bv=[v0.to(cfg.v_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.v_dtype)])

        def step_once(st=st, cfg=cfg):
            i, o = st["cur"], 1 - st["cur"]
            triton_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg)
            st["cur"] = o
        graphs.append(GraphRunner(step_once, n_steps, warmup_iters=1))
    ms = [[] for _ in allc]
    rng = random.Random(0)
    for _ in range(rounds):
        order = list(range(len(allc))); rng.shuffle(order)
        for i in order:
            ms[i].append(bench(graphs[i].replay, warmup=3, reps=20)["median_ms"] / n_steps)
    base = statistics.median(ms[0])
    return {c.name(): (1e3 * statistics.median(m), base / statistics.median(m) * c.dt_mult) for c, m in zip(allc, ms)}


# ----------------------------------------------------------------------------- comandos
def check(cand: str, a: float, noise: float, m: int, with_speed: bool):
    spec_kw, name = parse(cand)
    ui.header(f"GPULint · cardíaco (Aliev–Panfilov) · candidato: {name}")
    print(f"  régimen a={a}, ruido {noise:g} en u, N={ect.N_DEMO}, {m} corridas de "
          f"{ect.T_TRANSIENT + ect.T_WINDOW:g} u.t. (transitorio {ect.T_TRANSIENT:g})")
    ref = load_reference(a, noise)

    c = classic(spec_kw, a, noise)
    ui.header("1. Test clásico (1 paso, allclose rtol=atol=1e-2)")
    print(f"  error máximo {c['max_abs_err']:.2e}  →  {ui.ok(c['passed'])}")

    t0 = time.time()
    runs = [_run(ect.RunSpec(a, seed=s, noise=noise, label="cand", **spec_kw), f"corrida {i + 1}/{m}")
            for i, s in enumerate(list(SEEDS)[:m] if m <= 5 else range(400, 400 + m))]
    if ui._ON:
        print(" " * 60, end="\r")
    v, va, bands, abands = judge(runs, ref)
    ui.header(f"2. GPULint: invariantes vs. bandas de {len(ref['ref'])} corridas fp32 ({time.time() - t0:.0f} s)")
    rows = []
    for k in ect.INVARIANTS:
        vals = [r[k] for r in v["runs"]]
        inside = [bands.lo[k] <= x <= bands.hi[k] for x in vals]
        rows.append([INV_NAMES[k], band_text(bands, k),
                     " ".join(f"{x:.4g}{ui.mark(b)}" for x, b in zip(vals, inside)),
                     f"{sum(not b for b in inside)}/{len(vals)} fuera"])
    ui.table(rows, ["invariante", "banda", "corridas", ""])
    print(f"\n  corridas fuera de banda: {v['n_fail']}/{v['n_runs']} (falla si ≥ {ect.FAIL_RUNS})"
          + (f"  ·  motivo: {', '.join(INV_NAMES[k] for k in v['reasons'])}" if v["reasons"] else ""))
    print(f"  GPULint: {ui.ok(v['passed'])}")
    ui.header(f"3. Árbitro fp64 ({len(ref['arb'])} corridas fp64, mismas bandas y regla)")
    print(f"  corridas fuera: {va['n_fail']}/{va['n_runs']}"
          + (f"  ·  motivo: {', '.join(INV_NAMES[k] for k in va['reasons'])}" if va["reasons"] else ""))
    print(f"  Árbitro: {ui.ok(va['passed'])}")
    if v["passed"] != va["passed"]:
        print(ui.yellow("  ⚠ GPULint y el árbitro no coinciden en este candidato"))
    sp = None
    if with_speed and spec_kw["backend"] == "triton":
        ui.header("4. Velocidad a 2048² (contra Triton fp32 fusionado)")
        sp = speed([spec_kw["cfg"]])
        us, x = sp[spec_kw["cfg"].name()]
        print(f"  {us:.1f} µs/paso  ·  speedup por tiempo simulado {ui.bold(f'{x:.2f}×')}  (3 rondas, medición rápida)")
    ui.header("Veredicto")
    print(f"  test clásico {ui.ok(c['passed'])}   GPULint {ui.ok(v['passed'])}   árbitro {ui.ok(va['passed'])}")
    return dict(classic=c, gpulint=v["passed"], arbiter=va["passed"])


def search(a: float, noise: float, m: int):
    ui.header("GPULint search · cardíaco: configuraciones de precisión con dt×1")
    cfgs = [c for c in ALL_CONFIGS if c.dt_mult == 1]
    ref = load_reference(a, noise)
    res = {}
    for j, cfg in enumerate(cfgs):
        runs = [_run(ect.RunSpec(a, cfg=cfg, seed=s, noise=noise), f"{cfg.name()} ({j + 1}/{len(cfgs)}) corrida {i + 1}/{m}")
                for i, s in enumerate(range(400, 400 + m))]
        v, va, _, _ = judge(runs, ref)
        res[cfg.name()] = (v, va)
    if ui._ON:
        print(" " * 80, end="\r")
    print(ui.dim("  midiendo velocidad a 2048² (3 rondas intercaladas)..."))
    sp = speed(cfgs)
    rows, best = [], None
    for cfg in sorted(cfgs, key=lambda c: -sp[c.name()][1]):
        n = cfg.name(); v, va = res[n]; us, x = sp[n]
        good = v["passed"] and va["passed"]
        if good and best is None:
            best = (n, x)
        label = f"{NAMES[n]} [{n}]" if n in NAMES else n
        why = "—" if v["passed"] else ", ".join(INV_NAMES[k] for k in v["reasons"])
        rows.append([label, f"{us:7.1f}", f"{x:.2f}×", ui.ok(v["passed"]), ui.ok(va["passed"]), why])
    ui.table(rows, ["configuración", "µs/paso", "speedup", "GPULint", "árbitro fp64", "motivo (GPULint)"])
    ui.header("Recomendación")
    if best:
        print(f"  {ui.bold(ui.green(f'{NAMES.get(best[0], best[0])} [{best[0]}]'))}: {best[1]:.2f}× "
              "(la más rápida que pasa GPULint y el árbitro)")
    else:
        print(ui.red("  ninguna configuración pasa los dos chequeos"))
    return best
