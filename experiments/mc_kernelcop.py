"""Sección 7: KernelCop sobre el Monte Carlo de la opción barrera down-and-out (SPEC 4).
 - Test clásico: 1 paso del camino (2^20 caminos, x ~ ln S0 + 0.05 N(0,1)), allclose rtol=atol=1e-2 contra PyTorch fp32.
 - ECT: 30 corridas fp32 de referencia (semillas 0-29), bandas de ect.make_bands sobre (precio, prob. de knock-out),
   regla 2 de 5. Holdout fp32: semillas 100-119 (4 grupos de 5). Candidatos: semillas 400-404 (bug: 500-504).
 - Árbitro: fórmula analítica con corrección BGK. Una corrida falla si el valor analítico queda fuera de su IC 99 %
   (±2.576 se) en precio o en prob. de knock-out; el candidato falla si fallan >= 2 de 5.
 - Control del árbitro: Monte Carlo fp64 en PyTorch (2^24 caminos, otro generador) para ver cuánto se aleja BGK.
 - Benchmark: eventos CUDA, warmup, mediana de 30 por ronda, 7 rondas intercaladas en orden aleatorio, validación
   (finito y |precio - BGK| < 0.5) en una corrida nueva por candidato.
Salida: results/mc.json. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.mc_kernelcop"""
import json, math, random, statistics, time
import torch
import ect
from harness.bench import bench
from harness.classic import classic_check
from sims.barrier_mc import (MCParams, MCConfig, MC_CONFIGS, MC_FP32, MC_BUG, MCRunner, run_mc, path_step,
                             path_step_reference, analytic_bgk)

p = MCParams()
A = analytic_bgk(p)
KEYS = ("price", "ko_prob")
Z99 = 2.576
CANDS = {"path16-acc32": MCConfig(True, False), "path32-acc16": MCConfig(False, True),
         "path16-acc16": MCConfig(True, True), "bug:ito": MC_BUG}
out = dict(params=p.__dict__, analytic=A)
print("BGK:", A, flush=True)

# ---------------------------------------------------------------- test clásico (1 paso del camino)
g = torch.Generator(device="cuda").manual_seed(7)
x = math.log(p.S0) + 0.05 * torch.randn(p.n_paths, device="cuda", generator=g)
ref = path_step_reference(x, p, seed=7)
classic = {}
for name, cfg in [("fp32", MC_FP32)] + list(CANDS.items()):
    r = classic_check(path_step(x, p, cfg, seed=7), ref, rtol=1e-2, atol=1e-2)
    classic[name] = dict(passed=r["passed"], max_abs_err=r["per_tensor"][0]["max_abs_err"],
                         note="el acumulador no interviene en un paso del camino" if "acc16" in name else "")
    print("clásico", name, classic[name], flush=True)
out["classic"] = classic


# ---------------------------------------------------------------- corridas
def runs_for(cfg, seeds, label):
    rs = []
    for s in seeds:
        r = run_mc(p, cfg, s); r.update(seed=s, label=label, cfg=cfg.name()); rs.append(r)
    return rs


t0 = time.time()
ref_runs = runs_for(MC_FP32, range(30), "ref")
groups = {"fp32 (holdout)": runs_for(MC_FP32, range(100, 120), "holdout")}
for name, cfg in CANDS.items():
    groups[name] = runs_for(cfg, range(500, 505) if cfg.bug else range(400, 405), name)
print(f"corridas: {time.time() - t0:.1f}s", flush=True)
bands = ect.make_bands(ref_runs, keys=KEYS)


def arb_fail(r):
    bad = []
    if abs(r["price"] - A["price"]) > Z99 * r["price_se"]:
        bad.append("price")
    if abs(r["ko_prob"] - A["ko_prob"]) > Z99 * r["ko_se"]:
        bad.append("ko_prob")
    return bad


def judge(rs, fail_fn):
    subs = [rs[i:i + 5] for i in range(0, len(rs), 5)]
    sub_fail = [sum(1 for r in s if fail_fn(r)) >= ect.FAIL_RUNS for s in subs]
    return dict(n_runs=len(rs), n_fail=sum(1 for r in rs if fail_fn(r)), groups_failed=sum(sub_fail),
                n_groups=len(subs), passed=not any(sub_fail), reasons=sorted({k for r in rs for k in fail_fn(r)}))


res = {"ref": dict(ect=judge(ref_runs, bands.check), arbiter=judge(ref_runs, arb_fail),
                   price_mean=statistics.fmean(r["price"] for r in ref_runs),
                   ko_mean=statistics.fmean(r["ko_prob"] for r in ref_runs))}
for name, rs in groups.items():
    res[name] = dict(ect=judge(rs, bands.check), arbiter=judge(rs, arb_fail),
                     price_mean=statistics.fmean(r["price"] for r in rs), ko_mean=statistics.fmean(r["ko_prob"] for r in rs),
                     price_se=rs[0]["price_se"])
    v, va = res[name]["ect"], res[name]["arbiter"]
    print(f"{name:16s} precio={res[name]['price_mean']:.4f} ko={res[name]['ko_mean']:.5f} | ECT "
          f"{'PASA' if v['passed'] else 'FALLA'} {v['n_fail']}/{v['n_runs']} {v['reasons']} | árbitro "
          f"{'PASA' if va['passed'] else 'FALLA'} {va['n_fail']}/{va['n_runs']} {va['reasons']}", flush=True)
print("ref vs árbitro:", res["ref"]["arbiter"], flush=True)
out.update(bands={k: [bands.lo[k], bands.hi[k]] for k in KEYS},
           ref_stats={k: {kk: float(vv) for kk, vv in v.items()} for k, v in bands.stats.items()},
           verdicts=res, runs=dict(ref=ref_runs, **groups))

# ---------------------------------------------------------------- control fp64 del árbitro (PyTorch)
torch.manual_seed(12345)
n_ctl, chunk = 2 ** 24, 2 ** 22
tot = sq = ko = 0.0
for _ in range(n_ctl // chunk):
    xx = torch.full((chunk,), math.log(p.S0), device="cuda", dtype=torch.float64)
    alive = torch.ones(chunk, device="cuda", dtype=torch.bool)
    for _t in range(p.m):
        xx += p.drift() + p.sigma * math.sqrt(p.dt) * torch.randn(chunk, device="cuda", dtype=torch.float64)
        alive &= xx > math.log(p.H)
    pay = torch.where(alive, (xx.exp() - p.K).clamp_min(0), 0.0) * math.exp(-p.r * p.T)
    tot += float(pay.sum()); sq += float((pay * pay).sum()); ko += float((~alive).sum())
pm = tot / n_ctl
out["fp64_control"] = dict(n_paths=n_ctl, price=pm, price_ci99=Z99 * math.sqrt((sq / n_ctl - pm ** 2) / n_ctl),
                           ko_prob=ko / n_ctl, ko_ci99=Z99 * math.sqrt((ko / n_ctl) * (1 - ko / n_ctl) / n_ctl))
print("control fp64:", out["fp64_control"], flush=True)

# ---------------------------------------------------------------- benchmark
bench_cfgs = [("fp32", MC_FP32)] + list(CANDS.items())
runners, bres = [], []
for name, cfg in bench_cfgs:
    v = MCRunner(p, cfg, seed=9000 + len(runners)); v.launch(); vr = v.result()   # compila + valida estado nuevo
    valid = vr["finite"] and abs(vr["price"] - A["price"]) < 0.5
    runners.append(MCRunner(p, cfg, seed=9100 + len(runners)))
    bres.append(dict(name=name, valid=valid, price=vr["price"], ms=[]))
rng = random.Random(0)
for k in range(7):
    order = list(range(len(runners))); rng.shuffle(order)
    for i in order:
        bres[i]["ms"].append(bench(runners[i].launch, warmup=3, reps=30)["median_ms"])
for b in bres:
    b.update(ms_med=statistics.median(b["ms"]), ms_min=min(b["ms"]), ms_max=max(b["ms"]))
base = bres[0]["ms_med"]
for b in bres:
    b["speedup"] = base / b["ms_med"]
    print(f"bench {b['name']:14s} {b['ms_med']:.3f} ms [{b['ms_min']:.3f}-{b['ms_max']:.3f}] x{b['speedup']:.3f} "
          f"valid={b['valid']} (precio {b['price']:.3f})", flush=True)
out["bench"] = bres
json.dump(out, open("results/mc.json", "w"), indent=1, default=float)
