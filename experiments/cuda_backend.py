"""Sección 8: backend CUDA C++ (CuPy/NVRTC) del paso de Aliev–Panfilov.
 1. Validación: 200 pasos CUDA fp32 vs Triton fp32 (variantes naive, vec2, smem).
 2. Test clásico (1 paso, allclose 1e-2 contra PyTorch fp32) en los 3 estados de classic_step1, backend CUDA.
 3. ECT ruido 1e-3, a=0.10, backend CUDA (variante naive): fp32 holdout (semillas 100-119), u16-v32-c32, v fp16,
    todo fp16 (400-404) y bug ε0 (500-504). Bandas: las 30 corridas de referencia Triton fp32 y las 30 fp64 de
    results/runs_noise1e-3_a0.10.pt (mismas que la sección 6). Se compara con los veredictos Triton.
 4. Benchmark 2048²: barrido de bloque para cada variante CUDA (fp32 y todo fp16, 3 rondas), y tabla final Triton vs
    CUDA (mejor variante/bloque de cada clase de dtype) con 7 rondas intercaladas al azar, validación con estado nuevo
    y % del piso de ancho de banda.
Salida: results/cuda_backend.json. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.cuda_backend"""
import json, random, statistics, time
import torch
import ect
from harness.bench import GraphRunner, bench, bytes_per_cell, bandwidth_floor_ms, measure_peak_bandwidth
from harness.classic import classic_check
from sims.aliev_panfilov import ALL_CONFIGS, FP32, Sim, initial_condition, torch_step, triton_step
from sims.aliev_panfilov_cuda import VARIANTS, cuda_step

C = {c.name(): c for c in ALL_CONFIGS}
out = {}

# ---------------------------------------------------------------- 1. validación 200 pasos
p10 = ect.params(0.10)
u0, v0 = initial_condition(512, seed=3, noise=1e-3)
val = {}
t = Sim(u0, v0, p10, backend="triton", chunk=10); t.step(200)
for var in VARIANTS:
    s = Sim(u0, v0, p10, backend="cuda", chunk=10, cuda_variant=var); s.step(200)
    val[var] = dict(u=float((s.u - t.u).abs().max()), v=float((s.v - t.v).abs().max()))
    print(f"validación 200 pasos fp32 CUDA[{var}] vs Triton: u {val[var]['u']:.1e}  v {val[var]['v']:.1e}", flush=True)
out["validation_200_steps"] = val

# ---------------------------------------------------------------- 2. test clásico
states = {"IC": (0.15, initial_condition(512, seed=7, noise=ect.NOISE))}
for a in (0.15, 0.10):
    s = Sim(*initial_condition(512, seed=7, noise=ect.NOISE), ect.params(a), chunk=10)
    s.step(int(ect.T_TRANSIENT / ect.DT0))
    states[f"t2000_a{a}"] = (a, (s.u.float().clone(), s.v.float().clone()))
CL = [("fp32", "u32-v32-c32-dt1", ""), ("u fp16 + v fp32", "u16-v32-c32-dt1", ""), ("v fp16", "u32-v16-c32-dt1", ""),
      ("todo fp16", "u16-v16-c16-dt1", ""), ("dt×2 (vs 2 pasos)", "u32-v32-c32-dt2", ""), ("bug ε0", "u32-v32-c32-dt1", "eps0")]
classic = []
for st, (a, (u, v)) in states.items():
    p = ect.params(a)
    for name, cn, bug in CL:
        cfg = C[cn]
        ur, vr = torch_step(u, v, p)
        if cfg.dt_mult == 2:
            ur, vr = torch_step(ur, vr, p)
        ui, vi = u.to(cfg.u_dtype).contiguous(), v.to(cfg.v_dtype).contiguous()
        uo, vo = torch.empty_like(ui), torch.empty_like(vi)
        cuda_step(ui, vi, uo, vo, ect.cand_params(a, bug), cfg)
        r = classic_check((uo, vo), (ur, vr), rtol=1e-2, atol=1e-2)
        classic.append(dict(state=st, name=name, cfg=cn, bug=bug, passed=r["passed"],
                            u_maxabs=r["per_tensor"][0]["max_abs_err"], v_maxabs=r["per_tensor"][1]["max_abs_err"]))
        print(f"clásico CUDA {st:12s} {name:18s} {'PASA' if r['passed'] else 'FALLA'} "
              f"u {classic[-1]['u_maxabs']:.1e} v {classic[-1]['v_maxabs']:.1e}", flush=True)
out["classic"] = classic

# ---------------------------------------------------------------- 3. ECT
saved = torch.load("results/runs_noise1e-3_a0.10.pt", weights_only=False)
ref = [r for r in saved if r["label"] == "ref"]
arb = [r for r in saved if r["label"] == "fp64"]
GROUPS = [("fp32 (holdout)", "holdout", dict(), range(100, 120)),
          ("u fp16 + v fp32", "cfg:u16-v32-c32-dt1", dict(cfg=C["u16-v32-c32-dt1"]), range(400, 405)),
          ("v fp16", "cfg:u32-v16-c32-dt1", dict(cfg=C["u32-v16-c32-dt1"]), range(400, 405)),
          ("todo fp16", "cfg:u16-v16-c16-dt1", dict(cfg=C["u16-v16-c16-dt1"]), range(400, 405)),
          ("bug ε0", "bug:eps0", dict(bug="eps0"), range(500, 505))]
t0 = time.time()
cuda_runs = {}
for name, lab, kw, seeds in GROUPS:
    cuda_runs[lab] = [ect.run(ect.RunSpec(0.10, backend="cuda", seed=s, noise=1e-3, label="cuda:" + lab, **kw))
                      for s in seeds]
    print(f"ECT CUDA {name}: {len(seeds)} corridas ({time.time() - t0:.0f}s)", flush=True)


def judge(group, pool):
    g = [dict(r) for r in group]
    pl = [dict(r) for r in pool]
    ect.add_w1(g + pl, pl)
    b = ect.make_bands(pl)
    subs = [ect.verdict(g[i:i + 5], b) for i in range(0, len(g), 5)]
    return dict(n_runs=len(g), n_fail=sum(1 for r in g if b.check(r)), passed=all(s["passed"] for s in subs),
                groups_failed=sum(not s["passed"] for s in subs), reasons=sorted({k for r in g for k in b.check(r)}),
                mean={k: float(sum(r[k] for r in g) / len(g)) for k in ect.INVARIANTS})


triton_v = {g["label"]: g for g in json.load(open("results/ect_noise1e-3.json"))["groups"]}
ect_res = []
for name, lab, kw, seeds in GROUPS:
    v, va = judge(cuda_runs[lab], ref), judge(cuda_runs[lab], arb)
    tv = triton_v[lab]
    row = dict(name=name, label=lab, cuda_ect=v, cuda_arbiter=va, triton_ect_passed=tv["ect"]["passed"],
               triton_ect_fail=tv["ect"]["n_fail"], triton_arbiter_passed=tv["arbiter"]["passed"],
               triton_arbiter_fail=tv["arbiter"]["n_fail"],
               agree=(v["passed"] == tv["ect"]["passed"]) and (va["passed"] == tv["arbiter"]["passed"]))
    ect_res.append(row)
    f = lambda ok, n, m: f"{'PASA' if ok else 'FALLA'} {n}/{m}"
    print(f"ECT {name:16s} CUDA: KernelCop {f(v['passed'], v['n_fail'], v['n_runs'])} {v['reasons']}, árbitro "
          f"{f(va['passed'], va['n_fail'], va['n_runs'])} | Triton: KernelCop {f(tv['ect']['passed'], tv['ect']['n_fail'], tv['ect']['n_runs'])}"
          f", árbitro {f(tv['arbiter']['passed'], tv['arbiter']['n_fail'], tv['arbiter']['n_runs'])} | coinciden={row['agree']}", flush=True)
out["ect"] = ect_res

# ---------------------------------------------------------------- 4. benchmark
N, NSTEPS = 2048, 200
p = ect.params(0.15)
bw = measure_peak_bandwidth()
out["peak_bw_GBps"] = bw


def make(cfg, backend, variant="naive", block=(32, 8), seed=1):
    u0, v0 = initial_condition(N, seed=seed, noise=ect.NOISE)
    st = dict(cur=0, bu=[u0.to(cfg.u_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.u_dtype)],
              bv=[v0.to(cfg.v_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.v_dtype)], u0=u0, v0=v0)

    def step_once():
        i, o = st["cur"], 1 - st["cur"]
        if backend == "triton":
            triton_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg)
        else:
            cuda_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg, variant, block)
        st["cur"] = o
    return st, step_once


def validate(cfg, backend, variant, block):
    st, so = make(cfg, backend, variant, block, seed=2)
    g = GraphRunner(so, NSTEPS, warmup_iters=0)
    st["bu"][0].copy_(st["u0"].to(cfg.u_dtype)); st["bv"][0].copy_(st["v0"].to(cfg.v_dtype)); st["cur"] = 0
    g.replay(); torch.cuda.synchronize()
    u, v = st["u0"], st["v0"]
    for _ in range(NSTEPS * cfg.dt_mult):
        u, v = torch_step(u, v, p)
    e = max(float((st["bu"][0].float() - u).abs().max()), float((st["bv"][0].float() - v).abs().max()))
    return e, bool(torch.isfinite(st["bu"][0].float()).all()) and e < 0.1


def timing(cands, rounds, reps):
    graphs = []
    for c in cands:
        st, so = make(*c)
        graphs.append((st, GraphRunner(so, NSTEPS, warmup_iters=1)))
    ms = [[] for _ in cands]
    rng = random.Random(0)
    for _ in range(rounds):
        order = list(range(len(cands))); rng.shuffle(order)
        for i in order:
            ms[i].append(bench(graphs[i][1].replay, warmup=3, reps=reps)["median_ms"] / NSTEPS)
    return ms


# 4a. barrido de bloque por variante (fp32 y todo fp16)
SWEEP = {"naive": [(32, 4), (32, 8), (32, 16), (64, 4), (128, 2), (256, 1), (16, 16)],
         "vec2": [(32, 4), (32, 8), (64, 4), (128, 2), (16, 8)],
         "smem": [(32, 8), (32, 16), (64, 4), (16, 16)]}
sweep = {}
for cn in ("u32-v32-c32-dt1", "u16-v16-c16-dt1"):
    cands = [(C[cn], "triton")] + [(C[cn], "cuda", var, b) for var, bl in SWEEP.items() for b in bl]
    ms = timing(cands, rounds=3, reps=20)
    sweep[cn] = []
    for c, m in zip(cands, ms):
        lab = "triton" if c[1] == "triton" else f"cuda-{c[2]}-{c[3][0]}x{c[3][1]}"
        sweep[cn].append(dict(name=lab, us=1e3 * statistics.median(m)))
        print(f"barrido {cn} {lab:22s} {1e3 * statistics.median(m):7.1f} µs/paso", flush=True)
out["sweep"] = sweep
best = {cn: min((r for r in rows if r["name"] != "triton"), key=lambda r: r["us"])["name"] for cn, rows in sweep.items()}
print("mejor CUDA:", best, flush=True)


def parse_best(name):
    _, var, b = name.split("-")
    bx, by = b.split("x")
    return var, (int(bx), int(by))


# 4b. tabla final: Triton vs CUDA naive (32x8) vs CUDA mejor de su clase, 7 rondas intercaladas
FINAL = ["u32-v32-c32-dt1", "u16-v32-c32-dt1", "u32-v16-c32-dt1", "u16-v16-c16-dt1", "u32-v32-c32-dt2"]
cands, labels = [], []
for cn in FINAL:
    cls = "u16-v16-c16-dt1" if "16" in cn else "u32-v32-c32-dt1"
    var, b = parse_best(best[cls])
    for c, lab in (((C[cn], "triton"), "triton"), ((C[cn], "cuda", "naive", (32, 8)), "cuda-naive-32x8"),
                   ((C[cn], "cuda", var, b), f"cuda-{var}-{b[0]}x{b[1]}")):
        if (cn, lab) not in labels:
            cands.append(c); labels.append((cn, lab))
ms = timing(cands, rounds=7, reps=30)
final = []
base = statistics.median(ms[labels.index(("u32-v32-c32-dt1", "triton"))])
for (cn, lab), c, m in zip(labels, cands, ms):
    med = statistics.median(m)
    err, valid = validate(*(c if len(c) == 4 else (c[0], c[1], "naive", (32, 8))))
    floor = bandwidth_floor_ms(N, bytes_per_cell(C[cn]), bw)
    final.append(dict(cfg=cn, impl=lab, us_med=1e3 * med, us_min=1e3 * min(m), us_max=1e3 * max(m),
                      speedup_per_sim_time=base / med * C[cn].dt_mult, frac_floor=floor / med, valid=valid,
                      max_err_vs_torch=err))
    print(f"final {cn} {lab:20s} {1e3*med:7.1f} µs [{1e3*min(m):.1f}-{1e3*max(m):.1f}] x{base/med*C[cn].dt_mult:.3f} "
          f"piso {100*floor/med:.0f}% valid={valid} err={err:.1e}", flush=True)
out["final"] = final
json.dump(out, open("results/cuda_backend.json", "w"), indent=1, default=float)
