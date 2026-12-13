"""Paso 4: speedup a 2048² de las 16 configs + PyTorch fp32 contra Triton fp32 fusionado (SPEC 3.5).
harness.bench.bench_candidate: CUDA Graph de 200 pasos, eventos CUDA, mediana de 30, estado nuevo por medición,
validación contra PyTorch fp32 (mismo tiempo simulado) y piso de ancho de banda. 7 rondas intercaladas en orden aleatorio.
Salida: results/bench_2048.json o el path dado como primer argumento. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.bench_2048"""
import json, random, statistics, sys, torch
import ect
from sims.aliev_panfilov import ALL_CONFIGS, FP32, initial_condition, torch_step, triton_step
from harness.bench import GraphRunner, bench, bench_candidate, bytes_per_cell, measure_peak_bandwidth

N, NSTEPS, REPEATS = 2048, 200, 3
p = ect.params(0.15)
bw = measure_peak_bandwidth()
print(f"peak copy bandwidth: {bw:.1f} GB/s", flush=True)
seed = [1000]


def make_state(cfg):
    def mk():
        seed[0] += 1
        u0, v0 = initial_condition(N, seed=seed[0], noise=ect.NOISE)
        st = dict(u0=u0, v0=v0, cur=0,
                  bu=[u0.to(cfg.u_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.u_dtype)],
                  bv=[v0.to(cfg.v_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.v_dtype)])
        return st
    return mk


def factory(cfg, backend):
    def f(st):
        def step_once():
            i, o = st["cur"], 1 - st["cur"]
            if backend == "triton":
                triton_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg)
            else:
                un, vn = torch_step(st["bu"][i], st["bv"][i], p, p.dt * cfg.dt_mult)
                st["bu"][o].copy_(un); st["bv"][o].copy_(vn)
            st["cur"] = o
        return step_once
    return f


def validator(cfg, errs):
    def val(st, n):
        u, v = st["u0"], st["v0"]
        for _ in range(n * cfg.dt_mult):
            u, v = torch_step(u, v, p)
        cu, cv = st["bu"][st["cur"]].float(), st["bv"][st["cur"]].float()
        e = max(float((cu - u).abs().max()), float((cv - v).abs().max()))
        errs.append(e)
        return bool(torch.isfinite(cu).all() and torch.isfinite(cv).all() and e < 0.1)
    return val


cands = [("triton", c) for c in ALL_CONFIGS] + [("torch", FP32)]
ROUNDS = 7
# 1) validación + piso por candidato (harness.bench_candidate, estado nuevo)
res, graphs = [], []
for backend, cfg in cands:
    name = ("pytorch-fp32" if backend == "torch" else "triton-" + cfg.name())
    errs = []
    r = bench_candidate(make_state(cfg), factory(cfg, backend), validator(cfg, errs), N=N,
                        bytes_per_cell=bytes_per_cell(cfg), n_steps=NSTEPS, bw_GBps=bw, reps=10)
    res.append(dict(name=name, backend=backend, cfg=cfg.name(), dt_mult=cfg.dt_mult, valid=r["valid"],
                    max_abs_err_vs_ref=errs[0], bytes_per_cell=bytes_per_cell(cfg), floor_ms=r["floor_ms"],
                    ms=[]))
    graphs.append(GraphRunner(factory(cfg, backend)(make_state(cfg)()), NSTEPS, warmup_iters=1))
# 2) timing intercalado: ROUNDS rondas, orden aleatorio en cada una (deriva térmica / uso del host)
rng = random.Random(0)
for k in range(ROUNDS):
    order = list(range(len(cands))); rng.shuffle(order)
    for i in order:
        reps = 5 if cands[i][0] == "torch" else 30
        res[i]["ms"].append(bench(graphs[i].replay, warmup=3, reps=reps)["median_ms"] / NSTEPS)
    print(f"ronda {k + 1}/{ROUNDS}", flush=True)
for r in res:
    r["ms_med"] = statistics.median(r["ms"]); r["ms_min"] = min(r["ms"]); r["ms_max"] = max(r["ms"])
base = next(r for r in res if r["name"] == "triton-u32-v32-c32-dt1")
for r in res:
    r["speedup_per_step"] = base["ms_med"] / r["ms_med"]
    r["speedup_per_sim_time"] = r["speedup_per_step"] * r["dt_mult"]
    # rango conservador: peor/mejor combinación de rondas
    r["speedup_range"] = [base["ms_min"] / r["ms_max"] * r["dt_mult"], base["ms_max"] / r["ms_min"] * r["dt_mult"]]
    r["frac_of_floor"] = r["floor_ms"] / r["ms_med"]
    print(f"{r['name']:28s} {r['ms_med']*1e3:7.1f} us/paso [{r['ms_min']*1e3:.1f}-{r['ms_max']*1e3:.1f}]  "
          f"x{r['speedup_per_step']:.3f}/paso  x{r['speedup_per_sim_time']:.3f}/t.sim  "
          f"piso {r['floor_ms']*1e3:.1f}us ({100*r['frac_of_floor']:.0f}%)  valid={r['valid']} err={r['max_abs_err_vs_ref']:.1e}")
json.dump(dict(N=N, n_steps=NSTEPS, rounds=ROUNDS, peak_bw_GBps=bw, base_ms=base["ms_med"], results=res),
          open(sys.argv[1] if len(sys.argv) > 1 else "results/bench_2048.json", "w"), indent=1)
