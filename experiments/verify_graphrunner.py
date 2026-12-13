"""Verificación del bug de GraphRunner (el estado capturado podía liberarse; corregido en harness/bench.py).
 1. Benchmark 2048² con el harness corregido para fp32, u fp16+v fp32 y todo fp16, misma metodología que
    experiments/bench_2048.py (validación con estado nuevo, 7 rondas intercaladas al azar, mediana de 30), y además
    comprobando que cada grafo sigue escribiendo en SUS buffers (el estado queda vivo y cambia al reproducir).
 2. ECT (ruido 1e-3, a=0.10): 5 corridas de fp32 honesto (semillas 100-104 del holdout), todo fp16 y bug ε0
    (semillas 400-404 / 500-504), comparadas valor por valor con results/runs_noise1e-3_a0.10.pt.
Salida: results/verify_graphrunner.json. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.verify_graphrunner"""
import json, random, statistics
import torch
import ect
from harness.bench import GraphRunner, bench, bytes_per_cell, bandwidth_floor_ms, measure_peak_bandwidth
from sims.aliev_panfilov import FP32, PrecisionConfig, initial_condition, triton_step, torch_step

out = {}
# ---------------------------------------------------------------- 1. benchmark
N, NSTEPS, ROUNDS = 2048, 200, 7
p = ect.params(0.15)
CFGS = {"u32-v32-c32-dt1": FP32, "u16-v32-c32-dt1": PrecisionConfig(torch.float16, torch.float32, True, 1),
        "u16-v16-c16-dt1": PrecisionConfig(torch.float16, torch.float16, False, 1)}
bw = measure_peak_bandwidth()
states, graphs, checks = {}, {}, {}
for name, cfg in CFGS.items():
    u0, v0 = initial_condition(N, seed=1, noise=ect.NOISE)
    st = dict(cur=0, bu=[u0.to(cfg.u_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.u_dtype)],
              bv=[v0.to(cfg.v_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.v_dtype)])

    def step_once(st=st, cfg=cfg):
        i, o = st["cur"], 1 - st["cur"]
        triton_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg)
        st["cur"] = o
    states[name] = st
    graphs[name] = GraphRunner(step_once, NSTEPS, warmup_iters=1)
# validación: reproducir desde un estado conocido y comparar con PyTorch fp32 (mismo tiempo simulado)
for name, cfg in CFGS.items():
    st = states[name]
    u0, v0 = initial_condition(N, seed=2, noise=ect.NOISE)
    st["bu"][0].copy_(u0); st["bv"][0].copy_(v0)
    graphs[name].replay(); torch.cuda.synchronize()
    ur, vr = u0, v0
    for _ in range(NSTEPS):
        ur, vr = torch_step(ur, vr, p)
    err = max(float((st["bu"][0].float() - ur).abs().max()), float((st["bv"][0].float() - vr).abs().max()))
    checks[name] = err
    print(f"validación {name}: error máx. tras {NSTEPS} pasos = {err:.2e}", flush=True)
ms = {n: [] for n in CFGS}
rng = random.Random(0)
for _ in range(ROUNDS):
    order = list(CFGS); rng.shuffle(order)
    for n in order:
        ms[n].append(bench(graphs[n].replay, warmup=3, reps=30)["median_ms"] / NSTEPS)
old = {r["name"]: r for r in json.load(open("results/bench_2048.json"))["results"]}
base = statistics.median(ms["u32-v32-c32-dt1"])
bres = {}
for n, cfg in CFGS.items():
    med = statistics.median(ms[n]); o = old["triton-" + n]
    bres[n] = dict(us_med=1e3 * med, us_min=1e3 * min(ms[n]), us_max=1e3 * max(ms[n]), speedup=base / med,
                   frac_floor=bandwidth_floor_ms(N, bytes_per_cell(cfg), bw) / med, max_err_vs_torch=checks[n],
                   old_us_med=1e3 * o["ms_med"], old_speedup=o["speedup_per_step"])
    print(f"bench {n}: {1e3*med:.1f} µs/paso [{1e3*min(ms[n]):.1f}-{1e3*max(ms[n]):.1f}] x{base/med:.3f}  "
          f"| guardado: {1e3*o['ms_med']:.1f} µs/paso x{o['speedup_per_step']:.3f}", flush=True)
out["bench"] = dict(peak_bw_GBps=bw, results=bres)

# ---------------------------------------------------------------- 2. ECT
saved = torch.load("results/runs_noise1e-3_a0.10.pt", weights_only=False)
KEYS = ("ps_mean", "ps_max", "f_dom", "u_mean", "v_mean")
cmp = []
for label, kw, seeds in (("holdout", {}, range(100, 105)),
                         ("cfg:u16-v16-c16-dt1", dict(cfg=CFGS["u16-v16-c16-dt1"]), range(400, 405)),
                         ("bug:eps0", dict(bug="eps0"), range(500, 505))):
    for s in seeds:
        new = ect.run(ect.RunSpec(0.10, seed=s, noise=1e-3, label=label, **kw))
        old_r = next(r for r in saved if r["label"] == label and r["seed"] == s)
        diffs = {k: abs(new[k] - old_r[k]) for k in KEYS}
        same_counts = new["ps_counts"] == old_r["ps_counts"]
        same_sample = bool(torch.equal(new["_usample"], old_r["_usample"]))
        cmp.append(dict(label=label, seed=s, max_abs_diff=max(diffs.values()), diffs=diffs,
                        ps_counts_identical=same_counts, usample_identical=same_sample,
                        new={k: new[k] for k in KEYS}, old={k: old_r[k] for k in KEYS}))
        print(f"ECT {label} seed={s}: dif. máx. {max(diffs.values()):.3g}, conteos idénticos={same_counts}, "
              f"muestra de u idéntica={same_sample}", flush=True)
out["ect"] = cmp
json.dump(out, open("results/verify_graphrunner.json", "w"), indent=1, default=float)
