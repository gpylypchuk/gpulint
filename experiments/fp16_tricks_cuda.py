"""Sección 9, parte CUDA: las técnicas que pasaron con Triton (sr, kahan8) más rn de referencia, en el kernel CUDA vec2
(sims/aliev_panfilov_cuda.py: ap_trick_vec2).
 1. ECT ruido 1e-3, a=0.10: 20 corridas (semillas 400-419, 4 grupos de 5) de sr y kahan8 y 5 de rn, juzgadas con la
    referencia Triton fp32 (30) y el árbitro fp64 (30) de results/runs_noise1e-3_a0.10.pt.
 2. Benchmark 2048²: CUDA fp32 (mejor fp32 fusionado, naive 256×1), Triton fp32, CUDA u fp16 + v fp32 (vec2) y las
    3 técnicas CUDA vec2 (32×8). 7 rondas intercaladas al azar, mediana de 30, validación con estado nuevo, % del piso.
Salida: results/fp16_tricks_cuda.json. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.fp16_tricks_cuda"""
import json, random, statistics, time
import torch
import ect
from harness.bench import GraphRunner, bench, bytes_per_cell as bpc_cfg, bandwidth_floor_ms, measure_peak_bandwidth
from sims.aliev_panfilov import ALL_CONFIGS, FP32, initial_condition, torch_step, triton_step
from sims.aliev_panfilov_cuda import cuda_step, cuda_trick_step
from sims.fp16_tricks import encode_v, decode_v, bytes_per_cell

C = {c.name(): c for c in ALL_CONFIGS}
out = {}
saved = torch.load("results/runs_noise1e-3_a0.10.pt", weights_only=False)
ref = [r for r in saved if r["label"] == "ref"]
arb = [r for r in saved if r["label"] == "fp64"]


def judge(group, pool):
    g = [dict(r) for r in group]
    pl = [dict(r) for r in pool]
    ect.add_w1(g + pl, pl)
    bands = ect.make_bands(pl)
    subs = [ect.verdict(g[i:i + 5], bands) for i in range(0, len(g), 5)]
    return dict(n_runs=len(g), n_fail=sum(1 for r in g if bands.check(r)), passed=all(s["passed"] for s in subs),
                groups_failed=sum(not s["passed"] for s in subs), n_groups=len(subs),
                reasons=sorted({k for r in g for k in bands.check(r)}),
                mean={k: float(sum(r[k] for r in g) / len(g)) for k in ect.INVARIANTS})


t0 = time.time()
ect_res = {}
for m, n in (("rn", 5), ("sr", 20), ("kahan8", 20)):
    runs = [ect.run(ect.RunSpec(0.10, backend="cudatrick:" + m, seed=s, noise=1e-3, label="cudatrick:" + m))
            for s in range(400, 400 + n)]
    v, va = judge(runs, ref), judge(runs, arb)
    ect_res[m] = dict(kernelcop=v, arbiter=va)
    f = lambda d: f"{'PASA' if d['passed'] else 'FALLA'} {d['n_fail']}/{d['n_runs']} ({d['groups_failed']}/{d['n_groups']} grupos) {d['reasons']}"
    print(f"ECT CUDA {m:7s} KernelCop {f(v)} | árbitro {f(va)} | f_dom={v['mean']['f_dom']:.4f} ps={v['mean']['ps_mean']:.1f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
out["ect"] = ect_res

N, NSTEPS = 2048, 200
p = ect.params(0.15)
bw = measure_peak_bandwidth()
KINDS = [("cuda", "u32-v32-c32-dt1", "naive", (256, 1)), ("triton", "u32-v32-c32-dt1", None, None),
         ("cuda", "u16-v32-c32-dt1", "vec2", (32, 8)), ("cudatrick", "rn", None, (32, 8)),
         ("cudatrick", "sr", None, (32, 8)), ("cudatrick", "kahan8", None, (32, 8))]


def make(kind, seed=1):
    be, name, var, block = kind
    u0, v0 = initial_condition(N, seed=seed, noise=ect.NOISE)
    if be == "cudatrick":
        u16 = u0.half().contiguous()
        vs, aux = encode_v(v0, u16, p, name)
        st = dict(cur=0, bu=[u16.clone(), torch.empty_like(u16)], bv=[vs.contiguous(), torch.empty_like(vs)],
                  ba=[aux.contiguous(), torch.empty_like(aux)] if aux is not None else [None, None])

        def so():
            i, o = st["cur"], 1 - st["cur"]
            cuda_trick_step(st["bu"][i], st["bv"][i], st["ba"][i], st["bu"][o], st["bv"][o], st["ba"][o], p, name, block)
            st["cur"] = o
    else:
        cfg = C[name]
        st = dict(cur=0, bu=[u0.to(cfg.u_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.u_dtype)],
                  bv=[v0.to(cfg.v_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.v_dtype)], ba=[None, None])

        def so():
            i, o = st["cur"], 1 - st["cur"]
            if be == "triton":
                triton_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg)
            else:
                cuda_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg, var, block)
            st["cur"] = o
    return st, so


graphs = []
for kd in KINDS:
    st, so = make(kd)
    graphs.append((st, GraphRunner(so, NSTEPS, warmup_iters=1)))
ms = [[] for _ in KINDS]
rng = random.Random(0)
for _ in range(7):
    order = list(range(len(KINDS))); rng.shuffle(order)
    for i in order:
        ms[i].append(bench(graphs[i][1].replay, warmup=3, reps=30)["median_ms"] / NSTEPS)
base_cuda, base_triton = statistics.median(ms[0]), statistics.median(ms[1])
res = []
for kd, m, (st, g) in zip(KINDS, ms, graphs):
    be, name = kd[0], kd[1]
    u0, v0 = initial_condition(N, seed=2, noise=ect.NOISE)
    if be == "cudatrick":
        vs, aux = encode_v(v0, u0.half(), p, name)
        st["bu"][0].copy_(u0.half()); st["bv"][0].copy_(vs)
        if aux is not None:
            st["ba"][0].copy_(aux)
    else:
        st["bu"][0].copy_(u0.to(st["bu"][0].dtype)); st["bv"][0].copy_(v0.to(st["bv"][0].dtype))
    st["cur"] = 0
    g.replay(); torch.cuda.synchronize()
    uc = st["bu"][0].float()
    vc = decode_v(st["bv"][0], st["ba"][0], st["bu"][0], p, name) if be == "cudatrick" else st["bv"][0].float()
    ur, vr = u0, v0
    for _ in range(NSTEPS):
        ur, vr = torch_step(ur, vr, p)
    err = max(float((uc - ur).abs().max()), float((vc - vr).abs().max()))
    nbytes = bytes_per_cell(name) if be == "cudatrick" else bpc_cfg(C[name])
    med = statistics.median(m)
    floor = bandwidth_floor_ms(N, nbytes, bw)
    label = f"{be}:{name}" + (f"-{kd[2]}" if kd[2] else "")
    res.append(dict(kind=label, us_med=1e3 * med, us_min=1e3 * min(m), us_max=1e3 * max(m),
                    speedup_vs_cuda_fp32=base_cuda / med, speedup_vs_triton_fp32=base_triton / med,
                    bytes_per_cell=nbytes, frac_floor=floor / med, max_err_vs_torch=err))
    print(f"bench {label:28s} {1e3*med:7.1f} µs [{1e3*min(m):.1f}-{1e3*max(m):.1f}] x{base_cuda/med:.3f} vs CUDA fp32, "
          f"x{base_triton/med:.3f} vs Triton fp32, {nbytes} B/celda, piso {100*floor/med:.0f}%, err {err:.1e}", flush=True)
out["bench"] = dict(peak_bw_GBps=bw, results=res)
json.dump(out, open("results/fp16_tricks_cuda.json", "w"), indent=1, default=float)
