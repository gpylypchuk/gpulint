"""Sección 9: técnicas para que fp16 pase KernelCop y el árbitro (sims/fp16_tricks.py).
 0. Controles: modo rn bit a bit igual a Triton u16-v16-c32 (200 pasos); SR insesgado (media de 2^20 redondeos);
    error de codificar/decodificar v por modo.
 1. Test clásico: 1 paso vs PyTorch fp32 (allclose 1e-2) en los 3 estados de classic_step1.
 2. ECT ruido 1e-3, a=0.10: 5 corridas por modo (semillas 400-404), bandas de la referencia Triton fp32 (30) y del
    árbitro fp64 (30) de results/runs_noise1e-3_a0.10.pt. Los modos que pasan ambos se re-prueban con 15 corridas más
    (405-419): 20 en total, evaluadas como 4 grupos de 5.
 3. Benchmark 2048²: Triton fp32 (base), u fp16 + v fp32 y cada modo; 7 rondas intercaladas al azar, mediana de 30,
    validación con estado nuevo contra PyTorch fp32, % del piso de ancho de banda.
Salida: results/fp16_tricks.json. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.fp16_tricks"""
import json, random, statistics, time
import torch
import triton
import triton.language as tl
import ect
from harness.bench import GraphRunner, bench, bytes_per_cell as bpc_cfg, bandwidth_floor_ms, measure_peak_bandwidth
from harness.classic import classic_check
from sims.aliev_panfilov import ALL_CONFIGS, FP32, Sim, initial_condition, torch_step, triton_step
from sims.fp16_tricks import MODES, TrickSim, trick_launch, encode_v, decode_v, bytes_per_cell, _sr_f16

C = {c.name(): c for c in ALL_CONFIGS}
out = {}
p10 = ect.params(0.10)

# ---------------------------------------------------------------- 0. controles
u0, v0 = initial_condition(512, seed=3, noise=1e-3)
a = Sim(u0, v0, p10, C["u16-v16-c32-dt1"], chunk=10); a.step(200)
b = TrickSim(u0, v0, p10, "rn"); b.step(200)
out["rn_vs_triton_u16v16c32_bitwise"] = bool(torch.equal(a.u, b.u) and torch.equal(a.v.float(), b.v))
print("control: rn == Triton u16-v16-c32 bit a bit tras 200 pasos:", out["rn_vs_triton_u16v16c32_bitwise"], flush=True)


@triton.jit
def _sr_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + i, mask=i < n)
    tl.store(o_ptr + i, _sr_f16(x, i), mask=i < n)


sr_check = {}
for val in (1.0 + 2 ** -12, 0.3, 1.7e-3, -0.75 - 2 ** -13, 3e-6):
    x = torch.full((2 ** 20,), val, device="cuda")
    o = torch.empty(2 ** 20, device="cuda", dtype=torch.float16)
    _sr_kernel[(2 ** 20 // 1024,)](x, o, 2 ** 20, BLOCK=1024)
    x32 = torch.tensor(val, dtype=torch.float32).item()
    sr_check[str(val)] = dict(x=x32, mean_sr=float(o.float().double().mean()), rn=float(torch.tensor(x32).half().float()),
                              distinct=int(o.unique().numel()))
    print(f"control SR: x={x32:.9g} media SR={sr_check[str(val)]['mean_sr']:.9g} RN={sr_check[str(val)]['rn']:.9g} "
          f"valores distintos={sr_check[str(val)]['distinct']}", flush=True)
out["sr_unbiased"] = sr_check
vv = 2.5 * torch.rand(512, 512, device="cuda")
uu = torch.rand(512, 512, device="cuda").half()
codec = {}
for m in MODES:
    vs, aux = encode_v(vv, uu, p10, m)
    codec[m] = float((decode_v(vs, aux, uu, p10, m) - vv).abs().max()) if m != "sr" else None
print("control: error máx. de codificar/decodificar v en [0, 2.5]:", codec, flush=True)
out["codec_max_err"] = codec

# ---------------------------------------------------------------- 1. test clásico
states = {"IC": (0.15, initial_condition(512, seed=7, noise=ect.NOISE))}
for aa in (0.15, 0.10):
    s = Sim(*initial_condition(512, seed=7, noise=ect.NOISE), ect.params(aa), chunk=10)
    s.step(int(ect.T_TRANSIENT / ect.DT0))
    states[f"t2000_a{aa}"] = (aa, (s.u.float().clone(), s.v.float().clone()))
classic = []
for st, (aa, (u, v)) in states.items():
    p = ect.params(aa)
    ur, vr = torch_step(u, v, p)
    for m in MODES:
        u16 = u.half().contiguous()
        vs, aux = encode_v(v, u16, p, m)
        uo, vo = torch.empty_like(u16), torch.empty_like(vs)
        ao = torch.empty_like(aux) if aux is not None else None
        trick_launch(u16, vs.contiguous(), aux, uo, vo, ao, p, m)
        vdec = decode_v(vo, ao, uo, p, m)
        r = classic_check((uo, vdec), (ur, vr), rtol=1e-2, atol=1e-2)
        classic.append(dict(state=st, mode=m, passed=r["passed"], u_maxabs=r["per_tensor"][0]["max_abs_err"],
                            v_maxabs=r["per_tensor"][1]["max_abs_err"]))
        print(f"clásico {st:12s} {m:10s} {'PASA' if r['passed'] else 'FALLA'} u {classic[-1]['u_maxabs']:.1e} "
              f"v {classic[-1]['v_maxabs']:.1e}", flush=True)
out["classic"] = classic

# ---------------------------------------------------------------- 2. ECT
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


ect_res = {}
t0 = time.time()
for m in MODES:
    runs = [ect.run(ect.RunSpec(0.10, backend="trick:" + m, seed=s, noise=1e-3, label="trick:" + m))
            for s in range(400, 405)]
    v, va = judge(runs, ref), judge(runs, arb)
    extra = None
    if v["passed"] and va["passed"]:
        runs += [ect.run(ect.RunSpec(0.10, backend="trick:" + m, seed=s, noise=1e-3, label="trick:" + m))
                 for s in range(405, 420)]
        extra = dict(kernelcop=judge(runs, ref), arbiter=judge(runs, arb))
    ect_res[m] = dict(kernelcop5=v, arbiter5=va, extended20=extra)
    f = lambda d: f"{'PASA' if d['passed'] else 'FALLA'} {d['n_fail']}/{d['n_runs']} {d['reasons']}"
    print(f"ECT {m:10s} KernelCop {f(v)} | árbitro {f(va)} | f_dom={v['mean']['f_dom']:.4f} ps={v['mean']['ps_mean']:.1f}"
          + (f" || 20 corridas: KernelCop {f(extra['kernelcop'])} ({extra['kernelcop']['groups_failed']}/4 grupos), "
             f"árbitro {f(extra['arbiter'])} ({extra['arbiter']['groups_failed']}/4 grupos)" if extra else "")
          + f"  [{time.time() - t0:.0f}s]", flush=True)
out["ect"] = ect_res

# ---------------------------------------------------------------- 3. benchmark
N, NSTEPS = 2048, 200
p = ect.params(0.15)
bw = measure_peak_bandwidth()


def make(kind, seed=1):
    u0, v0 = initial_condition(N, seed=seed, noise=ect.NOISE)
    if kind.startswith("trick:"):
        m = kind.split(":")[1]
        u16 = u0.half().contiguous()
        vs, aux = encode_v(v0, u16, p, m)
        st = dict(cur=0, bu=[u16.clone(), torch.empty_like(u16)], bv=[vs.contiguous(), torch.empty_like(vs)],
                  ba=[aux.contiguous(), torch.empty_like(aux)] if aux is not None else [None, None], u0=u0, v0=v0)

        def so():
            i, o = st["cur"], 1 - st["cur"]
            trick_launch(st["bu"][i], st["bv"][i], st["ba"][i], st["bu"][o], st["bv"][o], st["ba"][o], p, m)
            st["cur"] = o
    else:
        cfg = C[kind]
        st = dict(cur=0, bu=[u0.to(cfg.u_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.u_dtype)],
                  bv=[v0.to(cfg.v_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.v_dtype)], ba=[None, None],
                  u0=u0, v0=v0)

        def so():
            i, o = st["cur"], 1 - st["cur"]
            triton_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg)
            st["cur"] = o
    return st, so


KINDS = ["u32-v32-c32-dt1", "u16-v32-c32-dt1"] + ["trick:" + m for m in MODES]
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
base = statistics.median(ms[0])
bres = []
for kd, m, (st, g) in zip(KINDS, ms, graphs):
    # validación: estado nuevo, una reproducción del grafo, comparación con PyTorch fp32
    u0, v0 = initial_condition(N, seed=2, noise=ect.NOISE)
    if kd.startswith("trick:"):
        md = kd.split(":")[1]
        vs, aux = encode_v(v0, u0.half(), p, md)
        st["bu"][0].copy_(u0.half()); st["bv"][0].copy_(vs)
        if aux is not None:
            st["ba"][0].copy_(aux)
    else:
        st["bu"][0].copy_(u0.to(st["bu"][0].dtype)); st["bv"][0].copy_(v0.to(st["bv"][0].dtype))
    st["cur"] = 0
    g.replay(); torch.cuda.synchronize()
    uc = st["bu"][0].float()
    vc = decode_v(st["bv"][0], st["ba"][0], st["bu"][0], p, kd.split(":")[1]) if kd.startswith("trick:") else st["bv"][0].float()
    ur, vr = u0, v0
    for _ in range(NSTEPS):
        ur, vr = torch_step(ur, vr, p)
    err = max(float((uc - ur).abs().max()), float((vc - vr).abs().max()))
    nbytes = bytes_per_cell(kd.split(":")[1]) if kd.startswith("trick:") else bpc_cfg(C[kd])
    med = statistics.median(m)
    floor = bandwidth_floor_ms(N, nbytes, bw)
    bres.append(dict(kind=kd, us_med=1e3 * med, us_min=1e3 * min(m), us_max=1e3 * max(m), speedup=base / med,
                     bytes_per_cell=nbytes, frac_floor=floor / med, valid=err < 0.1, max_err_vs_torch=err))
    print(f"bench {kd:18s} {1e3*med:7.1f} µs [{1e3*min(m):.1f}-{1e3*max(m):.1f}] x{base/med:.3f} "
          f"{nbytes} B/celda piso {100*floor/med:.0f}% err={err:.1e}", flush=True)
out["bench"] = dict(peak_bw_GBps=bw, results=bres)
json.dump(out, open("results/fp16_tricks.json", "w"), indent=1, default=float)
