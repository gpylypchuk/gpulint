"""Exporta los datos crudos de las figuras y tablas a export/ (sin .pt; ver export/README.md).
Lo que ya estaba medido se lee de results/; lo que faltaba se corre acá en GPU:
  - snapshots de u a t=0,300,700,1000,1500,2000 (a=0.10, fp32 honesto, protocolo de results/ps_series.json),
  - serie de singularidades del bug ε0 (mismo protocolo), y se re-corre la honesta para verificar que coincide,
  - error celda a celda al final de una corrida larga (t=3000) entre kernels.
Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.export_data"""
import csv, json, os, statistics
import numpy as np
import torch
import ect
from invariants import phase_singularities
from sims.aliev_panfilov import ALL_CONFIGS, FP32, FP64, Sim, initial_condition

OUT = "export"
os.makedirs(OUT, exist_ok=True)
C = {c.name(): c for c in ALL_CONFIGS}
log = {}


def wcsv(name, header, rows):
    with open(f"{OUT}/{name}", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} filas", flush=True)


def g(x, n=6):
    return "" if x is None else (f"{x:.{n}g}" if isinstance(x, float) else x)


# ------------------------------------------------------------------ 1. campos u (float16, 512×512)
for a in (0.15, 0.10):
    runs = torch.load(f"results/runs_a{a:.2f}.pt", weights_only=False)
    bug = torch.load(f"results/runs_bug_a{a:.2f}.pt", weights_only=False)
    honest = next(r for r in runs if r["label"] == "ref" and r["seed"] == 0)
    buggy = next(r for r in bug if r["seed"] == 500)
    np.save(f"{OUT}/u_t3000_a{a:.2f}_fp32_honesto.npy", honest["_final"][0].numpy().astype(np.float16))
    np.save(f"{OUT}/u_t3000_a{a:.2f}_bug_eps0.npy", buggy["_final"][0].numpy().astype(np.float16))
p10 = ect.params(0.10)
SNAP_T = [0, 300, 700, 1000, 1500, 2000]
s = Sim(*initial_condition(ect.N_DEMO, seed=0, noise=ect.NOISE), p10, chunk=10)
t = 0
snap_ps = {}
for T in SNAP_T:
    if T > t:
        s.step(int(round((T - t) / p10.dt))); t = T
    np.save(f"{OUT}/u_snapshot_a0.10_t{T:04d}.npy", s.u.float().cpu().numpy().astype(np.float16))
    snap_ps[T] = phase_singularities(s.u, s.v, ect.U_STAR, ect.V_STAR)[0]
print("snapshots a=0.10, singularidades:", snap_ps, flush=True)
log["snapshot_ps"] = snap_ps

# ------------------------------------------------------------------ 2. ps_timeseries.csv
saved = json.load(open("results/ps_series.json"))["series"]
rows, check = [], {}
for a in (0.10, 0.15):
    for kind, bugname in (("fp32_honesto", ""), ("bug_eps0", "eps0")):
        sim = Sim(*initial_condition(ect.N_DEMO, seed=0, noise=ect.NOISE), ect.cand_params(a, bugname), chunk=10)
        ts, cs = [], []
        for k in range(300):
            sim.step(int(round(10.0 / p10.dt)))
            ts.append(10.0 * (k + 1)); cs.append(phase_singularities(sim.u, sim.v, ect.U_STAR, ect.V_STAR)[0])
        if kind == "fp32_honesto":
            check[str(a)] = cs == saved[str(a)]["ps"]
        rows += [(a, kind, tt, c) for tt, c in zip(ts, cs)]
print("serie honesta re-corrida == results/ps_series.json:", check, flush=True)
log["ps_series_matches_saved"] = check
wcsv("ps_timeseries.csv", ["a", "kernel", "t", "n_singularidades"], rows)

# ------------------------------------------------------------------ 3-4. ect_runs.csv, ect_bands.csv
runs = torch.load("results/runs_noise1e-3_a0.10.pt", weights_only=False)
ref = [r for r in runs if r["label"] == "ref"]
ect.add_w1([r for r in runs if r["label"] != "fp64"], ref)
bands = ect.make_bands(ref)
arb_runs = [dict(r) for r in runs]
ect.add_w1(arb_runs, [r for r in arb_runs if r["label"] == "fp64"])
abands = ect.make_bands([r for r in arb_runs if r["label"] == "fp64"])
saved_bands = json.load(open("results/ect_noise1e-3.json"))["bands"]
assert all(abs(saved_bands[k][0] - bands.lo[k]) < 1e-12 and abs(saved_bands[k][1] - bands.hi[k]) < 1e-12
           for k in ect.INVARIANTS), "las bandas recalculadas no coinciden con results/ect_noise1e-3.json"
grp = lambda lab: {"ref": "ref", "holdout": "holdout", "fp64": "arbitro_fp64"}.get(lab, "candidato")
rows = []
for r, ra in zip(runs, arb_runs):
    lab = r["label"]
    w1 = r.get("w1")  # el pool fp64 no tiene W1 contra la referencia fp32
    out32 = ";".join(bands.check(r)) if lab != "fp64" else ""
    rows.append((lab, grp(lab), r["seed"], r["cfg"], r["backend"], "x".join(map(str, r["block"])), r["num_warps"],
                 r["bug"] or "", g(r["ps_mean"]), g(r["ps_max"]), g(r["f_dom"]), g(w1), g(ra["w1"]),
                 out32, ";".join(abands.check(ra))))
wcsv("ect_runs.csv", ["candidato", "grupo", "semilla", "config", "backend", "bloque", "num_warps", "bug", "ps_media",
                      "ps_max", "f_dom", "w1", "w1_vs_fp64", "fuera_banda_fp32", "fuera_banda_fp64"], rows)
wcsv("ect_bands.csv", ["banda", "invariante", "lo", "hi", "media", "desvio", "min", "max", "n_corridas"],
     [(nm, k, g(b.lo[k], 9), g(b.hi[k], 9), g(b.stats[k]["mean"], 9), g(b.stats[k]["std"], 9),
       g(b.stats[k]["min"], 9), g(b.stats[k]["max"], 9), 30)
      for nm, b in (("fp32_ref", bands), ("fp64_arbitro", abands)) for k in ect.INVARIANTS])

# ------------------------------------------------------------------ 5. verdicts.csv
ectj = {gr["label"]: gr for gr in json.load(open("results/ect_noise1e-3.json"))["groups"]}
cls = json.load(open("results/classic_step1.json"))
cls2 = json.load(open("results/classic_dt2.json"))
STATES = ["IC", "t2000_a0.15", "t2000_a0.1"]
benches = [json.load(open(f"results/bench_2048_v2_run{i}.json")) for i in (1, 2)]


def speed(name):
    meds, ratios = [], []
    for b in benches:
        R = {r["name"]: r for r in b["results"]}
        base, c = R["triton-u32-v32-c32-dt1"], R[name]
        m = c.get("dt_mult", 1)
        meds.append(base["ms_med"] / c["ms_med"] * m)
        ratios += [x / y * m for x, y in zip(base["ms"], c["ms"])]
    return meds, min(ratios), max(ratios)


def classic_of(cfg, bug):
    rr = {r["state"]: r for r in cls if r.get("cfg") == cfg and r.get("bug") == bug}
    return rr


rows = []
for lab, gr in ectj.items():
    if lab.startswith("cfg:"):
        cfg, bug, bname = lab[4:], "", "triton-" + lab[4:]
    elif lab == "bug:eps0":
        cfg, bug, bname = "u32-v32-c32-dt1", "eps0", None
    elif lab == "honest:torch-fp32":
        cfg, bug, bname = "u32-v32-c32-dt1", "", "pytorch-fp32"
    else:
        cfg, bug, bname = "u32-v32-c32-dt1", "", "triton-u32-v32-c32-dt1"
    if lab == "honest:torch-fp32":
        cl, det = "PASA", "es la referencia del test clásico"
    else:
        rr = classic_of(cfg, bug)
        cl = "PASA" if all(rr[s]["passed"] for s in STATES) else "FALLA"
        det = ";".join(f"{s}:{'PASA' if rr[s]['passed'] else 'FALLA'}" for s in STATES)
    det2 = ""
    if cfg.endswith("dt2") and bug == "":
        r2 = {r["state"]: r for r in cls2 if r["cfg"] == cfg}
        det2 = ";".join(f"{s}:{'PASA' if r2[s]['passed'] else 'FALLA'}" for s in STATES)
    if bname:
        meds, lo, hi = speed(bname)
        sp = (g(meds[0], 4), g(meds[1], 4), g(lo, 4), g(hi, 4))
    else:
        sp = ("", "", "", "")
    e, a = gr["ect"], gr["arbiter"]
    rows.append((lab, cfg, cl, det, det2, "PASA" if e["passed"] else "FALLA", f"{e['n_fail']}/{e['n_runs']}",
                 ";".join(e["reasons"]), "PASA" if a["passed"] else "FALLA", f"{a['n_fail']}/{a['n_runs']}",
                 ";".join(a["reasons"])) + sp)
wcsv("verdicts.csv", ["candidato", "config", "test_clasico", "test_clasico_por_estado", "test_clasico_dt2_vs_2pasos",
                      "kernelcop", "kernelcop_fuera", "kernelcop_invariantes", "arbitro_fp64", "arbitro_fuera",
                      "arbitro_invariantes", "speedup_2048_corrida1", "speedup_2048_corrida2", "speedup_2048_min",
                      "speedup_2048_max"], rows)

# ------------------------------------------------------------------ 6. classic_errors.csv
rows = [(r["cfg"], r["bug"] or "", "1_paso_vs_1_paso", r["state"], "PASA" if r["passed"] else "FALLA",
         g(r["u_maxabs"]), g(r["v_maxabs"])) for r in cls if "cfg" in r]
rows += [(r["cfg"], "", "1_paso_2dt_vs_2_pasos_dt", r["state"], "PASA" if r["passed"] else "FALLA",
          g(r["u_maxabs"]), g(r["v_maxabs"])) for r in cls2]
wcsv("classic_errors.csv", ["config", "bug", "comparacion", "estado", "veredicto", "err_max_u", "err_max_v"], rows)

# ------------------------------------------------------------------ 7. long_rollout_error.csv (GPU)
T_END = ect.T_TRANSIENT + ect.T_WINDOW
NOISE_LR, SEED = 1e-3, 0


def final_state(a, cfg=FP32, bug="", seed=SEED, backend="triton", block=(4, 64), num_warps=2, trick=None):
    p = ect.cand_params(a, bug)
    u0, v0 = initial_condition(ect.N_DEMO, seed=seed, noise=NOISE_LR)
    if trick:
        from sims.fp16_tricks import TrickSim
        sim = TrickSim(u0, v0, p, trick, chunk=10)
    else:
        sim = Sim(u0, v0, p, cfg, block=block, backend=backend, chunk=10, num_warps=num_warps)
    sim.step(int(round(T_END / (p.dt * cfg.dt_mult))))
    return sim.u.double(), sim.v.double()


CANDS = [("fp32 semilla 1", dict(seed=1), "honesto_distinta_semilla"),
         ("fp32 bloque 32x32 w4", dict(block=(32, 32), num_warps=4), "honesto_distinto_bloque"),
         ("fp32 bloque 1x512 w8", dict(block=(1, 512), num_warps=8), "honesto_distinto_bloque"),
         ("CUDA fp32 naive", dict(backend="cuda"), "honesto_otro_backend"),
         ("PyTorch fp32", dict(backend="torch"), "honesto_otro_backend"),
         ("fp64", dict(cfg=FP64), "arbitro_fp64")]
CANDS += [(c.name(), dict(cfg=c), "candidato") for c in ALL_CONFIGS if c.name() != "u32-v32-c32-dt1"]
CANDS += [("bug eps0", dict(bug="eps0"), "candidato"), ("trick:sr", dict(trick="sr"), "candidato_seccion9"),
          ("trick:kahan8", dict(trick="kahan8"), "candidato_seccion9")]
rows = []
for a in (0.10, 0.15):
    u_ref, v_ref = final_state(a)
    ps_ref = phase_singularities(u_ref.float(), v_ref.float(), ect.U_STAR, ect.V_STAR)[0]
    for name, kw, kind in CANDS:
        u, v = final_state(a, **kw)
        du, dv = (u - u_ref).abs(), (v - v_ref).abs()
        ps = phase_singularities(u.float(), v.float(), ect.U_STAR, ect.V_STAR)[0]
        rows.append((a, name, kind, T_END, g(float(du.max())), g(float(dv.max())), g(float(du.mean())),
                     g(float(dv.mean())), g(float((du > 0.5).double().mean())), ps_ref, ps))
        print(f"largo a={a} {name:22s} err máx u {float(du.max()):.3g} v {float(dv.max()):.3g} PS {ps} (ref {ps_ref})",
              flush=True)
wcsv("long_rollout_error.csv", ["a", "candidato", "tipo", "t_final", "err_max_u", "err_max_v", "err_medio_u",
                                "err_medio_v", "frac_celdas_err_u_mayor_0.5", "ps_referencia", "ps_candidato"], rows)

# ------------------------------------------------------------------ 8. mc_runs.csv, cuda_bench.csv
mc = json.load(open("results/mc.json"))
an = mc["analytic"]
rows = []
for lab, rr in mc["runs"].items():
    grpm = {"ref": "ref", "fp32 (holdout)": "holdout"}.get(lab, "candidato")
    for r in rr:
        rows.append((lab, grpm, r["seed"], g(r["price"], 9), g(r["price_se"], 6), g(r["ko_prob"], 9), g(r["ko_se"], 6),
                     r["finite"], g(an["price"], 9), g(an["ko_prob"], 9)))
fc = mc["fp64_control"]
rows.append(("control fp64 (2^24 caminos)", "control_fp64", "", g(fc["price"], 9), g(fc["price_ci99"] / 2.576, 6),
             g(fc["ko_prob"], 9), g(fc["ko_ci99"] / 2.576, 6), True, g(an["price"], 9), g(an["ko_prob"], 9)))
wcsv("mc_runs.csv", ["candidato", "grupo", "semilla", "precio", "precio_se", "prob_ko", "prob_ko_se", "finito",
                     "precio_bgk", "prob_ko_bgk"], rows)
cb = json.load(open("results/cuda_backend.json"))
tc = json.load(open("results/fp16_tricks_cuda.json"))
rows = []
for cfg, lst in cb["sweep"].items():
    for x in lst:
        rows.append(("barrido_3_rondas", x["name"], cfg, g(x["us"], 5), "", "", "", "", "", ""))
for r in cb["final"]:
    rows.append(("final_7_rondas", r["impl"], r["cfg"], g(r["us_med"], 5), g(r["us_min"], 5), g(r["us_max"], 5),
                 g(r["speedup_per_sim_time"], 4), "", g(r["frac_floor"], 3), g(r["max_err_vs_torch"], 3)))
for r in tc["bench"]["results"]:
    rows.append(("seccion9_7_rondas", r["kind"], "u16 + v codificado" if "trick" in r["kind"] else r["kind"].split(":")[1].split("-naive")[0].split("-vec2")[0],
                 g(r["us_med"], 5), g(r["us_min"], 5), g(r["us_max"], 5), g(r["speedup_vs_triton_fp32"], 4),
                 g(r["speedup_vs_cuda_fp32"], 4), g(r["frac_floor"], 3), g(r["max_err_vs_torch"], 3)))
wcsv("cuda_bench.csv", ["tabla", "implementacion", "config", "us_por_paso_mediana", "us_min", "us_max",
                        "speedup_vs_triton_fp32", "speedup_vs_cuda_fp32", "frac_piso", "err_200_pasos_vs_pytorch"], rows)
json.dump(log, open(f"{OUT}/_checks.json", "w"), indent=1)
