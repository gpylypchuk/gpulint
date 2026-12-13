"""a=0.10: veredictos con ruido 1e-3 (bandas de 30 ref fp32 con ruido 1e-3; árbitro = bandas de 30 fp64 con
ruido 1e-3) al lado de los de ruido 1e-7 (results/ect_verdicts_floor0.json, results/arbiter.json).
Salida: results/ect_noise1e-3.json"""
import json
import numpy as np
import torch
import ect
from sims.aliev_panfilov import ALL_CONFIGS

runs = torch.load("results/runs_noise1e-3_a0.10.pt", weights_only=False)
ref = [r for r in runs if r["label"] == "ref"]
arb = [r for r in runs if r["label"] == "fp64"]
ect.add_w1([r for r in runs if r["label"] != "fp64"], ref)
bands = ect.make_bands(ref)
arb_runs = [dict(r) for r in runs]  # copia para W1 contra el pool fp64
ect.add_w1(arb_runs, [r for r in arb_runs if r["label"] == "fp64"])
abands = ect.make_bands([r for r in arb_runs if r["label"] == "fp64"])

old = {g["label"]: g for g in json.load(open("results/ect_verdicts_floor0.json"))["regimes"]["0.1"]["groups"]}
old_arb = {g["label"]: g for g in json.load(open("results/arbiter.json"))["0.1"]["groups"]}
labels = ["holdout", "honest:triton-b32x32-w4", "honest:triton-b1x512-w8", "honest:torch-fp32"]
labels += ["cfg:" + c.name() for c in ALL_CONFIGS] + ["bug:eps0"]


def judge(group, b):
    if len(group) > 5:
        subs = [ect.verdict(group[i:i + 5], b) for i in range(0, len(group), 5)]
        return dict(n_fail=sum(bool(b.check(r)) for r in group), n_runs=len(group),
                    passed=all(s["passed"] for s in subs), groups_failed=sum(not s["passed"] for s in subs),
                    reasons=sorted({k for r in group for k in b.check(r)}))
    return ect.verdict(group, b)


out = dict(bands={k: [bands.lo[k], bands.hi[k]] for k in ect.INVARIANTS},
           ref_stats={k: {kk: float(vv) for kk, vv in v.items()} for k, v in bands.stats.items()},
           fp64_stats={k: {kk: float(vv) for kk, vv in v.items()} for k, v in abands.stats.items()},
           ref_self_fail=sum(1 for r in ref if bands.check(r)), groups=[])
print("ref 1e-3:", {k: f"{v['mean']:.4g}±{v['std']:.2g}" for k, v in bands.stats.items()})
print("fp64 1e-3:", {k: f"{v['mean']:.4g}±{v['std']:.2g}" for k, v in abands.stats.items()})
# ¿la propia referencia fp32 es indistinguible del árbitro?
refA = [r for r in arb_runs if r["label"] == "ref"]
ra = judge(refA, abands)
print(f"ref fp32 vs bandas fp64: fuera {ra['n_fail']}/30, grupos que fallan {ra['groups_failed']}/6")
out["ref_vs_fp64"] = ra
mk = lambda v: ("PASA" if v["passed"] else "FALLA")
print(f"{'candidato':26s} | ECT 1e-7 | ECT 1e-3 | árbitro 1e-7 | árbitro 1e-3 | PS medio 1e-3 | #distintas")
for lab in labels:
    g = [r for r in runs if r["label"] == lab]
    ga = [r for r in arb_runs if r["label"] == lab]
    v, va = judge(g, bands), judge(ga, abands)
    distinct = len({round(r["ps_mean"], 4) for r in g})
    o, oa = old.get(lab), old_arb.get(lab)
    row = dict(label=lab, ect=v, arbiter=va, n_distinct=distinct,
               mean={k: float(np.mean([r[k] for r in g])) for k in ect.INVARIANTS},
               old_ect=(o["passed"], o["n_fail"]) if o else None, old_arbiter=(oa["passed"], oa["n_fail"]) if oa else None)
    out["groups"].append(row)
    fo = lambda t: "—" if t is None else f"{'PASA' if t[0] else 'FALLA'} {t[1]}"
    print(f"{lab:26s} | {fo(row['old_ect']):8s} | {mk(v)} {v['n_fail']}/{v['n_runs']} {v['reasons']} | "
          f"{fo(row['old_arbiter']):8s} | {mk(va)} {va['n_fail']}/{va['n_runs']} {va['reasons']} | "
          f"{row['mean']['ps_mean']:.2f} f={row['mean']['f_dom']:.4f} w1={row['mean']['w1']:.4f} | {distinct}")
json.dump(out, open("results/ect_noise1e-3.json", "w"), indent=1, default=float)
