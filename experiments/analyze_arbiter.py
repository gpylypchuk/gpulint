"""Paso 5: bandas construidas con 30 corridas fp64 (mismo dt). ¿La referencia fp32 es indistinguible del
árbitro fp64? ¿Cambian los veredictos de los candidatos? Salida: results/arbiter.json"""
import json
import numpy as np
import torch
import ect

GROUPS = [("ref fp32 (30)", "ref"), ("holdout fp32 (20)", "holdout"), ("PyTorch fp32", "honest:torch-fp32"),
          ("u fp16 + v fp32", "cfg:u16-v32-c32-dt1"), ("v fp16", "cfg:u32-v16-c32-dt1"),
          ("todo fp16", "cfg:u16-v16-c16-dt1"), ("dt×2", "cfg:u32-v32-c32-dt2"), ("bug ε0=0.002", "bug:eps0")]
out = {}
for a in (0.15, 0.10):
    arb = torch.load(f"results/runs_fp64_a{a:.2f}.pt", weights_only=False)
    runs = torch.load(f"results/runs_a{a:.2f}.pt", weights_only=False)
    runs += torch.load(f"results/runs_bug_a{a:.2f}.pt", weights_only=False)
    ect.add_w1(arb + runs, arb)
    bands = ect.make_bands(arb)
    f64 = bands.stats["f_dom"]["mean"]
    reg = dict(fp64_stats={k: {kk: float(vv) for kk, vv in v.items()} for k, v in bands.stats.items()},
               bands={k: [bands.lo[k], bands.hi[k]] for k in ect.INVARIANTS}, groups=[])
    print(f"\n=== a={a}: fp64 ps={bands.stats['ps_mean']['mean']:.2f}±{bands.stats['ps_mean']['std']:.2f} "
          f"f={f64:.7f}±{bands.stats['f_dom']['std']:.2g}")
    for name, lab in GROUPS:
        g = [r for r in runs if r["label"] == lab]
        if len(g) > 5:  # en grupos de 5 disjuntos
            subs = [ect.verdict(g[i:i + 5], bands) for i in range(0, len(g) - len(g) % 5, 5)]
            v = dict(n_runs=len(g), n_fail=sum(bool(bands.check(r)) for r in g),
                     groups_failed=sum(not s["passed"] for s in subs), n_groups=len(subs),
                     reasons=sorted({k for r in g for k in bands.check(r)}))
            v["passed"] = v["groups_failed"] == 0
        else:
            v = ect.verdict(g, bands)
        mean = {k: float(np.mean([r[k] for r in g])) for k in ect.INVARIANTS}
        df = (mean["f_dom"] - f64) / f64
        reg["groups"].append(dict(name=name, label=lab, **v, mean=mean, df_rel_vs_fp64=df))
        extra = f" grupos que fallan {v['groups_failed']}/{v['n_groups']}" if "n_groups" in v else ""
        print(f"  {name:18s} fuera {v['n_fail']}/{v['n_runs']}{extra} -> {'PASA' if v['passed'] else 'FALLA'} "
              f"{v['reasons']} ps={mean['ps_mean']:.2f} df={100*df:+.4f}% w1={mean['w1']:.4f}")
    out[str(a)] = reg
json.dump(out, open("results/arbiter.json", "w"), indent=1, default=float)
