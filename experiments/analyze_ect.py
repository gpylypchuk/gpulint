"""Paso 2-3: bandas del ECT (30 corridas ref), regla 2 de 5, sobre corridas guardadas (CPU, sin GPU).
Uso: .venv/bin/python -m experiments.analyze_ect [floor_rel] -> results/ect_verdicts.json (+ impresión)"""
import json, sys
import numpy as np
import torch
import ect

FLOOR_REL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
GROUPS = [  # (nombre en la tabla, label en los .pt, honesto?)
    ("Triton fp32 (holdout, 20)", "holdout", True),
    ("Triton fp32 bloque 32x32 w4", "honest:triton-b32x32-w4", True),
    ("Triton fp32 bloque 1x512 w8", "honest:triton-b1x512-w8", True),
    ("Triton fp32 (cfg u32-v32-c32-dt1)", "cfg:u32-v32-c32-dt1", True),
    ("PyTorch fp32 sin fusionar", "honest:torch-fp32", True),
]
from sims.aliev_panfilov import ALL_CONFIGS
GROUPS += [(c.name(), "cfg:" + c.name(), None) for c in ALL_CONFIGS if c.name() != "u32-v32-c32-dt1"]
GROUPS += [("bug plantado ε0=0.002 (fp32)", "bug:eps0", False)]

out = {"floor_rel": FLOOR_REL, "regimes": {}}
for a in (0.15, 0.10):
    runs = torch.load(f"results/runs_a{a:.2f}.pt", weights_only=False)
    runs += torch.load(f"results/runs_bug_a{a:.2f}.pt", weights_only=False)
    ref = [r for r in runs if r["label"] == "ref"]
    ect.add_w1(runs, ref)
    bands = ect.make_bands(ref, floor_rel=FLOOR_REL)
    reg = {"bands": {k: [bands.lo[k], bands.hi[k]] for k in ect.INVARIANTS},
           "ref_stats": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in bands.stats.items()},
           "ref_self_fail": sum(1 for r in ref if bands.check(r)), "groups": []}
    print(f"\n=== a={a}  floor_rel={FLOOR_REL}")
    for k in ect.INVARIANTS:
        st = bands.stats[k]
        print(f"  {k:7s} ref mean={st['mean']:.5g} sd={st['std']:.3g} band=[{bands.lo[k]:.5g}, {bands.hi[k]:.5g}]")
    for name, lab, honest in GROUPS:
        g = [r for r in runs if r["label"] == lab]
        if lab == "holdout":  # regla 2 de 5 sobre 4 grupos disjuntos de 5
            fails = [bool(bands.check(r)) for r in g]
            subsets = [ect.verdict(g[i:i + 5], bands) for i in range(0, 20, 5)]
            v = dict(n_runs=len(g), n_fail=sum(fails), passed=all(s["passed"] for s in subsets),
                     reasons=sorted({k for r in g for k in bands.check(r)}),
                     subsets_failed=sum(not s["passed"] for s in subsets))
        else:
            v = ect.verdict(g, bands)
        mean = {k: float(np.mean([r[k] for r in g])) for k in ect.INVARIANTS}
        z = {k: (mean[k] - bands.stats[k]["mean"]) / bands.stats[k]["std"] if bands.stats[k]["std"] > 0 else None
             for k in ect.INVARIANTS}
        reg["groups"].append(dict(name=name, label=lab, honest=honest, **v, mean=mean, z=z))
        print(f"  {name:34s} fail {v['n_fail']}/{v['n_runs']} -> {'PASA' if v['passed'] else 'FALLA'} {v['reasons']}"
              f"  ps={mean['ps_mean']:.2f} max={mean['ps_max']:.1f} f={mean['f_dom']:.5f} w1={mean['w1']:.4f}")
    print(f"  ref auto-check: {reg['ref_self_fail']}/30 corridas ref fuera de banda (w1 leave-one-out)")
    out["regimes"][str(a)] = reg
json.dump(out, open(f"results/ect_verdicts_floor{FLOOR_REL:g}.json", "w"), indent=1, default=float)
