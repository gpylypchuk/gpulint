"""Sección 10: reproducibilidad en RTX 5060 y tamaño de la referencia (a=0.10, ruido 1e-3).
Agrega 70 corridas fp32 (ref) y 70 fp64 (árbitro), semillas 30-99, a la referencia de 30+30 del CLI
(results/cache/), y juzga u fp16 + v fp32 (semillas 400-419, 4 grupos de 5) con bandas 30/30 y 100/100.
Corridas extra: results/cache/ref_extra_s30-99.pt y arb_extra_s30-99.pt (se reutilizan si existen).
Salida: results/repro_5060_ufp16_100v100.json. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.repro_5060"""
import sys, time, json, torch

import ect
from gpulint import cardiac
from sims.aliev_panfilov import FP64
A, NZ = 0.10, 1e-3
ref = cardiac.load_reference(A, NZ)
p = "results/cache/arb_extra_s30-99.pt"
t0 = time.time()
p32 = "results/cache/ref_extra_s30-99.pt"
try:
    extra32 = torch.load(p32, weights_only=False)
except FileNotFoundError:
    extra32 = [{k: v for k, v in ect.run(ect.RunSpec(A, seed=s, noise=NZ, label="ref")).items() if k != "_final"}
               for s in range(30, 100)]
    torch.save(extra32, p32)
t0 = time.time()
try:
    extra64 = torch.load(p, weights_only=False)
except FileNotFoundError:
    extra64 = []
    for s in range(30, 100):
        extra64.append({k: v for k, v in ect.run(ect.RunSpec(A, cfg=FP64, seed=s, noise=NZ, label="fp64")).items() if k != "_final"})
        print(f"fp64 {s} {time.time()-t0:.0f}s f={extra64[-1]['f_dom']:.5f}", flush=True)
    torch.save(extra64, p)
ref100 = dict(ref=ref["ref"] + extra32, arb=ref["arb"] + extra64)
spec_kw, _ = cardiac.parse("u-fp16")
runs = [ect.run(ect.RunSpec(A, seed=s, noise=NZ, label="cand", **spec_kw)) for s in range(400, 420)]
out = {}
for nm, R in (("30/30", ref), ("100/100", ref100)):
    v, va, b, ab = cardiac.judge(runs, R)
    def grp(vv, bands):
        return [sum(1 for r in vv["runs"][g*5:(g+1)*5] if bands.check(r)) for g in range(4)]
    o = dict(bands32={k: [b.lo[k], b.hi[k], b.stats[k]["mean"], b.stats[k]["std"], b.stats[k]["min"], b.stats[k]["max"]] for k in ect.INVARIANTS},
             bands64={k: [ab.lo[k], ab.hi[k], ab.stats[k]["mean"], ab.stats[k]["std"], ab.stats[k]["min"], ab.stats[k]["max"]] for k in ect.INVARIANTS},
             kc_groups=grp(v, b), arb_groups=grp(va, ab),
             kc_first5=v["runs"] and sum(1 for r in v["runs"][:5] if b.check(r)),
             arb_first5=sum(1 for r in va["runs"][:5] if ab.check(r)),
             kc_reasons=sorted({k for r in v["runs"] for k in b.check(r)}),
             arb_reasons=sorted({k for r in va["runs"] for k in ab.check(r)}),
             w1_vs64=[round(r["w1"], 5) for r in va["runs"]])
    out[nm] = o
    print(nm, json.dumps({k: o[k] for k in ("kc_groups", "arb_groups", "kc_first5", "arb_first5", "kc_reasons", "arb_reasons")}), flush=True)
    for which in ("bands32", "bands64"):
        for k, x in o[which].items():
            print(f"  {nm} {which} {k}: [{x[0]:.5g}, {x[1]:.5g}] media={x[2]:.5g} sd={x[3]:.3g} min={x[4]:.5g} max={x[5]:.5g}")
f = lambda rs: sorted(round(r["f_dom"], 5) for r in rs if r["f_dom"] < 0.033)
print("fp64 100 f_dom<0.033:", f(ref100["arb"]))
json.dump(out, open("results/repro_5060_ufp16_100v100.json", "w"), indent=1, default=float)
