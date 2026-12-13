"""Paso 5: árbitro fp64 (almacenamiento y cómputo fp64, mismo dt). N corridas por régimen, semillas 0..N-1.
Salida: results/runs_fp64_a{a}.pt. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.run_arbiter 30 [a ...]"""
import sys, time, torch
import ect
from sims.aliev_panfilov import FP64

n = int(sys.argv[1])
regimes = [float(x) for x in sys.argv[2:]] or [0.15, 0.10]
for a in regimes:
    runs, t0 = [], time.time()
    for s in range(n):
        r = ect.run(ect.RunSpec(a, cfg=FP64, seed=s, label="fp64"), keep_final=(s == 0))
        runs.append(r)
        print(f"a={a} [{s+1}/{n} {time.time()-t0:.0f}s] ps={r['ps_mean']:.2f}/{r['ps_max']:.0f} f={r['f_dom']:.6f}", flush=True)
    torch.save(runs, f"results/runs_fp64_a{a:.2f}.pt")
