"""ECT de a=0.10 con ruido 1e-3 en u (referencia, honestos, candidatos y árbitro fp64 con la misma escala),
para que las variantes con cómputo fp16 tengan 5 muestras distintas.
Salida: results/runs_noise1e-3_a0.10.pt. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.run_ect_noise"""
import time, torch
import ect
from sims.aliev_panfilov import ALL_CONFIGS, FP64

A, NZ = 0.10, 1e-3
S = lambda **kw: ect.RunSpec(A, noise=NZ, **kw)
specs = [S(seed=s, label="ref") for s in range(30)]
specs += [S(seed=100 + s, label="holdout") for s in range(20)]
specs += [S(seed=300 + s, block=(32, 32), num_warps=4, label="honest:triton-b32x32-w4") for s in range(5)]
specs += [S(seed=310 + s, block=(1, 512), num_warps=8, label="honest:triton-b1x512-w8") for s in range(5)]
specs += [S(cfg=c, seed=400 + s, label="cfg:" + c.name()) for c in ALL_CONFIGS for s in range(5)]
specs += [S(seed=500 + s, bug="eps0", label="bug:eps0") for s in range(5)]
specs += [S(cfg=FP64, seed=s, label="fp64") for s in range(30)]
specs += [S(backend="torch", seed=200 + s, label="honest:torch-fp32") for s in range(5)]
runs, t0 = [], time.time()
for i, sp in enumerate(specs):
    r = ect.run(sp)
    runs.append(r)
    print(f"[{i+1}/{len(specs)} {time.time()-t0:.0f}s] {sp.label} seed={sp.seed} ps={r['ps_mean']:.2f}/{r['ps_max']:.0f} "
          f"f={r['f_dom']:.5f} finite={r['finite']}", flush=True)
torch.save(runs, "results/runs_noise1e-3_a0.10.pt")
