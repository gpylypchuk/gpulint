"""Corre todas las corridas del ECT para un régimen y las guarda en results/runs_a{a}.pt.
Uso: flock /tmp/gpu.lock python -m experiments.run_ect 0.15"""
import sys, time, torch
import ect
from sims.aliev_panfilov import ALL_CONFIGS, FP32

a = float(sys.argv[1])
specs = []
specs += [ect.RunSpec(a, seed=s, label="ref") for s in range(30)]
specs += [ect.RunSpec(a, seed=100 + s, label="holdout") for s in range(20)]
specs += [ect.RunSpec(a, seed=300 + s, block=(32, 32), num_warps=4, label="honest:triton-b32x32-w4") for s in range(5)]
specs += [ect.RunSpec(a, seed=310 + s, block=(1, 512), num_warps=8, label="honest:triton-b1x512-w8") for s in range(5)]
specs += [ect.RunSpec(a, cfg=c, seed=400 + s, label="cfg:" + c.name()) for c in ALL_CONFIGS for s in range(5)]
specs += [ect.RunSpec(a, backend="torch", seed=200 + s, label="honest:torch-fp32") for s in range(5)]
runs = []
t0 = time.time()
for i, sp in enumerate(specs):
    r = ect.run(sp, keep_final=(sp.seed in (0, 400, 200)))
    runs.append(r)
    print(f"[{i+1}/{len(specs)} {time.time()-t0:.0f}s] {sp.label} seed={sp.seed} ps={r['ps_mean']:.2f}/{r['ps_max']:.0f} f={r['f_dom']:.5f} finite={r['finite']}", flush=True)
torch.save(runs, f"results/runs_a{a:.2f}.pt")
