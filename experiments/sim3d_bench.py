"""Exploratorio 3D: µs/paso del kernel Triton 3D (fp32 y todo fp16) y tiempo estimado de 3000 u.t. (150 000 pasos).
Uso: python experiments/sim3d_bench.py  -> results/sim3d_bench.json"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
import ect
from sims.aliev_panfilov import FP32, PrecisionConfig
from sims.aliev_panfilov_3d import Sim3D, initial_condition_3d

FP16 = PrecisionConfig(torch.float16, torch.float16, False, 1)
out = []
for N in (96, 128, 192):
    for cfg in (FP32, FP16):
        p = ect.params(0.10)
        sim = Sim3D(*initial_condition_3d(N, seed=0, noise=1e-3), p, cfg)
        sim.step(1000); torch.cuda.synchronize()
        n = 5000
        t0 = time.perf_counter(); sim.step(n); torch.cuda.synchronize(); dt = time.perf_counter() - t0
        us = dt / n * 1e6
        r = dict(N=N, cfg=cfg.name(), us_per_step=us, est_s_3000ut=us * 150000 / 1e6)
        print(r, flush=True); out.append(r)
json.dump(out, open(ROOT / "results/sim3d_bench.json", "w"), indent=1)
