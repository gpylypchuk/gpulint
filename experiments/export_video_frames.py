"""Cuadros para un video: u y singularidades de fase cada 10 u.t., de t=0 a t=3000 (301 cuadros), para 4 corridas
con el kernel Triton fp32: a=0.15 y a=0.10, honesto y con el bug plantado ε0 = 0.002 (ect.BUGS["eps0"]).

Misma CI y parámetros que el ECT y las figuras (ect.cand_params, initial_condition "broken_front", N=512, h=0.5,
dt=0.02), con ruido 1e-3 y semilla 0 en las cuatro corridas.

Salida en export_video/ (no se versiona), por corrida <nombre>:
  <nombre>.npz : "u" uint8 (301, 512, 512) = round(clip(u, 0, 1) * 255); "t" float64 (301,)
  <nombre>.csv : t, x, y, carga — una fila por singularidad en cada cuadro (detector invariants.phase_singularities
                 con u*=0.5, v*=1.0). x, y son índices de plaqueta (columna, fila): el centro en píxeles es (x+0.5, y+0.5).
Uso: flock /tmp/gpu.lock python experiments/export_video_frames.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import ect
from invariants import phase_singularities, singularity_positions
from sims.aliev_panfilov import FP32, Sim, initial_condition

OUT = ROOT / "export_video"
NOISE, SEED = 1e-3, 0
T_END, EVERY_T = 3000.0, 10.0
RUNS = [("a0.15_honesto", 0.15, ""), ("a0.15_bug_eps0", 0.15, "eps0"),
        ("a0.10_honesto", 0.10, ""), ("a0.10_bug_eps0", 0.10, "eps0")]


def frame(sim):
    u = sim.u.float()
    assert torch.isfinite(u).all() and torch.isfinite(sim.v.float()).all(), "estado no finito"
    _, q = phase_singularities(sim.u, sim.v, ect.U_STAR, ect.V_STAR)
    return (u.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(), singularity_positions(q)


def main():
    OUT.mkdir(exist_ok=True)
    n_frames = int(round(T_END / EVERY_T)) + 1
    for name, a, bug in RUNS:
        p = ect.cand_params(a, bug)
        steps = int(round(EVERY_T / p.dt))
        sim = Sim(*initial_condition(ect.N_DEMO, seed=SEED, noise=NOISE), p, FP32, chunk=10)
        us, ts, rows = [], [], []
        for k in range(n_frames):
            if k:
                sim.step(steps)
            t = k * EVERY_T
            u8, ps = frame(sim)
            us.append(u8); ts.append(t)
            rows += [(t, x, y, c) for y, x, c in ps]
        np.savez_compressed(OUT / f"{name}.npz", u=np.stack(us), t=np.array(ts))
        with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t", "x", "y", "carga"])
            w.writerows(rows)
        last = sum(1 for r in rows if r[0] == ts[-1])
        print(f"{name}: a={a} bug={bug or '-'} eps0={p.eps0} dt={p.dt} pasos/cuadro={steps} cuadros={len(us)} "
              f"singularidades(t={ts[-1]:.0f})={last} filas_csv={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
