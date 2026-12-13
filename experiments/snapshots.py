"""Paso 1 (calibración): snapshots de u con singularidades de fase superpuestas para a=0.15 y a=0.10,
más la serie temporal del conteo de singularidades. Config de ect.py (N=512, h=0.5, dt=0.02, CI calibrada).
Salida: results/calib_snapshots.png, results/calib_ps_series.png, results/calib.json
Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.snapshots"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import ect
from sims.aliev_panfilov import Sim, initial_condition
from invariants import phase_singularities, singularity_positions

N = ect.N_DEMO
TIMES = [50, 200, 500, 1000, 2000, 3000]
fig, ax = plt.subplots(2, len(TIMES), figsize=(2.6 * len(TIMES), 5.6))
series = {}
out = {}
for i, a in enumerate((0.15, 0.10)):
    p = ect.params(a)
    s = Sim(*initial_condition(N, seed=0, noise=ect.NOISE), p, chunk=10)
    t, j = 0.0, 0
    ts, cs = [], []
    while t < max(TIMES) - 1e-9:
        s.step(int(round(10.0 / p.dt))); t += 10.0
        n, q = phase_singularities(s.u, s.v, ect.U_STAR, ect.V_STAR)
        ts.append(t); cs.append(n)
        if j < len(TIMES) and abs(t - TIMES[j]) < 1e-6:
            u = s.u.float().cpu()
            ax[i, j].imshow(u, vmin=0, vmax=1, cmap="inferno", origin="upper")
            for y, x, c in singularity_positions(q):
                ax[i, j].plot(x + 0.5, y + 0.5, "o", ms=3, mfc="white" if c > 0 else "black", mec="cyan", mew=0.5)
            ax[i, j].set_title(f"a={a}  t={TIMES[j]}  PS={n}", fontsize=8)
            ax[i, j].axis("off")
            j += 1
    series[a] = (ts, cs)
    post = [c for tt, c in zip(ts, cs) if tt > ect.T_TRANSIENT]
    out[str(a)] = dict(ps_after_transient_mean=float(np.mean(post)), ps_after_transient_min=int(min(post)),
                       ps_after_transient_max=int(max(post)),
                       first_t_ps_eq_1=next((tt for tt, c in zip(ts, cs) if c == 1), None) if a == 0.15 else None)
    print(a, out[str(a)], flush=True)
fig.suptitle(f"Aliev–Panfilov N={N}, h={ect.H}, dt={ect.DT0}, Triton fp32 (blanco=+1, negro=−1)", fontsize=9)
plt.tight_layout(); plt.savefig("results/calib_snapshots.png", dpi=90)

plt.figure(figsize=(7, 3))
for a, (ts, cs) in series.items():
    plt.plot(ts, cs, label=f"a={a}")
plt.axvline(ect.T_TRANSIENT, ls="--", c="gray", lw=0.8)
plt.yscale("log"); plt.ylim(0.8, 200); plt.xlabel("t (unidades del modelo)"); plt.ylabel("# singularidades")
plt.legend(); plt.tight_layout(); plt.savefig("results/calib_ps_series.png", dpi=90)
json.dump(dict(config=dict(N=N, h=ect.H, dt=ect.DT0, u_star=ect.U_STAR, v_star=ect.V_STAR), **out),
          open("results/calib.json", "w"), indent=1)
