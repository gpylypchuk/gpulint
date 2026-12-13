"""Exploración: montaje de snapshots de u para varios (a, h, dt). Uso: python -m experiments.calib_explore OUT.png"""
import sys, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sims.aliev_panfilov import APParams, Sim, initial_condition

N = 512
rows = [(a, h) for a in (0.15, 0.10) for h in (0.5, 1.0, 2.0)]
times = [100, 300, 1000, 2000, 4000, 6000]
dt = 0.02
fig, ax = plt.subplots(len(rows), len(times), figsize=(2*len(times), 2*len(rows)))
for i, (a, h) in enumerate(rows):
    p = APParams(a=a, h=h, dt=dt)
    u0, v0 = initial_condition(N)
    s = Sim(u0, v0, p); t = 0
    for j, T in enumerate(times):
        s.step(int(round((T - t) / dt))); t = T
        u = s.u.float().cpu()
        ax[i, j].imshow(u, vmin=0, vmax=1, cmap="inferno"); ax[i, j].axis("off")
        ax[i, j].set_title(f"a={a} h={h} t={T}", fontsize=7)
        print(a, h, T, float(u.max()), float((u > 0.5).float().mean()), flush=True)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=70)
