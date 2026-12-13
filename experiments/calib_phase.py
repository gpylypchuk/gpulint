"""Calibración de (u*, v*): conteo de singularidades en snapshots estacionarios de ambos regímenes."""
import torch
from sims.aliev_panfilov import APParams, Sim, initial_condition
from invariants import phase_singularities
N, dt, h = 512, 0.02, 0.5
snaps = {}
for a in (0.15, 0.10):
    s = Sim(*initial_condition(N), APParams(a=a, h=h, dt=dt))
    s.step(int(2000/dt)); L = []
    for _ in range(10):
        s.step(int(50/dt)); L.append((s.u.float().clone(), s.v.float().clone()))
    snaps[a] = L
    U = torch.stack([x[0] for x in L]); V = torch.stack([x[1] for x in L])
    print(f"a={a}: u in [{U.min():.3f},{U.max():.3f}] mean {U.mean():.3f}; v in [{V.min():.3f},{V.max():.3f}] mean {V.mean():.3f}")
print("u*   v*   smooth | counts a=0.15 | counts a=0.10")
for us in (0.3, 0.5, 0.6):
    for vs in (None, 0.5, 1.0, 1.5):
        for sm in (0, 3):
            c = {a: [phase_singularities(u, v, us, vs, smooth=sm)[0] for u, v in snaps[a]] for a in snaps}
            print(us, vs, sm, c[0.15], c[0.10])
