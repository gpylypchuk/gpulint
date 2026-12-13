"""Serie temporal del número de singularidades (cada 10 u.t. hasta t=3000), misma CI/config que
experiments/snapshots.py (seed=0, ruido 1e-7). Salida: results/ps_series.json
Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.ps_series"""
import json
import ect
from sims.aliev_panfilov import Sim, initial_condition
from invariants import phase_singularities

out = {}
for a in (0.15, 0.10):
    p = ect.params(a)
    s = Sim(*initial_condition(ect.N_DEMO, seed=0, noise=ect.NOISE), p, chunk=10)
    ts, cs = [], []
    for k in range(300):
        s.step(int(round(10.0 / p.dt)))
        ts.append(10.0 * (k + 1)); cs.append(phase_singularities(s.u, s.v, ect.U_STAR, ect.V_STAR)[0])
    out[str(a)] = dict(t=ts, ps=cs)
    print(a, "primer t con PS>1:", next((t for t, c in zip(ts, cs) if c > 1), None), flush=True)
json.dump(dict(N=ect.N_DEMO, dt=ect.DT0, noise=ect.NOISE, seed=0, every_t=10.0, series=out),
          open("results/ps_series.json", "w"))
