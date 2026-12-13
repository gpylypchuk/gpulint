"""Corridas ECT del bug plantado (5 por régimen). Salida: results/runs_bug_a{a}.pt
Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.run_bug"""
import torch
import ect

for a in (0.15, 0.10):
    runs = []
    for s in range(5):
        r = ect.run(ect.RunSpec(a, seed=500 + s, bug="eps0", label="bug:eps0"), keep_final=(s == 0))
        runs.append(r)
        print(f"a={a} bug seed={500+s} ps={r['ps_mean']:.2f}/{r['ps_max']:.0f} f={r['f_dom']:.5f} finite={r['finite']}", flush=True)
    torch.save(runs, f"results/runs_bug_a{a:.2f}.pt")
