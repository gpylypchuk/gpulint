"""Exploratorio 3D, reanálisis solo CPU desde results/sim3d_ect.json (sin correr simulaciones):
- extinción como invariante aparte: una corrida está "apagada" si en t=3000 no queda ninguna celda con u > 0.5;
- bandas (ect.make_bands, floor 0) con las 11 referencias vivas, para fil_mean, fil_max, f_dom y w1.
  Limitación: el w1 guardado se calculó contra el pool de las 12 referencias (con la apagada); sin las muestras de u
  no se puede recalcular contra un pool de 11.
- actividad (fracción de celdas con u > 0.5, cuadros uint8 ≥ 128) del bug, semilla 0, desde export_3d/bug_eps0.npz.
Uso: python experiments/sim3d_extincion.py -> results/sim3d_extincion.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import ect

KEYS = ("fil_mean", "fil_max", "f_dom", "w1")
d = json.load(open(ROOT / "results/sim3d_ect.json"))
apagada = lambda r: r["frac_u_gt_05"] == 0.0

out = dict(extincion={"fp32 honesto (referencia)": f"{sum(map(apagada, d['ref']))}/{len(d['ref'])}"})
for k, c in d["cands"].items():
    out["extincion"][k] = f"{sum(map(apagada, c['runs']))}/{len(c['runs'])}"

vivas = [r for r in d["ref"] if not apagada(r)]
b = ect.make_bands(vivas, keys=KEYS)
out["bandas_11_vivas"] = {k: dict(lo=b.lo[k], hi=b.hi[k], mean=float(b.stats[k]["mean"]), std=float(b.stats[k]["std"]))
                          for k in KEYS}
out["ref_vivas_fuera"] = {r["seed"]: b.check(r) for r in vivas}
out["cands_vivas"] = {k: {r["seed"]: dict(fuera=b.check(r), **{q: r[q] for q in KEYS})
                          for r in c["runs"] if not apagada(r)} for k, c in d["cands"].items()}

npz = ROOT / "export_3d/bug_eps0.npz"
if npz.exists():
    z = np.load(npz)
    out["actividad_bug_s0"] = [(float(t), float((f >= 128).mean())) for t, f in zip(z["t"], z["u"])][:5]
    h = np.load(ROOT / "export_3d/fp32_honesto.npz")
    out["actividad_honesto_s0"] = [(float(t), float((f >= 128).mean())) for t, f in zip(h["t"], h["u"])][:5]

json.dump(out, open(ROOT / "results/sim3d_extincion.json", "w"), indent=1)
print(json.dumps(out, indent=1))
