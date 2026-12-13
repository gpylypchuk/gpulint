"""Demo visual: ventrículos idealizados (sims/heart_3d.py), protocolo S1–S1–S2 fijo, a=0.10, h=0.5, dt=0.02, 256³.

Protocolo (igual para todas las corridas):
  S1: u=1 en una esfera de radio 6 u. en la punta del VI, en t = 0 y t = 160 (un latido tarda ~120 u.t. en activar
      y recuperar todo el tejido).
  S2: u=1 en una esfera de radio S2_R u. en la pared libre del VI a media altura, en t = T_S2 (ajustado con fp32 honesto,
      modo --ajuste, para que la reentrada se sostenga ≥ 1000 u.t.).
Registro cada REC_T u.t.: fracción de tejido excitado (u > 0.5) y voltaje sobre la superficie del corazón (uint8,
round(clip(u,0,1)*255) en los vértices de la malla de superficie, tomando la celda de tejido más cercana).
Cada 10 u.t. también el volumen submuestreado a 128³ (uint8) para el respaldo.

Uso: python experiments/heart_demo.py --ajuste   -> results/heart_ajuste.json
     python experiments/heart_demo.py            -> results/heart_demo.json, heart_demo/<corrida>.npz
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import ect
from sims.aliev_panfilov import FP32, PrecisionConfig
from sims.heart_3d import HeartGeom, HeartSim, heart_mask, sphere

G = HeartGeom()
A = 0.10
S1_TIMES = (0.0, 160.0)
APEX = (G.lv_c[0], G.lv_c[1], G.z_base - G.L_LV - G.T_LV + 5.0)
S1_R = 6.0
S2_C = (G.lv_c[0] - G.R_LV - G.T_LV / 2, G.lv_c[1], 65.0)   # pared libre del VI (lado opuesto al VD), media altura
S2_R = 12.0
T_S2 = None  # se fija tras el ajuste (ver results/heart_ajuste.json)
T_END = 1600.0
REC_T = 2.0
VOL_T = 10.0
FP16 = PrecisionConfig(torch.float16, torch.float16, False, 1)
OUT = ROOT / "heart_demo"


def steps(T, p):
    return int(round(T / p.dt))


def make(cfg=FP32, bug=""):
    m = heart_mask(G)
    p = ect.cand_params(A, bug)
    return HeartSim(m, p, cfg), p


def ajuste():
    """Barre T_S2 desde el estado en t=200 (después del segundo S1): ¿sigue habiendo actividad 300 u.t. después del S2?"""
    sim, p = make()
    apex, s2 = sphere(G, APEX, S1_R), sphere(G, S2_C, S2_R)
    sim.stimulate(apex); sim.step(steps(160, p)); sim.stimulate(apex)
    sim.step(steps(40, p))
    base = sim.state()
    out = []
    for dts in range(60, 145, 5):  # tiempo desde el segundo S1
        sim.load_state(base)
        sim.step(steps(dts - 40, p))
        frac_at_s2 = sim.excited_fraction()
        sim.stimulate(s2)
        tr = []
        for k in range(30):
            sim.step(steps(10, p)); tr.append(round(sim.excited_fraction(), 4))
        r = dict(t_s2=160 + dts, frac_at_s2=frac_at_s2, frac_after=tr, sostenida_300=tr[-1] > 0.01)
        print(r["t_s2"], round(frac_at_s2, 3), tr[::3], r["sostenida_300"], flush=True)
        out.append(r)
    json.dump(out, open(ROOT / "results/heart_ajuste.json", "w"), indent=1)


def surface(mask):
    """Malla de la superficie del corazón (contorno 0.5 de la máscara suavizada) en coordenadas de celda (x, y, z),
    y para cada vértice el índice plano [z, y, x] de la celda de tejido más cercana."""
    import pyvista as pv
    m = mask.float()[None, None]
    k = torch.tensor([0.25, 0.5, 0.25], device=m.device)
    for dim in range(3):  # suavizado separable [1 2 1]/4, dos pasadas
        for _ in range(2):
            shape = [1, 1, 1, 1, 1]; shape[2 + dim] = 3
            pad = [0] * 6; pad[2 * (2 - dim)] = 1; pad[2 * (2 - dim) + 1] = 1
            m = torch.nn.functional.conv3d(torch.nn.functional.pad(m, pad, mode="replicate"), k.view(shape))
    mf = m[0, 0].cpu().numpy()
    grid = pv.ImageData(dimensions=mf.shape[::-1])
    grid.point_data["m"] = mf.ravel()
    surf = grid.contour([0.5], scalars="m").triangulate().decimate(0.6).clean()
    pts = surf.points  # (x, y, z) en celdas
    mk = mask.cpu().numpy()
    N = mk.shape[0]
    base = np.rint(pts).astype(int)
    best, bestd = np.full(len(pts), -1), np.full(len(pts), np.inf)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                c = np.clip(base + np.array([dx, dy, dz]), 0, N - 1)
                ok = mk[c[:, 2], c[:, 1], c[:, 0]]
                d = ((c - pts) ** 2).sum(1)
                upd = ok & (d < bestd)
                best[upd] = (c[upd, 2] * N + c[upd, 1]) * N + c[upd, 0]
                bestd[upd] = d[upd]
    assert (best >= 0).all(), "vértices sin tejido cerca"
    return surf, best


def run(name, cfg=FP32, bug="", t_s2=None, t_end=T_END, surf_idx=None, keep_at=()):
    sim, p = make(cfg, bug)
    apex, s2 = sphere(G, APEX, S1_R), sphere(G, S2_C, S2_R)
    events = sorted([(t, "S1") for t in S1_TIMES] + ([(t_s2, "S2")] if t_s2 is not None else []))
    idx = torch.as_tensor(surf_idx, device="cuda") if surf_idx is not None else None
    n_rec = int(round(t_end / REC_T))
    every_vol = int(round(VOL_T / REC_T))
    ts, frac, sv, vol, kept = [], [], [], [], {}
    torch.cuda.synchronize(); t0 = time.perf_counter()
    ev = list(events)
    for k in range(n_rec + 1):
        t = k * REC_T
        while ev and ev[0][0] <= t + 1e-9:
            sim.stimulate(apex if ev[0][1] == "S1" else s2); ev.pop(0)
        uf = sim.u.float()
        ts.append(t); frac.append(float((uf > 0.5).sum() / sim.mask.sum()))
        if idx is not None:
            sv.append((uf.reshape(-1)[idx].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())
        if k % every_vol == 0:
            vol.append((uf[::2, ::2, ::2].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())
        for tk in keep_at:
            if abs(t - tk) < 1e-9:
                kept[tk] = uf.cpu().numpy()
        if k < n_rec:
            sim.step(steps(REC_T, p))
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    finite = bool(torch.isfinite(sim.u.float()).all())
    r = dict(name=name, cfg=cfg.name(), bug=bug, eps0=p.eps0, t_s2=t_s2, t_end=t_end, wall_s=wall, finite=finite,
             frac=frac, t=ts)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", t=np.array(ts), frac=np.array(frac),
                        surf_u=np.stack(sv) if sv else np.zeros(0, np.uint8),
                        vol_t=np.array(ts[::every_vol]), vol_u=np.stack(vol))
    r["_kept"] = kept
    return r


def resumen(r):
    f, t = np.array(r["frac"]), np.array(r["t"])
    after = t > (r["t_s2"] or 0) + 150
    alive = f > 0.005
    last_alive = float(t[alive][-1]) if alive.any() else None
    return dict(name=r["name"], wall_s=round(r["wall_s"], 1), finite=r["finite"], ultima_actividad_t=last_alive,
                frac_media_post_s2=float(f[after].mean()) if after.any() else None,
                frac_en=[(int(tt), round(float(ff), 3)) for tt, ff in zip(t, f) if int(tt) % 100 == 0])


def main(t_s2):
    import pyvista as pv
    mask = heart_mask(G)
    surf, idx = surface(mask)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "geometria.npz", mask_bits=np.packbits(mask.cpu().numpy()), mask_shape=np.array(mask.shape),
                        h=G.h, verts=surf.points.astype(np.float32), faces=surf.faces.astype(np.int64), surf_idx=idx)
    print("superficie:", surf.n_points, "vértices,", surf.n_cells, "triángulos", flush=True)
    corridas = [("correcto", FP32, ""), ("bug_eps0", FP32, "eps0"), ("todo_fp16", FP16, "")]
    out = dict(geom=G.__dict__, a=A, S1_times=S1_TIMES, S1_center=APEX, S1_R=S1_R, S2_center=S2_C, S2_R=S2_R,
               t_s2=t_s2, t_end=T_END, rec_t=REC_T, vol_t=VOL_T, tejido_celdas=int(mask.sum()), runs=[])
    for name, cfg, bug in corridas:
        r = run(name, cfg, bug, t_s2=t_s2, surf_idx=idx, keep_at=(700.0,) if name == "correcto" else ())
        if name == "correcto":
            np.save(OUT / "correcto_u_t700.npy", r["_kept"][700.0].astype(np.float16))
        s = resumen(r); print(s, flush=True)
        out["runs"].append(s | dict(t=r["t"], frac=r["frac"]))
        json.dump(out, open(ROOT / "results/heart_demo.json", "w"), indent=1)


if __name__ == "__main__":
    if "--ajuste" in sys.argv:
        ajuste()
    else:
        main(float(sys.argv[sys.argv.index("--t_s2") + 1]) if "--t_s2" in sys.argv else 240.0)
