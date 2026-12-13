"""EXPLORATORIO 3D: ECT reducido + test clásico de 1 paso + datos para video, a=0.10, grilla 192³.

Decisión de grilla: a 128³ (y 160) la CI 2D se apaga antes de t=100 (dominio de 64 u. con h=0.5, demasiado chico
para la espiral de a=0.10); a 192³ sobrevive y una corrida de 3000 u.t. tarda ~48 s (< 60 s). Ver RESULTS.md.

- Kernel: sims/aliev_panfilov_3d.py (Triton, 7 puntos, Neumann), h=0.5, dt=0.02, mismos parámetros que el 2D.
- CI: "broken_front" 2D con los anchos en celdas de N=512 (broken_front_phys), extendida en z (onda de rollo, filamento recto) + ruido 1e-3 en u (semilla = corrida).
- Transitorio 2000 u.t. + ventana 1000 u.t. (igual que el 2D). Invariantes en la ventana:
    fil_mean, fil_max : largo del filamento ≈ suma sobre los cortes z del número de singularidades del detector
                        2D (u*=0.5, v*=1.0, borde 2), cada 10 u.t.
    f_dom             : frecuencia dominante, mediana de 48 sondas (grilla 4x4 en (y, x) en z = 0.25N, 0.5N, 0.75N),
                        muestreo cada 1 u.t.
    w1                : W1 de u contra el pool de referencia (1000 valores por snapshot, leave-one-out en la referencia)
- Referencia: 12 corridas fp32 (semillas 0..11) -> ect.make_bands (floor_rel=0).
  Candidatos: bug ε0=0.002 y todo fp16 (u16-v16-c16), semillas 0..2; falla si ≥2 de 3 corridas fuera de banda.
- Test clásico: 1 paso del candidato vs torch_step_3d con los parámetros correctos, allclose rtol=atol=1e-2,
  en la CI (t=0) y en el estado desarrollado t=2000 de la referencia fp32 semilla 0.
- Video (fp32 honesto y bug ε0, semilla 0): u uint8 = round(clip(u,0,1)*255) cada 50 u.t. de 0 a 3000,
  submuestreado a 64³ (u[::3, ::3, ::3]), en export_3d/<nombre>.npz (claves "u", "t"), y estado final completo
  en export_3d/<nombre>_final.npz (claves "u", "v" float32 192³, "t").

Uso: python experiments/sim3d_ect.py  -> results/sim3d_ect.json, export_3d/
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import ect
from harness.classic import classic_check
from invariants import dominant_frequency, w1, subsample
from invariants.phase import wrap, TWO_PI
from sims.aliev_panfilov import FP32, PrecisionConfig
from sims.aliev_panfilov_3d import Sim3D, initial_condition_3d, torch_step_3d, triton_step_3d

N = 192
SUB = 3  # 192 / 3 = 64
A = 0.10
NOISE = 1e-3
T_TRANS, T_WIN = 2000.0, 1000.0
SAMPLE_T, FIL_T, FRAME_T = 1.0, 10.0, 50.0
N_REF, N_CAND = 12, 3
KEYS = ("fil_mean", "fil_max", "f_dom", "w1")
FP16 = PrecisionConfig(torch.float16, torch.float16, False, 1)
CANDS = [("bug_eps0", FP32, "eps0"), ("todo_fp16", FP16, "")]
OUT = ROOT / "export_3d"


def filament_length(u, v, border=2):
    """Suma sobre z del número de plaquetas con carga ≠ 0 en cada corte (mismo detector que invariants.phase)."""
    u = u.float(); v = v.float()
    phi = torch.atan2(v - ect.V_STAR, u - ect.U_STAR)
    p00, p01 = phi[:, :-1, :-1], phi[:, :-1, 1:]
    p11, p10 = phi[:, 1:, 1:], phi[:, 1:, :-1]
    q = torch.round((wrap(p01 - p00) + wrap(p11 - p01) + wrap(p10 - p11) + wrap(p00 - p10)) / TWO_PI)
    q[:, :border, :] = 0; q[:, -border:, :] = 0; q[:, :, :border] = 0; q[:, :, -border:] = 0
    return int(q.abs().sum().item())


def probes():
    c = torch.linspace(0.1 * (N - 1), 0.9 * (N - 1), 4).round().long()
    zs = torch.tensor([round(0.25 * N), round(0.5 * N), round(0.75 * N)])
    z, y, x = torch.meshgrid(zs, c, c, indexing="ij")
    return z.reshape(-1).cuda(), y.reshape(-1).cuda(), x.reshape(-1).cuda()


def u8(u):
    return (u.float().clamp(0, 1) * 255).round().to(torch.uint8)


def run3d(seed, cfg=FP32, bug="", export_name=None, keep_state_at=None):
    p = ect.cand_params(A, bug)
    steps = lambda T: int(round(T / p.dt))
    sim = Sim3D(*initial_condition_3d(N, seed=seed, noise=NOISE), p, cfg)
    pz, py, px = probes()
    frames, ftimes, fil_series, state = [], [], [], None

    def frame(t):
        if export_name and abs(t / FRAME_T - round(t / FRAME_T)) < 1e-9:
            frames.append(u8(sim.u[::SUB, ::SUB, ::SUB]).cpu().numpy()); ftimes.append(t)

    torch.cuda.synchronize(); t0 = time.perf_counter()
    t = 0.0
    frame(t); fil_series.append((t, filament_length(sim.u, sim.v)))
    while t < T_TRANS - 1e-9:   # transitorio en bloques de 50 u.t. (cuadros + serie del filamento)
        sim.step(steps(FRAME_T)); t += FRAME_T
        frame(t); fil_series.append((t, filament_length(sim.u, sim.v)))
    if keep_state_at is not None:
        state = (sim.u.float().clone(), sim.v.float().clone())
    series, fils, usamp = [], [], []
    for i in range(int(round(T_WIN / SAMPLE_T))):
        sim.step(steps(SAMPLE_T)); t = T_TRANS + (i + 1) * SAMPLE_T
        series.append(sim.u[pz, py, px].float())
        if (i + 1) % int(round(FIL_T / SAMPLE_T)) == 0:
            fils.append(filament_length(sim.u, sim.v))
            usamp.append(subsample(sim.u, ect.W1_PER_SNAP, seed=1000 * seed + i))
        if (i + 1) % int(round(FRAME_T / SAMPLE_T)) == 0:
            fil_series.append((t, fils[-1]))
            frame(t)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    u_end, v_end = sim.u.float(), sim.v.float()
    finite = bool(torch.isfinite(u_end).all() and torch.isfinite(v_end).all())
    r = dict(seed=seed, cfg=cfg.name(), bug=bug, wall_s=wall, finite=finite, steps=steps(T_TRANS + T_WIN),
             fil_mean=float(np.mean(fils)), fil_max=float(np.max(fils)),
             f_dom=float(dominant_frequency(torch.stack(series).cpu(), SAMPLE_T)) if finite else float("nan"),
             u_mean=float(u_end.mean()), frac_u_gt_05=float((u_end > 0.5).float().mean()),
             fil_series=fil_series)
    r["_usample"] = torch.cat(usamp).float().cpu() if finite else None
    r["_state"] = state
    if export_name:
        OUT.mkdir(exist_ok=True)
        np.savez_compressed(OUT / f"{export_name}.npz", u=np.stack(frames), t=np.array(ftimes))
        np.savez_compressed(OUT / f"{export_name}_final.npz", u=u_end.cpu().numpy(), v=v_end.cpu().numpy(),
                            t=np.array(T_TRANS + T_WIN))
    return r


def classic(state, cfg, bug):
    u, v = state
    ur, vr = torch_step_3d(u, v, ect.params(A))
    ui, vi = u.to(cfg.u_dtype).contiguous(), v.to(cfg.v_dtype).contiguous()
    uo, vo = torch.empty_like(ui), torch.empty_like(vi)
    triton_step_3d(ui, vi, uo, vo, ect.cand_params(A, bug), cfg)
    c = classic_check((uo, vo), (ur, vr), rtol=1e-2, atol=1e-2)
    return dict(passed=c["passed"], u_maxabs=c["per_tensor"][0]["max_abs_err"],
                v_maxabs=c["per_tensor"][1]["max_abs_err"])


def log(r):
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()
           if not k.startswith("_") and k != "fil_series"}, flush=True)


def main():
    t_start = time.perf_counter()
    ref = []
    for s in range(N_REF):
        r = run3d(s, export_name="fp32_honesto" if s == 0 else None, keep_state_at=T_TRANS if s == 0 else None)
        ref.append(r); log(r)
    ect.add_w1(ref, ref)
    bands = ect.make_bands(ref, keys=KEYS)
    print("bandas:", {k: (bands.lo[k], bands.hi[k]) for k in KEYS}, flush=True)
    ref_fails = [bands.check(r) for r in ref]

    states = {"ci_t0": initial_condition_3d(N, seed=0, noise=NOISE), "t2000_fp32_s0": ref[0]["_state"]}
    out = dict(exploratorio=True, N=N, a=A, noise=NOISE, T_trans=T_TRANS, T_win=T_WIN, keys=KEYS,
               bands={k: dict(lo=bands.lo[k], hi=bands.hi[k], **{q: float(x) for q, x in bands.stats[k].items()})
                      for k in KEYS},
               ref=[ect.strip(r) | dict(out=f) for r, f in zip(ref, ref_fails)],
               classic_fp32={n: classic(st, FP32, "") for n, st in states.items()}, cands={})
    for name, cfg, bug in CANDS:
        runs = []
        for s in range(N_CAND):
            r = run3d(s, cfg, bug, export_name=name if (bug == "eps0" and s == 0) else None)
            runs.append(r)
        ect.add_w1(runs, ref)
        for r in runs:
            r["out"] = bands.check(r); log(r)
        out["cands"][name] = dict(cfg=cfg.name(), bug=bug, verdict=ect.verdict(runs, bands),
                                  classic={n: classic(st, cfg, bug) for n, st in states.items()},
                                  runs=[ect.strip(r) for r in runs])
        print(name, out["cands"][name]["verdict"], out["cands"][name]["classic"], flush=True)
    out["wall_total_s"] = time.perf_counter() - t_start
    json.dump(out, open(ROOT / "results/sim3d_ect.json", "w"), indent=1, default=float)
    print("total", out["wall_total_s"], "s")


if __name__ == "__main__":
    main()
