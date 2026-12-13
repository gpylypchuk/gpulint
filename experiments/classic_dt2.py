"""Test clásico justo para dt×2: 1 paso de 2·dt del candidato vs 2 pasos de dt de la referencia (mismo tiempo
simulado). Mismos 3 estados que classic_step1. Salida: results/classic_dt2.json"""
import json, torch
import ect
from sims.aliev_panfilov import ALL_CONFIGS, Sim, initial_condition, torch_step, triton_step
from harness.classic import classic_check

N = ect.N_DEMO
states = {"IC": (0.15, initial_condition(N, seed=7, noise=ect.NOISE))}
for a in (0.15, 0.10):
    s = Sim(*initial_condition(N, seed=7, noise=ect.NOISE), ect.params(a), chunk=10)
    s.step(int(ect.T_TRANSIENT / ect.DT0))
    states[f"t2000_a{a}"] = (a, (s.u.float().clone(), s.v.float().clone()))
out = []
for name, (a, (u, v)) in states.items():
    p = ect.params(a)
    ur, vr = torch_step(*torch_step(u, v, p), p)
    for cfg in [c for c in ALL_CONFIGS if c.dt_mult == 2]:
        ui, vi = u.to(cfg.u_dtype).contiguous(), v.to(cfg.v_dtype).contiguous()
        uo, vo = torch.empty_like(ui), torch.empty_like(vi)
        triton_step(ui, vi, uo, vo, p, cfg)
        r = classic_check((uo, vo), (ur, vr), rtol=1e-2, atol=1e-2)
        out.append(dict(state=name, cfg=cfg.name(), passed=r["passed"],
                        u_maxabs=r["per_tensor"][0]["max_abs_err"], v_maxabs=r["per_tensor"][1]["max_abs_err"]))
        print(out[-1], flush=True)
json.dump(out, open("results/classic_dt2.json", "w"), indent=1)
