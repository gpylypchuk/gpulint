"""Test clásico (allclose rtol=atol=1e-2) del paso 1 para las 16 configuraciones, sobre 3 estados:
la condición inicial y estados desarrollados (t=2000) de ambos regímenes. Más un diagnóstico de absorción de Δv en fp16.
Salida: results/classic_step1.json"""
import json, torch
import ect
from sims.aliev_panfilov import ALL_CONFIGS, Sim, initial_condition, torch_step, triton_step
from harness.classic import classic_check

N = ect.N_DEMO
states = {"IC": initial_condition(N, seed=7, noise=ect.NOISE)}
for a in (0.15, 0.10):
    s = Sim(*initial_condition(N, seed=7, noise=ect.NOISE), ect.params(a), chunk=10)
    s.step(int(ect.T_TRANSIENT / ect.DT0))
    states[f"t2000_a{a}"] = (s.u.float().clone(), s.v.float().clone())

out = []
for name, (u, v) in states.items():
    a = 0.10 if "a0.1" in name and "a0.15" not in name else 0.15
    p = ect.params(a)
    ur, vr = torch_step(u, v, p)
    # absorción: celdas donde el Δv de fp32 es != 0 pero guardar en fp16 no cambia v
    v16 = v.half(); vr16 = vr.half()
    dv = vr - v
    absorbed = ((vr16 == v16) & (dv != 0)).float().mean().item()
    rel_small = (dv.abs() < 0.5 * (torch.nextafter(v16, torch.full_like(v16, 1e4)).float() - v16.float())).float().mean().item()
    for cfg in ALL_CONFIGS:
        ui, vi = u.to(cfg.u_dtype).contiguous(), v.to(cfg.v_dtype).contiguous()
        uo, vo = torch.empty_like(ui), torch.empty_like(vi)
        triton_step(ui, vi, uo, vo, p, cfg)
        r = classic_check((uo, vo), (ur, vr), rtol=1e-2, atol=1e-2)
        out.append(dict(state=name, cfg=cfg.name(), bug="", passed=r["passed"],
                        u_maxabs=r["per_tensor"][0]["max_abs_err"], v_maxabs=r["per_tensor"][1]["max_abs_err"],
                        u_frac_viol=r["per_tensor"][0]["frac_violating"], v_frac_viol=r["per_tensor"][1]["frac_violating"]))
    # bug plantado (fp32, parámetros mal copiados) contra la referencia correcta
    for bug in ect.BUGS:
        ui, vi = u.contiguous(), v.contiguous()
        uo, vo = torch.empty_like(ui), torch.empty_like(vi)
        triton_step(ui, vi, uo, vo, ect.cand_params(a, bug))
        r = classic_check((uo, vo), (ur, vr), rtol=1e-2, atol=1e-2)
        out.append(dict(state=name, cfg="u32-v32-c32-dt1", bug=bug, passed=r["passed"],
                        u_maxabs=r["per_tensor"][0]["max_abs_err"], v_maxabs=r["per_tensor"][1]["max_abs_err"],
                        u_frac_viol=r["per_tensor"][0]["frac_violating"], v_frac_viol=r["per_tensor"][1]["frac_violating"]))
    out.append(dict(state=name, diag="absorption", frac_dv_lost_in_fp16=absorbed, frac_dv_below_half_ulp=rel_small,
                    median_abs_dv=dv.abs().median().item()))
for o in out:
    print(o)
json.dump(out, open("results/classic_step1.json", "w"), indent=1)
