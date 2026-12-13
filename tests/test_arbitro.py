"""Tests del árbitro fp64. No viene de los tests del repo de desarrollo original.

GPU: el kernel en modo fp64 contra la misma ecuación evaluada en fp64 en el test.
CPU: nombre y prioridad del modo fp64, y que results/arbiter.json respalda las cifras de RESULTS.md sección 5.
"""
import dataclasses
import json
from pathlib import Path

import pytest
import torch

from sims.aliev_panfilov import APParams, FP32, FP64, PrecisionConfig, Sim, triton_step

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
ROOT = Path(__file__).resolve().parents[1]


def params_f32(p):
    """Parámetros redondeados a fp32: así los recibe el kernel (triton_step los pasa como escalares fp32 y el
    kernel los convierte al tipo de cómputo). El árbitro calcula en fp64 con estos valores, no con los exactos."""
    r32 = lambda x: torch.tensor(x, dtype=torch.float32).item()
    return dataclasses.replace(p, **{f.name: r32(getattr(p, f.name)) for f in dataclasses.fields(p)})


def step_f64(u, v, p):
    """Misma ecuación que torch_step, pero en fp64 (torch_step convierte a fp32)."""
    up = torch.nn.functional.pad(u[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    lap = up[:-2, 1:-1] + up[2:, 1:-1] + up[1:-1, :-2] + up[1:-1, 2:] - 4.0 * u
    du = p.D_h2 * lap - p.k * u * (u - p.a) * (u - 1.0) - u * v
    eps = p.eps0 + p.mu1 * v / (u + p.mu2)
    dv = eps * (-v - p.k * u * (u - p.b - 1.0))
    return u + p.dt * du, v + p.dt * dv


def test_nombre_y_prioridad_fp64():
    assert FP64.name() == "u64-v64-c64-dt1"
    assert PrecisionConfig(compute_f32=False, compute_f64=True).name() == "u32-v32-c64-dt1"


@cuda
def test_paso_fp64_contra_oraculo():
    p = APParams(a=0.10, h=0.5)
    g = torch.Generator(device="cuda").manual_seed(0)
    u = torch.rand(97, 97, device="cuda", generator=g, dtype=torch.float64)
    v = 2 * torch.rand(97, 97, device="cuda", generator=g, dtype=torch.float64)
    uo, vo = torch.empty_like(u), torch.empty_like(v)
    triton_step(u, v, uo, vo, p, FP64)
    ur, vr = step_f64(u, v, params_f32(p))
    torch.testing.assert_close(uo, ur, rtol=0, atol=1e-12)
    torch.testing.assert_close(vo, vr, rtol=0, atol=1e-12)
    # con los parámetros exactos en fp64 la diferencia es del orden del redondeo de los parámetros (~1e-9)
    ue, _ = step_f64(u, v, p)
    assert 1e-12 < (uo - ue).abs().max() < 1e-7
    # fp32 queda cerca pero no es igual
    u32, v32 = torch.empty(97, 97, device="cuda"), torch.empty(97, 97, device="cuda")
    triton_step(u.float(), v.float(), u32, v32, p, FP32)
    assert 0 < (u32.double() - uo).abs().max() < 1e-5


@cuda
def test_sim_fp64_guarda_fp64():
    from sims.aliev_panfilov import initial_condition
    s = Sim(*initial_condition(64), APParams(), FP64)
    s.step(50)
    assert s.u.dtype == torch.float64 and s.v.dtype == torch.float64 and torch.isfinite(s.u).all()


def test_arbiter_json_respalda_results_md():
    d = json.loads((ROOT / "results" / "arbiter.json").read_text())
    st = d["0.1"]["fp64_stats"]
    assert round(st["ps_mean"]["mean"], 2) == 68.96 and round(st["ps_mean"]["std"], 2) == 5.55
    assert round(st["f_dom"]["mean"], 5) == 0.03549 and round(st["f_dom"]["std"], 5) == 0.00089
    passed = {g["label"]: g["passed"] for g in d["0.1"]["groups"]}
    assert passed["honest:torch-fp32"] and passed["cfg:u16-v32-c32-dt1"] and passed["cfg:u32-v32-c32-dt2"]
    assert not (passed["cfg:u32-v16-c32-dt1"] or passed["cfg:u16-v16-c16-dt1"] or passed["bug:eps0"])
    ref = next(g for g in d["0.1"]["groups"] if g["label"] == "ref")
    assert (ref["n_fail"], ref["n_runs"], ref["groups_failed"], ref["n_groups"]) == (3, 30, 0, 6)
    # a=0.15: fp64 también es degenerado (σ de f_dom ~ 6e-13)
    assert d["0.15"]["fp64_stats"]["f_dom"]["std"] < 1e-11
