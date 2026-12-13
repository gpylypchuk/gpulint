"""Tests del Monte Carlo de la opción barrera. No viene de los tests del repo de desarrollo original (los analíticos del original están en
tests/test_cli_mc.py, que llega con el CLI).

CPU: árbitro BGK con los valores de RESULTS.md sección 7, configuraciones, bug de Itô y trazabilidad de results/mc.json.
GPU: kernel completo (determinismo, reproduce la corrida guardada, BGK dentro del IC 99 %) y paso del camino.
"""
import json
import math
from pathlib import Path

import pytest
import torch

from sims.barrier_mc import MC_BUG, MC_CONFIGS, MC_FP32, MCParams, analytic_bgk

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
ROOT = Path(__file__).resolve().parents[1]
P = MCParams()


def test_arbitro_bgk():
    a = analytic_bgk(P)
    assert round(a["H_adj"], 3) == 89.178 and round(a["price"], 4) == 9.5272
    assert round(a["ko_prob"], 5) == 0.62448 and round(a["price_continuous"], 4) == 9.1112


def test_configuraciones_y_bug():
    assert [c.name() for c in MC_CONFIGS] == ["path32-acc32", "path32-acc16", "path16-acc32", "path16-acc16"]
    assert MC_BUG.name() == "path32-acc32+bug:ito" and MC_FP32.name() == "path32-acc32"
    assert math.isclose(P.drift(), (0.05 - 0.5 * 0.25 ** 2) / 252) and math.isclose(P.drift(ito=False), 0.05 / 252)
    assert P.n_paths == 2 ** 20 and P.m == 252


def test_mc_json_respalda_results_md():
    d = json.loads((ROOT / "results" / "mc.json").read_text())
    st = d["ref_stats"]
    assert round(st["price"]["mean"], 4) == 9.5227 and round(st["price"]["std"], 4) == 0.0166
    assert round(st["ko_prob"]["mean"], 5) == 0.62466 and round(st["ko_prob"]["std"], 5) == 0.00045
    v = d["verdicts"]
    for cand in ("path16-acc32", "path16-acc16", "bug:ito"):
        assert v[cand]["ect"]["n_fail"] == 5 and not v[cand]["ect"]["passed"] and not v[cand]["arbiter"]["passed"]
    assert v["path32-acc16"]["ect"]["passed"] and v["path32-acc16"]["arbiter"]["passed"]
    assert v["ref"]["arbiter"]["n_fail"] == 0 and v["ref"]["arbiter"]["n_runs"] == 30
    fp64 = d["fp64_control"]
    assert round(fp64["price"], 4) == 9.5329 and round(fp64["price_ci99"], 4) == 0.0113
    assert d["classic"]["path16-acc32"]["passed"] and f"{d['classic']['path16-acc32']['max_abs_err']:.1e}" == "3.9e-03"


@cuda
def test_kernel_reproduce_corrida_guardada():
    from sims.barrier_mc import run_mc
    ref0 = json.loads((ROOT / "results" / "mc.json").read_text())["runs"]["ref"][0]
    assert ref0["seed"] == 0 and ref0["cfg"] == "path32-acc32"
    r = run_mc(P, MC_FP32, seed=0)
    assert r == run_mc(P, MC_FP32, seed=0)                          # determinista por semilla
    assert abs(r["price"] - ref0["price"]) < 1e-6 and abs(r["ko_prob"] - ref0["ko_prob"]) < 1e-9
    assert abs(analytic_bgk(P)["price"] - r["price"]) < 2.576 * r["price_se"]


@cuda
def test_paso_del_camino():
    from harness.classic import classic_check
    from sims.barrier_mc import MCConfig, path_step, path_step_reference
    g = torch.Generator(device="cuda").manual_seed(0)
    x = math.log(P.S0) + 0.05 * torch.randn(2 ** 16, device="cuda", generator=g)
    ref = path_step_reference(x, P, seed=7)
    f32 = path_step(x, P, MC_FP32, seed=7)
    f16 = path_step(x, P, MCConfig(path_f16=True), seed=7)
    assert float((f32 - ref).abs().max()) < 1e-5
    assert not torch.equal(f16, f32) and classic_check(f16, ref)["passed"]
