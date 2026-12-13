import math
import pytest
from kernelcop import cardiac, mc, ui
from sims.barrier_mc import MCParams, analytic_bgk, bs_call, down_and_out_call, hit_probability


def test_parse_cardiac():
    kw, _ = cardiac.parse("todo-fp16")
    assert kw["cfg"].name() == "u16-v16-c16-dt1"
    kw, _ = cardiac.parse("bug:eps0")
    assert kw["bug"] == "eps0"
    assert cardiac.parse("torch")[0]["backend"] == "torch"
    assert cardiac.parse("u32-v16-c32-dt2")[0]["cfg"].dt_mult == 2
    with pytest.raises(SystemExit):
        cardiac.parse("fp8")


def test_parse_mc():
    assert mc.parse("camino-fp16").path_f16 and not mc.parse("camino-fp16").acc_f16
    assert mc.parse("bug:ito").bug == "ito"
    with pytest.raises(SystemExit):
        mc.parse("bug:otro")


def test_ui_table_alignment(capsys):
    ui.table([["a", ui.ok(True)], ["bbb", ui.ok(False)]], ["x", "y"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3


def test_black_scholes_known_value():
    # S=K=100, r=0.05, σ=0.2, T=1: valor de referencia de libro 10.4506
    assert abs(bs_call(100, 100, 0.05, 0.2, 1) - 10.4506) < 1e-3


def test_barrier_limits():
    # barrera muy lejana: el down-and-out tiende al call vainilla y la prob. de tocarla a 0
    assert abs(down_and_out_call(100, 100, 1e-3, 0.05, 0.25, 1) - bs_call(100, 100, 0.05, 0.25, 1)) < 1e-9
    assert hit_probability(100, 1e-3, 0.05, 0.25, 1) < 1e-12
    # barrera pegada al spot: casi seguro se toca
    assert hit_probability(100, 99.999, 0.05, 0.25, 1) > 0.999


def test_bgk_shift_direction():
    a = analytic_bgk(MCParams())
    assert a["H_adj"] < 90 and a["price"] > a["price_continuous"]
    assert math.isclose(a["H_adj"], 90 * math.exp(-0.5826 * 0.25 * math.sqrt(1 / 252)))
