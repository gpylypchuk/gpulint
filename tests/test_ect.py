"""Tests del ECT (ect.py). No viene de los tests del repo de desarrollo original: el original no tenía tests directos de este módulo.

Los de CPU cubren bandas, veredicto 2 de 5, holdout por grupos, W1 leave-one-out y el bug plantado. El de GPU hace
corridas reales con el protocolo completo en tiempo simulado, sobre una grilla chica.
"""
import numpy as np
import pytest
import torch

import ect
from invariants import w1

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


def fake_runs(n, seed=0):
    g = np.random.default_rng(seed)
    return [dict(ps_mean=g.normal(70, 5), ps_max=g.normal(85, 6), f_dom=g.normal(0.0355, 0.002),
                 w1=abs(g.normal(0.003, 0.001))) for _ in range(n)]


def test_bandas_sin_piso():
    ref = fake_runs(30)
    b = ect.make_bands(ref)
    for k in ect.INVARIANTS:
        x = np.array([r[k] for r in ref])
        m, s = x.mean(), x.std(ddof=1)
        lo = min(np.quantile(x, 0.005), m - 3 * s)
        hi = max(np.quantile(x, 0.995), m + 3 * s)
        assert np.isclose(b.lo[k], lo, rtol=0, atol=1e-12) and np.isclose(b.hi[k], hi, rtol=0, atol=1e-12)
        assert b.stats[k]["std"] == s
    assert b.check(ref[0]) == []


def test_banda_degenerada_con_piso():
    ref = [dict(ps_mean=1.0, ps_max=1.0, f_dom=0.030163, w1=0.0) for _ in range(30)]
    b = ect.make_bands(ref)
    assert np.isclose(b.lo["f_dom"], 0.030163, rtol=0, atol=1e-15)   # sin piso: ancho ~0
    assert np.isclose(b.hi["f_dom"], 0.030163, rtol=0, atol=1e-15)
    b = ect.make_bands(ref, floor_rel=0.01, floor_abs={"w1": 1e-3})
    assert np.isclose(b.hi["f_dom"] - 0.030163, 0.01 * 0.030163) and np.isclose(0.030163 - b.lo["f_dom"], 0.01 * 0.030163)
    assert np.isclose(b.hi["w1"], 1e-3) and np.isclose(b.lo["w1"], -1e-3)


def test_veredicto_2_de_5():
    b = ect.make_bands(fake_runs(30))
    ok = fake_runs(5, seed=1)
    for r in ok:                                   # dentro de banda por construcción
        r.update({k: (b.lo[k] + b.hi[k]) / 2 for k in ect.INVARIANTS})
    v = ect.verdict(ok, b)
    assert v == dict(n_runs=5, n_fail=0, passed=True, reasons=[])

    one = [dict(r) for r in ok]
    one[0]["f_dom"] = b.hi["f_dom"] + 1
    v = ect.verdict(one, b)
    assert v["passed"] and v["n_fail"] == 1 and v["reasons"] == ["f_dom"]

    two = [dict(r) for r in one]
    two[3]["w1"] = float("nan")                    # no finito cuenta como fuera de banda
    v = ect.verdict(two, b)
    assert not v["passed"] and v["n_fail"] == 2 and v["reasons"] == ["f_dom", "w1"]
    assert ect.FAIL_RUNS == 2 and ect.M_CAND == 5


def test_holdout_por_grupos():
    ref, hold = fake_runs(30), fake_runs(20, seed=7)
    b = ect.make_bands(ref)
    groups = [hold[i:i + ect.M_CAND] for i in range(0, len(hold), ect.M_CAND)]
    assert len(groups) == 4
    vs = [ect.verdict(g, b) for g in groups]
    assert all(v["n_runs"] == 5 for v in vs)
    assert sum(v["n_fail"] for v in vs) == sum(1 for r in hold if b.check(r))


def test_w1_leave_one_out():
    g = torch.Generator().manual_seed(0)
    ref = [dict(_usample=torch.rand(200, generator=g) + 0.1 * i) for i in range(4)]
    cand = dict(_usample=ref[2]["_usample"].clone())
    dead = dict(_usample=None)
    ect.add_w1(ref + [cand, dead], ref)
    pool_sin_2 = torch.cat([r["_usample"] for i, r in enumerate(ref) if i != 2])
    pool = torch.cat([r["_usample"] for r in ref])
    assert ref[2]["w1"] == w1(ref[2]["_usample"], pool_sin_2)
    assert cand["w1"] == w1(cand["_usample"], pool)
    assert ref[2]["w1"] != cand["w1"] and np.isnan(dead["w1"])


def test_bug_eps0_y_params():
    p, pb = ect.cand_params(0.10), ect.cand_params(0.10, "eps0")
    assert (p.h, p.dt, p.eps0, p.a) == (0.5, 0.02, 0.01, 0.10)
    assert pb.eps0 == 0.002 and dict(vars(pb), eps0=0.01) == vars(p)
    assert ect.params(0.10).eps0 == 0.01   # la referencia no cambia
    assert ect.strip(dict(a=1, _usample=2)) == dict(a=1)


@cuda
def test_corrida_gpu_tiempo_simulado():
    from sims.aliev_panfilov import PrecisionConfig
    r1 = ect.run(ect.RunSpec(a=0.10, seed=0), N=64)
    r2 = ect.run(ect.RunSpec(a=0.10, seed=0, cfg=PrecisionConfig(dt_mult=2)), N=64)
    assert r1["steps"] == 150_000 and r2["steps"] == 75_000
    for r in (r1, r2):
        assert r["finite"] and len(r["ps_counts"]) == 100 and np.isfinite(r["f_dom"])
        assert r["_usample"].shape == (100 * ect.W1_PER_SNAP,)
    assert ect.run(ect.RunSpec(a=0.10, seed=0), N=64)["ps_counts"] == r1["ps_counts"]  # determinista
