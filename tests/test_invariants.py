import math
import numpy as np
import torch
import pytest
from scipy.stats import wasserstein_distance
from invariants import *

N = 64
yy, xx = torch.meshgrid(torch.arange(N).float(), torch.arange(N).float(), indexing="ij")
VBAR = 0.3


def field(theta, a=0.4):
    return 0.5 + a * torch.cos(theta), VBAR + a * torch.sin(theta)


def ang(y0, x0):
    return torch.atan2(yy - y0, xx - x0)


def test_single_spiral_charges():
    u, v = field(ang(31.3, 30.6))
    n, q = phase_singularities(u, v, 0.5, VBAR)
    assert n == 1 and q.sum() == 1
    pos = singularity_positions(q)
    assert pos[0][2] == 1 and abs(pos[0][0] - 31) <= 1 and abs(pos[0][1] - 30) <= 1
    u, v = field(-ang(31.3, 30.6))
    n, q = phase_singularities(u, v, 0.5, VBAR)
    assert n == 1 and q.sum() == -1


def test_two_opposite_spirals():
    u, v = field(ang(20.3, 20.6) - ang(40.3, 44.6))
    n, q = phase_singularities(u, v, 0.5, VBAR)
    assert n == 2 and q.sum() == 0


def test_radial_phase():
    r = torch.sqrt((yy - 31.3) ** 2 + (xx - 30.6) ** 2)
    u, v = field(ang(31.3, 30.6) + 0.3 * r)
    assert phase_singularities(u, v, 0.5, VBAR)[0] == 1


def test_no_singularity():
    # plane wave and uniform, far from (u*, v*)
    u = 0.9 + 0.02 * torch.sin(xx / 5)
    v = 0.8 + 0.02 * torch.cos(yy / 7)
    assert phase_singularities(u, v, 0.5, 0.3)[0] == 0
    assert phase_singularities(torch.full((N, N), 0.9), torch.full((N, N), 0.8), 0.5, 0.3)[0] == 0
    g = torch.Generator().manual_seed(0)
    un = 0.9 + 0.02 * torch.randn(N, N, generator=g)
    vn = 0.8 + 0.02 * torch.randn(N, N, generator=g)
    assert phase_singularities(un, vn, 0.5, 0.3)[0] == 0


def test_border_ignored():
    u, v = field(ang(1.3, 30.6))
    assert phase_singularities(u, v, 0.5, VBAR, border=2)[0] == 0
    assert phase_singularities(u, v, 0.5, VBAR, border=0)[0] >= 1


def test_fp16_and_smooth_and_stats():
    u, v = field(ang(31.3, 30.6))
    n, _ = phase_singularities(u.half(), v.half(), 0.5, VBAR)
    assert n == 1
    n, _ = phase_singularities(u, v, 0.5, VBAR, smooth=3)
    assert n == 1
    c = count_over_time([u, u], [v, v], u_star=0.5, v_star=VBAR)
    assert ps_stats(c) == dict(mean=1.0, max=1.0)


def make_series(f, T=512, dt=0.5, P=16, noise=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T).double() * dt
    ph = torch.rand(P, generator=g).double() * 2 * math.pi
    s = torch.sin(2 * math.pi * f * t[:, None] + ph) + noise * torch.randn(T, P, generator=g).double()
    return s


@pytest.mark.parametrize("f", [0.0371, 0.0823, 0.1])
def test_dominant_frequency(f):
    T, dt = 512, 0.5
    s = make_series(f, T, dt)
    bin_ = 1 / (T * dt)
    f0 = dominant_frequency(s, dt, interpolate=False)
    assert abs(f0 - f) <= bin_
    f1 = dominant_frequency(s, dt)
    assert abs(f1 - f) / f < 0.01


def test_constant_signal():
    assert dominant_frequency(torch.full((100, 16), 0.7), 1.0) == 0.0
    s = make_series(0.05)
    s[:, :8] = 1.0
    assert abs(dominant_frequency(s, 0.5) - 0.05) < 1e-3


def test_probes_recorder():
    ys, xs = probe_points(64)
    assert len(ys) == 16 and ys.min() >= 6 and ys.max() <= 58
    assert (probe_points(64)[0] == ys).all()
    rec = ProbeRecorder(ys, xs)
    for i in range(5):
        rec.record(torch.full((64, 64), float(i)).half())
    s = rec.series()
    assert s.shape == (5, 16) and s.dtype == torch.float32 and s[3, 0] == 3


def test_w1():
    g = np.random.default_rng(0)
    x, y = g.normal(size=1000), g.normal(0.3, 1.2, size=1000)
    assert abs(w1(torch.tensor(x), torch.tensor(y)) - wasserstein_distance(x, y)) < 1e-9
    x2, y2 = g.normal(size=700), g.normal(0.3, 1.2, size=1300)
    ref = wasserstein_distance(x2, y2)
    assert abs(w1(torch.tensor(x2), torch.tensor(y2)) - ref) / ref < 1e-3
    assert abs(w1(torch.tensor(x), torch.tensor(x + 0.25)) - 0.25) < 1e-9
    assert w1(torch.tensor(x), torch.tensor(x)) == 0
    assert abs(w1(torch.tensor(x2).float(), torch.tensor(y2).half()) - ref) / ref < 1e-2


def test_subsample():
    u = torch.randn(64, 64).half()
    a, b = subsample(u, 100, 1), subsample(u, 100, 1)
    assert a.dtype == torch.float32 and a.shape == (100,) and (a == b).all()
