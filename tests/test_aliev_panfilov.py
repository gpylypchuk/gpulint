import dataclasses
import pytest
import torch
from sims.aliev_panfilov import (APParams, PrecisionConfig, ALL_CONFIGS, FP32, torch_step, triton_step,
                                 Sim, initial_condition)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
P = APParams()


def rand_fields(N, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.rand(N, N, device="cuda", generator=g), 0.5 * torch.rand(N, N, device="cuda", generator=g))


def tri(u, v, cfg=FP32, p=P, **kw):
    uo, vo = torch.empty_like(u), torch.empty_like(v)
    triton_step(u, v, uo, vo, p, cfg, **kw)
    return uo, vo


@cuda
@pytest.mark.parametrize("N", [100, 512, 37])
@pytest.mark.parametrize("src", ["rand", "ic"])
def test_one_step_matches_torch(N, src):
    u, v = rand_fields(N) if src == "rand" else initial_condition(N)
    ut, vt = tri(u, v)
    ur, vr = torch_step(u, v, P)
    torch.testing.assert_close(ut, ur, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(vt, vr, rtol=1e-5, atol=1e-5)


@cuda
def test_100_steps_close():
    u0, v0 = initial_condition(100)
    s = Sim(u0, v0, P)
    s.step(100)
    u, v = u0, v0
    for _ in range(100):
        u, v = torch_step(u, v, P)
    assert (s.u - u).abs().max() < 1e-4 and (s.v - v).abs().max() < 1e-4


@cuda
@pytest.mark.parametrize("cfg", [FP32, PrecisionConfig(torch.float16, torch.float32, True, 1)])
def test_graph_equals_eager(cfg):
    u0, v0 = initial_condition(130)
    for n in (73, 20, 41, 5):
        a = Sim(u0, v0, P, cfg)
        a.step(n)
        a.step(n)  # exercises odd/even buffer position
        b = Sim(u0, v0, P, cfg)
        for _ in range(2 * n):
            b._step_once()
        assert torch.equal(a.u, b.u) and torch.equal(a.v, b.v)


@cuda
def test_fp16_storage_and_compute():
    u, v = rand_fields(200)
    for cfg in ALL_CONFIGS:
        s = Sim(u, v, P, cfg)
        s.step(3)
        assert s.u.dtype == cfg.u_dtype and s.v.dtype == cfg.v_dtype
        assert torch.isfinite(s.u.float()).all()
    assert len(ALL_CONFIGS) == 16 and len({c.name() for c in ALL_CONFIGS}) == 16
    # fp16 math is real: fp32 storage, differing compute
    a = tri(u, v, PrecisionConfig(compute_f32=True))
    b = tri(u, v, PrecisionConfig(compute_f32=False))
    assert not torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    assert (a[0] - b[0]).abs().max() < 1e-2  # but still close


@cuda
def test_neumann_uniform():
    p = dataclasses.replace(P, k=0.0, eps0=0.0, mu1=0.0)  # no reaction in u, v constant
    u = torch.full((100, 100), 0.37, device="cuda"); v = torch.zeros_like(u)
    uo, _ = tri(u, v, p=p)
    assert torch.equal(uo, u)
    ur, _ = torch_step(u, v, p)
    assert torch.equal(ur, u)
    # no flux: total mass of u conserved under pure diffusion
    u = rand_fields(100)[0]
    uo, _ = tri(u, v, p=p)
    torch.testing.assert_close(uo.sum(), u.sum(), rtol=1e-5, atol=1e-2)


@cuda
def test_block_sizes_identical():
    u, v = rand_fields(300)
    ref = tri(u, v)
    for blk in (32, 16, (8, 128), (4, 64), (1, 256)):
        o = tri(u, v, block=blk)
        assert torch.equal(o[0], ref[0]) and torch.equal(o[1], ref[1]), blk
    o = tri(u, v, block=32, num_warps=2)
    assert torch.equal(o[0], ref[0])
