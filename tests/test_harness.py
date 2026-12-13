import pytest
import torch
from sims._triton import triton, tl

from harness.classic import classic_check, one_step_test
from harness import bench as B

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


def test_classic_pass_fp16():
    u = torch.rand(64, 64, device="cuda"); v = torch.rand(64, 64, device="cuda")
    r = classic_check((u.half(), v.half()), (u, v))
    assert r["passed"]


def test_classic_fail_perturbed():
    u = torch.rand(64, 64, device="cuda") + 1; v = torch.rand(64, 64, device="cuda") + 1
    r = classic_check((u * 1.05, v), (u, v))
    assert not r["passed"]
    assert not r["per_tensor"][0]["passed"] and r["per_tensor"][1]["passed"]
    assert r["per_tensor"][0]["frac_violating"] > 0.9


def test_one_step_test():
    mk = lambda g: (torch.rand(32, 32, device="cuda", generator=g),) * 2
    ref = lambda u, v: (0.5 * u, v)
    assert one_step_test(lambda u, v: (0.5 * u.half(), v), ref, mk)["passed"]
    assert not one_step_test(lambda u, v: (0.6 * u, v), ref, mk)["passed"]


@triton.jit
def _avg(i_ptr, o_ptr, n, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(i_ptr + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(i_ptr + (offs + 1) % n, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + offs, (0.5 * (a + b)).to(o_ptr.dtype.element_ty), mask=m)


def make_pingpong(N, dtype):
    st = dict(a=torch.rand(N * N, device="cuda").to(dtype),
              b=torch.empty(N * N, dtype=dtype, device="cuda"))
    n = N * N

    def step_once():
        _avg[(triton.cdiv(n, 1024),)](st["a"], st["b"], n, N, BLOCK=1024)
        st["a"], st["b"] = st["b"], st["a"]
    return st, step_once


def test_graph_equals_eager():
    N = 128
    torch.manual_seed(0)
    x0 = torch.rand(N * N, device="cuda")
    st, step = make_pingpong(N, torch.float32)
    st["a"].copy_(x0)
    eager_ref = x0.clone()
    for _ in range(10):
        eager_ref = 0.5 * (eager_ref + torch.roll(eager_ref, -1))
    # warm up compile on a throwaway, then capture on fresh state
    _, s2 = make_pingpong(N, torch.float32); s2()
    s2()
    gr = B.GraphRunner(step, 10, warmup_iters=0)
    gr.replay(); torch.cuda.synchronize()
    assert torch.allclose(st["a"], eager_ref, atol=1e-5)
    gr.replay(); torch.cuda.synchronize()  # continue: 20 steps total
    for _ in range(10):
        eager_ref = 0.5 * (eager_ref + torch.roll(eager_ref, -1))
    assert torch.allclose(st["a"], eager_ref, atol=1e-5)
    with pytest.raises(ValueError):
        B.GraphRunner(step, 3)


def test_bench_sane():
    x = torch.rand(1 << 20, device="cuda")
    r = B.bench(lambda: x.mul_(1.0), warmup=3, reps=10)
    assert 0 < r["p10"] <= r["median_ms"] <= r["p90"] < 100 and len(r["all"]) == 10


def test_bandwidth_plausible():
    bw = B.measure_peak_bandwidth()
    print("peak GB/s", bw)
    assert 250 < bw < 460


def test_floor_math():
    assert abs(B.bandwidth_floor_ms(2048, 16, 400) - 16 * 2048**2 / 400e9 * 1e3) < 1e-12


def test_toy_fp32_vs_fp16_speedup(capsys):
    N = 2048
    bw = B.measure_peak_bandwidth()
    res = {}
    for name, dt, bpc in (("fp32", torch.float32, 8), ("fp16", torch.float16, 4)):
        holder = {}

        def mk(dt=dt):
            st, step = make_pingpong(N, dt)
            holder["step"] = step
            return st
        res[name] = B.bench_candidate(
            mk, lambda st: holder["step"], lambda st, n: bool(torch.isfinite(st["a"].float()).all()),
            N=N, bytes_per_cell=bpc, n_steps=50, bw_GBps=bw)
    sp = res["fp32"]["ms_per_step"] / res["fp16"]["ms_per_step"]
    with capsys.disabled():
        print(f"\nTOY bw={bw:.0f} GB/s fp32={res['fp32']['ms_per_step']:.4f} ms "
              f"fp16={res['fp16']['ms_per_step']:.4f} ms speedup={sp:.2f}x "
              f"floors={res['fp32']['floor_ms']:.4f}/{res['fp16']['floor_ms']:.4f} "
              f"faster_than_floor={res['fp32']['faster_than_floor']},{res['fp16']['faster_than_floor']}")
    assert all(r["valid"] for r in res.values())
    assert 1.6 < sp < 2.3


@pytest.mark.parametrize("N", [2048, 512])
def test_graph_vs_eager_overhead(N, capsys):
    st, step = make_pingpong(N, torch.float32)
    r = B.bench_steps(step, n_steps=100, reps=15)
    with capsys.disabled():
        print(f"\nN={N} eager={r['eager_ms_per_step']*1e3:.1f} us/step "
              f"graph={r['graph_ms_per_step']*1e3:.1f} us/step")
    assert r["graph_ms_per_step"] > 0 and r["eager_ms_per_step"] > 0
