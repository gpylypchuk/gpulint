import pytest
import torch

cupy = pytest.importorskip("cupy")
import ect
from sims.aliev_panfilov import ALL_CONFIGS, FP32, Sim, initial_condition, torch_step, triton_step
from sims.aliev_panfilov_cuda import VARIANTS, cuda_step

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
P = ect.params(0.10)


def fields(N=256, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(N, N, device="cuda", generator=g), 0.5 * torch.rand(N, N, device="cuda", generator=g)


def step(fn, u, v, cfg, p=P, **kw):
    ui, vi = u.to(cfg.u_dtype).contiguous(), v.to(cfg.v_dtype).contiguous()
    uo, vo = torch.empty_like(ui), torch.empty_like(vi)
    fn(ui, vi, uo, vo, p, cfg, **kw)
    return uo.float(), vo.float()


@cuda
def test_200_steps_fp32_matches_triton():
    u0, v0 = initial_condition(512, seed=3, noise=1e-3)
    a = Sim(u0, v0, P, backend="triton", chunk=10)
    b = Sim(u0, v0, P, backend="cuda", chunk=10)
    a.step(200); b.step(200)
    assert float((a.u - b.u).abs().max()) < 1e-6 and float((a.v - b.v).abs().max()) < 1e-6


@cuda
@pytest.mark.parametrize("cfg", ALL_CONFIGS, ids=lambda c: c.name())
def test_one_step_all_configs_close_to_triton(cfg):
    u, v = fields()
    t = step(triton_step, u, v, cfg)
    c = step(cuda_step, u, v, cfg)
    tol = 1e-6 if cfg.compute_f32 else 2e-3   # cómputo fp16: hasta 1 ulp de fp16 por distinta contracción FMA
    assert max(float((t[0] - c[0]).abs().max()), float((t[1] - c[1]).abs().max())) <= tol


@cuda
@pytest.mark.parametrize("cfg", ALL_CONFIGS, ids=lambda c: c.name())
def test_variants_bitwise_equal(cfg):
    u, v = fields(N=130)   # N no múltiplo del bloque: prueba bordes y máscaras
    ref = step(cuda_step, u, v, cfg, variant="naive")
    for var in VARIANTS[1:]:
        out = step(cuda_step, u, v, cfg, variant=var)
        assert torch.equal(ref[0], out[0]) and torch.equal(ref[1], out[1]), var


@cuda
def test_neumann_and_matches_torch_reference():
    u, v = fields(N=64)
    ur, vr = torch_step(u, v, P)
    c = step(cuda_step, u, v, FP32)
    assert float((c[0] - ur).abs().max()) < 1e-5 and float((c[1] - vr).abs().max()) < 1e-5


@cuda
def test_bug_and_dt2_reach_the_kernel():
    u, v = fields(N=64)
    base = step(cuda_step, u, v, FP32)
    bug = step(cuda_step, u, v, FP32, p=ect.cand_params(0.10, "eps0"))
    assert not torch.equal(base[1], bug[1]) and torch.equal(base[0], bug[0])   # ε0 solo entra en v
    dt2 = [c for c in ALL_CONFIGS if c.name() == "u32-v32-c32-dt2"][0]
    t = step(triton_step, u, v, dt2)
    c = step(cuda_step, u, v, dt2)
    assert float((t[0] - c[0]).abs().max()) < 1e-6


@cuda
def test_graph_equals_eager():
    u0, v0 = initial_condition(128, seed=1, noise=1e-3)
    a = Sim(u0, v0, P, backend="cuda", chunk=10)
    b = Sim(u0, v0, P, backend="cuda", chunk=10)
    a.step(100)                       # usa el CUDA Graph
    for _ in range(100):
        b._step_once()                # eager
    assert torch.equal(a.u, b.u) and torch.equal(a.v, b.v)


@cuda
def test_capture_with_fresh_tensors():
    """Tensores que se ven por primera vez durante la captura del grafo (sin warmup)."""
    from harness.bench import GraphRunner
    u0, v0 = initial_condition(128, seed=1, noise=1e-3)
    st = dict(cur=0, bu=[u0.clone(), torch.empty_like(u0)], bv=[v0.clone(), torch.empty_like(v0)])

    def so():
        i, o = st["cur"], 1 - st["cur"]
        cuda_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], P, FP32)
        st["cur"] = o
    g = GraphRunner(so, 10, warmup_iters=0)
    g.replay(); torch.cuda.synchronize()
    ref = Sim(u0, v0, P, backend="cuda", chunk=10)
    for _ in range(10):
        ref._step_once()
    assert torch.equal(st["bu"][0], ref.u)
