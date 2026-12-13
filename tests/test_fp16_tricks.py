"""Sección 9: técnicas de almacenamiento fp16 (sims/fp16_tricks.py) y su versión CUDA vec2."""
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="sin GPU")
pytestmark = cuda

import ect
from sims.aliev_panfilov import ALL_CONFIGS, Sim, initial_condition, torch_step
from sims.fp16_tricks import MODES, TrickSim, encode_v, decode_v

C = {c.name(): c for c in ALL_CONFIGS}
P = ect.params(0.10)


def test_rn_equals_triton_u16v16c32():
    u0, v0 = initial_condition(128, seed=1, noise=1e-3)
    a = Sim(u0, v0, P, C["u16-v16-c32-dt1"], chunk=10); a.step(100)
    b = TrickSim(u0, v0, P, "rn"); b.step(100)
    assert torch.equal(a.u, b.u) and torch.equal(a.v.float(), b.v)


@pytest.mark.parametrize("mode", [m for m in MODES if m != "sr"])
def test_codec_roundtrip(mode):
    v = 2.5 * torch.rand(64, 64, device="cuda")
    u = torch.rand(64, 64, device="cuda").half()
    vs, aux = encode_v(v, u, P, mode)
    tol = {"kahan16": 1e-6, "kahan8": 1e-5}.get(mode, 1.1e-3)
    assert float((decode_v(vs, aux, u, P, mode) - v).abs().max()) < tol


@pytest.mark.parametrize("mode", ["kahan16", "kahan8"])
def test_compensated_close_to_u16v32(mode):
    """Con suma compensada, v queda ~fp32: 200 pasos cerca de u fp16 + v fp32."""
    u0, v0 = initial_condition(128, seed=2, noise=1e-3)
    a = Sim(u0, v0, P, C["u16-v32-c32-dt1"], chunk=10); a.step(200)
    b = TrickSim(u0, v0, P, mode); b.step(200)
    tol = {"kahan16": 1e-4, "kahan8": 5e-4}[mode]   # kahan8: ~18 bits efectivos (medido 1.8e-4)
    assert float((a.v.float() - b.v).abs().max()) < tol


@pytest.mark.parametrize("mode", ["rn", "sr", "kahan8"])
def test_cuda_matches_triton_one_step(mode):
    u0, v0 = initial_condition(128, seed=3, noise=1e-3)
    a = TrickSim(u0, v0, P, mode); b = TrickSim(u0, v0, P, mode, backend="cuda")
    a.step(2); b.step(2)
    assert torch.equal(a.u, b.u)
    assert float((a.v - b.v).abs().max()) <= 2e-3     # sr: el bit elegido puede diferir (FMA)


def test_one_step_vs_torch():
    u0, v0 = initial_condition(128, seed=4, noise=1e-3)
    ur, vr = torch_step(u0, v0, P)
    for m in MODES:
        for be in (("triton", "cuda") if m in ("rn", "sr", "kahan8") else ("triton",)):
            s = TrickSim(u0, v0, P, m, backend=be)
            s._step_once()
            assert float((s.u.float() - ur).abs().max()) < 1e-3
            assert float((s.v - vr).abs().max()) < 3e-3
