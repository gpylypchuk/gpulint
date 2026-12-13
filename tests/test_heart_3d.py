"""Demo del corazón: un paso del kernel Triton con máscara contra la referencia PyTorch."""
import pytest
import torch

from sims._triton import HAS_TRITON

pytestmark = pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="necesita GPU + Triton")


def test_un_paso_con_mascara_vs_torch():
    import ect
    from sims.heart_3d import HeartGeom, heart_mask, torch_step_masked, triton_step_masked
    g = HeartGeom(N=64, h=2.0)  # misma forma, grilla chica
    m = heart_mask(g)
    assert 0.05 < m.float().mean() < 0.6
    p = ect.params(0.10)
    gen = torch.Generator(device="cuda").manual_seed(0)
    u = (torch.rand(m.shape, device="cuda", generator=gen) * 1.2 - 0.1) * m
    v = (torch.rand(m.shape, device="cuda", generator=gen) * 2.0) * m
    ur, vr = torch_step_masked(u, v, m, p)
    uo, vo = torch.zeros_like(u), torch.zeros_like(v)
    triton_step_masked(u, v, m.to(torch.uint8), uo, vo, p)
    torch.testing.assert_close(uo, ur, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(vo, vr, rtol=1e-5, atol=1e-6)
    assert float(uo[~m].abs().max()) == 0.0 and float(vo[~m].abs().max()) == 0.0
