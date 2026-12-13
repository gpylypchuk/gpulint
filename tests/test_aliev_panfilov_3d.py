"""Exploratorio 3D: un paso del kernel Triton fp32 contra la referencia PyTorch."""
import pytest
import torch

from sims._triton import HAS_TRITON

pytestmark = pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="necesita GPU + Triton")


@pytest.mark.parametrize("N", [17, 64])
def test_un_paso_fp32_vs_torch(N):
    import ect
    from sims.aliev_panfilov_3d import torch_step_3d, triton_step_3d
    p = ect.params(0.10)
    g = torch.Generator(device="cuda").manual_seed(0)
    u = torch.rand(N, N, N, device="cuda", generator=g) * 1.2 - 0.1
    v = torch.rand(N, N, N, device="cuda", generator=g) * 2.0
    ur, vr = torch_step_3d(u, v, p)
    uo, vo = torch.empty_like(u), torch.empty_like(v)
    triton_step_3d(u, v, uo, vo, p)
    torch.testing.assert_close(uo, ur, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(vo, vr, rtol=1e-5, atol=1e-6)


def test_ci_3d_es_la_2d_extendida():
    from sims.aliev_panfilov import initial_condition
    from sims.aliev_panfilov_3d import initial_condition_3d
    from sims.aliev_panfilov_3d import broken_front_phys
    u, v = initial_condition_3d(32, kind="frac")
    u2, v2 = initial_condition(32)
    assert torch.equal(u[7], u2) and torch.equal(v[31], v2)
    # a N=512 la versión con anchos físicos es la CI 2D
    for a, b in zip(broken_front_phys(512), initial_condition(512)):
        assert torch.equal(a, b)
