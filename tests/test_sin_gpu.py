"""Tests que corren sin GPU: import opcional de Triton y partes de la simulación que no usan kernels.

No viene de los tests del repo de desarrollo original: cubren lo que se agregó para poder importar el proyecto en una máquina sin Triton.
"""
import pytest
import torch

from sims._triton import HAS_TRITON, triton, tl


@pytest.mark.skipif(HAS_TRITON, reason="solo aplica sin Triton")
def test_stub_falla_al_lanzar():
    @triton.jit
    def kernel(x_ptr, BLOCK: tl.constexpr):
        pass

    with pytest.raises(RuntimeError, match="Triton no está instalado"):
        kernel[(1,)](None, BLOCK=1)
    with pytest.raises(RuntimeError, match="Triton no está instalado"):
        triton.cdiv(10, 3)


def test_simulacion_importa():
    from sims.aliev_panfilov import APParams, ALL_CONFIGS, FP32, FP64
    p = APParams()
    assert (p.k, p.a, p.b, p.eps0, p.mu1, p.mu2, p.D, p.h, p.dt) == (8.0, 0.15, 0.1, 0.01, 0.11, 0.3, 1.0, 1.0, 0.02)
    assert len(ALL_CONFIGS) == 16 and len({c.name() for c in ALL_CONFIGS}) == 16
    assert FP32.name() == "u32-v32-c32-dt1" and FP64.name() == "u64-v64-c64-dt1"


def test_condicion_inicial_cpu():
    from sims.aliev_panfilov import initial_condition
    u, v = initial_condition(100, device="cpu")
    assert set(u.unique().tolist()) == {0.0, 1.0} and set(v.unique().tolist()) == {0.0, 2.0}
    a = initial_condition(100, device="cpu", seed=3, noise=1e-3)
    b = initial_condition(100, device="cpu", seed=3, noise=1e-3)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
