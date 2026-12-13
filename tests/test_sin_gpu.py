"""Tests que corren sin GPU: import opcional de Triton y partes de la simulación que no usan kernels.

No vienen de ../kernelcop/tests: cubren lo que se agregó para poder importar el proyecto en una máquina sin Triton.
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

