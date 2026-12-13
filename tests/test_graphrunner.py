"""Regresión del arreglo de GraphRunner (RESULTS.md, "Verificación del bug de GraphRunner").

GraphRunner tiene que guardar la función capturada: si no, el estado que ella cierra (los buffers) puede liberarse
mientras el grafo sigue escribiendo ahí. No viene de los tests del repo de desarrollo original.
"""
import gc
import weakref

import pytest
import torch

from harness import bench as B

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


def _build_without_state():
    """Arma un GraphRunner y descarta todas las referencias locales al estado."""
    st = dict(a=torch.rand(64 * 64, device="cuda"), b=torch.empty(64 * 64, device="cuda"))

    def step_once():
        torch.add(st["a"], 1.0, out=st["b"])
        st["a"], st["b"] = st["b"], st["a"]

    refs = [weakref.ref(st["a"]), weakref.ref(st["b"])]
    return B.GraphRunner(step_once, 4, warmup_iters=1), refs


def test_graphrunner_mantiene_vivo_el_estado():
    gr, refs = _build_without_state()
    gc.collect()
    assert all(r() is not None for r in refs)
    before = refs[0]().clone()
    gr.replay(); torch.cuda.synchronize()
    torch.testing.assert_close(refs[0](), before + 4.0)   # 4 pasos de +1, buffers en su posición inicial
    del gr
    gc.collect()
    assert all(r() is None for r in refs)                  # al soltar el grafo, el estado se libera
