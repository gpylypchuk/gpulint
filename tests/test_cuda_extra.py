"""Tests extra del backend CUDA. No viene de los tests del repo de desarrollo original.

CPU: las cifras de RESULTS.md sección 8 salen de results/cuda_backend.json.
CuPy + GPU: el backend CUDA rechaza fp64 (el árbitro usa Triton).
"""
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_cuda_backend_json_respalda_results_md():
    d = json.loads((ROOT / "results" / "cuda_backend.json").read_text())
    final = {(r["cfg"], r["impl"]): r for r in d["final"]}
    base = final[("u32-v32-c32-dt1", "cuda-naive-256x1")]["us_med"]
    mixed = final[("u16-v32-c32-dt1", "cuda-vec2-32x8")]["us_med"]
    assert round(base, 1) == 172.7 and round(mixed, 1) == 130.3
    assert round(base / mixed, 2) == 1.33
    assert round(final[("u32-v32-c32-dt1", "triton")]["us_med"], 1) == 184.9
    assert all(r["valid"] for r in d["final"])
    for var in ("naive", "vec2", "smem"):
        val = d["validation_200_steps"][var]
        assert f"{val['u']:.1e}" == "6.0e-08" and f"{val['v']:.1e}" == "2.4e-07"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_cuda_rechaza_fp64():
    pytest.importorskip("cupy")
    from sims.aliev_panfilov import APParams, FP64
    from sims.aliev_panfilov_cuda import cuda_step
    u = torch.zeros(8, 8, device="cuda", dtype=torch.float64)
    with pytest.raises(ValueError, match="fp64"):
        cuda_step(u, u.clone(), u.clone(), u.clone(), APParams(), FP64)
