"""Las cifras de RESULTS.md sección 9 salen de results/fp16_tricks*.json. No viene de los tests del repo de desarrollo original (CPU)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def test_controles_triton():
    d = load("fp16_tricks.json")
    assert d["rn_vs_triton_u16v16c32_bitwise"] is True
    sr = d["sr_unbiased"]["1.000244140625"]
    assert sr["rn"] == 1.0 and sr["distinct"] == 2 and f"{sr['mean_sr']:.8f}" == "1.00024437"
    err = d["codec_max_err"]
    assert all(f"{err[m]:.1e}" == "9.8e-04" for m in ("rn", "scaled", "nullcline"))
    assert f"{err['kahan16']:.1e}" == "2.4e-07" and f"{err['kahan8']:.1e}" == "4.8e-06"
    assert all(c["passed"] for c in d["classic"]) and len(d["classic"]) == 18   # 6 modos x 3 estados


def test_benchmark_y_veredictos_cuda():
    d = load("fp16_tricks_cuda.json")
    b = {r["kind"]: r for r in d["bench"]["results"]}
    assert round(b["cuda:u32-v32-c32-dt1-naive"]["us_med"], 1) == 173.1
    assert round(b["cudatrick:kahan8"]["speedup_vs_cuda_fp32"], 2) == 1.47
    assert round(b["cudatrick:sr"]["speedup_vs_cuda_fp32"], 2) == 1.61
    assert b["cudatrick:sr"]["max_err_vs_torch"] > 0.1 > b["cudatrick:kahan8"]["max_err_vs_torch"]
    for mode, kc_fail in (("sr", 0), ("kahan8", 1)):
        kc, arb = d["ect"][mode]["kernelcop"], d["ect"][mode]["arbiter"]
        assert kc["passed"] and arb["passed"] and kc["n_runs"] == arb["n_runs"] == 20
        assert kc["n_groups"] == 4 and kc["groups_failed"] == 0 and kc["n_fail"] == kc_fail and arb["n_fail"] == 0
