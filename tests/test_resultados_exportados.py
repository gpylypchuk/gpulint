"""Regresión: el código migrado reproduce, desde los datos de export/, las bandas y los veredictos publicados.

No viene de los tests del repo de desarrollo original y no usa GPU: recalcula con ect.make_bands / ect.verdict a partir de los invariantes
exportados (RESULTS.md sección 6 y sección 7) y compara con lo guardado.
"""
import csv
import json
import subprocess
from pathlib import Path

import pytest

import ect

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "export"
RTOL = 1e-5   # el CSV redondea a ~9 cifras


def read_csv(name):
    with open(EXPORT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def inv(r, w1col="w1"):
    return dict(ps_mean=float(r["ps_media"]), ps_max=float(r["ps_max"]), f_dom=float(r["f_dom"]), w1=float(r[w1col]))


@pytest.fixture(scope="module")
def runs():
    return read_csv("ect_runs.csv")


@pytest.fixture(scope="module")
def bands32(runs):
    return ect.make_bands([inv(r) for r in runs if r["candidato"] == "ref"])


def close(a, b):
    return abs(a - b) <= RTOL * max(abs(a), abs(b))


def test_bandas_ect_recalculadas(runs, bands32):
    saved = {(r["banda"], r["invariante"]): (float(r["lo"]), float(r["hi"])) for r in read_csv("ect_bands.csv")}
    b64 = ect.make_bands([inv(r, "w1_vs_fp64") for r in runs if r["candidato"] == "fp64"])
    for name, b in (("fp32_ref", bands32), ("fp64_arbitro", b64)):
        for k in ect.INVARIANTS:
            lo, hi = saved[(name, k)]
            assert close(b.lo[k], lo) and close(b.hi[k], hi), (name, k)


def test_invariantes_fuera_de_banda(runs, bands32):
    checked = 0
    for r in runs:
        if r["w1"] == "":          # corridas del árbitro: su W1 es contra el pool fp64
            continue
        assert ";".join(bands32.check(inv(r))) == r["fuera_banda_fp32"], (r["candidato"], r["semilla"])
        checked += 1
    assert checked == 150          # 30 ref + 20 holdout + 100 de candidatos


def test_veredictos_recalculados(runs, bands32):
    by_cand = {}
    for r in runs:
        by_cand.setdefault(r["candidato"], []).append(inv(r) if r["w1"] else None)
    verdicts = {r["candidato"]: r for r in read_csv("verdicts.csv")}
    assert len(verdicts) == 21
    for cand, v in verdicts.items():
        group = by_cand[cand]
        n_fail = sum(1 for g in group if bands32.check(g))
        if len(group) > ect.M_CAND:   # holdout: grupos disjuntos de 5
            passed = all(ect.verdict(group[i:i + 5], bands32)["passed"] for i in range(0, len(group), 5))
        else:
            passed = ect.verdict(group, bands32)["passed"]
        assert ("PASA" if passed else "FALLA") == v["kernelcop"], cand
        assert f"{n_fail}/{len(group)}" == v["kernelcop_fuera"], cand
    # algunas filas que cita RESULTS.md (sección 6)
    assert verdicts["cfg:u16-v16-c16-dt1"]["kernelcop"] == "FALLA" and verdicts["cfg:u16-v16-c16-dt1"]["kernelcop_fuera"] == "5/5"
    assert verdicts["cfg:u16-v32-c32-dt1"]["kernelcop_fuera"] == "1/5" and verdicts["holdout"]["kernelcop_fuera"] == "0/20"


def test_bandas_mc_recalculadas():
    ref = [dict(price=float(r["precio"]), ko_prob=float(r["prob_ko"])) for r in read_csv("mc_runs.csv")
           if r["candidato"] == "ref"]
    assert len(ref) == 30
    b = ect.make_bands(ref, keys=("price", "ko_prob"))
    saved = json.loads((ROOT / "results" / "mc.json").read_text())["bands"]
    for k in ("price", "ko_prob"):
        assert close(b.lo[k], saved[k][0]) and close(b.hi[k], saved[k][1]), k


def test_sin_artefactos_pesados():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert files, "no es un repo git"
    assert not [f for f in files if f.endswith(".pt") or f.startswith("results/cache/")]
    # videos/GIF de las demos (figures/): hasta 12 MB; el resto, hasta 2 MB
    limit = lambda f: 12 * 2**20 if f.startswith("figures/") and f.endswith((".mp4", ".gif")) else 2 * 2**20
    big = [f for f in files if (ROOT / f).is_file() and (ROOT / f).stat().st_size > limit(f)]
    assert not big, big
