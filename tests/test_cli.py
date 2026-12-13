"""CLI de punta a punta. No viene de ../kernelcop/tests.

CPU: la ayuda. GPU: `check` en el dominio Monte Carlo (la referencia se arma en ~1 s); los veredictos esperados son los
de RESULTS.md ("CLI de demo"): bug:ito falla KernelCop y el árbitro, fp32 pasa los dos.
"""
import pytest
import torch

from kernelcop.__main__ import main


def test_ayuda(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "check" in out and "search" in out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
@pytest.mark.parametrize("cand, code", [("bug:ito", 1), ("fp32", 0)])
def test_check_mc_punta_a_punta(cand, code, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)          # main() cambia a la raíz del repo; monkeypatch restaura el directorio
    assert main(["check", cand, "--dominio", "mc"]) == code
    out = capsys.readouterr().out
    assert "Test clásico" in out and "Árbitro" in out
