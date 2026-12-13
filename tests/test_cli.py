"""CLI de punta a punta. No viene de los tests del repo de desarrollo original.

CPU: la ayuda. GPU: `check` en el dominio Monte Carlo (la referencia se arma en ~1 s); los veredictos esperados son los
de RESULTS.md ("CLI de demo"): bug:ito falla GPULint y el árbitro, fp32 pasa los dos.
"""
import pytest
import torch

from gpulint.__main__ import main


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


def test_banda_recortada_a_cero_solo_en_pantalla():
    import ect
    from gpulint.cardiac import band_text
    b = ect.Bands(lo=dict(ps_mean=-14.2, ps_max=-3.0, f_dom=-0.001, w1=-0.29),
                  hi=dict(ps_mean=1494.0, ps_max=2109.0, f_dom=0.0645, w1=0.44))
    assert band_text(b, "w1") == "[0, 0.44]"
    assert band_text(b, "ps_mean") == "[0, 1494]" and band_text(b, "ps_max") == "[0, 2109]"
    assert band_text(b, "f_dom") == "[-0.001, 0.0645]"      # f_dom no se recorta
    assert b.lo["w1"] == -0.29                              # la banda real no cambia
    assert b.check(dict(ps_mean=0, ps_max=0, f_dom=0.03, w1=0.0)) == []
