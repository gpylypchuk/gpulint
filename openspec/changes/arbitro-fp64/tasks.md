# Tasks

## 1. Árbitro

- [ ] 1.1 Copiar `experiments/run_arbiter.py` y `experiments/analyze_arbiter.py` sin cambios; verificar con `cmp` que son idénticos y que compilan con `py_compile`
- [ ] 1.2 Copiar `results/arbiter.json`, `results/log_fp64.txt` y `results/log_arbiter.txt`; verificar con `cmp` que son idénticos y que no entra ningún `.pt`
- [ ] 1.3 Escribir `tests/test_arbitro.py` (kernel fp64 contra oráculo fp64 en GPU; nombre y prioridad de fp64 y trazabilidad de `results/arbiter.json` en CPU) y verificar que los de CPU pasan en la Mac

## 2. Verificación en la GPU

- [ ] 2.1 Correr `python -m pytest -q` en la PC y verificar que pasan todos los tests

## Workflow follow-up

- Validar con `openspec validate arbitro-fp64 --strict`, archivar y hacer push.
