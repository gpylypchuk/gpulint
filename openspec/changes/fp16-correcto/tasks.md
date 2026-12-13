# Tasks

## 1. fp16 correcto

- [x] 1.1 Copiar `sims/fp16_tricks.py` con el import de Triton vía `sims._triton`; verificar con `diff` que es el único cambio y que se importa en la Mac
- [x] 1.2 Copiar `tests/test_fp16_tricks.py` sin cambios y verificar en la Mac que se recolecta y se saltea
- [x] 1.3 Copiar `experiments/fp16_tricks.py`, `experiments/fp16_tricks_cuda.py`, `results/fp16_tricks.json`, `results/fp16_tricks_cuda.json`, `results/log_fp16_tricks.txt` y `results/log_fp16_tricks_cuda.txt`; verificar con `cmp` y `py_compile`
- [x] 1.4 Escribir `tests/test_fp16_resultados.py` (trazabilidad de la sección 9) y verificar que pasa en la Mac

## 2. Verificación en la GPU

- [ ] 2.1 Correr `python -m pytest -q` en la PC y verificar que pasan todos los tests

## Workflow follow-up

- Validar con `openspec validate fp16-correcto --strict`, archivar y hacer push.
