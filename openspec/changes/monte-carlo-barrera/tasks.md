# Tasks

## 1. Monte Carlo

- [x] 1.1 Copiar `sims/barrier_mc.py` con el import de Triton vía `sims._triton`; verificar con `diff` que es el único cambio y que se importa en la Mac
- [ ] 1.2 Copiar `experiments/mc_kernelcop.py`, `results/mc.json` y `results/log_mc.txt`; verificar con `cmp` y `py_compile`
- [ ] 1.3 Escribir `tests/test_barrier_mc.py` (árbitro, configuraciones y trazabilidad en CPU; kernel en GPU) y verificar que los de CPU pasan en la Mac

## 2. Verificación en la GPU

- [ ] 2.1 Correr `python -m pytest -q` en la PC y verificar que pasan todos los tests

## Workflow follow-up

- Validar con `openspec validate monte-carlo-barrera --strict`, archivar y hacer push.
