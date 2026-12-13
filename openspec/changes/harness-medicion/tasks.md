# Tasks

## 1. Harness

- [ ] 1.1 Copiar `harness/classic.py` y `harness/bench.py` sin cambios; verificar con `diff` que son idénticos (incluida la línea `self._step_once = step_once`) y que `import harness.bench, harness.classic` funciona en la Mac
- [ ] 1.2 Copiar `tests/test_harness.py` con el import de Triton vía `sims._triton` y verificar con `diff` que es el único cambio y que en la Mac se recolecta sin errores
- [ ] 1.3 Escribir `tests/test_graphrunner.py` (regresión del arreglo: estado vivo vía weakref) y verificar en la Mac que se recolecta (se saltea sin CUDA)

## 2. Verificación en la GPU

- [ ] 2.1 Correr `python -m pytest -q` en la PC (`~/kernelcop/.venv`, `flock /tmp/gpu.lock`) y verificar que pasan todos los tests

## Workflow follow-up

- Validar con `openspec validate harness-medicion --strict`, archivar y hacer push.
