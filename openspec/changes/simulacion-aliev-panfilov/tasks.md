# Tasks

## 1. Import opcional de Triton

- [ ] 1.1 Crear `sims/_triton.py` (reexporta Triton si está; si no, stub que falla al lanzar) con `tests/test_sin_gpu.py`, y verificar que el test pasa en la Mac

## 2. Simulación

- [ ] 2.1 Copiar `sims/aliev_panfilov.py` cambiando solo los imports de Triton y las limpiezas de design.md; verificar con `diff` contra el original que no hay otros cambios y que el módulo se importa en la Mac
- [ ] 2.2 Copiar `tests/test_aliev_panfilov.py` y verificar que en la Mac se recolecta y se saltea (sin errores de recolección)

## 3. Verificación en la GPU

- [ ] 3.1 Clonar el repo en `/home/suipaya/wetboys` en la PC, correr `python -m pytest -q` con `~/kernelcop/.venv` bajo `flock /tmp/gpu.lock`, y verificar que pasan todos los tests

## Workflow follow-up

- Validar con `openspec validate simulacion-aliev-panfilov --strict`, archivar y hacer push.
