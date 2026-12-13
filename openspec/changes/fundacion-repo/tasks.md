# Tasks

## 1. Reglas de versionado

- [x] 1.1 Crear `.gitignore` con las reglas de `../kernelcop` más `.DS_Store`, y verificar con `git check-ignore` que `.venv/`, `__pycache__/`, `.pytest_cache/`, `results/x.pt` y `results/cache/` quedan ignorados

## 2. Dependencias

- [ ] 2.1 Crear `requirements.txt` con las versiones del `pip freeze` del venv real de la PC (marcadores de plataforma para triton, cupy y torch cu124) y verificar que coincide con la salida de `pip freeze` de `~/kernelcop/.venv`
- [ ] 2.2 Crear `.venv` en la Mac con Python 3.12, instalar `requirements.txt` y verificar que `import torch, numpy, scipy, matplotlib, pytest` funciona

## 3. Estructura de carpetas

- [ ] 3.1 Crear `sims/__init__.py` y `harness/__init__.py` (vacíos, como en el original), `conftest.py` en la raíz y `.gitkeep` en `tests/`, `experiments/`, `results/`, `figures/`, `export/`; verificar que `python -c "import sims, harness"` funciona desde la raíz
- [ ] 3.2 Copiar `../kernelcop/test_triton.py` como `check_triton.py` y verificar que `python -m pytest -q` en la Mac no lo recolecta

## 4. README inicial

- [ ] 4.1 Escribir `README.md` inicial (qué es KernelCop, estado de la migración, instalación en PC y Mac) y verificar que los comandos de instalación documentados son los que se usaron en 2.2

## Workflow follow-up

- Validar el cambio con `openspec validate fundacion-repo`.
- Archivar el cambio con `openspec archive fundacion-repo` y hacer push.
