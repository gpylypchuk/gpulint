# Tasks

## 1. Backend CUDA

- [ ] 1.1 Copiar `sims/aliev_panfilov_cuda.py` sin cambios y verificar con `cmp` que es idéntico y que compila con `py_compile`
- [ ] 1.2 Copiar `tests/test_cuda_backend.py` sin cambios y verificar en la Mac que se recolecta y se saltea (sin CuPy)
- [ ] 1.3 Copiar `experiments/cuda_backend.py`, `results/cuda_backend.json` y `results/log_cuda_backend.txt`; verificar con `cmp` y `py_compile`
- [ ] 1.4 Escribir `tests/test_cuda_extra.py` (trazabilidad de la sección 8 en CPU; rechazo de fp64 con CuPy) y verificar que el de CPU pasa en la Mac

## 2. Verificación en la GPU

- [ ] 2.1 Correr `python -m pytest -q` en la PC y verificar que pasan todos los tests (incluidos los 37 del backend CUDA)

## Workflow follow-up

- Validar con `openspec validate backend-cuda --strict`, archivar y hacer push.
