# Tasks

## 1. ECT

- [x] 1.1 Copiar `ect.py` con las limpiezas de design.md; verificar con `diff` que no hay otros cambios y que `import ect` funciona en la Mac
- [x] 1.2 Escribir `tests/test_ect.py` (bandas, veredicto 2 de 5, holdout, W1 leave-one-out, bug; corrida corta en GPU con skip sin CUDA) y verificar que los tests de CPU pasan en la Mac

## 2. Verificación en la GPU

- [ ] 2.1 Correr `python -m pytest -q` en la PC (`~/kernelcop/.venv`, `flock /tmp/gpu.lock`) y verificar que pasan todos los tests

## Workflow follow-up

- Validar con `openspec validate ect --strict`, archivar y hacer push.
