# Tasks

## 1. Copia

- [x] 1.1 Copiar los 17 scripts restantes de `experiments/`; verificar con `cmp` y `py_compile`
- [x] 1.2 Copiar los resultados livianos restantes de `results/` (sin `.pt` ni `cache/`); verificar con `cmp` y con `git status` que no entra ningún `.pt`
- [ ] 1.3 Copiar `figures/` (6 PNG); verificar con `cmp`
- [ ] 1.4 Copiar `export/` (README, CSV, NPY, `_checks.json`); verificar con `cmp` y tamaños
- [ ] 1.5 Copiar `RESULTS.md` y `SPEC.md`; verificar con `cmp` y que las rutas que cita RESULTS.md existen en el repo

## 2. Trazabilidad

- [ ] 2.1 Escribir `tests/test_resultados_exportados.py` y verificar que pasa en la Mac junto con la suite completa

## Workflow follow-up

- Validar con `openspec validate experimentos-resultados --strict`, archivar y hacer push.
