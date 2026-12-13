# Design

## Context

Ver proposal.md. Los scripts y resultados del árbitro (bloque f), backend CUDA (g), fp16 correcto (h) y Monte Carlo
(i) ya están migrados junto a su código. Este bloque trae el resto. Casi todos los scripts leen `.pt` de `results/`
que no se versionan, así que se pueden leer y compilar pero no re-ejecutar desde un clon.

## Goals / Non-Goals

**Goals:**
- Copia byte a byte de scripts, resultados, figuras, `export/`, RESULTS.md y SPEC.md.
- Un test que demuestre que el código migrado reproduce las bandas y los veredictos publicados a partir de los datos
  exportados.

**Non-Goals:**
- Re-correr experimentos o regenerar figuras.
- Editar RESULTS.md: es el informe medido tal como quedó; el README (bloque l) resume y aclara.

## Decisions

- **SPEC.md entra** aunque no estaba en la lista del bloque: lo citan RESULTS.md, `export/README.md` y docstrings
  (`harness/bench.py`, `ect.py`, `sims/*`). Se copia sin cambios (sin el bit de ejecutable, que no aplica a un .md).
- **Commits separados** por tipo: scripts; resultados; figuras; export; informes; test.
- **Test de regresión (`tests/test_resultados_exportados.py`, CPU):** bandas ECT fp32 y fp64 desde
  `export/ect_runs.csv` contra `export/ect_bands.csv`; invariantes fuera de banda por corrida; veredicto y conteo por
  candidato contra `export/verdicts.csv` (holdout en 4 grupos de 5); bandas MC desde `export/mc_runs.csv` contra
  `results/mc.json`; y que ningún archivo versionado es `.pt` ni pesa más de 2 MB. El CSV redondea a ~9 cifras, de
  ahí la tolerancia relativa de 1e-5 (en el prototipo la diferencia máxima fue 1.6e-6).

## Risks / Trade-offs

- [Un valor redondeado en el CSV podría cruzar un límite de banda] → se comprobó con un prototipo: los invariantes
  fuera de banda coinciden en todas las corridas.
