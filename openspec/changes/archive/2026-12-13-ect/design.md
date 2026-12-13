# Design

## Context

Ver proposal.md. `ect.py` vive en la raíz y se importa como `import ect` desde experimentos, CLI y tests. `run()`
usa `torch.cuda.synchronize()` y `initial_condition` con device CUDA, así que solo corre con GPU; las bandas y el
veredicto son numpy puro.

## Goals / Non-Goals

**Goals:**
- Copia fiel de `ect.py`: constantes calibradas, regla de bandas y veredicto sin cambios.
- Tests para un módulo que en el original no tenía tests directos.

**Non-Goals:**
- Los scripts que construyen el ensamble y el holdout (`experiments/run_ect*.py`, `analyze_*.py`): bloque k. El
  holdout es la misma función `verdict` aplicada a grupos de 5 corridas nuevas.
- Re-correr el ECT completo: los resultados ya están medidos.

## Decisions

- **Limpiezas:** se quitan los imports sin uso `json` y `asdict`. El docstring del módulo decía que el piso de las
  bandas era "necesario"; en los resultados se usa `floor_rel=0` (RESULTS.md, sección 2.2), así que se corrige para
  decir que es opcional y que el ruido por defecto es 1e-7 (la sección 6 usa 1e-3).
- **Tests nuevos (`tests/test_ect.py`):**
  - CPU: bandas sin piso contra el cálculo directo con numpy, banda degenerada con piso, veredicto 1/5 y 2/5,
    corrida no finita, holdout 20 → 4 grupos, W1 leave-one-out, parámetros del bug.
  - GPU: una corrida real a N=64 (mismo protocolo en tiempo, grilla chica) que verifica 100 conteos, frecuencia
    finita, tamaño de la muestra y que dt×2 da la mitad de pasos. Se marca con `skipif` sin CUDA.
  - Alternativa descartada: un test de regresión contra las bandas guardadas en `export/ect_bands.csv`. Esos datos
    llegan en el bloque k; ese test va con ellos.

## Risks / Trade-offs

- [Una corrida de GPU a N=64 tarda segundos: 150 000 pasos] → aceptable en la PC; con CUDA Graphs el costo por paso
  a N=64 es chico. Las dos corridas (dt×1 y dt×2) tardan pocos segundos.
