# Proposal

## Why

El ECT dice si un candidato es indistinguible de la referencia fp32, pero no si la referencia fp32 es correcta. El
árbitro fp64 (mismo kernel con almacenamiento y cómputo fp64, mismo dt) da una verdad independiente: los veredictos de
KernelCop se contrastan contra bandas construidas con 30 corridas fp64 (RESULTS.md, secciones 5 y 6).

## What Changes

- El modo fp64 del kernel (`FP64`, `compute_f64`) ya llegó con el bloque b; acá se cubre con tests propios.
- `experiments/run_arbiter.py`: corre N corridas fp64 por régimen y guarda `results/runs_fp64_a{a}.pt` (no se
  versiona).
- `experiments/analyze_arbiter.py`: bandas sobre las corridas fp64, veredicto de la referencia fp32, del holdout
  (grupos disjuntos de 5) y de los candidatos; escribe `results/arbiter.json`.
- Resultados livianos del árbitro: `results/arbiter.json`, `results/log_fp64.txt`, `results/log_arbiter.txt`.
- Tests nuevos: kernel fp64 contra una referencia fp64 escrita en el test (GPU), y consistencia de
  `results/arbiter.json` con las cifras de RESULTS.md sección 5 (CPU).

## Capabilities

### New Capabilities
- `arbitro-fp64`: referencia de verdad en fp64 para juzgar candidatos y la propia referencia fp32 con la misma regla
  de bandas del ECT.

### Modified Capabilities

## Impact

- Archivos nuevos en `experiments/`, `results/` y `tests/`. No cambia código existente.
- `analyze_arbiter.py` necesita los `.pt` de corridas, que no se versionan; los scripts quedan para reproducir, no se
  re-corren (los resultados ya están medidos).
