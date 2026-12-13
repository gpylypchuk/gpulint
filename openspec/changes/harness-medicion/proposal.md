# Proposal

## Why

Un proyecto antidoping necesita números propios impecables: el test clásico de un paso (el chequeo débil que KernelCop
muestra insuficiente) y un benchmark honesto (eventos CUDA, CUDA Graphs, mediana, validación con estado nuevo y piso
de ancho de banda). Todos los speedups de RESULTS.md salen de este harness.

## What Changes

- `harness/classic.py`: `classic_check` (allclose rtol=atol=1e-2 por tensor, con error máximo, error relativo,
  fracción de celdas que violan la tolerancia y finitud) y `one_step_test` (varios ensayos con entradas nuevas).
- `harness/bench.py`: `bench` (eventos CUDA, warmup, mediana y percentiles), `GraphRunner` (captura de n pasos en un
  CUDA Graph, n par), `bench_steps`, `bytes_per_cell`, `bandwidth_floor_ms`, `measure_peak_bandwidth` y
  `bench_candidate`. Incluye el arreglo de GraphRunner: guarda la función capturada para que el estado que ella cierra
  (los buffers) no se libere mientras el grafo sigue escribiendo ahí.
- `tests/test_harness.py`, copiado de `../kernelcop/tests`, con el import de Triton a través de `sims._triton`.
- Test nuevo de regresión del arreglo de GraphRunner.

## Capabilities

### New Capabilities
- `medicion-honesta`: test clásico de un paso y benchmark de GPU con CUDA Graphs, validación y piso físico.

### Modified Capabilities

## Impact

- Código nuevo en `harness/` y `tests/`. Lo usan los experimentos, el backend CUDA, fp16 correcto, Monte Carlo y el
  CLI.
- Los tests son todos de GPU; verificación en la PC (incluye un test de ancho de banda plausible para la 2060 Super).
