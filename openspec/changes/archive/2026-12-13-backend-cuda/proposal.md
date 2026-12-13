# Proposal

## Why

La regla del proyecto es medir siempre contra el mejor kernel fp32 fusionado. El kernel Triton no satura el ancho de
banda en fp16 en la 2060; un backend CUDA C++ sí, y pasa a ser la base honesta (RESULTS.md, sección 8). Con él,
u fp16 + v fp32 llega a su techo teórico de 1.33× contra CUDA fp32.

## What Changes

- `sims/aliev_panfilov_cuda.py`, copiado tal cual: kernel CUDA C++ templado `<TU, TV, TC>` compilado con NVRTC vía
  CuPy (sin nvcc), variantes `naive`, `vec2` y `smem`, intercambio con torch por DLPack sin copias (vista por puntero
  durante la captura de un CUDA Graph) y lanzamientos en el stream actual de torch. Incluye también el kernel de la
  sección 9 (`ap_trick_vec2`, `cuda_trick_step`), que comparte el mismo módulo compilado; sus tests llegan en el
  bloque h.
- `tests/test_cuda_backend.py`, copiado tal cual (37 tests; se saltean sin CuPy o sin CUDA).
- `experiments/cuda_backend.py` y sus resultados `results/cuda_backend.json`, `results/log_cuda_backend.txt`.
- Test nuevo de trazabilidad de las cifras de la sección 8 contra `results/cuda_backend.json`.

## Capabilities

### New Capabilities
- `backend-cuda`: paso de Aliev–Panfilov en CUDA C++ con precisión configurable, intercambiable con el kernel Triton
  en la simulación, el ECT y el benchmark.

### Modified Capabilities

## Impact

- `Sim(backend="cuda")` y `ect.RunSpec(backend="cuda")` (bloques b y d) pasan a funcionar: importan este módulo de forma
  perezosa.
- Requiere `cupy-cuda12x` (solo Linux, ya en `requirements.txt`). Verificación en la PC.
