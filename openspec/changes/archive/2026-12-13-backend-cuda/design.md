# Design

## Context

Ver proposal.md. En la PC no hay `nvcc`; CuPy compila con NVRTC. Todos los usos de `sims.aliev_panfilov_cuda` son
perezosos (`Sim._step_once`, `TrickSim`) o están en scripts y tests de GPU; el test usa `pytest.importorskip("cupy")`.

## Goals / Non-Goals

**Goals:**
- Copia byte a byte del módulo, de su test, del experimento y de sus resultados.

**Non-Goals:**
- Hacer CuPy opcional al importar el módulo: no hace falta, porque nadie lo importa en la Mac.
- Separar el kernel de la sección 9: comparte `_SRC` y `_names` con el resto; separarlo cambiaría el módulo compilado.
- Re-correr el barrido o el ECT CUDA.

## Decisions

- **Sin cambios de código.** El módulo ya está limpio (imports usados, comentarios correctos).
- **Experimento y resultados en el bloque:** `experiments/cuda_backend.py`, `results/cuda_backend.json`,
  `results/log_cuda_backend.txt`. El script necesita `results/runs_noise1e-3_a0.10.pt` (no versionado) para el paso 3;
  no se re-corre.
- **Test de trazabilidad (CPU):** valida en `cuda_backend.json` la base CUDA fp32 (172.7 µs), CUDA vec2
  u fp16 + v fp32 (130.3 µs) y el 1.33× resultante, y que las tres variantes dan el mismo error de validación de 200
  pasos (6.0e-8 en u, 2.4e-7 en v).

## Risks / Trade-offs

- [La compilación NVRTC del módulo tarda la primera vez] → se cachea en el proceso (`_module`); los tests la pagan
  una vez.
