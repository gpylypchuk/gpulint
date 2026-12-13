# Proposal

## Why

Todo KernelCop se apoya en la simulación Aliev–Panfilov 2D: el test clásico, el ECT, el árbitro fp64 y el benchmark
corren sobre ella. Es el primer módulo que hay que migrar desde `../kernelcop/sims/aliev_panfilov.py`, con el mismo
kernel y los mismos parámetros, porque los resultados medidos dependen de ellos.

## What Changes

- `sims/aliev_panfilov.py`, copiado fielmente: parámetros del modelo (`APParams`), configuraciones de precisión
  (`PrecisionConfig`, las 16 de `ALL_CONFIGS`, `FP32` y el árbitro `FP64`), paso de referencia en PyTorch fp32
  (`torch_step`), kernel Triton parametrizado (`ap_step`, `triton_step`), estado con doble buffer y CUDA Graphs
  (`Sim`) y condiciones iniciales (`initial_condition`).
- `sims/_triton.py`: import opcional de Triton. Con Triton instalado expone los módulos reales; sin Triton (macOS) el
  módulo de simulación se importa igual y lanzar un kernel da un error claro.
- `tests/test_aliev_panfilov.py`, copiado de `../kernelcop/tests` (todos requieren GPU y se saltean sin CUDA).
- Un test nuevo, sin GPU, para el import opcional de Triton.

## Capabilities

### New Capabilities
- `simulacion-cardiaca`: integración del modelo Aliev–Panfilov 2D con precisión configurable por variable, bordes
  sin flujo, referencia PyTorch fp32, condiciones iniciales y ejecución con CUDA Graphs.

### Modified Capabilities

## Impact

- Código nuevo en `sims/` y `tests/`. El backend CUDA (`backend="cuda"`) de `Sim` importa
  `sims.aliev_panfilov_cuda`, que llega en el bloque g; hasta entonces ese backend no está disponible.
- Verificación en la PC con GPU (primer bloque con tests de GPU).
