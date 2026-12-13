# Design

## Context

Ver proposal.md. `FP64 = PrecisionConfig(float64, float64, True, 1, compute_f64=True)` está en
`sims/aliev_panfilov.py` (bloque b). El backend CUDA no implementa fp64; el árbitro siempre usa Triton. Los scripts
del árbitro leen y escriben `.pt` en `results/`, que no se versionan.

## Goals / Non-Goals

**Goals:**
- Migrar los scripts del árbitro y sus resultados livianos sin cambios.
- Tests que cubran el modo fp64 (el original no tenía) y la trazabilidad de las cifras.

**Non-Goals:**
- Re-correr el árbitro (30 corridas × 2 regímenes, ~12 s por corrida).
- El árbitro con ruido 1e-3 (`run_ect_noise.py`, sección 6) y el árbitro dentro del CLI: bloques k y j.

## Decisions

- **Scripts y resultados del árbitro en este bloque**, el resto de experimentos en el k: así cada resultado queda
  junto al script que lo produce. Se copian byte a byte.
- **Oráculo fp64 en el test:** `torch_step` convierte a fp32, así que no sirve para fp64. El test evalúa la misma
  ecuación en fp64 con padding replicado (copia literal de las fórmulas de `torch_step`, sin `.float()`).
- **Test de trazabilidad** (CPU): lee `results/arbiter.json` y verifica las cifras de RESULTS.md sección 5
  (68.96 ± 5.55, f_dom 0.03549 ± 0.00089) y los veredictos de a=0.10 (pasan PyTorch fp32, u fp16 + v fp32 y dt×2;
  fallan v fp16, todo fp16 y el bug).

## Risks / Trade-offs

- [Los scripts no se pueden ejecutar sin los `.pt`] → se verifica que compilan (`py_compile`) y se documenta en el
  docstring de cada uno de dónde salen sus entradas (ya lo dicen).
