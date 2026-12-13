# Proposal

## Why

Guardar v en fp16 con redondeo al más cercano introduce un sesgo (≈5 singularidades menos en el régimen de ruptura) y
deja a esa variante en el límite del ECT. La sección 9 de RESULTS.md prueba técnicas para guardar v en fp16 sin cambiar
la dinámica; dos de ellas (redondeo estocástico y suma compensada con residuo de 8 bits) pasan KernelCop y el árbitro
con 20 corridas y superan el 1.18× de partida.

## What Changes

- `sims/fp16_tricks.py`: kernel Triton aparte con u fp16 y cómputo fp32, y seis modos de almacenamiento de v: `rn`,
  `sr`, `scaled`, `nullcline`, `kahan16`, `kahan8`; codificación y decodificación de v (`encode_v`, `decode_v`);
  `TrickSim` (doble buffer y CUDA Graph, backend Triton o CUDA vec2 para rn, sr y kahan8). Único cambio: import de
  Triton vía `sims._triton`.
- La parte CUDA (`ap_trick_vec2`, `cuda_trick_step`) ya llegó con el bloque g; acá se ejercita.
- `tests/test_fp16_tricks.py`, copiado tal cual.
- `experiments/fp16_tricks.py`, `experiments/fp16_tricks_cuda.py` y sus resultados (`results/fp16_tricks*.json`,
  `results/log_fp16_tricks*.txt`).
- Test nuevo de trazabilidad de las cifras de la sección 9.

## Capabilities

### New Capabilities
- `almacenamiento-fp16`: modos de guardar v en fp16 (incluidos redondeo estocástico y suma compensada) con cómputo
  fp32, en Triton y CUDA.

### Modified Capabilities

## Impact

- `ect.run` con backends `trick:<modo>` y `cudatrick:<modo>` (bloque d) pasa a funcionar.
- No cambia ninguna configuración de las secciones 1–8. Verificación en la PC.
