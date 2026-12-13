# Design

## Context

Ver proposal.md. `sims/fp16_tricks.py` importa Triton al cargarse y lo importa `ect.run` de forma perezosa. Los
experimentos de la sección 9 son scripts de GPU y leen `results/runs_noise1e-3_a0.10.pt` (no versionado).

## Goals / Non-Goals

**Goals:**
- Copia fiel del módulo, de su test, de los experimentos y de los resultados.

**Non-Goals:**
- Re-correr los ECT ni los benchmarks de la sección 9.
- Investigar por qué falla `nullcline`: RESULTS.md lo deja abierto y así se documenta.

## Decisions

- **Import de Triton vía `sims._triton`** en `sims/fp16_tricks.py`, como en el bloque b, para que se importe en la
  Mac. Es el único cambio (verificado con `diff`).
- **Experimentos byte a byte.** `experiments/fp16_tricks.py` importa `triton` directamente; solo corre en la GPU, así
  que se deja igual que el original.
- **Test de trazabilidad (CPU):** `rn` bit a bit igual a u16-v16-c32; media del SR para x = 1.000244140625; errores de
  codificación; benchmark CUDA (base 173.1 µs, kahan8 1.47×, sr 1.61×, error de sr > 0.1) y veredictos de 20 corridas
  de sr y kahan8 en CUDA.

## Risks / Trade-offs

- [El SR es determinista en (índice, bits de v nuevo): una celda en reposo repite la decisión] → limitación ya
  documentada en RESULTS.md; va a las limitaciones del README.
