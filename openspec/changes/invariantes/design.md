# Design

## Context

Ver proposal.md. Los tres módulos son PyTorch puro y no dependen de `sims/`: corren igual en CPU y en GPU.

## Goals / Non-Goals

**Goals:**
- Copia fiel de `invariants/` y de `tests/test_invariants.py`.

**Non-Goals:**
- La calibración de (u*, v*) = (0.5, 1.0) para el modelo cardíaco: la hace `experiments/calib_phase.py` (bloque k) y
  la usa el ECT (bloque d). Acá solo están los valores por defecto genéricos.

## Decisions

- **Limpiezas permitidas, sin cambio de comportamiento:**
  - `singularity_positions`: `vals = q[q != 0].cpu() if False else q.cpu()[idx[:, 0], idx[:, 1]]` tiene una rama
    muerta; queda `vals = q.cpu()[idx[:, 0], idx[:, 1]]`, que es lo que ya se ejecutaba.
  - `probe_points`: el `import math` dentro de la función pasa al principio del módulo.
- **Verificación solo en la Mac.** Todos los tests son de CPU; el bloque c no está en la lista de bloques que se
  verifican en la PC.

## Risks / Trade-offs

- [Diferencias numéricas CPU vs. GPU en atan2/FFT] → los tests usan márgenes (≤ 1 celda, < 1 %, 1e-9 en W1 con
  float64) que no dependen del dispositivo; en la GPU se ejercitan desde el ECT en el bloque d.
