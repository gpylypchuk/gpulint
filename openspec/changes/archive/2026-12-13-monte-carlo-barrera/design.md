# Design

## Context

Ver proposal.md. `sims/barrier_mc.py` importa Triton al cargarse. Las fórmulas analíticas son Python puro y corren en
la Mac. `tests/test_cli_mc.py` del original prueba esas fórmulas, pero importa `kernelcop.cardiac`, `kernelcop.mc` y
`kernelcop.ui`, que llegan en el bloque j.

## Goals / Non-Goals

**Goals:**
- Copia fiel del módulo, del experimento y de sus resultados.

**Non-Goals:**
- Partir `tests/test_cli_mc.py`: se copia entero, sin cambios, en el bloque j.
- Re-correr el ECT, el control fp64 de 2²⁴ caminos o el benchmark.

## Decisions

- **Import de Triton vía `sims._triton`**, como en los bloques b y h; es el único cambio (verificado con `diff`).
- **Tests nuevos (`tests/test_barrier_mc.py`):**
  - CPU: valores del árbitro BGK (los de RESULTS.md sección 7), nombres de configuración, drift del bug, y
    trazabilidad de `results/mc.json` (referencia, veredictos, control fp64).
  - GPU: determinismo por semilla, BGK dentro del IC 99 % de una corrida fp32, y paso del camino contra la referencia
    PyTorch.

## Risks / Trade-offs

- [El test de GPU "BGK dentro del IC 99 %" puede fallar por azar ~1 % de las veces] → se usa una semilla fija
  (semilla 0 de la referencia) cuyo resultado está en `results/mc.json`: 0/30 corridas de referencia caen fuera
  contra el árbitro, así que con la semilla 0 el test es determinista.
