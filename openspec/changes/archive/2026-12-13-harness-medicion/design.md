# Design

## Context

Ver proposal.md. El arreglo de GraphRunner se hizo en `../kernelcop` (commit "CLI de demo ... fix GraphRunner") y ya
está en el archivo que se copia. RESULTS.md ("Verificación del bug de GraphRunner") documenta su impacto: el ECT no
cambió, y el benchmark de la sección 4 quedó reemplazado por las corridas v2. Las dos cosas se migran en el bloque k.

## Goals / Non-Goals

**Goals:**
- Copia fiel de `harness/` y de sus tests.
- Un test que falle si se pierde el arreglo de GraphRunner.

**Non-Goals:**
- Re-medir benchmarks (los resultados ya están medidos).

## Decisions

- **Sin cambios en `harness/`.** Se copia tal cual; el `diff` contra el original queda vacío.
- **`tests/test_harness.py`:** se cambia solo `import triton` / `import triton.language as tl` por
  `from sims._triton import triton, tl`. El módulo ya se saltea entero sin CUDA (`pytestmark`), pero el import de
  Triton rompía la recolección en la Mac. En la PC se usan los mismos módulos.
- **Test de regresión del arreglo (`tests/test_graphrunner.py`):** construye un GraphRunner dentro de una función que
  descarta el estado, y verifica con `weakref` que los buffers siguen vivos. Sin `self._step_once = step_once`, el
  closure se libera y el weakref queda muerto. Alternativa descartada: reproducir el acceso a memoria liberada; según
  RESULTS.md, el A/B en el mismo proceso da acceso ilegal a memoria.

## Risks / Trade-offs

- [`test_bandwidth_plausible` y `test_toy_fp32_vs_fp16_speedup` dependen de la GPU (250–460 GB/s; 1.6–2.3×)] → se
  copian sin cambiar los umbrales; si fallan en la PC se reporta y no se ajustan.
