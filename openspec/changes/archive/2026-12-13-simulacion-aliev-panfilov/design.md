# Design

## Context

Ver proposal.md. El original importa `triton` al cargarse. En macOS no hay rueda de Triton, así que ni este módulo
ni los que lo importan (`ect.py`, el CLI) se podrían importar en la Mac. Los módulos de `sims/` usan solo
`triton.jit`, `triton.cdiv` y `triton.language`, y todos tienen `from __future__ import annotations`: las
anotaciones `tl.constexpr` no se evalúan al importar.

## Goals / Non-Goals

**Goals:**
- Copia fiel de `sims/aliev_panfilov.py` y de sus tests.
- Que el módulo se importe en la Mac sin cambiar nada de lo que corre en la GPU.

**Non-Goals:**
- Una implementación en CPU del kernel: en la Mac solo hay referencia PyTorch.
- El backend CUDA (bloque g).

## Decisions

- **`sims/_triton.py` con import opcional.** Con Triton instalado reexporta `triton` y `triton.language` tal cual, así
  que en la PC el código que corre es el mismo. Sin Triton, `triton.jit` devuelve un objeto que falla con
  `RuntimeError("... Triton no está instalado")` al lanzarse, y cualquier atributo de `tl` es un marcador. En
  `aliev_panfilov.py` cambian solo las dos líneas de import. Alternativa descartada: `pytest.importorskip("triton")`
  en los tests. Los tests se saltearían, pero `ect.py` y el CLI seguirían sin poder importarse en la Mac, y el
  análisis del ECT corre en CPU. La misma ayuda la van a usar `fp16_tricks.py` y `barrier_mc.py`.
- **Limpiezas permitidas:** el docstring de `initial_condition` describía la CI vieja (`legacy_front`) y ahora
  describe las tres; se quita un `for _ in range(2): pass` sin efecto en `Sim._capture`, cuyo comentario era engañoso
  (el warmup real está en las líneas siguientes). No cambia ninguna operación ni parámetro.
- **Tests:** `tests/test_aliev_panfilov.py` se copia tal cual (ya marca todo con `skipif` sin CUDA). Se agrega
  `tests/test_sin_gpu.py`, nuevo y solo para el import opcional.

## Risks / Trade-offs

- [El stub oculta un error de import real en Linux] → en Linux Triton está en `requirements.txt`; `HAS_TRITON` queda
  expuesto, y el test sin GPU verifica el comportamiento del stub solo cuando Triton falta.
- [El backend `cuda` de `Sim` falla hasta el bloque g] → es un import perezoso dentro de `_step_once`; ningún test de
  este bloque lo usa.
