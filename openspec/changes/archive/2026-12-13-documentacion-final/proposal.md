# Proposal

## Why

Con la migración completa (bloques a–k), el README inicial ya no alcanza: quien llega al repo tiene que entender el
problema, ver los resultados principales con números trazables a RESULTS.md, saber cómo correrlo y conocer las
limitaciones sin que nada quede escondido.

## What Changes

- `README.md` completo:
  - el problema en 3 líneas y la tabla principal (test clásico vs. KernelCop vs. árbitro fp64, con speedups);
  - resultados destacados (bug ε0 y todo fp16; 0 falsos positivos; kahan8 1.47×; comparación celda a celda; Monte
    Carlo con el bug de Itô);
  - cómo correrlo (requisitos, instalación, CLI `check`/`search`/`--dominio mc`, tests);
  - figuras de `figures/`;
  - limitaciones: punto ciego de dt×2, régimen estable degenerado, casos límite v fp16 / u16-v16-c32, árbitro con
    parámetros redondeados a fp32, timing que depende de la ubicación de los buffers, sr falla la validación de 200
    pasos, y lo que del plan no se construyó;
  - nota sobre fuentes: SPEC.md es el plan original; RESULTS.md es la fuente de verdad de los números.
- Verificación final: todas las specs archivadas y válidas, suite completa en la Mac y en la PC.

## Capabilities

### New Capabilities

### Modified Capabilities

Ninguna: es documentación (`skip_specs: true`).

## Impact

- Solo `README.md` y OpenSpec. Ningún número nuevo: todos salen de RESULTS.md o de `results/`.
