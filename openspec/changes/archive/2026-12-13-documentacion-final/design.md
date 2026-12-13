# Design

## Context

Ver proposal.md. RESULTS.md tiene números que se corrigieron dentro del mismo informe: el benchmark de la sección 4
quedó reemplazado por las corridas v2 (arreglo de GraphRunner), y la sección 8 cambió la base honesta a CUDA fp32.
El "Resumen" de RESULTS.md todavía muestra los speedups de la sección 4.

## Goals / Non-Goals

**Goals:**
- Un README que se pueda leer solo, con cada cifra trazable a una sección de RESULTS.md.

**Non-Goals:**
- Editar RESULTS.md o SPEC.md (quedan como fuentes originales).

## Decisions

- **Speedups de la tabla principal:** Triton con los números v2 (harness corregido, corrida 1) y CUDA contra CUDA fp32
  (sección 8 y 9), con una nota que dice que el Resumen de RESULTS.md muestra los de la sección 4 (1.18/1.21/1.57/
  2.00×). Así el README usa los números vigentes sin esconder los anteriores.
- **Veredictos de la tabla:** régimen de ruptura a=0.10 con ruido 1e-3 (sección 6), con el número de corridas fuera,
  que es el veredicto que RESULTS.md declara confiable.
- **Limitaciones:** además de las seis pedidas, se declara lo que del plan (SPEC.md) no se construyó (agente LLM, UI
  web, sandbox) y que la mayoría de los scripts no se pueden re-ejecutar desde un clon porque los `.pt` no se
  versionan.
- **Verificación de cifras:** cada número del README se coteja contra RESULTS.md con un script que busca cada cifra en
  el informe (o en `results/`), antes del commit.

## Risks / Trade-offs

- [Un número transcrito mal] → cotejo automático de las cifras del README contra RESULTS.md y `results/`.
