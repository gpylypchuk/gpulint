# Design

## Context

Ver proposal.md. El CLI hace `os.chdir` a la raíz del repo para que `results/` sea relativo. La referencia cardíaca
rápida depende de `results/runs_noise1e-3_a0.10.pt`, que no se versiona: en un clon nuevo, el primer `check` cardíaco
corre 30 corridas fp32 y 30 fp64 (varios minutos) y las deja en `results/cache/`.

## Goals / Non-Goals

**Goals:**
- Copia byte a byte de `kernelcop/` y de `tests/test_cli_mc.py`.
- Verificar el CLI de punta a punta sin correr experimentos largos.

**Non-Goals:**
- Correr `check` o `search` cardíacos en la verificación (necesitan la referencia de 60 corridas o el `.pt`).
- Re-medir velocidades.

## Decisions

- **Sin cambios de código.** Los módulos ya importan solo lo que usan.
- **Tests nuevos (`tests/test_cli.py`):** `--help` en CPU (código 0, comandos listados), y en GPU `check bug:ito
  --dominio mc` (código 1) y `check fp32 --dominio mc` (código 0). El dominio Monte Carlo arma su referencia en ~1 s,
  así que es la prueba de punta a punta barata. Los veredictos esperados salen de RESULTS.md ("CLI de demo").

## Risks / Trade-offs

- [`check fp32 --dominio mc` usa las semillas 400–404: el veredicto depende de esas corridas] → es determinista (mismas
  semillas, mismos Z); RESULTS.md registra que `search --dominio mc` recomienda fp32, o sea que fp32 pasa los dos.
