# Proposal

## Why

Los resultados de KernelCop ya están medidos; la entrega tiene que traer los scripts que los produjeron, los
resultados livianos, las figuras del pitch, los datos crudos en formatos abiertos y el informe (RESULTS.md), de modo
que cada cifra sea trazable a un archivo.

## What Changes

- `experiments/`: los 17 scripts que faltan (calibración, test clásico, ECT y ruido 1e-3, bug, benchmark 2048² y
  verificación de GraphRunner, figuras, exportación). Se copian byte a byte.
- `results/`: los resultados livianos que faltan (`*.json`, `log_*.txt`, PNG de calibración y candidatos). Sin `.pt`
  ni `cache/`.
- `figures/`: las 6 figuras del pitch.
- `export/`: datos crudos (`*.csv`, `*.npy` en float16, `_checks.json`) con su `README.md`.
- `RESULTS.md` y `SPEC.md` en la raíz. RESULTS.md y varios docstrings citan secciones de SPEC ("SPEC 3.5", "SPEC 4.3");
  sin SPEC.md esas referencias quedarían colgadas.
- Test nuevo de regresión (CPU): con `ect.make_bands`/`verdict`, recalcula desde `export/` las bandas del ECT, los
  invariantes fuera de banda y los veredictos, y los compara con lo guardado.

## Capabilities

### New Capabilities
- `resultados-trazables`: los resultados publicados se pueden rastrear a archivos versionados y recalcular con el
  código migrado.

### Modified Capabilities

## Impact

- ~10 MB de archivos de datos (el mayor es un PNG de 1.9 MB). No entra ningún `.pt`.
- No se re-corre ningún experimento. Solo CPU: verificación en la Mac.
