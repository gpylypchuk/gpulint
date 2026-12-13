# Proposal

## Why

La demo de KernelCop es una línea de comando: dado un candidato, muestra el test clásico, el veredicto por invariante,
el del árbitro y (opcional) la velocidad; y una búsqueda que recomienda la configuración más rápida que pasa los dos
chequeos. Integra todos los bloques anteriores.

## What Changes

- Paquete `kernelcop/`, copiado tal cual: `__main__.py` (`python -m kernelcop check|search`, `--dominio
  cardiaco|mc`, `--a`, `--ruido`, `--corridas`, `--velocidad`; código de salida 0 si pasan KernelCop y el árbitro),
  `cardiac.py` (alias de candidatos, referencia cacheada en `results/cache/`, test clásico sobre un estado
  desarrollado, juicio contra bandas fp32 y fp64, velocidad rápida a 2048²), `mc.py` (lo mismo para la opción
  barrera, con árbitro BGK) y `ui.py` (colores ANSI que se apagan sin TTY o con `NO_COLOR`).
- `tests/test_cli_mc.py`, copiado tal cual (parseo de candidatos, tabla de la UI y fórmulas analíticas del Monte
  Carlo; corre en CPU).
- Tests nuevos: ayuda del CLI (CPU) y `check` de punta a punta en el dominio Monte Carlo (GPU).

## Capabilities

### New Capabilities
- `cli-kernelcop`: interfaz de línea de comando para juzgar un candidato y buscar la precisión más rápida que pasa
  KernelCop y el árbitro.

### Modified Capabilities

## Impact

- Paquete nuevo `kernelcop/`. `results/cache/` ya está en `.gitignore` (bloque a).
- Verificación en la PC.
