# Proposal

## Why

El repo de entrega (wetboys) está vacío y el código validado de KernelCop vive en `../kernelcop`. Antes de migrar
cualquier módulo hace falta una base que fije el entorno con el que se midieron los resultados (torch 2.6.0+cu124,
Triton 3.2.0 en una RTX 2060 Super) y que impida versionar artefactos pesados o de caché.

## What Changes

- `.gitignore` con las reglas de `../kernelcop` (`.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`,
  `results/*.pt`, `results/cache/`) más archivos del sistema (`.DS_Store`).
- `requirements.txt` con las versiones exactas del venv real de la PC con GPU (`pip freeze` de
  `~/kernelcop/.venv`): torch 2.6.0+cu124, triton 3.2.0, cupy-cuda12x 14.2.0, numpy, scipy, matplotlib, pytest.
  Triton y CuPy se instalan solo en Linux; en macOS se instala torch para CPU.
- Estructura de carpetas del proyecto: paquetes `sims/` y `harness/` (vacíos por ahora), `tests/`, `experiments/`,
  `results/`, `figures/`, `export/`, y `conftest.py` en la raíz para que pytest importe desde la raíz del repo.
- `check_triton.py`: chequeo del entorno GPU copiado de `../kernelcop/test_triton.py`, renombrado para que pytest
  no lo recolecte en máquinas sin GPU.
- `README.md` inicial: qué es KernelCop, estado de la migración y cómo instalar el entorno.

## Capabilities

### New Capabilities
- `entorno-reproducible`: instalación del entorno con las versiones medidas, en la PC con GPU y en una máquina sin
  GPU, y reglas sobre qué no se versiona.

### Modified Capabilities

## Impact

- Archivos nuevos en la raíz del repo; ningún módulo de simulación todavía.
- Dependencias: se fijan las versiones del entorno real. No cambia nada en `../kernelcop` (solo lectura).
