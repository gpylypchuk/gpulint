# Design

## Context

Ver proposal.md. El venv real está en la PC con GPU (`~/kernelcop/.venv`, WSL2, Python 3.12.3); `../kernelcop` no
trae `requirements.txt`. La Mac de desarrollo no tiene GPU NVIDIA: triton y cupy-cuda12x no tienen ruedas para macOS.

## Goals / Non-Goals

**Goals:**
- Un solo archivo de dependencias que sirva en la PC y en la Mac.
- Estructura de carpetas igual a la de `../kernelcop`, para que los bloques siguientes se copien sin mover imports.

**Non-Goals:**
- Empaquetar el proyecto (no hay `pyproject.toml` en el original; se importa desde la raíz).
- Recrear el venv de la PC: los bloques con GPU se verifican con `~/kernelcop/.venv`.

## Decisions

- **`requirements.txt` con marcadores de plataforma** (`sys_platform == "linux"`) en vez de dos archivos. La versión
  de torch cambia de `2.6.0+cu124` (Linux, índice `https://download.pytorch.org/whl/cu124` vía `--extra-index-url`)
  a `2.6.0` (macOS, PyPI). Alternativa descartada: `pyproject.toml` con extras; el original no lo usa.
- **Solo dependencias directas.** Las versiones salen del `pip freeze` del venv real. Las transitivas (paquetes
  `nvidia-*`, sympy, etc.) las resuelve pip a partir de torch 2.6.0+cu124.
- **`conftest.py` en la raíz**, igual que en el original: pytest agrega la raíz a `sys.path` y los tests importan
  `sims`, `harness`, `ect`, etc. sin instalar nada.
- **`test_triton.py` → `check_triton.py`.** El original corre código CUDA al importarse; con su nombre original
  pytest lo recolecta y en la Mac falla la recolección. Se renombra sin tocar el código.
- **Carpetas de datos con `.gitkeep`** (`experiments/`, `results/`, `figures/`, `export/`, `tests/`): se llenan en
  bloques posteriores. `invariants/` y `kernelcop/` se crean en sus bloques porque sus `__init__.py` importan
  módulos que todavía no existen.

## Risks / Trade-offs

- [Las versiones fijadas pueden no tener rueda para la Python de la Mac] → se usa Python 3.12, la misma de la PC.
- [Sin tests propios, pytest en el bloque a no ejecuta nada (código de salida 5)] → se reporta así; los tests llegan
  con el bloque b.
