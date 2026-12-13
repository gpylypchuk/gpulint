# entorno-reproducible Specification

## Purpose

Garantizar que el código de KernelCop corra con las mismas versiones con las que se midieron los resultados, y que
el repo de entrega no versione artefactos pesados ni de caché.

## Requirements

### Requirement: Dependencias fijadas al entorno medido
El repo SHALL declarar las dependencias con las versiones exactas del entorno donde se midieron los resultados:
torch 2.6.0+cu124, triton 3.2.0, cupy-cuda12x 14.2.0, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2 y pytest 9.2.0.

#### Scenario: Instalación en la PC con GPU (Linux)
- **WHEN** se instalan las dependencias declaradas en Linux con acceso al índice de PyTorch cu124
- **THEN** quedan instaladas torch 2.6.0+cu124, triton 3.2.0 y cupy-cuda12x 14.2.0, iguales al venv de `../kernelcop`

### Requirement: Instalación sin GPU NVIDIA
El repo MUST poder instalarse en macOS sin GPU NVIDIA, omitiendo los paquetes que solo existen para Linux/CUDA
(triton, cupy-cuda12x) y usando torch 2.6.0 para CPU.

#### Scenario: Instalación en la Mac
- **WHEN** se instalan las dependencias declaradas en macOS
- **THEN** la instalación termina sin errores y `import torch, numpy, scipy, matplotlib` funciona

### Requirement: Artefactos pesados y de caché fuera del control de versiones
El repo MUST ignorar entornos virtuales, cachés de Python y pytest, los tensores `results/*.pt` y el directorio
`results/cache/`.

#### Scenario: Archivos generados no aparecen en git
- **WHEN** existen `.venv/`, `__pycache__/`, `.pytest_cache/`, `results/x.pt` o `results/cache/` en el árbol
- **THEN** `git status` no los lista como archivos sin seguimiento

### Requirement: Tests ejecutables desde la raíz
Los tests SHALL poder correrse con `python -m pytest` desde la raíz del repo, importando los paquetes del proyecto
sin instalarlos, y ningún script de chequeo de GPU MUST ser recolectado como test.

#### Scenario: pytest en una máquina sin GPU
- **WHEN** se corre `python -m pytest -q` en la Mac
- **THEN** la recolección no falla por módulos que requieren CUDA o Triton
