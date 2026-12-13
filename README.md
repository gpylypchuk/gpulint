# KernelCop

Control antidoping y optimizador de precisión mixta para kernels de GPU escritos por IA (SHIP BA, 2026).

Un kernel de simulación optimizado por un agente puede pasar el test clásico de un paso (`allclose` con tolerancia
1e-2) y aun así cambiar el comportamiento de la simulación después de miles de pasos. KernelCop no compara números
punto a punto: compara **invariantes del comportamiento** (singularidades de fase, frecuencia dominante, distribución
del estado) contra un ensamble de corridas honestas, y busca la precisión mixta más rápida que los conserva.

Dominios: tejido cardíaco (modelo Aliev–Panfilov 2D) y Monte Carlo de una opción barrera.

## Estado

Este repo es la entrega del proyecto. El código se está migrando por bloques desde el repo de desarrollo, con un
cambio de [OpenSpec](https://github.com/Fission-AI/OpenSpec) por bloque (`openspec/changes/` y
`openspec/specs/`). El README completo (resultados, limitaciones) llega al final de la migración.

## Entorno

Los resultados se midieron en una RTX 2060 Super (WSL2) con Python 3.12, torch 2.6.0+cu124 y Triton 3.2.0.
Turing (sm_75) no tiene soporte en Triton 3.3 o posterior, así que esas versiones están fijadas.

**PC con GPU NVIDIA (Linux / WSL2):**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # torch cu124 desde el índice de PyTorch, triton, cupy-cuda12x
python check_triton.py            # chequeo rápido de que Triton corre en la GPU
```

**Mac (sin GPU NVIDIA):** el mismo `requirements.txt` instala torch para CPU y omite triton y cupy.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q     # los tests que necesitan GPU se saltean
```

## Limitaciones

(Sección en construcción; se completa al final de la migración.)

- **El árbitro fp64 usa parámetros redondeados a fp32.** El kernel recibe dt, a, ε0, μ1, μ2, etc. como escalares fp32
  y los convierte a fp64 adentro. La aritmética del árbitro es fp64, pero el modelo que integra es el mismo que el de
  la referencia fp32 (por ejemplo, a = 0.10000000149… en vez de 0.1). Mide el efecto de la precisión aritmética, no el
  del redondeo de los parámetros. Por paso, la diferencia con el modelo de parámetros exactos es del orden de 1e-9.

## Estructura

```
sims/          simulaciones y kernels (Triton, CUDA C++)
harness/       test clásico de un paso y benchmark
tests/         tests (pytest); los que necesitan GPU se saltean sin CUDA
experiments/   scripts que generaron los resultados
results/       resultados livianos (json, logs, png); *.pt y cache/ no se versionan
figures/       figuras
export/        datos crudos en formatos abiertos
openspec/      especificaciones y cambios
```
