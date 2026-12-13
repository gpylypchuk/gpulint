# GPULint

![Corazón simulado en GPU](figures/3d/bucle_corazon_3d.gif)

**Verificación automática para el código de simulación que escriben agentes de IA.**

## El problema

Los agentes de IA ya escriben el código que simula moléculas, corazones y precios, y lo aceleran para la GPU.
Hoy ese código se prueba comparando **un solo paso** de la simulación contra el original. Pero en estas
simulaciones un error minúsculo crece con el tiempo: pasa la prueba del primer paso y, miles de pasos después,
la física es otra.

## La idea

No comparar números, comparar el comportamiento:

1. GPULint corre la simulación correcta 30 veces y aprende el **rango normal** de lo que importa
   (cuántos remolinos aparecen, la energía, la frecuencia).
2. Corre el código nuevo 5 veces.
3. Si 2 o más corridas caen fuera del rango, **falla**.

![Código correcto contra un número mal copiado](figures/a_espiral_honesta_vs_bug.png)

## Qué probamos

| Caso | Test de un paso | GPULint |
|---|---|---|
| Corazón: un número mal copiado | pasa | **detecta** |
| Corazón: todo en fp16 | pasa | **detecta** |
| Precios (Monte Carlo): un término de la fórmula mal puesto | pasa | **detecta** |
| Moléculas (4000 átomos): un parámetro 0,5 % mal | pasa | **detecta** |
| 10 kernels correctos escritos por IA | pasa | pasa (0 falsas alarmas) |
| fp16 con suma compensada | pasa | pasa, con **32 % menos tiempo** |

## Probarlo

Necesita una GPU NVIDIA y Python 3.12.

    git clone https://github.com/gpylypchuk/wetboys && cd wetboys
    bash demo.sh --rapido

Instala todo y corre 4 demos: en los dos códigos con error, GPULint sale con código 1 (detectó); en los dos
correctos, con 0 (pasa). Para un candidato suelto: `python -m gpulint check <candidato> [--dominio mc|md]`.

## Límites

- Duplicar el paso de tiempo (dt × 2) no lo detecta.
- Péptidos con OpenMM (rama `md-openmm`): con corridas cortas todavía no distingue.
- La simulación 3D y los ventrículos son exploratorios.

## Más detalle

[DETALLE.md](DETALLE.md) (versión técnica completa) y [RESULTS.md](RESULTS.md) (todas las mediciones).
