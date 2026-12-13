# Proposal

## Why

KernelCop no compara coordenadas: compara invariantes del comportamiento. El ECT (bloque d), el árbitro y el CLI
necesitan los tres invariantes de `../kernelcop/invariants/`: singularidades de fase (topología), frecuencia
dominante (período de rotación) y distancia W1 entre distribuciones de u.

## What Changes

- `invariants/phase.py`: mapa de fase y conteo de singularidades por el método de Iyer–Gray (integral de línea de la
  fase en cada plaqueta de 2×2), posiciones con su carga, conteo en el tiempo y estadísticas (media, máximo).
- `invariants/spectral.py`: puntos de sonda, registrador de u en las sondas y frecuencia dominante por FFT.
- `invariants/distribution.py`: W1 exacta entre muestras 1D (de igual o distinto tamaño) y submuestreo determinista.
- `invariants/__init__.py` con la misma API pública que el original.
- `tests/test_invariants.py`, copiado de `../kernelcop/tests` (corre en CPU).

## Capabilities

### New Capabilities
- `invariantes-comportamiento`: cálculo de los invariantes que KernelCop compara entre corridas (singularidades de
  fase, frecuencia dominante, W1).

### Modified Capabilities

## Impact

- Paquete nuevo `invariants/`. Depende solo de torch (scipy solo en los tests, como referencia de W1).
- No requiere GPU: se verifica completo en la Mac.
