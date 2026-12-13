# Proposal

## Why

El ECT (Ensemble Consistency Test) es el aporte central de KernelCop: decide si un candidato es indistinguible de la
variabilidad natural de corridas honestas. Usa la simulación (bloque b) y los invariantes (bloque c), y lo necesitan
el árbitro, el backend CUDA, fp16 correcto y el CLI.

## What Changes

- `ect.py`, copiado de `../kernelcop/ect.py`:
  - Configuración calibrada: N=512, h=0.5, dt=0.02, (u*, v*) = (0.5, 1.0), transitorio de 2000 u.t., ventana de
    1000 u.t., sondas cada 1 u.t., snapshots cada 10 u.t., 1000 valores de u por snapshot, ruido 1e-7 por defecto.
  - `RunSpec` y `run()`: una corrida perturbada medida en tiempo simulado, con sus invariantes.
  - Bug plantado `eps0` (ε0 = 0.002 en vez de 0.01) vía `cand_params`.
  - `add_w1` (W1 contra el pool de referencia, leave-one-out para las corridas de referencia), `make_bands`,
    `Bands.check`, `verdict` (regla 2 de 5) y `strip`.
- Tests nuevos (el original no tiene tests de `ect.py`): bandas, veredicto, holdout por grupos y W1 leave-one-out en
  CPU, y una corrida corta en GPU.

## Capabilities

### New Capabilities
- `ensemble-consistency-test`: corridas perturbadas, bandas por invariante sobre un ensamble de referencia y
  veredicto de un candidato por la regla 2 de 5.

### Modified Capabilities

## Impact

- Archivo nuevo `ect.py` en la raíz (como en el original; lo importan experimentos, CLI y tests como `import ect`).
- Los backends `trick:`/`cudatrick:` de `run()` importan `sims.fp16_tricks` (bloque h) de forma perezosa; hasta
  entonces no están disponibles.
- Verificación en la PC con GPU.
