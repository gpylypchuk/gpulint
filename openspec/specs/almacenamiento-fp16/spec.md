# almacenamiento-fp16 Specification

## Purpose

Guardar la variable lenta v en fp16 sin cambiar la dinámica de largo plazo, para obtener la velocidad de mover menos
bytes sin el sesgo del redondeo al más cercano.

## Requirements

### Requirement: Modos de almacenamiento de v
Con u en fp16 (redondeo al más cercano) y cómputo fp32, el sistema SHALL ofrecer seis modos para v: `rn` (fp16 al más
cercano), `sr` (fp16 con redondeo estocástico), `scaled` (v·2⁸ en fp16), `nullcline` (desvío w = v − k·u·(1+b−u) en
fp16), `kahan16` (hi + lo, ambos fp16) y `kahan8` (hi fp16 + residuo int8).

#### Scenario: rn es u16-v16-c32
- **WHEN** se avanzan 100 pasos con el modo rn y con la configuración u16-v16-c32 desde la misma CI
- **THEN** u y v son bit a bit iguales

#### Scenario: Un paso contra la referencia
- **WHEN** se da un paso con cualquier modo y backend disponible
- **THEN** u difiere de PyTorch fp32 menos de 1e-3 y v menos de 3e-3

### Requirement: Codificación de v
Codificar y decodificar v en [0, 2.5] SHALL tener error máximo < 1.1e-3 en rn, scaled y nullcline, < 1e-6 en kahan16 y
< 1e-5 en kahan8.

#### Scenario: Ida y vuelta
- **WHEN** se codifica y decodifica un v aleatorio en [0, 2.5] con cada modo determinista
- **THEN** el error máximo queda bajo la cota de su modo

### Requirement: Suma compensada cerca de v fp32
Con kahan16 o kahan8, v MUST quedar cerca de guardarlo en fp32: tras 200 pasos, a menos de 1e-4 (kahan16) o 5e-4
(kahan8) de u fp16 + v fp32.

#### Scenario: 200 pasos
- **WHEN** se avanzan 200 pasos con kahan16 o kahan8 y con u16-v32-c32
- **THEN** la diferencia máxima en v queda bajo la cota del modo

### Requirement: Redondeo estocástico dentro del CUDA Graph
El redondeo estocástico SHALL elegir siempre uno de los dos vecinos fp16, con un número al azar que sale de un hash
del índice de la celda y de los bits de v nuevo, sin semilla por paso, de modo que funcione dentro del CUDA Graph.

#### Scenario: Insesgado
- **WHEN** se promedian 2²⁰ redondeos estocásticos de x = 1.000244140625
- **THEN** la media es 1.00024437… (redondeo al más cercano: 1) y solo aparecen 2 valores distintos

### Requirement: Backend CUDA de las técnicas
Los modos rn, sr y kahan8 SHALL tener una versión CUDA vec2 que coincida con Triton: u bit a bit igual y v a ≤ 2e-3
tras 2 pasos.

#### Scenario: Dos pasos Triton contra CUDA
- **WHEN** se avanzan 2 pasos con el mismo modo en los dos backends
- **THEN** u es bit a bit igual y v difiere ≤ 2e-3

### Requirement: Cifras de la sección 9 trazables
Las cifras de la sección 9 que cita la documentación MUST coincidir con `results/fp16_tricks*.json`.

#### Scenario: Candidatos que superan 1.18×
- **WHEN** se leen las mediciones CUDA vec2 a 2048²
- **THEN** kahan8 da 1.47× y sr 1.61× contra CUDA fp32 (173.1 µs), los dos pasan KernelCop y el árbitro en 4 grupos
  de 5, y sr tiene error de 200 pasos > 0.1
