# ensemble-consistency-test Specification

## Purpose

Decidir si un kernel candidato conserva el comportamiento de largo plazo de la simulación, comparando sus invariantes
contra las bandas de un ensamble de corridas honestas perturbadas, en lugar de comparar coordenadas.

## Requirements

### Requirement: Corrida perturbada en tiempo simulado
Una corrida SHALL partir de la condición inicial calibrada con ruido gaussiano en u (amplitud configurable, 1e-7 por
defecto, reproducible por semilla), descartar un transitorio de 2000 u.t. y medir durante una ventana de 1000 u.t.
Los tiempos MUST medirse en tiempo simulado, así que una variante con dt×2 da la mitad de pasos.

#### Scenario: Corrida con dt×2
- **WHEN** se corre la misma especificación con dt×1 y con dt×2
- **THEN** la corrida con dt×2 informa la mitad de pasos

### Requirement: Invariantes de una corrida
Cada corrida SHALL informar la media y el máximo de singularidades de fase (u*=0.5, v*=1.0) en 100 snapshots, la
frecuencia dominante de 16 sondas muestreadas cada 1 u.t. y una muestra de u (1000 valores por snapshot) para W1.

#### Scenario: Corrida terminada
- **WHEN** termina una corrida finita
- **THEN** tiene 100 conteos de singularidades, frecuencia dominante finita y una muestra de 100 000 valores de u

### Requirement: Bug plantado
El sistema SHALL poder correr un candidato con el bug "eps0" (ε0 = 0.002 en lugar de 0.01) sin cambiar los demás
parámetros ni la referencia.

#### Scenario: Parámetros del bug
- **WHEN** se piden los parámetros del candidato con el bug "eps0"
- **THEN** ε0 vale 0.002 y el resto coincide con los parámetros honestos (h=0.5, dt=0.02)

### Requirement: W1 contra el pool de referencia
La W1 de cada corrida SHALL calcularse contra el pool de muestras de u de las corridas de referencia; para una
corrida que forma parte de la referencia, el pool MUST excluirla (leave-one-out).

#### Scenario: Leave-one-out
- **WHEN** se calcula W1 para una corrida de referencia y para un candidato idéntico a ella
- **THEN** la de referencia usa el pool sin ella misma y la del candidato usa el pool completo

### Requirement: Bandas por invariante
Para cada invariante, la banda SHALL ser [min(q0.5%, μ−3σ), max(q99.5%, μ+3σ)] sobre las corridas de referencia
(σ con ddof=1), con un semiancho mínimo opcional relativo y absoluto (0 por defecto).

#### Scenario: Banda sin piso
- **WHEN** se arman las bandas de 30 corridas sin piso
- **THEN** cada banda es exactamente la unión de [q0.5%, q99.5%] y [μ−3σ, μ+3σ]

#### Scenario: Banda degenerada con piso
- **WHEN** todas las corridas de referencia dan el mismo valor y se pide un piso relativo
- **THEN** la banda se centra en ese valor con semiancho igual al piso

### Requirement: Veredicto 2 de 5
Una corrida SHALL fallar si algún invariante es no finito o cae fuera de su banda; un candidato MUST fallar si fallan
2 o más de sus corridas, e informar qué invariantes fallaron.

#### Scenario: Una corrida fuera
- **WHEN** 1 de 5 corridas tiene un invariante fuera de banda
- **THEN** el candidato pasa e informa ese invariante como motivo

#### Scenario: Dos corridas fuera
- **WHEN** 2 de 5 corridas tienen algún invariante fuera de banda o no finito
- **THEN** el candidato falla

#### Scenario: Holdout por grupos
- **WHEN** 20 corridas honestas nuevas se evalúan como 4 grupos de 5
- **THEN** cada grupo recibe su propio veredicto con la misma regla
