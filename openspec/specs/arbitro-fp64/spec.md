# arbitro-fp64 Specification

## Purpose

Dar una referencia de verdad independiente de fp32: corridas con almacenamiento y cómputo fp64 que permiten juzgar
tanto a los candidatos como a la propia referencia fp32 con la misma regla del ECT.

## Requirements

### Requirement: Kernel en fp64
El árbitro SHALL usar el mismo kernel y el mismo dt que la referencia, con u y v almacenados en fp64 y todo el cómputo
en fp64; el modo fp64 MUST tener prioridad sobre la elección de cómputo fp32/fp16.

#### Scenario: Un paso fp64
- **WHEN** se da un paso con la configuración fp64 sobre campos fp64
- **THEN** u y v quedan en fp64 y coinciden hasta 1e-12 con la ecuación evaluada en fp64 con los parámetros redondeados
  a fp32

### Requirement: Parámetros del árbitro redondeados a fp32
Los parámetros escalares (dt, D/h², k, a, b, ε0, μ1, μ2) MUST llegar al kernel como valores fp32 y convertirse al tipo
de cómputo dentro del kernel, también en el árbitro: su aritmética es fp64, pero usa los mismos parámetros que la
referencia fp32, no los valores decimales exactos.

#### Scenario: Diferencia con los parámetros exactos
- **WHEN** se compara un paso del árbitro con la ecuación en fp64 usando los parámetros decimales exactos
- **THEN** la diferencia es mayor que 1e-12 y menor que 1e-7 (del orden del redondeo de los parámetros)

#### Scenario: Prioridad del modo fp64
- **WHEN** una configuración pide cómputo fp64 y cómputo fp16 a la vez
- **THEN** su nombre indica cómputo de 64 bits

### Requirement: Bandas del árbitro
Las bandas del árbitro SHALL construirse con la misma regla del ECT sobre 30 corridas fp64 por régimen (semillas
0–29), con W1 contra el pool fp64.

#### Scenario: Juzgar la referencia fp32
- **WHEN** se evalúan las 30 corridas fp32 de referencia contra las bandas fp64
- **THEN** se informa cuántas caen fuera y cuántos grupos disjuntos de 5 fallan

### Requirement: Grupos de más de 5 corridas
Un grupo con más de 5 corridas (referencia, holdout) SHALL juzgarse en grupos disjuntos de 5, y pasa solo si no falla
ningún grupo; un grupo de 5 se juzga con la regla 2 de 5.

#### Scenario: Holdout de 20 corridas
- **WHEN** se juzga el holdout fp32 de 20 corridas contra el árbitro
- **THEN** se informan 4 grupos y el holdout falla si falla alguno

### Requirement: Resultados del árbitro trazables
Las cifras del árbitro que cita la documentación MUST coincidir con `results/arbiter.json`.

#### Scenario: Régimen de ruptura
- **WHEN** se leen las estadísticas fp64 de a=0.10 en `results/arbiter.json`
- **THEN** las singularidades dan 68.96 ± 5.55 y f_dom 0.03549 ± 0.00089, como en RESULTS.md sección 5
