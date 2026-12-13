# resultados-trazables Specification

## Purpose

Que cada cifra publicada de KernelCop se pueda rastrear a un archivo versionado y recalcular con el código migrado,
sin re-correr simulaciones.

## Requirements

### Requirement: Resultados versionados sin artefactos pesados
El repo SHALL incluir los scripts de `experiments/`, los resultados livianos de `results/` (json, logs, png), las
figuras y los datos de `export/`, y MUST NOT incluir tensores `.pt` ni el caché de la CLI.

#### Scenario: Archivos versionados
- **WHEN** se listan los archivos versionados
- **THEN** no hay ningún `.pt` ni nada bajo `results/cache/`, y ningún archivo pesa más de 2 MB

### Requirement: Bandas recalculables desde los datos exportados
Las bandas del ECT de ruido 1e-3 (fp32 y árbitro fp64) SHALL poder recalcularse desde `export/ect_runs.csv` con la
regla del ECT y coincidir con `export/ect_bands.csv` dentro del redondeo del CSV.

#### Scenario: Bandas fp32 y fp64
- **WHEN** se arman las bandas con las 30 corridas `ref` (W1 contra fp32) y las 30 `fp64` (W1 contra fp64)
- **THEN** cada límite coincide con el guardado con error relativo < 1e-5

### Requirement: Veredictos recalculables
Los invariantes fuera de banda de cada corrida y el veredicto de KernelCop de cada candidato SHALL coincidir con los
guardados en `export/ect_runs.csv` y `export/verdicts.csv` al recalcularlos con la regla 2 de 5 (holdout en grupos de
5).

#### Scenario: Candidatos de la sección 6
- **WHEN** se juzga cada candidato contra las bandas fp32 recalculadas
- **THEN** su veredicto y su número de corridas fuera coinciden con `verdicts.csv` (por ejemplo, todo fp16 falla 5/5,
  u fp16 + v fp32 pasa 1/5, el holdout pasa 0/20)

### Requirement: Bandas del Monte Carlo recalculables
Las bandas del Monte Carlo SHALL recalcularse desde `export/mc_runs.csv` y coincidir con las de `results/mc.json`.

#### Scenario: Precio y knock-out
- **WHEN** se arman las bandas de precio y probabilidad de knock-out con las 30 corridas de referencia
- **THEN** coinciden con las guardadas con error relativo < 1e-5
