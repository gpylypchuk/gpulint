# monte-carlo-barrera Specification

## Purpose

Valuar por Monte Carlo en GPU una opción barrera down-and-out con precisión configurable, y juzgar candidatos contra
un árbitro analítico con corrección de Broadie–Glasserman–Kou para monitoreo discreto.

## Requirements

### Requirement: Parámetros y configuraciones
El Monte Carlo SHALL usar por defecto S0=100, K=100, H=90, r=0.05, σ=0.25, T=1, m=252 fechas y 2²⁰ caminos, y ofrecer
4 configuraciones (estado del camino y acumulador de payoffs, cada uno en fp32 o fp16) más un bug plantado de Itô
(drift r·Δt en vez de (r − σ²/2)·Δt).

#### Scenario: Nombres de configuración
- **WHEN** se enumeran las configuraciones
- **THEN** son path32-acc32, path32-acc16, path16-acc32, path16-acc16, y el bug se llama path32-acc32+bug:ito

### Requirement: Simulación de caminos
Cada camino SHALL dar m pasos en log-precio con normales que dependen solo de (semilla, camino, paso), quedar muerto si
el precio cae a la barrera o por debajo en alguna fecha, y pagar max(S_T − K, 0) descontado si sigue vivo. El
resultado MUST informar precio, error estándar, probabilidad de knock-out y su error estándar.

#### Scenario: Misma semilla
- **WHEN** se corre dos veces la misma configuración con la misma semilla
- **THEN** los resultados son idénticos

#### Scenario: Corrida fp32 contra el árbitro
- **WHEN** se corre la configuración fp32 con 2²⁰ caminos
- **THEN** el precio BGK queda dentro de ±2.576 errores estándar del precio Monte Carlo

### Requirement: Paso del camino para el test clásico
Un paso del camino SHALL usar el mismo código de actualización que el kernel completo, y su referencia PyTorch fp32
los mismos Z.

#### Scenario: Paso fp32 contra la referencia
- **WHEN** se da un paso fp32 sobre x ~ ln S0 + 0.05·N(0,1)
- **THEN** coincide con la referencia PyTorch hasta 1e-5, y con el camino en fp16 difiere pero pasa allclose 1e-2

### Requirement: Árbitro analítico BGK
El árbitro SHALL dar precio y probabilidad de knock-out con las fórmulas de monitoreo continuo evaluadas en la barrera
corrida H·e^(−0.5826·σ·√Δt).

#### Scenario: Valores del árbitro
- **WHEN** se evalúa el árbitro con los parámetros por defecto
- **THEN** la barrera corrida es 89.178, el precio 9.5272, la probabilidad de knock-out 0.62448 y el precio sin
  corrección 9.1112

### Requirement: Cifras de la sección 7 trazables
Las cifras del Monte Carlo que cita la documentación MUST coincidir con `results/mc.json`.

#### Scenario: Veredictos y referencia
- **WHEN** se leen los resultados guardados
- **THEN** la referencia fp32 da 9.5227 ± 0.0166 y 0.62466 ± 0.00045, el camino fp16 y el bug fallan KernelCop y el
  árbitro 5/5, el acumulador fp16 pasa los dos, y el control fp64 da 9.5329 ± 0.0113
