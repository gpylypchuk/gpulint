# invariantes-comportamiento Specification

## Purpose

Calcular los invariantes del comportamiento de una simulación (topología de espirales, frecuencia de rotación y
distribución del estado) que KernelCop compara contra un ensamble de corridas honestas.

## Requirements

### Requirement: Conteo de singularidades de fase
El sistema SHALL contar singularidades de fase con el método de Iyer–Gray: fase φ = atan2(v − v*, u − u*), suma de
diferencias envueltas a (−π, π] en el borde de cada plaqueta de 2×2 y carga q = round(suma / 2π) ∈ {−1, 0, +1}. El
conteo es la suma de |q|.

#### Scenario: Una espiral
- **WHEN** el campo tiene un único centro de fase en el interior
- **THEN** el conteo es 1, la carga tiene el signo del sentido de giro y la posición queda a ≤ 1 celda del centro

#### Scenario: Dos espirales opuestas
- **WHEN** el campo tiene dos centros de giro opuesto
- **THEN** el conteo es 2 y la carga total es 0

#### Scenario: Sin singularidades
- **WHEN** el campo es uniforme, una onda plana o ruido chico lejos de (u*, v*)
- **THEN** el conteo es 0

### Requirement: Opciones del detector
El detector SHALL usar por defecto u*=0.5, v* igual a la media de v, 2 plaquetas de borde ignoradas y sin
suavizado; MUST calcular en fp32 aunque la entrada sea fp16.

#### Scenario: Bordes ignorados
- **WHEN** el único centro está a menos de 2 celdas del borde
- **THEN** con borde 2 el conteo es 0 y con borde 0 es al menos 1

#### Scenario: Entrada fp16 y suavizado
- **WHEN** el campo de una espiral llega en fp16, o se suaviza con un filtro de caja de 3
- **THEN** el conteo sigue siendo 1

### Requirement: Estadísticas en el tiempo
El sistema SHALL contar singularidades en una serie de snapshots y resumirla con media y máximo.

#### Scenario: Serie constante
- **WHEN** se cuentan dos snapshots iguales con una espiral cada uno
- **THEN** la media y el máximo son 1

### Requirement: Frecuencia dominante
El sistema SHALL estimar la frecuencia dominante como la mediana entre sondas del pico no nulo de la FFT (con ventana
de Hann e interpolación parabólica opcional), en ciclos por unidad de tiempo, ignorando sondas planas; MUST devolver
0 si todas las sondas son planas.

#### Scenario: Senoide con ruido
- **WHEN** 16 sondas registran una senoide de frecuencia f (0.0371, 0.0823 o 0.1) con ruido, 512 muestras cada 0.5
- **THEN** sin interpolar el error es ≤ 1 bin, e interpolando el error relativo es < 1 %

#### Scenario: Señal plana
- **WHEN** todas las sondas son constantes
- **THEN** la frecuencia es 0, y si solo la mitad es constante se usa la otra mitad

### Requirement: Sondas
El sistema SHALL ubicar las sondas en una grilla interior determinista (4×4 para 16 sondas, margen de 10 %) y
registrar u en ellas como series fp32 sin sincronizar con el host.

#### Scenario: Registro de sondas
- **WHEN** se registran 5 campos fp16 en una grilla de 64 con 16 sondas
- **THEN** la serie tiene forma (5, 16), es fp32 y las sondas caen dentro de [6, 58]

### Requirement: Distancia W1
El sistema SHALL calcular la distancia de Wasserstein-1 exacta entre dos muestras 1D, de igual o distinto tamaño.

#### Scenario: Contra scipy
- **WHEN** se comparan muestras normales de igual tamaño o de tamaños 700 y 1300
- **THEN** W1 coincide con `scipy.stats.wasserstein_distance` (1e-9 absoluto en igual tamaño, 1e-3 relativo en
  distinto tamaño)

#### Scenario: Corrimiento
- **WHEN** una muestra es la otra desplazada 0.25
- **THEN** W1 es 0.25, y W1 de una muestra consigo misma es 0

### Requirement: Submuestreo determinista
El sistema SHALL tomar una submuestra fp32 de n valores de un campo, reproducible por semilla.

#### Scenario: Misma semilla
- **WHEN** se submuestrea dos veces el mismo campo fp16 con la misma semilla
- **THEN** las dos muestras son fp32, de tamaño n e idénticas
