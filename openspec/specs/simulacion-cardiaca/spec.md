# simulacion-cardiaca Specification

## Purpose

Integrar el modelo Aliev–Panfilov 2D (Euler explícito, Laplaciano de 5 puntos, bordes sin flujo) con la precisión de
cada variable configurable, que es el sistema sobre el que KernelCop evalúa candidatos.

## Requirements

### Requirement: Parámetros del modelo
La simulación SHALL usar por defecto k=8, a=0.15, b=0.1, ε0=0.01, μ1=0.11, μ2=0.3, D=1, h=1 y dt=0.02, y MUST permitir
cambiar cualquiera de ellos por corrida.

#### Scenario: Parámetros por defecto
- **WHEN** se construyen los parámetros sin argumentos
- **THEN** valen k=8, a=0.15, b=0.1, ε0=0.01, μ1=0.11, μ2=0.3, D=1, h=1, dt=0.02, y D/h² se deriva de D y h

### Requirement: Configuraciones de precisión
El sistema SHALL ofrecer 16 configuraciones: almacenamiento de u y de v en fp32 o fp16, cómputo en fp32 o fp16 y dt
multiplicado por 1 o 2, más una configuración fp64 de almacenamiento y cómputo para el árbitro.

#### Scenario: Nombres únicos
- **WHEN** se enumeran las 16 configuraciones
- **THEN** cada una tiene un nombre distinto con el formato `u{bits}-v{bits}-c{bits}-dt{mult}`, la base fp32 se llama
  `u32-v32-c32-dt1` y el árbitro `u64-v64-c64-dt1`

#### Scenario: El almacenamiento respeta la configuración
- **WHEN** se avanza una simulación con cualquiera de las 16 configuraciones
- **THEN** u y v quedan guardados en el dtype de la configuración y los valores son finitos

#### Scenario: El cómputo fp16 es real
- **WHEN** se da un paso con almacenamiento fp32 y cómputo fp16
- **THEN** el resultado difiere del cómputo fp32, con diferencia máxima menor que 1e-2

### Requirement: Kernel fusionado equivalente a la referencia
El kernel de GPU SHALL calcular un paso igual a la referencia PyTorch fp32 sin fusionar, dentro de 1e-5, para
cualquier tamaño de grilla, y MUST dar resultados bit a bit idénticos con cualquier tamaño de bloque.

#### Scenario: Un paso contra la referencia
- **WHEN** se da un paso fp32 sobre campos aleatorios o la condición inicial, con N=37, 100 o 512
- **THEN** u y v coinciden con la referencia PyTorch con rtol=atol=1e-5

#### Scenario: Cien pasos
- **WHEN** se avanzan 100 pasos desde la condición inicial con N=100
- **THEN** la diferencia máxima con 100 pasos de referencia es menor que 1e-4 en u y en v

#### Scenario: Tamaños de bloque
- **WHEN** se da un paso con bloques 32, 16, (8, 128), (4, 64) o (1, 256)
- **THEN** el resultado es bit a bit igual al del bloque por defecto

### Requirement: Bordes sin flujo
La simulación MUST aplicar bordes Neumann (sin flujo): el vecino fuera de la grilla es la propia celda.

#### Scenario: Campo uniforme sin reacción
- **WHEN** se da un paso sobre u uniforme con k=0, ε0=0 y μ1=0
- **THEN** u no cambia, tanto en el kernel como en la referencia

#### Scenario: Conservación de masa por difusión
- **WHEN** se da un paso de difusión pura sobre u aleatorio
- **THEN** la suma de u se conserva (rtol 1e-5, atol 1e-2)

### Requirement: Ejecución con CUDA Graphs
Avanzar n pasos SHALL dar exactamente el mismo estado con CUDA Graphs que paso a paso, para cualquier n y cualquier
posición del doble buffer.

#### Scenario: Grafo contra ejecución paso a paso
- **WHEN** se avanzan n pasos dos veces (n = 73, 20, 41, 5) con la configuración fp32 o u fp16 + v fp32
- **THEN** u y v son bit a bit iguales a 2n pasos dados de a uno

### Requirement: Condiciones iniciales
El sistema SHALL generar la condición inicial "broken_front": u=1 en x∈[0.50N, 0.53N) de la mitad superior y v=2 en
x∈[0.40N, 0.50N) de la mitad superior, con ruido gaussiano opcional en u reproducible por semilla.

#### Scenario: Ruido reproducible
- **WHEN** se generan dos condiciones iniciales con la misma semilla y amplitud de ruido
- **THEN** son idénticas, y sin ruido u solo toma los valores 0 y 1

### Requirement: Importable sin Triton
El módulo de simulación MUST poder importarse sin Triton instalado (máquinas sin GPU NVIDIA), dejando disponibles
los parámetros, las configuraciones, la referencia PyTorch y las condiciones iniciales.

#### Scenario: Lanzar un kernel sin Triton
- **WHEN** Triton no está instalado y se intenta lanzar el kernel de GPU
- **THEN** se produce un error que dice que Triton no está instalado
