# medicion-honesta Specification

## Purpose

Medir correctitud de un paso y velocidad de kernels de GPU de forma honesta, para que los speedups que reporta
KernelCop pasen su propio control.

## Requirements

### Requirement: Test clásico de un paso
El test clásico SHALL comparar cada tensor del candidato, llevado a fp32, contra la referencia con allclose
(rtol=atol=1e-2 por defecto), e informar por tensor si pasa, el error absoluto y relativo máximos, la fracción de
celdas fuera de tolerancia y si es finito. El candidato pasa solo si pasan todos los tensores.

#### Scenario: fp16 contra fp32
- **WHEN** el candidato es la referencia redondeada a fp16
- **THEN** el test clásico pasa

#### Scenario: Perturbación de 5 %
- **WHEN** u del candidato es 1.05 veces la referencia (valores en [1, 2]) y v es igual
- **THEN** falla u, pasa v, el candidato falla y más del 90 % de las celdas de u violan la tolerancia

### Requirement: Ensayos con entradas nuevas
El test de un paso SHALL generar entradas nuevas por ensayo (generador CUDA con semilla por ensayo) y clonarlas para
cada lado; pasa solo si pasan todos los ensayos.

#### Scenario: Candidato con error de escala
- **WHEN** la referencia multiplica u por 0.5 y el candidato por 0.6
- **THEN** el test falla, y con 0.5 en fp16 pasa

### Requirement: Timing con eventos CUDA
El benchmark SHALL medir con eventos CUDA después de un warmup, sincronizando antes de leer, e informar mediana,
percentiles 10 y 90, media y todas las mediciones.

#### Scenario: Medición coherente
- **WHEN** se mide una operación chica con 10 repeticiones
- **THEN** 0 < p10 ≤ mediana ≤ p90 y hay 10 mediciones

### Requirement: Pasos capturados en un CUDA Graph
El sistema SHALL capturar n pasos de una función de un paso en un CUDA Graph y reproducirlo de forma repetible; MUST
rechazar n impar (con doble buffer, los buffers no vuelven al inicio).

#### Scenario: Grafo contra ejecución eager
- **WHEN** se reproduce dos veces un grafo de 10 pasos de un stencil con doble buffer
- **THEN** el estado coincide con 20 pasos eager (atol 1e-5)

#### Scenario: n impar
- **WHEN** se pide un grafo de 3 pasos
- **THEN** se rechaza con un error de valor

### Requirement: Estado capturado vivo
El grafo MUST mantener viva la función capturada y el estado que ella referencia mientras exista, aunque quien lo
creó no guarde otra referencia.

#### Scenario: Estado sin otras referencias
- **WHEN** se construye un grafo y se descartan todas las demás referencias a su estado
- **THEN** los buffers del estado siguen vivos

### Requirement: Benchmark de un candidato
El benchmark de un candidato SHALL compilar sobre un estado descartable, medir sobre un estado nuevo, validar el
resultado de una reproducción del grafo, avisar si el working set es menor que 4×L2 (L2 de 4 MB) y, con un ancho de
banda dado, informar el piso físico y si el candidato es más rápido que ese piso.

#### Scenario: fp16 contra fp32 en un stencil limitado por memoria
- **WHEN** se mide un stencil de 2048² en fp32 y en fp16 con el piso de ancho de banda medido
- **THEN** los dos validan y el speedup de fp16 está entre 1.6× y 2.3×

### Requirement: Piso de ancho de banda
El piso por paso SHALL ser bytes_por_celda × N² / ancho_de_banda, con bytes por celda = lectura y escritura de u y v en
sus dtypes, y el ancho de banda medido por una copia dispositivo a dispositivo (lectura y escritura contadas).

#### Scenario: Cuenta del piso
- **WHEN** N=2048, 16 B/celda y 400 GB/s
- **THEN** el piso es 16·2048²/400e9 s expresado en ms

#### Scenario: Ancho de banda plausible
- **WHEN** se mide el ancho de banda en la RTX 2060 Super
- **THEN** queda entre 250 y 460 GB/s
