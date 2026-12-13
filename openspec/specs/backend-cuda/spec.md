# backend-cuda Specification

## Purpose

Dar un segundo backend de GPU (CUDA C++) para el paso de Aliev–Panfilov, más rápido que Triton en la 2060, que sirve
como base fp32 honesta y como implementación alternativa para contrastar veredictos.

## Requirements

### Requirement: Mismo paso que Triton
El backend CUDA SHALL implementar la misma discretización y el mismo orden de operaciones que el kernel Triton, para
las 16 configuraciones de precisión (dt×2 por el escalar dt), con bordes Neumann.

#### Scenario: Cómputo fp32
- **WHEN** se da un paso con cualquier configuración de cómputo fp32
- **THEN** la diferencia máxima con Triton es ≤ 1e-6

#### Scenario: Cómputo fp16
- **WHEN** se da un paso con cualquier configuración de cómputo fp16
- **THEN** la diferencia máxima con Triton es ≤ 2e-3 (hasta 1 ulp de fp16 por distinta contracción FMA)

#### Scenario: 200 pasos fp32
- **WHEN** se avanzan 200 pasos fp32 a 512² con los dos backends desde la misma CI
- **THEN** u y v difieren menos de 1e-6

#### Scenario: Referencia PyTorch y parámetros del candidato
- **WHEN** se da un paso fp32 contra la referencia PyTorch, o con el bug ε0
- **THEN** coincide con PyTorch hasta 1e-5, y con el bug cambia v pero no u

### Requirement: Variantes bit a bit iguales
Las variantes naive, vec2 (requiere N par) y smem SHALL dar resultados bit a bit iguales entre sí en las 16
configuraciones, incluso con N que no es múltiplo del bloque.

#### Scenario: N=130
- **WHEN** se da un paso con cada variante sobre una grilla de 130
- **THEN** vec2 y smem son bit a bit iguales a naive

### Requirement: Sin fp64
El backend CUDA MUST rechazar configuraciones fp64: el árbitro usa el kernel Triton.

#### Scenario: Configuración fp64
- **WHEN** se pide un paso CUDA con cómputo o almacenamiento fp64
- **THEN** se produce un error de valor

### Requirement: Integración con CUDA Graphs sin copias
Los tensores de torch SHALL pasarse al kernel sin copias y los lanzamientos MUST ir al stream actual de torch, de modo
que se puedan capturar en un CUDA Graph, incluso con tensores vistos por primera vez durante la captura.

#### Scenario: Grafo contra eager
- **WHEN** se avanzan 100 pasos CUDA con grafo y 100 de a uno
- **THEN** los estados son bit a bit iguales

#### Scenario: Tensores nuevos durante la captura
- **WHEN** se captura un grafo de 10 pasos sin warmup sobre tensores nuevos
- **THEN** el resultado es bit a bit igual a 10 pasos eager

### Requirement: Cifras de la sección 8 trazables
Las cifras del backend CUDA que cita la documentación MUST coincidir con `results/cuda_backend.json`.

#### Scenario: Base honesta y u fp16 + v fp32
- **WHEN** se leen las mediciones finales a 2048²
- **THEN** CUDA fp32 naive 256×1 mide 172.7 µs/paso, CUDA vec2 u fp16 + v fp32 130.3 µs/paso, y el cociente redondea a
  1.33×
