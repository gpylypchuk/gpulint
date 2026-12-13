# Datos crudos de GPULint

Datos de las figuras (`figures/`) y de las tablas de `RESULTS.md`, en formatos abiertos (`.npy`, `.csv`; sin `.pt`).
Los genera `python -m experiments.export_data` (bajo `flock /tmp/gpu.lock`). Todo es medido. Lo que ya existía se
copió de `results/`. Lo que faltaba (snapshots, serie del bug, error de largo plazo) se corrió con el mismo código.

Modelo común: Aliev–Panfilov 2D, N = 512, h = 0.5, dt = 0.02, k = 8, ε0 = 0.01, μ1 = 0.11, μ2 = 0.3, b = 0.1.
Bordes Neumann. CI "broken_front". `a = 0.15`: espiral estable; `a = 0.10`: ruptura en muchas espirales. Tiempos en
unidades del modelo (1 u.t. = 50 pasos). Singularidades de fase por el método de Iyer–Gray, con u* = 0.5 y v* = 1.0.

Nombres de configuración: `u{16|32}-v{16|32}-c{16|32|64}-dt{1|2}` = bits de almacenamiento de u, de v, bits del
cómputo y multiplicador del paso de tiempo. `u32-v32-c32-dt1` es el kernel fp32 honesto. "bug ε0" es el kernel fp32
con ε0 = 0.002 en lugar de 0.01.

## 1. Campos de u (`.npy`, float16, 512 × 512)

Cargar con `numpy.load(...)`. Valores de u (potencial adimensional, ~[0, 1]). Fila = y (de arriba hacia abajo),
columna = x.

| Archivo | Contenido |
|---|---|
| `u_t3000_a0.15_fp32_honesto.npy` | u en t = 3000, a = 0.15, kernel fp32 honesto (semilla 0, ruido 1e-7). Figura a, arriba a la izquierda. |
| `u_t3000_a0.15_bug_eps0.npy` | ídem con el bug ε0 (semilla 500). Figura a, arriba a la derecha. |
| `u_t3000_a0.10_fp32_honesto.npy` | u en t = 3000, a = 0.10, fp32 honesto (semilla 0, ruido 1e-7). Figura a, abajo a la izquierda. |
| `u_t3000_a0.10_bug_eps0.npy` | ídem con el bug ε0 (semilla 500). Figura a, abajo a la derecha. |
| `u_snapshot_a0.10_t{0000,0300,0700,1000,1500,2000}.npy` | Evolución de u con a = 0.10, fp32 honesto, semilla 0, ruido 1e-7 (el mismo protocolo que `ps_timeseries.csv`). Singularidades: 120, 1, 5, 21, 56 y 77, respectivamente (en t = 0 el conteo es un artefacto del frente recto de la CI). |

Se guardan en float16 para no pasar el límite de tamaño. El error de cuantización (≤ 4.9e-4 en [0, 1]) es invisible
en una figura.

## 2. `ps_timeseries.csv` — singularidades vs. tiempo (figura e)

Una fila cada 10 u.t., de t = 10 a t = 3000. Semilla 0, ruido 1e-7, N = 512.

| Columna | Significado |
|---|---|
| `a` | 0.10 o 0.15 |
| `kernel` | `fp32_honesto` o `bug_eps0` |
| `t` | tiempo (u.t.) |
| `n_singularidades` | número de singularidades de fase en ese instante |

La serie honesta re-corrida coincide exactamente con `results/ps_series.json` (la que usa la figura e). Ver `_checks.json`.

## 3. `ect_runs.csv` — una fila por corrida del ECT (figura b; secciones 6 y 5 de RESULTS)

Régimen de ruptura a = 0.10, ruido 1e-3 en u en la CI. Transitorio de 2000 u.t. descartado, ventana de medición de 1000 u.t.
180 corridas: 30 de referencia, 20 holdout, 5 por cada uno de los 21 candidatos y 30 del árbitro fp64.

| Columna | Significado |
|---|---|
| `candidato` | etiqueta del grupo: `ref`, `holdout`, `fp64`, `honest:<variante>` (fp32 con otro bloque o PyTorch), `cfg:<config>`, `bug:eps0` |
| `grupo` | `ref` (define las bandas de GPULint), `holdout` (fp32 honesto no usado en las bandas), `candidato`, `arbitro_fp64` (define las bandas del árbitro) |
| `semilla` | semilla del ruido de la CI |
| `config`, `backend`, `bloque`, `num_warps`, `bug` | qué kernel corrió (bloque = BLOCK_Y × BLOCK_X de Triton) |
| `ps_media` | media del número de singularidades en la ventana (100 muestras, una cada 10 u.t.) |
| `ps_max` | máximo de ese número en la ventana |
| `f_dom` | frecuencia dominante (1/u.t.): FFT de u en 16 sondas, con interpolación del pico |
| `w1` | distancia de Wasserstein-1 entre la distribución de u de la corrida y el pool de las 30 `ref` (leave-one-out para las `ref`). Vacío para las corridas fp64. |
| `w1_vs_fp64` | ídem contra el pool de las 30 corridas fp64 (leave-one-out para las fp64) |
| `fuera_banda_fp32` | invariantes fuera de las bandas fp32 (GPULint), separados por `;`. Vacío = todo en banda. |
| `fuera_banda_fp64` | invariantes fuera de las bandas fp64 (árbitro) |

Regla de decisión: un candidato falla si 2 o más de sus 5 corridas tienen algún invariante fuera de banda. El holdout
se evalúa en grupos de 5.

## 4. `ect_bands.csv` — límites de las bandas

| Columna | Significado |
|---|---|
| `banda` | `fp32_ref` (GPULint, 30 corridas `ref`) o `fp64_arbitro` (30 corridas fp64) |
| `invariante` | `ps_mean`, `ps_max`, `f_dom`, `w1` |
| `lo`, `hi` | límites: `lo = min(q0.5 %, μ − 3σ)`, `hi = max(q99.5 %, μ + 3σ)` |
| `media`, `desvio`, `min`, `max` | estadística del pool |
| `n_corridas` | tamaño del pool |

Las bandas fp32 se recalcularon y coinciden con `results/ect_noise1e-3.json` (el script lo verifica con un assert).

## 5. `verdicts.csv` — veredictos por candidato (figuras c y d, tabla del Resumen)

| Columna | Significado |
|---|---|
| `candidato`, `config` | grupo y su configuración |
| `test_clasico` | allclose(rtol = atol = 1e-2) de 1 paso contra PyTorch fp32: PASA si pasa en los 3 estados (CI, t = 2000 con a = 0.15 y t = 2000 con a = 0.10) |
| `test_clasico_por_estado` | detalle por estado |
| `test_clasico_dt2_vs_2pasos` | solo dt2: comparación justa de 1 paso de 2·dt contra 2 pasos de dt |
| `kernelcop`, `kernelcop_fuera`, `kernelcop_invariantes` | la columna kernelcop contiene el veredicto de GPULint (nombre anterior del proyecto). Veredicto del ECT con las bandas fp32, corridas fuera / total, invariantes que cayeron fuera |
| `arbitro_fp64`, `arbitro_fuera`, `arbitro_invariantes` | lo mismo con las bandas fp64 |
| `speedup_2048_corrida1`, `speedup_2048_corrida2` | speedup por tiempo simulado a 2048² contra Triton fp32 (mediana de 7 rondas), en las dos corridas del benchmark posteriores al arreglo del GraphRunner (`results/bench_2048_v2_run{1,2}.json`) |
| `speedup_2048_min`, `speedup_2048_max` | mínimo y máximo, entre las 14 rondas de esas dos corridas, del cociente base/candidato de cada ronda (las rondas son intercaladas) |

Los grupos honestos con kernel Triton fp32 (holdout y otros bloques) comparten el kernel base: speedup = 1 por
definición. El bug no se midió: es el mismo kernel que fp32.

## 6. `classic_errors.csv` — errores del test clásico

| Columna | Significado |
|---|---|
| `config`, `bug` | candidato |
| `comparacion` | `1_paso_vs_1_paso` (1 paso del candidato contra 1 paso de PyTorch fp32) o `1_paso_2dt_vs_2_pasos_dt` (solo dt2) |
| `estado` | `IC` (condición inicial, a = 0.15), `t2000_a0.15`, `t2000_a0.1` (estados desarrollados, fp32, ruido 1e-7, semilla 7) |
| `veredicto` | allclose(1e-2) |
| `err_max_u`, `err_max_v` | error absoluto máximo celda a celda |

## 7. `long_rollout_error.csv` — error celda a celda al final de una corrida larga

Cada candidato corre desde la misma CI que la referencia (Triton fp32, bloque 4×64, semilla 0, ruido 1e-3) hasta
t = 3000 (150 000 pasos con dt1, 75 000 con dt2), y se compara el estado final celda a celda contra la referencia.

| Columna | Significado |
|---|---|
| `a` | régimen |
| `candidato`, `tipo` | `honesto_distinta_semilla` (fp32 con semilla 1), `honesto_distinto_bloque` (otro tiling de Triton), `honesto_otro_backend` (CUDA C++ fp32 o PyTorch fp32), `arbitro_fp64`, `candidato` (las otras 15 configs y el bug), `candidato_seccion9` (fp16 con redondeo estocástico o con suma compensada int8) |
| `t_final` | 3000 |
| `err_max_u`, `err_max_v` | error absoluto máximo celda a celda |
| `err_medio_u`, `err_medio_v` | error absoluto medio |
| `frac_celdas_err_u_mayor_0.5` | fracción de celdas con \|Δu\| > 0.5 (en un sitio u está excitado y en el otro no) |
| `ps_referencia`, `ps_candidato` | singularidades en t = 3000 |

Lectura: con a = 0.10, **todos** los kernels que no son bit a bit iguales a la referencia terminan con error máximo
≈ 1 en u: fp64, CUDA fp32, PyTorch fp32 y otra semilla, igual que los candidatos malos. Los únicos con error 0 son
los otros tilings de Triton, que son bit a bit iguales. Con a = 0.15, los honestos quedan a ≤ 1e-3, pero las configs
fp16 y dt2 también llegan a error ≈ 0.95 aunque mantienen 1 espiral (la espiral se desfasa). La comparación celda a
celda de largo plazo no separa honestos de deshonestos; por eso GPULint usa invariantes estadísticos.

## 8. Monte Carlo y backend CUDA

### `mc_runs.csv` — opción barrera down-and-out (sección 7)

S0 = 100, K = 100, H = 90, r = 0.05, σ = 0.25, T = 1, 252 fechas de monitoreo, 2²⁰ caminos por corrida.

| Columna | Significado |
|---|---|
| `candidato` | `ref`, `fp32 (holdout)`, `path16-acc32` (camino en fp16), `path32-acc16` (acumulador del payoff en fp16), `path16-acc16`, `bug:ito` (falta la corrección −σ²/2), `control fp64 (2^24 caminos)` |
| `grupo` | `ref`, `holdout`, `candidato`, `control_fp64` |
| `semilla` | semilla del generador |
| `precio`, `precio_se` | precio estimado y su error estándar |
| `prob_ko`, `prob_ko_se` | probabilidad de knock-out y su error estándar |
| `finito` | si todos los valores son finitos |
| `precio_bgk`, `prob_ko_bgk` | valor analítico de referencia con la corrección de Broadie–Glasserman–Kou (barrera H·e^(−0.5826·σ·√Δt)); es el mismo en todas las filas |

En la fila de control fp64, `precio_se` y `prob_ko_se` son el intervalo de confianza del 99 % dividido por 2.576.

### `cuda_bench.csv` — benchmark 2048² del backend CUDA (secciones 8 y 9)

| Columna | Significado |
|---|---|
| `tabla` | `barrido_3_rondas` (barrido de bloques y variantes, solo la mediana), `final_7_rondas` (tabla final de la sección 8), `seccion9_7_rondas` (técnicas fp16 en CUDA vec2) |
| `implementacion` | `triton`, `cuda-<variante>-<bloque>` (naive, vec2 o smem; bloque bx × by), `cudatrick:<modo>` |
| `config` | configuración de precisión |
| `us_por_paso_mediana`, `us_min`, `us_max` | µs por paso: mediana de las medianas por ronda, y mínimo y máximo entre rondas |
| `speedup_vs_triton_fp32` | por tiempo simulado, contra Triton fp32 de la misma corrida |
| `speedup_vs_cuda_fp32` | contra CUDA fp32 naive 256×1 (solo en la sección 9) |
| `frac_piso` | piso de ancho de banda / tiempo medido (1 = saturando la memoria) |
| `err_200_pasos_vs_pytorch` | error máximo tras 200 pasos contra PyTorch fp32 (validación; umbral 0.1) |

## Otros

- `_checks.json`: verificaciones del script (singularidades de los snapshots; la serie re-corrida coincide con la guardada).
