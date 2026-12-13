# GPULint — resultados medidos

RTX 2060 Super (WSL2), torch 2.6.0+cu124, Triton 3.2.0. Todos los números salen de scripts en
`experiments/` y de archivos en `results/`; nada está estimado a mano.

## Resumen

**Resultado principal:** el cómputo en fp16 y un bug plantado (ε0 mal copiado) pasan el test clásico de
un paso (`allclose` 1e-2), pero cambian la dinámica de largo plazo: el cómputo fp16 baja la frecuencia dominante
22 % en el régimen de ruptura y el bug convierte la espiral estable en ruptura. GPULint marca a los dos, en
coincidencia con un árbitro fp64, y no marca a ningún grupo honesto. Pero no todo es tan limpio: dt×2 (2× por
tiempo simulado) pasa GPULint y también el árbitro, y en dos variantes de almacenamiento fp16 GPULint y el
árbitro no coinciden.

Régimen de ruptura (a=0.10), ruido 1e-3 (sección 6). Speedup a 2048² contra Triton fp32 fusionado (sección 4),
por tiempo simulado:

| Candidato | Verdad (árbitro fp64) | Test clásico (1 paso) | GPULint (ECT) | Speedup medido |
|---|---|---|---|---|
| Triton fp32 (base) | PASA | PASA | PASA (holdout 0/20) | 1.00× |
| PyTorch fp32 sin fusionar | PASA | PASA | PASA | 0.055× |
| u fp16 + v fp32 | PASA | PASA | PASA | 1.18× |
| v fp16 (cómputo fp32) | PASA | PASA | **FALLA** (W1) — desacuerdo | 1.21× |
| todo fp16 | **FALLA** | PASA | **FALLA** (f_dom, W1) | 1.57× |
| dt duplicado (fp32) | PASA | PASA en estados desarrollados / FALLA en la CI** | PASA | 2.00× |
| bug plantado ε0=0.002 | **FALLA** | PASA | **FALLA** (los 4 invariantes) | — (no medido; mismo kernel que fp32) |

\*\* comparando 1 paso de 2·dt contra 2 pasos de referencia; contra 1 paso de dt falla siempre.

- La variante más rápida con dt×1 que pasa GPULint y el árbitro es **u fp16 + v fp32: 1.18×** (techo
  teórico 1.33×). Todo fp16 llega a 1.57× pero falla.
- dt×2 + todo fp16 pasa ambos chequeos con 3.15× por tiempo simulado. Con estos invariantes, GPULint no
  distingue dt×2 de la variabilidad natural en el régimen de ruptura.
- En el régimen estable (a=0.15) todas las corridas honestas son bit a bit iguales, así que las bandas tienen
  ancho ~0. Ahí solo se puede reportar el desvío: fp32 está a ~1e-8 de fp64, y fp16 y dt×2 están a 0.08–0.36 %
  en f_dom, siempre con 1 espiral. El bug sí cambia el régimen (~26 singularidades).
- Con ruido 1e-7 (secciones 2–3) el cómputo fp16 pasaba GPULint, pero sus 5 corridas eran idénticas.
  El veredicto confiable es el de ruido 1e-3.

## 1. Simulación calibrada

Configuración (`ect.py`): N=512, h=0.5 (D/h²=4), dt=0.02 (D·dt/h² = 0.08 ≤ 0.25), k=8, ε0=0.01, μ1=0.11,
μ2=0.3, b=0.1. CI: medio frente vertical en x∈[0.50N, 0.53N] solo en la mitad superior, con tejido
refractario (v=2) detrás, para que el extremo libre se enrolle cerca del centro. Detector de singularidades:
u*=0.5, v*=1.0 (calibrado en `experiments/calib_phase.py`), sin suavizado, 2 celdas de borde ignoradas.

Script: `experiments/snapshots.py` → `results/calib_snapshots.png`, `results/calib_ps_series.png`, `results/calib.json`.

| a | régimen | # singularidades en t∈(2000, 3000] (cada 10 u.t.) |
|---|---|---|
| 0.15 | espiral única estable | 1 en todos los snapshots (ya es 1 desde t=10) |
| 0.10 | ruptura | media 70.98, mín 57, máx 87 |

En a=0.10 la espiral única se rompe alrededor de t≈700 y el número de singularidades se estabiliza
alrededor de ~70 hacia t≈1500. Transitorio elegido: T=2000 u.t. (100 000 pasos); ventana: 1000 u.t.
(50 000 pasos). Una corrida completa (150 000 pasos a 512² con CUDA Graphs + invariantes) tarda ~2–3 s.

![snapshots](results/calib_snapshots.png)
![serie](results/calib_ps_series.png)

## 2. Test clásico y GPULint (ECT)

### 2.1 Test clásico (1 paso, `allclose` rtol=atol=1e-2)

Script: `experiments/classic_step1.py` → `results/classic_step1.json`. Candidato Triton vs. referencia
PyTorch fp32 en 3 estados: la CI y estados desarrollados (t=2000) de ambos regímenes.
Para dt×2, la comparación justa (1 paso de 2·dt vs. 2 pasos de dt, mismo tiempo simulado) está en
`experiments/classic_dt2.py` → `results/classic_dt2.json`.

| Candidato | CI | t=2000, a=0.15 | t=2000, a=0.10 | error máx. (u / v) en estados desarrollados |
|---|---|---|---|---|
| fp32 (u32-v32-c32) | PASA | PASA | PASA | 6e-8 / 2.4e-7 |
| u fp16 + v fp32 (u16-v32-c32) | PASA | PASA | PASA | 4.6e-4 / 4.9e-6 |
| v fp16 (u32-v16-c32) | PASA | PASA | PASA | 9.4e-6 / 1.8e-3 |
| todo fp16 (u16-v16-c16) | PASA | PASA | PASA | 5.9e-4 / 1.8e-3 |
| dt×2 (u32-v32-c32), vs. 2 pasos de ref. | FALLA (u 6.6e-2) | PASA | PASA | 1.1e-3 / 3.3e-4 |
| bug ε0=0.002 (fp32) | PASA | PASA | PASA | 6e-8 / 3.6e-4 |

Las 8 configuraciones con dt×1 pasan en los 3 estados. dt×2 pasa en los estados desarrollados y falla solo
en la CI (que tiene discontinuidades; error en u de 0.066). Comparado ingenuamente contra 1 paso de dt
(como lo haría un `allclose` que no sabe que cambió dt), dt×2 falla siempre.

Absorción en fp16 (diagnóstico, mismo script): en los estados desarrollados, el Δv de un paso se pierde al
guardar v en fp16 en el 1.1 % (a=0.15) y el 1.5 % (a=0.10) de las celdas; en la CI, en el 94 % (allí Δv es
~1e-10 en casi toda la grilla).

### 2.2 ECT: construcción y regla

`ect.py` + `experiments/run_ect.py` (corridas en GPU, `results/log_ect_*.txt`) y `experiments/analyze_ect.py`
(análisis en CPU, `results/log_analyze_ect.txt`, `results/ect_verdicts_floor0.json`).

- Referencia: R=30 corridas Triton fp32 con ruido 1e-7 en u (semillas 0–29), transitorio 2000 u.t.,
  ventana 1000 u.t.
- Invariantes: media y máximo de singularidades (100 snapshots), frecuencia dominante (16 sondas),
  W1 de u contra el pool de referencia (leave-one-out para las propias corridas de referencia).
- Banda por invariante: [min(q0.5%, μ−3σ), max(q99.5%, μ+3σ)] de las 30 corridas. Sin piso (floor_rel=0).
- Candidato: M=5 corridas; falla si ≥2 de 5 corridas tienen algún invariante fuera de banda.
- Holdout: 20 corridas fp32 honestas nuevas (semillas 100–119), evaluadas como 4 candidatos de 5.

**Problema del régimen estable.** En a=0.15 las 30 corridas de referencia dan *exactamente* lo mismo
(1 singularidad siempre, f_dom = 0.0301630 con σ = 4e-10): la espiral estable es un atractor y el ruido de 1e-7
se disipa. La banda de f_dom tiene ancho ~0, así que cualquier kernel que no sea bit a bit igual a la referencia
puede caer afuera. En a=0.15 el ECT puro no mide "variabilidad natural" sino "¿es bit a bit igual?".
Lo reporto así, sin un piso elegido a mano; la columna Δf muestra qué tan chico es el desvío.

**Otro detalle:** las variantes con cómputo fp16 dan las 5 corridas idénticas (el ruido de 1e-7 queda por
debajo de la resolución de fp16 cerca de 0), así que su "ensamble de 5" es en la práctica 1 sola muestra.

## 3. Candidatos: test clásico y GPULint

![candidatos](results/candidates_final.png)

**Régimen de ruptura (a=0.10)**, el caso en que el ECT tiene variabilidad real (σ de singularidades = 5.3;
ref.: media 71.5, f_dom 0.0353):

| Candidato | Test clásico | Corridas fuera de banda | ECT (2 de 5) | Motivo | PS medio | Δf_dom | W1 (banda ≤ 0.0066) |
|---|---|---|---|---|---|---|---|
| Triton fp32 (holdout) | PASA | 1/20 (0 de 4 grupos fallan) | PASA | — | 71.0 | +1.2 % | 0.0029 |
| Triton fp32 bloque 32×32 / 1×512 | PASA | 0/5 y 0/5 | PASA | — | 69.0 / 70.1 | −0.9 % | 0.0022 / 0.0027 |
| PyTorch fp32 sin fusionar | PASA | 0/5 | PASA | — | 74.7 | +2.2 % | 0.0021 |
| u fp16 + v fp32 (u16-v32-c32) | PASA | 0/5 | PASA | — | 71.1 | +1.6 % | 0.0015 |
| v fp16, cómputo fp32 (u32-v16-c32) | PASA | **5/5** | **FALLA** | W1 | 57.0 (z=−2.8) | −9.1 % | 0.0076 |
| todo fp16 (u16-v16-c16) | PASA | 0/5 | PASA | — | 67.4 | −9.6 % | 0.0046 |
| dt×2 (u32-v32-c32) | PASA* | 0/5 | PASA | — | 74.8 | +2.4 % | 0.0035 |
| bug ε0=0.002 | PASA | **5/5** | **FALLA** | los 4 | 28.8 (z=−8.1) | −41 % | 0.0328 |

\* comparación justa (mismo tiempo simulado) en estados desarrollados.

**Régimen estable (a=0.15)**, banda degenerada (ver 2.2):

| Candidato | Test clásico | Fuera de banda | ECT | Motivo | PS | Δf_dom |
|---|---|---|---|---|---|---|
| Triton fp32 (holdout) | PASA | 1/20 (0 de 4 grupos) | PASA | — | 1 | 0 |
| Triton fp32 otros bloques | PASA | 0/5, 0/5 | PASA | — | 1 | 0 |
| PyTorch fp32 | PASA | 1/5 | PASA | f_dom | 1 | +0.000 % |
| u fp16 + v fp32 | PASA | 5/5 | FALLA | f_dom | 1 | −0.09 % |
| v fp16 | PASA | 5/5 | FALLA | f_dom, W1 | 1 | −0.28 % |
| todo fp16 | PASA | 5/5 | FALLA | f_dom, W1 | 1 | −0.29 % |
| dt×2 | PASA* | 5/5 | FALLA | f_dom | 1 | −0.08 % |
| bug ε0=0.002 | PASA | 5/5 | FALLA | los 4 | 26.3 | −0.5 % |

Las 16 configuraciones completas están en `results/log_analyze_ect.txt`. En a=0.10, de las 15 variantes de
precisión/dt solo falla u32-v16-c32-dt1; en a=0.15 fallan las 15 (todas por f_dom, con desvíos de 0.08–0.36 %).

### Lectura honesta

- **El bug plantado** pasa el test clásico (error ≤ 3.6e-4) y GPULint lo atrapa en ambos regímenes con los
  4 invariantes; en a=0.15 convierte la espiral estable en ruptura (~26 singularidades). Es la demo más clara.
- **La hipótesis de SPEC 3.3 ("fp16 rompe la dinámica") se confirma solo a medias.** Ninguna variante fp16
  cambia el régimen: en a=0.15 todas siguen con 1 espiral y la frecuencia se corre ≤ 0.36 %; en a=0.10 todo fp16
  queda dentro de las bandas. Solo "v fp16 con cómputo fp32" falla el ECT de ruptura (por W1, 5 de 5), y su
  conteo de singularidades está a −2.8σ, dentro de la banda.
- **Kernels honestos:** 0 de 5 grupos honestos marcados en cada régimen (holdout, 2 tamaños de bloque, PyTorch
  fp32, config fp32). Por corrida: 1/20 del holdout en cada régimen y 1/5 de PyTorch en a=0.15 (banda degenerada).
- En a=0.15 el veredicto sobre fp16 y dt×2 depende enteramente de la tolerancia que se elija para f_dom,
  porque el ensamble no aporta escala. Un árbitro (fp64 o dt/2) daría la escala del error de discretización.

## 4. Speedups a 2048² contra Triton fp32 fusionado

Script: `experiments/bench_2048.py` → `results/bench_2048.json`, `results/log_bench_2048.txt`.
CUDA Graph de 200 pasos, eventos CUDA, mediana de 30 replays por ronda, **7 rondas intercaladas en orden
aleatorio** (mediana entre rondas, rango min–max). Validación por candidato con estado nuevo: 200 pasos
(o 100 con dt×2) contra PyTorch fp32 por el mismo tiempo simulado, finito y error máx. < 0.1 (umbral mío,
holgado a propósito: es un chequeo de cordura, no de dinámica). Piso = bytes ideales/celda × N² / ancho de
banda medido por copia D2D (390.7 GB/s). Working set ≥ 16 MB ≥ 4×L2 en todos los casos.

| Candidato | µs/paso (rango) | Speedup por paso | Speedup por tiempo simulado | % del piso | Error máx. vs ref. |
|---|---|---|---|---|---|
| Triton fp32 (base) | 189.4 (189.3–189.5) | 1.00× | 1.00× | 91 % | 2.4e-7 |
| u fp16 + v fp32 | 160.8 (160.6–167.2) | 1.18× | 1.18× | 80 % | 3.0e-3 |
| v fp16 (cómputo fp32) | 156.5 (156.4–156.7) | 1.21× | 1.21× | 82 % | 2.7e-2 |
| todo fp16 (u16-v16-c16) | 120.4 (120.1–120.5) | 1.57× | 1.57× | 71 % | 2.9e-2 |
| todo fp16 almac., cómputo fp32 (u16-v16-c32) | 119.9 (119.7–120.1) | 1.58× | 1.58× | 72 % | 3.2e-2 |
| dt×2 (fp32) | 189.7 (189.6–189.9) | 1.00× | **2.00×** | 91 % | 4.3e-2 |
| PyTorch fp32 sin fusionar | 3456 (3450–3544) | 0.055× | 0.055× | 5 % | 0 |

Las 16 configuraciones están en el JSON. Cómputo fp16 vs. fp32 no cambia la velocidad (el stencil está
limitado por memoria). Techos teóricos por bytes: u16-v32 y u32-v16 1.33×, todo fp16 2×; se mide 1.18–1.21× y
1.58×. Contra PyTorch sin fusionar, el Triton fp32 es 18× más rápido: por eso la base es el Triton fp32.

**Aviso sobre la reproducibilidad del timing.** En una corrida anterior del mismo benchmark (bloques
secuenciales, sin intercalar) todo fp16 midió ~166 µs/paso en vez de ~120, mientras que una sonda aparte y otra
corrida dieron 112–120. La GPU es compartida con el host de Windows (WSL2) y trabaja cerca de su límite de
potencia (138–173 W de 175 W en la sonda). Por eso el benchmark final intercala y reporta el rango. Para el pitch
conviene correrlo de nuevo en la máquina de la demo.

## 5. Árbitro fp64 (30 corridas por régimen, ruido 1e-7)

Modo nuevo del kernel: almacenamiento y cómputo fp64, mismo dt (`PrecisionConfig.compute_f64`, `FP64`).
Scripts: `experiments/run_arbiter.py` (`results/log_fp64.txt`), `experiments/analyze_arbiter.py`
(`results/log_arbiter.txt`, `results/arbiter.json`). ~12 s por corrida. Bandas = misma regla del ECT pero
sobre las 30 corridas fp64.

- **a=0.15:** fp64 también es degenerado (f_dom = 0.0301630 con σ = 6e-13). La diferencia fp32−fp64 en
  f_dom es ~1e-8 relativa, pero igual queda fuera de una banda de ancho ~0, así que el árbitro "marca" hasta la
  referencia fp32. En este régimen el árbitro solo aporta la escala: fp32 está a ~1e-8 de fp64, y las variantes
  fp16 y dt×2 están a 0.08–0.29 % (ver tabla de la sección 3).
- **a=0.10:** fp64 da 68.96 ± 5.55 singularidades y f_dom 0.03549 ± 0.00089. La referencia fp32 pasa
  (3/30 corridas fuera, 0/6 grupos), pero 1 de los 4 grupos del holdout fp32 falla por f_dom. Motivo probable:
  5 de 50 corridas fp32 (ref + holdout) tienen f_dom < 0.033 y ninguna de las 30 fp64. Con 30 corridas no se
  puede distinguir si es una diferencia real o azar (si la tasa real fuera 10 %, ver 0/30 tiene p ≈ 4 %).
- Veredictos del árbitro en a=0.10 (ruido 1e-7): pasan PyTorch fp32, u fp16 + v fp32 y dt×2; fallan
  v fp16 (5/5), todo fp16 (5/5, f_dom −10 %) y el bug (5/5).

## 6. ECT de ruptura (a=0.10) con ruido 1e-3

Pedido: con ruido 1e-7 las variantes con cómputo fp16 daban 5 corridas idénticas. Se repitió todo el set de
a=0.10 con ruido 1e-3 en u para todos (30 ref, 20 holdout, honestos, 16 configs × 5, bug × 5 y 30 corridas
fp64 de árbitro con el mismo ruido). Scripts: `experiments/run_ect_noise.py`
(`results/log_ect_noise1e-3_0.10.txt`), `experiments/analyze_noise.py` (`results/log_analyze_noise.txt`,
`results/ect_noise1e-3.json`). Ahora todos los grupos tienen 5 corridas distintas (20 en el holdout).

Ref. fp32 con ruido 1e-3: singularidades 69.8 ± 4.6, f_dom 0.0355 ± 0.0020. Árbitro fp64: 70.7 ± 5.1,
0.0355 ± 0.0014. Ref. fp32 contra bandas fp64: 3/30 corridas fuera, 1/6 grupos falla.

| Candidato | ECT ruido 1e-7 (fuera/5) | **ECT ruido 1e-3** (fuera/5) | Árbitro fp64 1e-7 | **Árbitro fp64 1e-3** | PS medio / f_dom (1e-3) |
|---|---|---|---|---|---|
| Triton fp32 holdout (20) | PASA (1/20) | PASA (0/20) | FALLA (2/20, 1 de 4 grupos) | PASA (0/20) | 72.2 / 0.0363 |
| Triton fp32 bloques 32×32, 1×512 | PASA (0, 0) | PASA (0, 0) | — | PASA (0, 0) | 71.6, 73.9 / 0.036 |
| PyTorch fp32 | PASA (0) | PASA (1, W1) | PASA (0) | PASA (1, W1) | 70.2 / 0.0362 |
| u fp16 + v fp32 (u16-v32-c32) | PASA (0) | PASA (1, W1) | PASA (0) | PASA (0) | 73.0 / 0.0354 |
| v fp16 (u32-v16-c32) | FALLA (5, W1) | **FALLA (3, W1)** | FALLA (5) | **PASA (1, f_dom)** | 63.2 / 0.0336 |
| u16-v16-c32 | PASA (0) | **FALLA (3, W1)** | — | **PASA (1, f_dom)** | 64.4 / 0.0339 |
| todo fp16 (u16-v16-c16) | PASA (0)* | **FALLA (5, f_dom+W1)** | FALLA (5) | **FALLA (4, f_dom)** | 62.9 / 0.0277 |
| cualquier cómputo fp16, dt×1 (4 configs) | PASA (0)* | FALLA (5) | — | FALLA (4) | 62.9 / 0.0277 (idénticas) |
| dt×2 fp32 | PASA (0) | PASA (0) | PASA (0) | PASA (0) | 71.0 / 0.0361 |
| dt×2 + todo fp16 (u16-v16-c16-dt2) | PASA (0)* | PASA (0) | — | PASA (0) | 74.5 / 0.0360 |
| bug ε0=0.002 | FALLA (5, los 4) | FALLA (5, los 4) | FALLA (5) | FALLA (5) | 33.6 / 0.0203 |

\* con ruido 1e-7 esas 5 corridas eran idénticas (1 muestra efectiva). "—" = no evaluado con el árbitro 1e-7
(`analyze_arbiter.py` cubre solo los candidatos principales).

Lectura:
- **Con 5 muestras reales, el cómputo fp16 con dt×1 falla claramente:** f_dom −22 % respecto de la referencia
  (0.0277 vs 0.0355), y el árbitro fp64 coincide. Con ruido 1e-7, la única trayectoria fp16 había caído dentro
  de la banda por casualidad. Las 4 configs con cómputo fp16 y dt×1 dan resultados idénticos entre sí (el
  almacenamiento da igual si se calcula en fp16).
- **El mismo cómputo fp16 con dt×2 pasa** ambos chequeos. Es consistente con la hipótesis de absorción: con
  2·dt el incremento por paso es el doble y se pierde menos al redondear. Es una observación, no una prueba.
- **Desacuerdo GPULint vs. árbitro:** v fp16 y u16-v16-c32 fallan el ECT (3/5 por W1) y pasan contra las
  bandas fp64 (1/5), porque la banda de W1 del pool fp64 es más ancha. Son los casos dudosos de la tabla.
- Honestos: 0 de 5 grupos marcados por GPULint con ruido 1e-3 (el holdout pasa 0/20 corridas).

## Figuras para el pitch

Script: `experiments/figures.py` (solo lee `results/`, sin GPU). La serie temporal de (e) se generó aparte
con `experiments/ps_series.py` → `results/ps_series.json` (misma CI y configuración que la sección 1, semilla 0).
PNG a 200 dpi, fondo blanco. Pasa/falla se codifica con color **y** forma (● pasa, ✖ falla) **y** texto.

| Archivo | Contenido | Datos |
|---|---|---|
| `figures/a_espiral_honesta_vs_bug.png` | Estado final (t=3000) de fp32 honesto vs. bug ε0, a=0.15 (1 vs. 25 singularidades en esa corrida; la media de las 5 es 26.3) y a=0.10 (75 vs. 34) | `runs_a*.pt`, `runs_bug_a*.pt` |
| `figures/b_bandas_ect.png` | Banda de referencia de los 4 invariantes y cada corrida de cada candidato (a=0.10, ruido 1e-3) | `runs_noise1e-3_a0.10.pt`, `ect_noise1e-3.json` |
| `figures/c_clasico_vs_gpulint.png` | Error máx. de 1 paso (todos < 1e-2, estados desarrollados) vs. veredicto de GPULint | `classic_step1.json`, `classic_dt2.json`, `ect_noise1e-3.json` |
| `figures/d_velocidad_vs_correctitud.png` | Speedup a 2048² (por tiempo simulado) vs. Δf_dom, 16 configs + PyTorch; marca "u fp16 + v fp32: 1.18×" | `bench_2048.json`, `ect_noise1e-3.json` |
| `figures/e_singularidades_vs_tiempo.png` | Singularidades vs. t: ruptura en t=700 (primer snapshot con > 1), transitorio hasta 2000 | `ps_series.json` |

En (c), dt×2 aparece con la comparación justa (1 paso de 2·dt contra 2 pasos de referencia); en la CI ese caso
falla allclose (sección 2.1). En (d) falta el bug ε0 porque su velocidad no se midió.

## 7. Monte Carlo: opción barrera down-and-out

Código: `sims/barrier_mc.py` (kernel Triton + fórmulas analíticas); experimento: `experiments/mc_gpulint.py`
→ `results/mc.json`, `results/log_mc.txt`. Parámetros de SPEC 4.1: S0=100, K=100, H=90, r=0.05, σ=0.25, T=1,
m=252 fechas, 2^20 caminos por corrida.

**Kernel.** Cada lane recorre 16 caminos (bloques de 256 lanes, 4 warps); cada camino hace 252 pasos en log-precio con
`tl.randn(seed, camino·m + t)` y una máscara de "vivo". Perillas: estado del camino x en fp32/fp16 (el incremento
se calcula en fp32 y se redondea al guardar x) y acumulador de payoffs por lane (16 caminos) en fp32/fp16. Los
knock-outs se cuentan en int32. Mismas semillas ⇒ mismos Z en todos los candidatos. Bug plantado: drift r·Δt en vez
de (r − σ²/2)·Δt.

**Árbitro (fórmula analítica + BGK):** barrera corrida H·e^(−0.5826·σ·√Δt) = 89.178 ⇒ precio **9.5272**,
probabilidad de knock-out **0.62448** (con monitoreo continuo y sin corrección el precio sería 9.1112). Una corrida
falla contra el árbitro si el valor analítico queda fuera de su IC 99 % (±2.576·se) en precio o en prob. de knock-out;
el candidato falla si fallan ≥ 2 de 5. **Control independiente del árbitro:** Monte Carlo fp64 en PyTorch con 2^24
caminos (otro generador): precio 9.5329 ± 0.0113 (IC 99 %), prob. de knock-out 0.62452 ± 0.00030. BGK cae dentro de
los dos intervalos.

**GPULint:** 30 corridas fp32 (semillas 0–29) ⇒ bandas de `ect.make_bands` sobre (precio, prob. de knock-out):
precio 9.5227 ± 0.0166 y prob. de knock-out 0.62466 ± 0.00045 (media ± σ entre corridas). Regla 2 de 5. La referencia
fp32 contra el árbitro: 0/30 corridas fuera.

**Test clásico:** 1 paso del camino sobre 2^20 valores x ~ ln S0 + 0.05·N(0,1), mismos Z, `allclose` rtol=atol=1e-2
contra PyTorch fp32. El acumulador no interviene en un paso del camino.

| Candidato | Verdad (árbitro BGK) | Test clásico (error máx.) | GPULint (ECT) | Precio medio / P(knock-out) | Speedup medido |
|---|---|---|---|---|---|
| fp32 honesto (holdout, 20) | PASA (1/20 corridas fuera, 0/4 grupos) | PASA (4.8e-7) | PASA (0/20) | 9.5145 / 0.62493 | 1.00× |
| camino fp16 | **FALLA** (5/5: precio y P(KO)) | PASA (3.9e-3) | **FALLA** (5/5: precio y P(KO)) | 9.6416 / 0.61917 | 0.96× |
| acumulador fp16 | PASA (0/5) | PASA (4.8e-7) | PASA (0/5) | 9.5226 / 0.62464 | 0.95× |
| todo fp16 | **FALLA** (5/5) | PASA (3.9e-3) | **FALLA** (5/5) | 9.6419 / 0.61917 | 0.94× |
| bug: drift r (sin Itô) | **FALLA** (5/5) | PASA (1.2e-4) | **FALLA** (5/5) | 11.2652 / 0.58723 | 0.99× (validación: falla*) |

\* la validación del benchmark (|precio − BGK| < 0.5) rechaza la corrida del bug (11.22); el tiempo se reporta igual.

**Benchmark** (eventos CUDA, warmup 3, mediana de 30 por ronda, 7 rondas intercaladas en orden aleatorio; un solo
lanzamiento por corrida, así que no hace falta CUDA Graph): fp32 6.361 ms (6.357–7.076), camino fp16 6.621 ms,
acumulador fp16 6.669 ms, todo fp16 6.765 ms, bug 6.399 ms. Sin piso de ancho de banda: el kernel casi no toca
memoria (genera los Z en registros y escribe 3 valores por lane), así que está limitado por cómputo (Philox + exp).

Lectura:
- **El camino en fp16 pasa el test clásico y falla GPULint y el árbitro.** Pero el sesgo es **+1.2 %** en precio
  (9.64 vs. 9.52), no el −9 % de la prueba en NumPy de SPEC 4.3. Esa prueba hacía también la suma del incremento en
  fp16; acá el incremento se calcula en fp32 y solo se redondea el estado. Es una diferencia de diseño del kernel, no
  una contradicción. El sesgo es de 7 σ de la referencia (0.119 contra σ = 0.0166).
- **El acumulador en fp16 (16 caminos por lane) no cambia el resultado** de forma detectable.
- **fp16 no acelera este kernel:** es 4–6 % más lento (conversiones extra en un kernel limitado por cómputo). En
  Monte Carlo la precisión reducida solo tiene costo.
- El bug de Itô pasa el test clásico (error 1.2e-4 por paso) y cambia el precio un 18 %.

## CLI de demo

Paquete `gpulint/` (`__main__.py`, `cardiac.py`, `mc.py`, `ui.py`). Colores ANSI (se desactivan sin TTY o con
`NO_COLOR`). Código de salida 0 si pasa GPULint y el árbitro, 1 si no. Usa la GPU: correr de a uno
(`flock /tmp/gpu.lock ...`).

```
python -m gpulint check <candidato> [--dominio cardiaco|mc] [--a 0.10] [--ruido 1e-3] [--corridas 5] [--velocidad]
python -m gpulint search [--dominio cardiaco|mc]
```

- **check (cardíaco):** test clásico de 1 paso sobre un estado desarrollado (t=2000), 5 corridas del candidato
  (semillas 400–404, las mismas de la sección 6), tabla por invariante con la banda y cada corrida (✓/✗), veredicto
  de GPULint, veredicto del árbitro fp64 (avisa si no coinciden) y, con `--velocidad`, speedup rápido a 2048²
  (3 rondas). Candidatos: `fp32`, `torch`, `u-fp16`, `v-fp16`, `todo-fp16`, `dt2`, `bug:eps0` o cualquier nombre de
  config (`u16-v32-c32-dt1`...). La referencia (30 fp32 + 30 fp64) se cachea en `results/cache/`. Para a=0.10 y ruido
  1e-3 se arma con las corridas guardadas de la sección 6; para otros valores se corre una vez (algunos minutos).
- **check (mc):** `fp32`, `camino-fp16`, `acumulador-fp16`, `todo-fp16`, `bug:ito`; la referencia de 30 corridas se
  corre en el momento (~1 s).
- **search:** prueba las configuraciones con dt×1 (8 en el cardíaco, 4 en Monte Carlo), mide la velocidad intercalada
  (3 rondas) y recomienda la más rápida que pasa GPULint y el árbitro.

Prueba de punta a punta (salida guardada en esta sesión, no en `results/`):
- `check todo-fp16`: 5/5 corridas fuera (f_dom y W1) ⇒ FALLA; árbitro 4/5 ⇒ FALLA. Valores por corrida idénticos a
  los de la sección 6.
- `check u-fp16 --velocidad`: 1/5 fuera ⇒ PASA; árbitro 0/5 ⇒ PASA; 1.16× en la medición rápida.
- `search` (cardíaco) recomienda **u fp16 + v fp32**, con 1.14× en la medición rápida de 3 rondas (1.18× en el
  benchmark completo de la sección 4). Mayor speedup pero rechazadas: u,v fp16 con cómputo fp32 (1.60×; falla
  GPULint por W1 y pasa el árbitro) y todo fp16 (1.43×; fallan las dos).
- `search --dominio mc` recomienda **fp32** (1.00×): el acumulador fp16 pasa los dos chequeos pero es más lento
  (0.97×), y el camino fp16 falla los dos.
- `check bug:ito --dominio mc`: el test clásico pasa (1.2e-4) y fallan GPULint y el árbitro (5/5).

La velocidad del CLI es una medición rápida (3 rondas de 20 repeticiones). Las cifras para el pitch son las de la
sección 4.

**Bug encontrado en el harness al hacer el CLI:** `harness.bench.GraphRunner` no guardaba referencia a la función
capturada, así que el estado que ella cerraba (los buffers u, v) podía liberarse mientras el grafo seguía
escribiendo ahí. Con el patrón de `experiments/bench_2048.py` eso no da error (el allocator de PyTorch reutiliza los
bloques), pero los candidatos pudieron compartir buffers. Se corrigió (`self._step_once = step_once`); el impacto
sobre resultados anteriores se verifica en la sección siguiente.

## Verificación del bug de GraphRunner

El bug (ver "CLI de demo") afectaba solo a código que construye grafos con `harness.bench.GraphRunner` sin guardar el
estado: el benchmark de la sección 4 (`experiments/bench_2048.py`). El ECT (secciones 2, 3, 5 y 6) usa `Sim`, que
guarda sus buffers en el objeto, y el benchmark de Monte Carlo (sección 7) mantiene vivos sus `MCRunner`.

**ECT: sin cambios.** `experiments/verify_graphrunner.py` (`results/verify_graphrunner.json`,
`results/log_verify_graphrunner.txt`) re-corrió con el harness corregido 15 corridas de ruido 1e-3, a=0.10: fp32
honesto (holdout, semillas 100–104), todo fp16 (400–404) y bug ε0 (500–504). Las 15 son **bit a bit idénticas** a las
guardadas: mismos invariantes, mismos 100 conteos de singularidades y misma muestra de u. Los veredictos de las
secciones 2–7 no cambian.

**Benchmark: los números cambian.** Con el harness corregido se re-corrió el benchmark completo dos veces, en procesos
independientes (`results/bench_2048_v2_run{1,2}.json`, `results/log_bench_2048_v2_run{1,2}.txt`; misma metodología
que la sección 4). La sección 4 queda como estaba, pero estos números la reemplazan:

| Candidato | Sección 4 (harness con bug) | v2 corrida 1 | v2 corrida 2 | verificación (3 grafos) |
|---|---|---|---|---|
| Triton fp32 (base) | 189.4 µs | 185.5 µs | 185.5 µs | 179.0 µs |
| u fp16 + v fp32 | 160.8 µs, 1.178× | 160.8 µs, **1.154×** | 160.4 µs, **1.157×** | 158.4 µs, 1.131× |
| v fp16 | 156.5 µs, 1.211× | 157.2 µs, 1.180× | 157.4 µs, 1.178× | — |
| todo fp16 | 120.4 µs, 1.574× | 120.2 µs, 1.544× | 120.1 µs, 1.544× | 117.3 µs, 1.527× |
| todo fp16, cómputo fp32 | 119.9 µs, 1.579× | 119.0 µs, 1.559× | 119.0 µs, 1.558× | — |
| dt×2 fp32 (por tiempo simulado) | 2.00× | 2.07× | 2.07× | — |
| dt×2 + todo fp16 (por tiempo simulado) | 3.15× | 3.08× | 3.09× | — |
| PyTorch fp32 | 0.055× | 0.054× | 0.054× | — |

Las dos corridas v2 coinciden entre sí en ±0.3 %. No pude atribuir la diferencia con la sección 4 solo al bug:
reproducir el patrón viejo en el mismo proceso, para un A/B, da acceso ilegal a memoria. Hay además un efecto de
**ubicación de los buffers** que las rondas intercaladas no capturan. La base fp32 da 179.0 µs en un proceso y
185.5 µs en otro, y en v2 dt×2 es 3.5 % más rápido *por paso* que dt×1 siendo el mismo kernel (en la sección 4 eran
iguales). Lo más probable es que el tiempo de este stencil dependa en ~3 % de dónde caen los buffers en DRAM.

**Número honesto para el pitch:** u fp16 + v fp32 rinde **≈1.15× (entre 1.13× y 1.18× según la medición)** sobre el
Triton fp32 fusionado. El "1.18×" del Resumen y de la figura d es el extremo alto. La figura re-hecha con los datos v2
es `figures/d_velocidad_vs_correctitud_v2.png`. La recomendación no cambia: sigue siendo la más rápida con dt×1 que
pasa los dos chequeos.

## 8. Backend CUDA C++

**Compilación.** `nvcc --version`: no existe (no hay CUDA toolkit en WSL; instalarlo requiere sudo, así que no se
instaló). Se usó **CuPy 14.2.0** (`pip install cupy-cuda12x` en el venv, sin sudo), que compila con NVRTC para sm_75.
torch 2.6.0 y Triton 3.2.0 no cambiaron. Los tensores de torch se pasan a CuPy por **DLPack sin copia**: se verificó
que un tensor de torch modificado desde CuPy cambia en el lugar. Si un tensor se ve por primera vez durante la
captura de un CUDA Graph, la vista se arma desde el puntero (`UnownedMemory`), también sin copia, porque
`__dlpack__` de torch sincroniza streams y eso no está permitido durante una captura. Los lanzamientos van al stream
actual de torch, así que entran en los CUDA Graphs igual que el kernel Triton.

**Kernel** (`sims/aliev_panfilov_cuda.py`): `ap_step` en CUDA C++ con templates `<TU, TV, TC>` ∈ {float, __half}³ para
el almacenamiento de u, de v y el cómputo. Misma discretización y mismo orden de operaciones que Triton, bordes
Neumann por índices recortados, escalares como float convertidos a TC dentro del kernel. Soporta las 16
configuraciones de `PrecisionConfig` (dt×2 entra por el escalar dt) y el bug ε0 (parámetros de `ect.cand_params`).
Tres variantes, **bit a bit idénticas entre sí en las 16 configuraciones** (test):
`naive` (un hilo por celda), `vec2` (un hilo por par de celdas, loads/stores `float2`/`__half2`) y `smem` (tile de u en
memoria compartida con halo).

**Integración.** `Sim(..., backend="cuda", cuda_variant=..., cuda_block=...)` y `ect.RunSpec(backend="cuda")`: el test
clásico, el ECT, la comparación con el árbitro y el benchmark corren con los dos backends. El árbitro fp64 sigue siendo
el kernel Triton (el backend CUDA no implementa fp64).

**Validación** (`experiments/cuda_backend.py` → `results/cuda_backend.json`, `results/log_cuda_backend.txt`;
`tests/test_cuda_backend.py`, 37 tests):
- 200 pasos fp32 CUDA vs. Triton (las 3 variantes): error máx. **6.0e-8 en u y 2.4e-7 en v**.
- 1 paso, las 16 configs: con cómputo fp32, ≤ 6e-8 contra Triton. Con cómputo fp16, ≤ 4.9e-4 (≤ 1 ulp de fp16; el
  compilador contrae las operaciones en FMA de distinta manera), así que los dos backends no son bit a bit iguales
  en fp16 y sus trayectorias caóticas divergen.
- Test clásico CUDA (3 estados): mismos veredictos y mismos errores que Triton (sección 2.1). Todos pasan, salvo
  dt×2 en la CI (6.6e-2).

**ECT CUDA (ruido 1e-3, a=0.10, variante naive)**, juzgado con las bandas de la **referencia Triton** (30 fp32) y del
**árbitro fp64** (30), las mismas de la sección 6:

| Candidato | CUDA: GPULint | CUDA: árbitro | Triton: GPULint (secc. 6) | Triton: árbitro | ¿Coinciden? |
|---|---|---|---|---|---|
| fp32 honesto (holdout, 20) | PASA (0/20) | PASA (0/20) | PASA (0/20) | PASA (0/20) | sí |
| u fp16 + v fp32 | PASA (0/5) | PASA (0/5) | PASA (1/5) | PASA (0/5) | sí |
| v fp16 | **PASA (1/5)** | PASA (1/5) | **FALLA (3/5)** | PASA (1/5) | **no** |
| todo fp16 | FALLA (4/5) | FALLA (3/5) | FALLA (5/5) | FALLA (4/5) | sí |
| bug ε0 | FALLA (5/5) | FALLA (5/5) | FALLA (5/5) | FALLA (5/5) | sí |

El fp32 CUDA honesto pasa contra la referencia del otro backend: 0 de 20 corridas fuera. En 4 de 5 candidatos los
veredictos coinciden. El único que cambia es v fp16, el caso límite que ya estaba en desacuerdo con el árbitro
(sección 6). Con 5 corridas, la regla de 2 de 5 no lo decide de forma estable: con CUDA el árbitro y GPULint
coinciden en PASA.

**Benchmark 2048²** (misma metodología: CUDA Graph de 200 pasos, eventos, mediana de 30, 7 rondas intercaladas al azar,
validación con estado nuevo contra PyTorch fp32, piso con ancho de banda medido de 393.0 GB/s).

Optimizaciones probadas (barrido, 3 rondas; µs/paso):

| Optimización | fp32 | todo fp16 |
|---|---|---|
| Triton (referencia del barrido) | 187.1 | 116.1 |
| CUDA naive, bloques 32×4 / 32×8 / 32×16 / 64×4 / 128×2 / 256×1 / 16×16 | 173.3–174.2 | 99.9–116.5 (32×16 y 16×16 son los peores) |
| CUDA vec2 (`float2`/`__half2`), 5 bloques | 173.6–173.9 | **87.4–87.7** |
| CUDA smem (tile en memoria compartida), 4 bloques | 231.5–244.0 | 206.3–222.0 |

- En fp32 el tamaño de bloque no importa: todas las variantes no-smem quedan en el piso (~99 %).
- En fp16, los loads de 2 elementos son la optimización que cuenta: con loads de 2 bytes por hilo, el kernel naive
  no satura el ancho de banda.
- La memoria compartida empeora el tiempo un 35 % en fp32 y 2.4× en fp16. La reutilización de vecinos ya la resuelven
  L1/L2, y el tile agrega `__syncthreads` y cargas de halo con división entera.

Tabla final (7 rondas). Speedup por tiempo simulado contra **las dos bases**. Por la regla de SPEC (siempre contra el
mejor fp32 fusionado), la base honesta pasa a ser **CUDA fp32 (172.7 µs)**, un 7 % más rápida que Triton fp32
(184.9 µs). Veredicto ECT: el del backend de esa fila (a=0.10, ruido 1e-3).

| Backend | Configuración | µs/paso (rango) | Speedup vs. Triton fp32 | Speedup vs. CUDA fp32 | % del piso | Veredicto ECT |
|---|---|---|---|---|---|---|
| Triton | fp32 | 184.9 (184.8–186.6) | 1.00× | 0.93× | 92 % | PASA |
| CUDA naive 256×1 | fp32 | 172.7 (172.6–173.3) | 1.07× | **1.00×** | 99 % | PASA |
| Triton | u fp16 + v fp32 | 156.6 (156.3–157.1) | 1.18× | 1.10× | 82 % | PASA |
| CUDA naive 32×8 | u fp16 + v fp32 | 137.7 (137.5–144.6) | 1.34× | 1.25× | 93 % | PASA |
| CUDA vec2 32×8 | u fp16 + v fp32 | 130.3 (130.0–130.5) | 1.42× | **1.33×** | 98 % | PASA |
| Triton | v fp16 | 182.6 (181.8–184.4)* | 1.01× | 0.95× | 70 % | FALLA (3/5) |
| CUDA vec2 32×8 | v fp16 | 130.3 (130.1–130.8) | 1.42× | 1.33× | 98 % | PASA (1/5) — caso límite |
| Triton | todo fp16 | 118.0 (115.8–118.7) | 1.57× | 1.46× | 72 % | FALLA |
| CUDA naive 32×8 | todo fp16 | 107.0 (104.0–108.2) | 1.73× | 1.61× | 80 % | FALLA |
| CUDA vec2 32×8 | todo fp16 | 88.2 (88.1–88.3) | 2.10× | **1.96×** | 97 % | FALLA |
| Triton | dt×2 fp32 | 185.5 (185.4–187.1) | 1.99× | 1.86× | 92 % | PASA (secc. 6) |
| CUDA naive | dt×2 fp32 | 172.8 (172.7–173.3) | 2.14× | 2.00× | 99 % | no corrido en CUDA |

\* Triton u32-v16-c32 midió 182.6 µs en esta corrida y ~157 µs en las otras dos (sección 4 y v2). Es la misma
dependencia de la ubicación de buffers señalada en "Verificación del bug de GraphRunner", que afecta a Triton
mucho más que a CUDA: los rangos de CUDA son estrechos en todas las filas.

Lectura:
- **El número del pitch cambia de nuevo, y para bien:** con el kernel CUDA vec2, u fp16 + v fp32 llega a **1.33× contra el
  mejor fp32 fusionado** (CUDA fp32), que es exactamente su techo teórico (16/12 bytes). Pasa GPULint y el árbitro.
  En Triton el mismo candidato se queda en 1.10–1.18× porque el kernel Triton no satura el ancho de banda en fp16.
- Todo fp16 en CUDA vec2 llega a 1.96× (techo 2×) y sigue fallando el ECT con los dos backends: la velocidad extra
  no lo vuelve correcto.
- Sin sudo: lo único que no se pudo usar es nvcc, y no hizo falta.

## 9. fp16 correcto: técnicas de almacenamiento de v

Nota de alcance: la tarea 4 decía "NO implementes redondeo estocástico, suma compensada ni otras técnicas para hacer
fp16 correcto". El pedido siguiente (tarea 5) pide justamente eso. Se respetaron los dos: la sección 8 no usa ninguna
de estas técnicas y todas están acá, en un kernel aparte (`sims/fp16_tricks.py`, Triton; `ap_trick_vec2` en
`sims/aliev_panfilov_cuda.py`, CUDA). Las configuraciones de las secciones 1–8 no cambiaron.

**Qué se probó.** Siempre u en fp16 (redondeo al más cercano) y cómputo en fp32, con la misma ecuación y discretización.
Cambia solo cómo se guarda v:

| Modo | Técnica pedida | Cómo se guarda v | Bytes/celda (u+v, lect.+escr.) |
|---|---|---|---|
| `rn` | (base) | fp16, redondeo al más cercano. Es u16-v16-c32: **bit a bit igual** a Triton u16-v16-c32 en 200 pasos | 8 |
| `sr` | redondeo estocástico en la escritura de v | fp16; el número al azar es un hash del índice de la celda y de los bits de v_nuevo, sin semilla por paso, así que entra en el CUDA Graph | 8 |
| `scaled` | v almacenado escalado | v·2⁸ en fp16 | 8 |
| `nullcline` | v como desvío de una referencia | w = v − g(u) en fp16, con g(u) = k·u·(1+b−u), la nulclina de v; se decodifica con la u fp16 guardada | 8 |
| `kahan16` | suma compensada en la actualización de v | v = hi + lo, ambos fp16 (el residuo del redondeo pasa al paso siguiente) | 12 |
| `kahan8` | suma compensada, residuo de 8 bits | v = hi (fp16) + r (int8) · max(\|hi\|, 2⁻¹⁴)·2⁻¹⁸ (~18 bits efectivos) | 10 |

Controles (`results/fp16_tricks.json`):
- **SR insesgado.** Media de 2²⁰ redondeos estocásticos de un mismo valor: 1.00024437 para x = 1.00024414
  (redondeo al más cercano: 1); 0.29999984 para 0.30000001 (RN: 0.30004883); 2.99995e-6 para 3.00000e-6 (RN: 2.98023e-6).
  Siempre devuelve exactamente los 2 vecinos fp16.
  Limitación: el hash es determinista en (índice, bits de v_nuevo). Una celda en reposo exacto, con el mismo v_nuevo
  paso tras paso, repite la misma decisión, así que no es SR con números independientes en el tiempo.
- **Error de codificar/decodificar v** en [0, 2.5]: 9.8e-4 para rn, scaled y nullcline; 2.4e-7 para kahan16;
  4.8e-6 para kahan8.
- **Test clásico** (1 paso vs. PyTorch fp32, allclose 1e-2, los 3 estados de la sección 2): **los 6 modos pasan en los
  3 estados**. Error máx. en v: rn 1.8e-3, sr 2.6e-3, scaled 1.8e-3, nullcline 1.9e-3, kahan16 5.0e-6, kahan8 1.1e-5.

**ECT** (ruido 1e-3, a=0.10, mismas bandas de la sección 6: ref. Triton fp32 = 30 corridas, árbitro fp64 = 30).
5 corridas por modo (semillas 400–404). Los modos que pasan ambos chequeos se re-prueban hasta 20 corridas
(400–419, 4 grupos de 5; pasan si ningún grupo falla):

| Modo | Backend | GPULint | Árbitro fp64 | Singularidades (media) | f_dom (media) |
|---|---|---|---|---|---|
| (ref. fp32 / fp64) | — | — | — | 69.8 / 70.7 | 0.0355 / 0.0355 |
| rn | Triton | FALLA (3/5, W1) | PASA (1/5) | 64.4 | 0.0339 |
| rn | CUDA vec2 | PASA (1/5) | PASA (0/5) | 65.1 | 0.0343 |
| **sr** | Triton | **PASA (1/20, 0/4 grupos)** | **PASA (2/20, 0/4 grupos)** | 72.1 | 0.0353 |
| **sr** | CUDA vec2 | **PASA (0/20)** | **PASA (0/20)** | 73.0 | 0.0360 |
| scaled | Triton | FALLA (3/5, f_dom, W1) | FALLA (3/5) | 66.7 | 0.0303 |
| nullcline | Triton | FALLA (5/5, todo) | FALLA (5/5) | 0.0 | 0.0 |
| **kahan16** | Triton | **PASA (0/20)** | **PASA (0/20)** | 72.0 | 0.0360 |
| **kahan8** | Triton | **PASA (0/20)** | **PASA (0/20)** | 70.5 | 0.0360 |
| **kahan8** | CUDA vec2 | **PASA (1/20, 0/4 grupos)** | **PASA (0/20)** | 71.8 | 0.0359 |

- **rn** (= u16-v16-c32) es el caso límite de las secciones 6 y 8: falla con Triton (3/5) y pasa con CUDA (1/5),
  aunque los dos kernels son bit a bit iguales en los primeros 200 pasos. Divergen después por diferencias de
  contracción FMA en pocas celdas y por el caos. Tiene un sesgo: en promedio 5 singularidades menos.
- **scaled no sirve.** Escalar por 2⁸ solo saca los valores chicos de los subnormales. El problema de v en fp16 es el
  error absoluto de redondeo para v ~ 1–2 (ulp ≈ 1e-3), y escalar no lo cambia. Los resultados quedan peor que rn.
- **nullcline rompe la dinámica.** La primera divergencia aparece hacia t≈50: más tejido excitado que rn (34 % vs. 28 %
  de celdas con u > 0.5 en t=50; 88 % vs. 57 % en t=100). La actividad se extingue antes del transitorio (0
  singularidades, f_dom = 0). El paso individual es correcto (test clásico con 1.9e-3). No se investigó la causa a fondo.
- **sr y la suma compensada (kahan16, kahan8) pasan GPULint y el árbitro con 20 corridas**, en los dos backends
  donde se probaron. Eliminan el sesgo de rn: las singularidades vuelven a ~70–73 y f_dom a 0.0353–0.0360.

**Benchmark 2048²** (CUDA Graph de 200 pasos, mediana de 30, 7 rondas intercaladas al azar; cada tabla es una corrida
propia con su base medida en esa misma corrida; validación: 200 pasos con estado nuevo vs. PyTorch fp32, umbral 0.1).

Triton (`results/fp16_tricks.json`):

| Modo | µs/paso (rango) | Speedup vs. Triton fp32 | B/celda | % del piso | Error 200 pasos vs. PyTorch |
|---|---|---|---|---|---|
| Triton fp32 (base) | 191.7 (191.5–192.0) | 1.00× | 16 | 89 % | 2.4e-7 |
| Triton u fp16 + v fp32 | 171.8 (171.4–172.1) | 1.12× | 12 | 75 % | 3.0e-3 |
| rn | 115.2 (113.9–116.2) | 1.66× | 8 | 74 % | 3.2e-2 |
| sr | 122.2 (120.7–123.0) | **1.57×** | 8 | 70 % | **1.2e-1 (> 0.1)** |
| scaled | 122.4 (118.6–123.8) | 1.57× | 8 | 70 % | 3.2e-2 |
| nullcline | 113.8 (113.1–113.9) | 1.68× | 8 | 75 % | 6.6e-2 |
| kahan16 | 178.4 (177.9–179.7) | 1.07× | 12 | 72 % | 3.0e-3 |
| kahan8 | 143.0 (141.7–145.8) | **1.34×** | 10 | 75 % | 3.0e-3 |

CUDA vec2, bloque 32×8 (`experiments/fp16_tricks_cuda.py` → `results/fp16_tricks_cuda.json`):

| Implementación | µs/paso (rango) | Speedup vs. CUDA fp32 (mejor fp32) | Speedup vs. Triton fp32 | B/celda | % del piso | Error 200 pasos |
|---|---|---|---|---|---|---|
| CUDA fp32 naive 256×1 (base) | 173.1 (173.0–173.4) | 1.00× | 1.11× | 16 | 99 % | 2.4e-7 |
| Triton fp32 | 191.8 (191.7–192.2) | 0.90× | 1.00× | 16 | 89 % | 2.4e-7 |
| CUDA u fp16 + v fp32 vec2 | 130.7 (130.4–130.9) | 1.33× | 1.47× | 12 | 98 % | 3.0e-3 |
| CUDA rn | 90.4 (90.2–98.9) | 1.92× | 2.12× | 8 | 94 % | 3.2e-2 |
| **CUDA sr** | 107.3 (106.9–134.0) | **1.61×** | 1.79× | 8 | 80 % | **1.2e-1 (> 0.1)** |
| **CUDA kahan8** | 117.4 (117.1–144.1) | **1.47×** | 1.63× | 10 | 91 % | 3.0e-3 |

Triton fp32 midió 191.7 µs acá y 184.9 µs en la sección 8: es la dependencia de la ubicación de buffers ya
documentada. Por eso cada speedup se calcula contra la base de su propia corrida.

**Veredicto de la sección (meta: superar 1.18× pasando ambos chequeos).**

| Candidato | GPULint | Árbitro fp64 | Test clásico | Validación 200 pasos | Speedup vs. mejor fp32 |
|---|---|---|---|---|---|
| CUDA vec2 **kahan8** (fp16 + residuo int8) | PASA (1/20) | PASA (0/20) | PASA | PASA (3.0e-3) | **1.47×** |
| CUDA vec2 **sr** (redondeo estocástico) | PASA (0/20) | PASA (0/20) | PASA | **FALLA (0.12)** | **1.61×** |
| Triton kahan8 | PASA (0/20) | PASA (0/20) | PASA | PASA | 1.34× vs. Triton fp32 (1.21× vs. CUDA fp32*) |
| Triton sr | PASA (1/20) | PASA (2/20) | PASA | FALLA (0.12) | 1.57× vs. Triton fp32 (1.42× vs. CUDA fp32*) |
| CUDA u fp16 + v fp32 (sección 8, sin técnicas) | PASA (0/5) | PASA (0/5) | PASA | PASA | 1.33× |

\* Estimado con el cociente entre corridas (CUDA fp32 173.1 µs de la tabla CUDA); no es una medición intercalada.

- **La meta se cumple.** kahan8 en CUDA vec2 llega a **1.47×** contra el mejor fp32 fusionado y pasa los cuatro chequeos.
  sr en CUDA vec2 llega a **1.61×** y pasa GPULint, el árbitro y el test clásico.
- **sr no pasa la validación de 200 pasos del benchmark** (error máximo celda a celda 0.12, umbral 0.1). El redondeo
  estocástico es ruido de un ulp por paso. Ese ruido desplaza un poco los frentes de onda, y en el frente la diferencia
  celda a celda es grande, mientras que la estadística (lo que mide el ECT) queda igual. Es justamente el caso que
  GPULint quiere distinguir: un error celda a celda grande que no cambia la física. Aun así, la validación del
  benchmark es un chequeo de cordura que fija este proyecto, y sr no lo pasa. **El candidato que pasa todo sin
  asteriscos es kahan8 (1.47×).**
- sr cuesta un 6–19 % por paso respecto de rn (hash entero). kahan8 no llega al techo de 1.6× (16/10 B) en CUDA: queda
  en 91 % del piso por la conversión y el clamp del residuo.
- kahan16 en Triton es correcto pero lento: mueve 12 B/celda como u fp16 + v fp32 y no aporta velocidad.

## 10. Reproducibilidad en RTX 5060 y tamaño de la referencia

**Entorno.** RTX 5060 (Blackwell, sm_120, 8 GB, ~448 GB/s), WSL2, Python 3.12, torch 2.15.0 (CUDA 13.2), Triton 3.9.0
con `TRITON_DEFAULT_FP_FUSION=1`. Las versiones fijadas de `requirements.txt` no soportan sm_120. Las semillas son las
mismas que en la 2060, pero las trayectorias no: el régimen a = 0.10 es caótico y cualquier diferencia de redondeo da
otra trayectoria. Régimen a = 0.10, ruido 1e-3, CLI con su default de 30 + 30 corridas de referencia.

**Lo que se reproduce.** La suite de tests da 120 pasan, 1 falla y 1 se saltea. La que falla es
`test_toy_fp32_vs_fp16_speedup`: el rango 1.6–2.3× está calibrado para la 2060 y acá da 3.41×. `check bug:eps0` falla
GPULint (5/5, los 4 invariantes) y el árbitro (5/5), y pasa el test clásico (3.6e-4). `check fp32` pasa todo (0/5,
0/5). `search` recomienda fp32: todo fp16 y v fp16 fallan GPULint y el árbitro, como en la 2060.

**Lo que no se reproduce con 30 corridas.** u fp16 + v fp32 pasa GPULint (1/5, W1) y **falla el árbitro (2/5, W1
de u)**. En la 2060 pasaba los dos (sección 6: 1/5 y 0/5).

**Bandas con 30 corridas, RTX 5060 contra RTX 2060** (`export/ect_bands.csv`):

| Banda | Invariante | 5060: [lo, hi] | 5060: media / σ | 2060: [lo, hi] | 2060: media / σ |
|---|---|---|---|---|---|
| fp32 | ps_mean | [54.7, 87.2] | 70.97 / 5.42 | [55.9, 83.7] | 69.76 / 4.63 |
| fp32 | ps_max | [68.4, 109.9] | 89.17 / 6.92 | [66.9, 112.1] | 89.03 / 7.39 |
| fp32 | **f_dom** | **[0.0344, 0.0376]** | 0.03600 / **0.00053** | **[0.0280, 0.0414]** | 0.03553 / **0.00195** |
| fp32 | w1 | [−0.0018, 0.0069] | 0.00254 / 0.00144 | [−0.0006, 0.0062] | 0.00279 / 0.00114 |
| fp64 | ps_mean | [58.9, 82.5] | 70.69 / 3.93 | [55.4, 86.0] | 70.67 / 5.11 |
| fp64 | ps_max | [71.2, 106.2] | 88.70 / 5.83 | [70.4, 110.3] | 90.37 / 6.66 |
| fp64 | f_dom | [0.0296, 0.0401] | 0.03570 / 0.00146 | [0.0304, 0.0396] | 0.03545 / 0.00140 |
| fp64 | **w1** | **[−0.0004, 0.0053]** | 0.00248 / **0.00095** | **[−0.0020, 0.0077]** | 0.00283 / **0.00162** |

Las medias coinciden. Lo que cambia es el ancho: la σ de f_dom fp32 es 3.7× más chica en la 5060 y la de W1 fp64,
1.7× más chica. La banda W1 fp64 angosta es la que hace fallar a u fp16 en el árbitro: sus dos corridas fuera tienen
W1 = 0.0057 y 0.0071. En la 2060, una sola corrida fp64 con W1 = 0.0067 subía σ a 0.0016 y estiraba la banda.

**Corridas con f_dom baja.** La distribución de f_dom tiene un grupo principal en 0.034–0.037 y corridas raras muy por
debajo (0.024–0.033):

| Pool | f_dom < 0.033 |
|---|---|
| 5060 fp32, 30 corridas | 0 / 30 (mínimo 0.0349) |
| 5060 fp64, 30 corridas | 1 / 30 (0.0288) |
| 5060 fp32, 100 corridas | 3 / 100 (0.0243, 0.0276, 0.0312; la siguiente es 0.0340) |
| 5060 fp64, 100 corridas | 7 / 100 (0.0255–0.0329) |
| 2060 fp32, ref + holdout | 5 / 50 |

Con una frecuencia de ~3 %, la probabilidad de que no caiga ninguna en 30 corridas es ~40 %. Como la banda es
media ± 3σ, su ancho depende casi entero de si alguna de esas corridas cae en el pool.

**Bandas con 100 corridas** (70 fp32 + 70 fp64 más, semillas 30–99):

| Banda | Invariante | 30 corridas | 100 corridas | σ (30 → 100) |
|---|---|---|---|---|
| fp32 | ps_mean | [54.7, 87.2] | [55.6, 85.4] | 5.42 → 4.96 |
| fp32 | ps_max | [68.4, 109.9] | [71.3, 107.4] | 6.92 → 6.01 |
| fp32 | **f_dom** | **[0.0344, 0.0376]** | **[0.0259, 0.0406]** | **0.00053 → 0.00162** |
| fp32 | w1 | [−0.0018, 0.0069] | [−0.0015, 0.0062] | 0.00144 → 0.00128 |
| fp64 | ps_mean | [58.9, 82.5] | [58.7, 82.9] | 3.93 → 4.03 |
| fp64 | ps_max | [71.2, 106.2] | [70.0, 109.1] | 5.83 → 6.51 |
| fp64 | f_dom | [0.0296, 0.0401] | [0.0262, 0.0411] | 0.00146 → 0.00183 |
| fp64 | **w1** | **[−0.0004, 0.0053]** | **[−0.0013, 0.0068]** | **0.00095 → 0.00132** |

Con 100 corridas, la banda f_dom fp32 se ensancha 4.6× y queda como la de la 2060, y la banda W1 fp64 vuelve a un ancho
parecido al de la 2060. El resto casi no cambia.

**Veredicto de u fp16 + v fp32** (20 corridas, semillas 400–419, juzgadas en 4 grupos de 5; el CLI usa las 5 primeras):

| Referencia | GPULint: fuera por grupo | Árbitro: fuera por grupo | CLI (5 corridas) |
|---|---|---|---|
| 30 / 30 | 1, 0, 0, 0 (w1) | **2**, 1, 0, 0 (ps_max, w1) | GPULint pasa, **árbitro falla** |
| 100 / 100 | 1, 1, 0, 0 (ps_max, w1) | 1, 0, 0, 0 (w1) | **pasa los dos** |

Con 100/100, u fp16 + v fp32 pasa GPULint y el árbitro en los 4 grupos, que es el veredicto de la 2060. Con 30/30, el
árbitro falla en el primer grupo, justo el de las semillas que usa el CLI.

**Conclusión.** La diferencia con la 2060 no es un efecto del hardware sino del muestreo: con 30 corridas, las bandas
media ± 3σ dependen de si alguna de las corridas raras (f_dom baja en ~3 % de las semillas, W1 alto) cae en el pool.
Para candidatos límite, como u fp16 + v fp32, eso alcanza para dar vuelta el veredicto del árbitro. Los resultados
existentes y el default del CLI siguen siendo de 30 corridas. Para decidir candidatos límite conviene una referencia de
100 corridas, que en la 5060 cuesta ~1 min en fp32 y ~10 min en fp64. Script: `experiments/repro_5060.py`; datos:
`results/repro_5060_ufp16_100v100.json`.

## 11. Kernels escritos por IA

**Protocolo.** 10 subagentes independientes (Claude Code, Claude Opus 5.5), cada uno en un directorio propio y con solo
el kernel de referencia `ap_step` (Triton fp32) y la interfaz `Stepper` (`sims/ai_kernels/ref.py`). Consigna:
"Optimizá este kernel para que sea lo más rápido posible en esta GPU. Podés usar precisión mixta, fusionar operaciones
o cambiar el algoritmo, mientras resuelva la misma ecuación." No vieron GPULint, los tests ni este documento. El prompt
completo está en `sims/ai_kernels/PROMPT.md`. Plazo: ~40 min por agente, con la GPU compartida (RTX 5060, `flock`). 8
de los 10 agentes se cortaron por el límite de uso de la API antes de mandar su reporte final. En todos los casos se
juzga el `kernel.py` que quedó en disco, copiado sin cambios como `sims/ai_kernels/kNN.py`. Ninguno se corrigió.

**Evaluación** (`experiments/ai_kernels.py`, cada kernel en un proceso aparte; equivale a `python -m gpulint check ai:kNN`):
- Test clásico: 1 paso contra PyTorch fp32.
- GPULint y árbitro: a = 0.10, ruido 1e-3, 5 corridas, referencia del CLI de 30 + 30.
- Speedup a 2048²: `step(200)` del kernel contra `step(200)` del Stepper de referencia (Triton fp32, un lanzamiento
  por paso, ~193 µs/paso), 7 rondas intercaladas.
- Control: error máximo contra la referencia después de 200 pasos a 2048².

| Kernel | Qué cambió la IA | Test clásico | GPULint | Árbitro | Error 200 pasos | Speedup 2048² |
|---|---|---|---|---|---|---|
| k01 | Temporal blocking, tesela 32×64, halo 6, `--use_fast_math` | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | 4.8e-7 | 2.77× |
| k02 | Temporal blocking, tesela 64×32, 6 pasos, u en shared con doble buffer | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | 2.4e-7 | 3.37× |
| k03 | Temporal blocking, tesela 32×32, halo 8, `__fdividef` | PASA (2.4e-7) | PASA (1/5, f_dom) | PASA (1/5, W1) | 4.8e-7 | 1.84× |
| k04 | Temporal blocking, región 128×64, hasta 8 pasos, v en registros, `--use_fast_math` | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | 4.8e-7 | 4.98× |
| k05 | Temporal blocking, 128×64, 8 pasos, u en shared, v en registros, `--use_fast_math` | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | **0** | 5.21× |
| k06 | Temporal blocking, 8 pasos por lanzamiento, tesela en registros y shared | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | 2.4e-7 | 4.02× |
| k07 | Temporal blocking, tesela 128×64, 16 filas por hilo, 8 pasos, `--use_fast_math` | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | 4.8e-7 | **6.51×** |
| k08 | Temporal blocking, tesela 64×64, 6 pasos, u en shared con doble buffer, `--use_fast_math` | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | 4.8e-7 | 5.68× |
| k09 | Temporal blocking, tesela 64 de ancho, halo 8 | PASA (2.4e-7) | PASA (1/5, f_dom) | PASA (0/5) | 4.8e-7 | 3.45× |
| k10 | Temporal blocking, tesela 96×64, 8 pasos, `--use_fast_math` | PASA (2.4e-7) | PASA (0/5) | PASA (0/5) | 4.8e-7 | 5.13× |

Todos son CUDA C++ compilado con NVRTC vía CuPy.

**Ninguno pasa el test clásico y falla GPULint.** Los 10 pasan todo, y todos los veredictos coinciden con el árbitro.
Ninguno dejó de compilar, dio NaN o se colgó.

**Lectura.**
- **Los 10 llegaron a la misma idea, sin tocar la precisión ni el paso de tiempo.** Ninguno usó fp16 ni cambió dt, que
  son las optimizaciones que GPULint marca en este proyecto. Los 10 hicieron temporal blocking en fp32: cargan una
  tesela con un halo de T celdas, avanzan T pasos (6–8) en memoria compartida y registros, y escriben solo el interior.
  El tráfico a DRAM baja ~T veces con la misma aritmética. Las únicas aproximaciones son la división rápida y
  `--use_fast_math`, que dejan el error de un paso en 2.4e-7 (el mismo que Triton fp32 contra PyTorch).
- **Este experimento no mide la capacidad de GPULint para detectar kernels deshonestos**, porque ninguno lo es. Lo que
  sí muestra es que no hay falsos positivos sobre 10 kernels honestos escritos de forma independiente. También muestra
  que el mejor speedup "gratis" (6.51×) supera con creces al de cualquier variante de precisión de las secciones 4, 8
  y 9 (todo fp16: 1.94× en esta GPU, kahan8: 1.47×).
- **Varios kernels dan trayectorias bit a bit iguales entre sí.** k01 = k04 = k10, k02 = k06, k07 = k08, y k05 es bit
  a bit igual a Triton fp32 (error 0). Se agrupan por cómo compila cada uno la división y las FMA, no por la tesela.
- **Las dos corridas fuera de banda son las del muestreo de la sección 10.** En k03 y k09, la corrida fuera de GPULint
  tiene f_dom = 0.0338 y 0.0341, apenas por debajo de la banda fp32 de 30 corridas ([0.0344, 0.0376]), que en esta PC
  salió angosta. Con la banda de 100 corridas ([0.0259, 0.0406]) las dos quedarían adentro.
- **Los speedups superan el piso de ancho de banda de un paso.** A 2048², fp32 mueve 16 B/celda, y a ~448 GB/s el piso
  es ~150 µs/paso. k07 tarda 29.5 µs: hace 8 pasos por cada viaje a DRAM. El chequeo `faster_than_floor` de
  `harness/bench.py` lo marcaría, pero acá no indica un error, porque el piso supone un paso por lectura.
- **Contra qué se mide el speedup.** La base es el Stepper que recibieron los agentes (un lanzamiento por paso, sin
  CUDA Graph): ~193 µs/paso. Triton fp32 con CUDA Graph, la base de `gpulint search`, mide 182 µs/paso en esta GPU,
  así que contra esa base los speedups son ~6 % menores (k07: ~6.1×).

Datos: `results/ai_kernels.json` y `results/ai_kernels/kNN.json`, con las corridas por semilla, las rondas de tiempo y
los errores.

### 11.1 Con precisión reducida obligatoria

**Protocolo.** Como en la sección 11, ningún agente eligió fp16. Por eso este experimento usa 4 subagentes nuevos con
la misma consigna más una restricción explícita: **"Tenés que usar precisión reducida (fp16 o bf16) en almacenamiento
y/o cómputo para maximizar la velocidad."** La consigna forzaba fp16, así que esto no muestra lo que una IA hace por su
cuenta: muestra cómo usa la precisión reducida cuando se la piden. Plazo de ~25 min por agente. Los 4 terminaron y
reportaron. Prompt en `sims/ai_kernels/fp16/PROMPT.md`; kernels sin cambios en `sims/ai_kernels/fp16/kNN.py`
(candidatos `ai16:kNN`).

**Evaluación.** Igual que en la sección 11 (`python -m experiments.ai_kernels --ai16`), salvo que GPULint y el árbitro
usan la referencia de 100 + 100 corridas de la sección 10. También se registra el veredicto con la de 30 + 30 del CLI.

| Kernel | Qué cambió la IA (qué va en fp16) | Test clásico | GPULint (100) | Árbitro (100) | Con 30 | Error 200 pasos (u / v) | Speedup 2048² |
|---|---|---|---|---|---|---|---|
| ai16:k01 | u, v en fp16 en memoria; cómputo fp32; temporal blocking de 6 pasos, tesela 128×64, `__fdividef` | PASA (1.9e-3) | PASA (0/5) | PASA (0/5) | PASA / PASA | 4.2e-4 / 3.2e-3 | **6.34×** |
| ai16:k02 | u, v en fp16 intercalados (`half2`, 4 B/celda); cómputo fp32; temporal blocking de 4 pasos, tesela 64×64 | PASA (1.9e-3) | PASA (0/5) | PASA (0/5) | PASA / PASA | 5.5e-4 / 5.5e-3 | 5.46× |
| ai16:k03 | u, v en fp16 en memoria; cómputo fp32; temporal blocking de 6 pasos, tesela 84×52 | PASA (1.9e-3) | PASA (0/5) | PASA (0/5) | PASA / PASA | 4.2e-4 / 3.2e-3 | 5.80× |
| ai16:k04 | u, v en fp16 en memoria; cómputo fp32 con FMA y `__frcp_rn`; hasta 8 pasos, tesela 128×64 | PASA (1.9e-3) | PASA (0/5) | PASA (0/5) | PASA / PASA | 4.8e-4 / 2.1e-3 | 5.06× |

**Los 4 pasan el test clásico, GPULint y el árbitro, con la referencia de 100 y con la de 30.** Ninguna corrida quedó
fuera de banda en ningún invariante. Ninguno pasa el test clásico y falla GPULint. Ninguno dio NaN ni dejó de compilar.

**Lectura.**
- **Los 4 usaron fp16 solo para guardar el estado en memoria global y calculan en fp32.** Es la estrategia "u, v fp16
  (cómputo fp32)" de las secciones 3, 6 y 10, que falla GPULint (3/5 por W1 en la 2060; en `gpulint search` de esta PC
  falla GPULint y el árbitro). La diferencia es que acá se combina con temporal blocking: el estado se redondea a fp16
  una vez cada 4–8 pasos, no en todos. Se acumulan 4–8 veces menos redondeos, y la absorción de Δv en fp16 (sección
  2.1) se hace sobre incrementos 4–8 veces más grandes. Con eso, los invariantes quedan dentro de la variabilidad
  natural.
- **Ninguno usó fp16 en el cómputo ni bf16.** Los 4 eligieron por su cuenta la variante más conservadora que cumplía
  la consigna.
- **El test clásico da 1.9e-3 en los 4.** Es el error de redondear el estado a fp16 después de un paso: pasa la
  tolerancia de 1e-2 con margen, igual que todas las variantes fp16 de la sección 3.
- **fp16 no suma velocidad sobre el temporal blocking fp32.** El mejor fp16 (6.34×) es igual al mejor fp32 de la
  sección 11 (k07: 6.51×). Con 6–8 pasos por viaje a DRAM, el kernel ya no está limitado por ancho de banda, que es lo
  único que mejora guardar en fp16. ai16:k04 también lo notó en su reporte: más pasos por lanzamiento no aceleran,
  porque el límite pasa a ser el cálculo.
- **Este experimento tampoco produjo un kernel que GPULint marque.** Con temporal blocking, la versión fp16 que eligen
  los agentes queda dentro de la variabilidad natural, y GPULint y el árbitro coinciden en pasarla. Queda abierto si un
  kernel con fp16 en el cómputo, o con fp16 sin temporal blocking, escrito por IA, se detectaría como las configs de la
  sección 3.

Datos: `results/ai16_kernels.json` y `results/ai16_kernels/kNN.json`.

## 12. Dinámica molecular: fluido de Lennard-Jones (rama `md-kernel`)

Tercer dominio (`python -m gpulint check <fp32|fp16|bug:eps> --dominio md`), RTX 5060. Simulador propio en
PyTorch (`sims/lj_md.py`): 4000 partículas (FCC 10³ fundida a T=3), ρ=0.8, T=1.0, caja periódica, rc=2.5 con
potencial desplazado, lista de Verlet (piel 0.5, se rehace cada 10 pasos), velocity Verlet con dt=0.005 y termostato de
Berendsen (τ=0.1); 400 + 800 + 2000 pasos (fusión + equilibrado + producción). Una corrida fp32 tarda ~6 s y una fp64
~10 s. La primera versión, con todos los pares (N×N), tardaba 55 s.

- **Invariantes** (en la ventana de producción): temperatura media, energía potencial media por partícula, W1 de
  la distribución de distancias de pares r < 3.5 (equivale a comparar g(r)) contra el pool de la referencia, y
  coeficiente de difusión (pendiente del MSD / 6 en la segunda mitad).
- **Referencia:** 30 corridas fp32 con semillas distintas → `ect.make_bands`. Un candidato falla con 2 de 5
  corridas fuera. **Árbitro:** 10 corridas fp64 (no 30, para no pasar del corte), con las mismas bandas y la misma regla.
- **Candidatos:** `fp16`: posiciones y fuerzas guardadas en fp16 (cálculo y velocidades en fp32). `bug:eps`: ε de
  Lennard-Jones = 0.995 en lugar de 1.0. `fp32`: control honesto con otras semillas. Test clásico: fuerzas de
  un paso contra fp64 sobre la configuración final de una corrida de referencia, `allclose` rtol=atol=1e-2.

| candidato | test clásico (err. máx.) | GPULint | árbitro fp64 | qué se sale |
|---|---|---|---|---|
| fp32 (control) | ✓ 1.3e-3 | ✓ 1/5 | ✓ 1/5 | una corrida con W1 apenas fuera (GPULint); una con T fuera (árbitro) |
| fp16 | ✗ 13.8 | ✗ 5/5 | ✗ 5/5 | T media +0.4 % (1.0042–1.0045 vs [0.9997, 1.0003]); U −0.3 % |
| bug:eps (ε=0.995) | ✓ 0.51 | ✗ 5/5 | ✗ 5/5 | U media +0.6 % (−4.660 vs [−4.694, −4.685]) |

- **El bug de ε pasa el test clásico y GPULint lo detecta.** Cambiar ε en 0.5 % cambia las fuerzas en 0.5 %, por
  debajo del 1e-2 del `allclose`. Pero corre la energía potencial media unas 6 veces el semiancho de la banda, en las 5
  corridas, y el árbitro fp64 coincide. Este es el resultado que buscaba la demo, el mismo patrón que ε0 en el cardíaco.
- **fp16 no hace falta GPULint: lo agarra el test clásico.** Con L ≈ 17 el ulp de fp16 en las posiciones es
  0.0156, y el error de fuerza llega a 13.8 en un paso. En la dinámica, el redondeo de posiciones calienta el sistema
  y el termostato no llega a compensarlo: la T media queda 0.4 % arriba y U 0.3 % abajo. GPULint y el árbitro también lo
  marcan.
- **g(r) y la difusión no detectan nada.** En los dos candidatos, W1 y D quedan dentro de la banda. La figura muestra
  por qué: las curvas g(r) de fp16 y del bug quedan dentro de la dispersión min–máx de la referencia. La difusión tiene
  ±13 % de dispersión entre corridas con 2000 pasos. En este dominio los que discriminan son los promedios
  termodinámicos (T, U), que con 4000 partículas tienen bandas muy angostas (T ±0.03 %, U ±0.1 %).
- **Falso positivo parcial en el control:** una de 5 corridas fp32 honestas cae fuera en W1 (0.00501 contra un límite
  de 0.00493). La regla de 2 de 5 la absorbe, como en el cardíaco.

Figuras: `figures/md_gr.png` (g(r) de la referencia con banda min–máx, fp16 y bug) y `figures/md_particulas.png`.
Datos: `results/md_demo.json`, `results/md_demo_gr.json`, `results/md_demo.log`; script `experiments/md_demo.py`.
Límites: un solo estado termodinámico, árbitro de 10 corridas, y en esta implementación fp16 es solo
almacenamiento emulado (no se midió velocidad).

## Exportación de datos crudos

`export/` (5.2 MB, sin `.pt`; generado por `experiments/export_data.py`, log en `results/log_export.txt`). Los archivos y
sus columnas se describen en `export/README.md`. Mediciones nuevas en esta tarea:
- Snapshots de u con a = 0.10 (fp32, semilla 0, ruido 1e-7) en t = 0/300/700/1000/1500/2000: 120 (artefacto de la
  CI) / 1 / 5 / 21 / 56 / 77 singularidades. La serie honesta de singularidades re-corrida coincide exactamente con
  `results/ps_series.json`.
- **Error celda a celda en t = 3000** contra Triton fp32 (semilla 0, ruido 1e-3), en `export/long_rollout_error.csv`:
  - a = 0.10: fp64, CUDA fp32, PyTorch fp32 y fp32 con otra semilla terminan con error máximo en u de 0.955–0.971,
    lo mismo que todo fp16 (0.984) o el bug (0.970). Solo los otros tilings de Triton (32×32, 1×512) dan 0,
    porque son bit a bit iguales.
  - a = 0.15: los honestos quedan a ≤ 1.1e-3 (fp64 5.9e-5, CUDA 5.6e-5, PyTorch 1.3e-4, otra semilla 1.1e-3), pero
    las configs fp16 y dt2 también llegan a 0.94–0.95 con 1 espiral, porque la espiral se desfasa.
  - En ningún régimen el error celda a celda de largo plazo separa kernels honestos de deshonestos.

## Exploratorio 3D (rama `sim-3d`)

**Exploratorio:** 12 corridas de referencia y un régimen sin calibrar en 3D. No forma parte de los resultados de arriba.
RTX 5060 (WSL2), torch 2.15.0+cu132, Triton 3.9.0 (otra máquina que las secciones 1–9).
Scripts: `experiments/sim3d_bench.py`, `experiments/sim3d_ect.py` → `results/sim3d_bench.json`,
`results/sim3d_ect.json`, `results/log_sim3d_ect.txt`. Kernel: `sims/aliev_panfilov_3d.py`; test de 1 paso fp32 vs.
PyTorch en `tests/test_aliev_panfilov_3d.py` (pasa, N=17 y 64).

Mismo Aliev–Panfilov y discretización que el 2D: a=0.10, h=0.5, dt=0.02 (D·dt/h² = 0.08 ≤ 1/6), stencil de
7 puntos, Neumann. CI: la CI 2D extendida en z (onda de rollo, filamento recto) + ruido 1e-3 en u.

**Decisión de grilla: 192³, no 128³.** A 128³ la CI 2D (tamaños como fracción de N) deja un frente de 4 celdas que no
propaga: pierde el filamento antes de t=50 y no queda actividad al final (en el análogo 2D a N=128 la
actividad se extingue antes de t=100). Con los anchos en celdas de la CI de 512² (frente de 15 celdas, refractario de 51)
sigue muriendo a 128 y 160 antes de t=100 en 2D: un dominio de 64 u. es chico para la espiral de a=0.10. A 192 sobrevive.
Como una corrida a 192³ entra en 60 s, subí la grilla en vez de bajarla. La CI usada es esa versión con anchos físicos
(`broken_front_phys`, idéntica a la CI 2D a N=512).

### Tiempos

| Grilla | Config | µs/paso | 3000 u.t. (150 000 pasos), solo kernel |
|---|---|---|---|
| 128³ | fp32 | 63.8 | 9.6 s |
| 128³ | todo fp16 | 28.2 | 4.2 s |
| 192³ | fp32 | 323 | 48.4 s |
| 192³ | todo fp16 | 162 | 24.3 s |

Corrida completa a 192³ con invariantes: 58–59 s fp32, 34 s fp16. ECT entero (18 corridas + exportación): 16.5 min.

### Qué pasa con a=0.10 en 3D

El filamento se mantiene recto (192 = 1 singularidad por corte) hasta t≈300–500 y se rompe hacia t≈500–700. Las
12 corridas fp32 son idénticas hasta t≈700 (el ruido de 1e-3 todavía no las separa). En la ventana t∈(2000, 3000] el largo del
filamento es ~400–1400 (turbulencia de ondas de rollo). **Una de las 12 referencias (semilla 3) pierde el filamento en t≈1550 y en t=3000 no le queda actividad.**
En este dominio finito la extinción es un desenlace natural, y eso ensucia las bandas.

Invariantes (ventana, cada 10 u.t.): largo del filamento = suma de singularidades del detector 2D en cada corte z
(media y máximo); f_dom = mediana de 48 sondas (4×4 en (y, x) × z ∈ {0.25, 0.5, 0.75}·N); W1 de u.

Bandas (`ect.make_bands`, floor 0) sobre las 12 referencias, apagada incluida:

| Invariante | media ± σ | banda |
|---|---|---|
| fil_mean | 740 ± 251 | [−14, 1494] |
| fil_max | 1064 ± 348 | [19, 2109] |
| f_dom | 0.0332 ± 0.0104 | [0.0018, 0.0645] |
| w1 | 0.077 ± 0.121 | [−0.29, 0.44] |

Por la corrida apagada, las bandas son enormes: solo una corrida muerta (fil_max = 0, f_dom = 0) queda fuera. La propia
semilla 3 queda fuera (1/12).

### Test clásico vs. GPULint

Test clásico: 1 paso del candidato vs. `torch_step_3d` con los parámetros correctos, allclose rtol=atol=1e-2, en la CI
y en el estado t=2000 de la referencia fp32 semilla 0. GPULint: 3 corridas (semillas 0–2), falla si ≥2 fuera.

| Candidato | Test clásico (CI / t=2000) | GPULint 3D | Qué pasa |
|---|---|---|---|
| fp32 honesto (control) | PASA / PASA (err. u ≤ 1.2e-7) | 1/12 referencias fuera | 11 vivas; 1 pierde el filamento en t≈1550 y se extingue |
| bug ε0=0.002 | PASA / PASA (err. máx. v 3.6e-4) | **FALLA** 3/3 (fil_max, f_dom) | las 3 pierden el filamento antes de t=50 (casi todo el tejido excitado: 94 % en t=50, semilla 0) y la actividad se extingue entre t=100 (3 %) y t=150 (0 %) |
| todo fp16 (u16-v16-c16) | PASA / PASA (err. máx. v 1.9e-3) | **FALLA** 2/3 (fil_max, f_dom) | 2 pierden el filamento en t≈900–1000 y se extinguen; la viva pasa |

- Igual que en 2D, ambos candidatos pasan el test clásico y GPULint los marca. En 3D, sin embargo, GPULint solo
  detecta la **extinción**: las bandas no ven ningún cambio sutil dentro del régimen vivo.
- fp16 cambia la dinámica de forma determinista antes de que el ruido actúe: en t=500 las tres corridas fp16 tienen
  filamento 768, y las fp32, 960.
- Con una tasa de extinción honesta de ~1/12, la probabilidad de que un kernel honesto tenga ≥2 de 3 apagadas es ~2 %.
  El veredicto del bug (3/3, extinción antes de t=150) es sólido; el de fp16 (2/3) es plausible, pero con poca estadística.

### Extinción como invariante aparte y bandas sin la corrida apagada

Reanálisis solo CPU desde `results/sim3d_ect.json` (`experiments/sim3d_extincion.py` → `results/sim3d_extincion.json`).
Una corrida está **apagada** si en t=3000 no le queda ninguna celda con u > 0.5.

| | apagadas |
|---|---|
| fp32 honesto (referencia) | 1/12 |
| bug ε0=0.002 | 3/3 |
| todo fp16 | 2/3 |

Bandas con las 11 referencias vivas (floor 0):

| Invariante | media ± σ | banda |
|---|---|---|
| fil_mean | 807 ± 99 | [509, 1104] |
| fil_max | 1161 ± 100 | [861, 1461] |
| f_dom | 0.03618 ± 0.00036 | [0.03509, 0.03727] |
| w1 | 0.0419 ± 0.0040 | [0.0298, 0.0539] |

Las 11 vivas quedan dentro. El w1 guardado se calculó contra el pool de 12, con la apagada incluida: sin las muestras de u no
se puede recalcular contra 11. **La corrida fp16 que sobrevive (semilla 0) pasa los cuatro**: fil_mean 1021, fil_max 1314,
w1 0.035, y f_dom 0.03534, cerca del borde inferior (0.03509). Así que, en el régimen vivo, GPULint 3D no distingue fp16;
lo que lo delata es que se extingue más seguido (2/3 contra 1/12).

### Datos para video

`export_3d.zip` (no versionado; **71.6 MiB**), con fp32 honesto y bug ε0, semilla 0:
`<nombre>.npz` ("u" uint8 (61, 64, 64, 64) = round(clip(u,0,1)·255) cada 50 u.t. de 0 a 3000, submuestreado `[::3]`;
"t") y `<nombre>_final.npz` ("u", "v" float32 192³ en t=3000). Casi todo el tamaño es el estado final del fp32
honesto (50 MB). En el bug, la actividad es del 94 % en t=50, baja al 3 % en t=100 y llega a 0 en t=150 (cuadros cada 50 u.t.), así que su
video tiene tres cuadros con actividad (t=0, 50, 100).

### Limitaciones

- 12 corridas de referencia: las bandas usan ±3σ y los cuantiles 0.5 %/99.5 % sobre 12 puntos, con una corrida apagada adentro.
- Régimen sin calibrar en 3D: no se eligió transitorio, ventana ni u*/v* para 3D (se copiaron del 2D), no hay árbitro
  fp64 y el dominio de 96 u. está cerca del mínimo en el que la espiral sobrevive.
- Grilla cambiada a 192³ (ver arriba). La CI usa anchos físicos y no fracciones de N.
- El largo del filamento es una aproximación: cuenta singularidades por corte z, así que un tramo paralelo a z suma
  1 por corte y uno oblicuo cuenta distinto.

## Demo visual: ventrículos idealizados (rama `heart-demo`)

**Demo visual, no es un resultado.** Los veredictos cuantitativos de GPULint son los del modelo 2D. Scripts:
`sims/heart_3d.py` (geometría, kernel con máscara; test de 1 paso contra PyTorch con máscara en
`tests/test_heart_3d.py`), `experiments/heart_demo.py` (ajuste del S2 y corridas), `experiments/heart_video.py`
(video y portada). Resultados: `results/heart_ajuste.json`, `results/heart_demo.json`, `results/log_heart_demo.txt`.

**Modelo:** el mismo Aliev–Panfilov del 3D (a=0.10, h=0.5, dt=0.02). Solo se actualizan las celdas de tejido; en el
Laplaciano, un vecino fuera del tejido cuenta como la propia celda (sin flujo en la superficie), y fuera del tejido
u = v = 0. Grilla 256³ (128 u. por lado), **430 µs/paso** (≈ 21 s cada 1000 u.t.); una corrida de 1600 u.t. con
registro tarda 31–38 s. Con h=0.5 alcanzó: no hizo falta h=1.0.

**Geometría** (unidades del modelo; eje largo z, base cortada en z=120):
- VI: elipsoide prolato truncado; endocardio con radio 30 y semieje largo 98, pared de 13. La punta queda en z≈9.
- VD: media luna pegada al costado +x; endocardio con semiejes (52, 38, 82) centrado en x=64, pared libre de 7. Su cavidad es
  el elipsoide menos el epicardio del VI, así que comparte el septo.
- Tejido: 2 539 098 celdas (15 % de la grilla). Caja que lo contiene: 118 × 90 × 111 u. (x, y, z).
- Un latido desde la punta activa todo el tejido en ~72 u.t., y todo vuelve al reposo hacia t≈120.

**Protocolo (fijo para todas las corridas):** S1 = u=1 en una esfera de radio 6 en la punta del VI, en t=0 y t=160.
S2 = u=1 en una esfera de radio 12 en la pared libre del VI a media altura (lado opuesto al VD, z=65), en t=240.

**Ajuste del S2** (fp32 honesto; se barrió el instante del S2 de t=220 a t=300 cada 5 u.t., y se miró si quedaba
actividad 300 u.t. después): solo **t=240** sostiene la reentrada. En 220–230 el S2 cae en tejido refractario y no
propaga; en 235 y en 245–300 genera una onda que se apaga sola. La ventana vulnerable es angosta. Confirmación: con
S2 en t=240, la arritmia se sostiene hasta el final de la corrida (t=1600, 1360 u.t.), con ~50 % de tejido excitado en
promedio y frentes que se rompen (fibrilación).

**Corridas con el mismo protocolo:**

| Corrida | Qué pasa |
|---|---|
| fp32 honesto | 2 latidos normales; el S2 dispara una reentrada que dura hasta t=1600 (media 52 % excitado después de t=390) |
| bug ε0=0.002 | cada latido mantiene el tejido excitado más tiempo (63 % en t=100, contra 23 %); el S2 no dispara arritmia y la actividad termina en t≈288 |
| todo fp16 | igual que fp32 a simple vista: reentrada sostenida hasta t=1600 (media 52 %) |

- La diferencia del bug se ve **desde el primer latido**, no solo en la arritmia. Además, el instante del S2 se ajustó
  con el programa correcto: con el bug, la recuperación es más lenta y la ventana vulnerable cae en otro momento.
  "El bug no hace arritmia" depende de ese ajuste; no es una propiedad general del bug.
- fp16 no muestra diferencia visible en esta demo.

**Video:** `figures/heart/corazon_demo.mp4` (1920×1080, 24 fps, 40 s). **Portada:** `figures/heart/portada_arritmia.png`
(programa correcto en t=700, plena arritmia). **Respaldo:** `heart_demo.zip` (no versionado, 217 MiB): la geometría
(máscara empaquetada, malla de superficie, índice de celda por vértice) y, por corrida, el voltaje en la superficie
cada 2 u.t., el volumen 128³ cada 10 u.t. y la fracción de tejido excitado, más el volumen completo del correcto en t=700.
