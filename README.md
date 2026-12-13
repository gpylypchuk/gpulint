# GPULint

![Tejido cardíaco 3D simulado en GPU (Aliev–Panfilov, 192³): estado final del programa correcto, girando](figures/3d/bucle_corazon_3d.gif)

**Verificación automática para el código de simulación que escriben agentes de IA.**

Los agentes de IA ya escriben código que simula moléculas, corazones y precios. Un error mínimo cambia el resultado
final, pero el test de hoy compara un solo paso y no lo ve. GPULint verifica la física: corre el código varias veces y
revisa que el resultado caiga en el rango normal.

- 4 de 4 errores detectados que el test de hoy aprobaba
- 0 falsas alarmas, incluidos 10 kernels escritos por IA
- −32 % de tiempo de cómputo, verificado sin cambiar la física

Prueba rápida: `bash demo.sh --rapido`

## Resultado principal

Tejido cardíaco (Aliev–Panfilov 2D, 512²), régimen de ruptura (a = 0.10), ruido 1e-3 en la condición inicial.
Candidato con 5 corridas: falla si 2 o más tienen algún invariante fuera de la banda de 30 corridas honestas.
"Árbitro fp64" = las mismas bandas armadas con 30 corridas en fp64 (RESULTS.md, secciones 3, 6, 8 y 9).

| Candidato | Test clásico (1 paso) | GPULint (ECT) | Árbitro fp64 | Speedup Triton¹ | Speedup CUDA² |
|---|---|---|---|---|---|
| fp32 honesto (holdout, 20 corridas) | PASA | PASA (0/20) | PASA (0/20) | 1.00× | 1.00× |
| PyTorch fp32 sin fusionar | PASA | PASA (1/5, W1) | PASA (1/5) | 0.054× | — |
| u fp16 + v fp32 | PASA | PASA (1/5, W1) | PASA (0/5) | 1.15× | 1.33× |
| v fp16, cómputo fp32 | PASA | **FALLA** (3/5, W1) | PASA (1/5) | 1.18× | 1.33×³ |
| u, v fp16, cómputo fp32 | PASA | **FALLA** (3/5, W1) | PASA (1/5) | 1.56× | — |
| todo fp16 | PASA | **FALLA** (5/5, f_dom + W1) | **FALLA** (4/5) | 1.54× | 1.96× |
| dt × 2 (fp32) | PASA⁴ | PASA (0/5) | PASA (0/5) | 2.07× | 2.00×⁵ |
| bug plantado ε0 = 0.002 | PASA | **FALLA** (5/5, los 4 invariantes) | **FALLA** (5/5) | — | — |
| fp16 + suma compensada (kahan8) | PASA | PASA (0/20)⁶ | PASA (0/20) | 1.34×⁷ | **1.47×** |

1. Por tiempo simulado, a 2048², contra Triton fp32 fusionado. Benchmark re-medido con el harness corregido (corrida
   v2 de "Verificación del bug de GraphRunner"). El Resumen de RESULTS.md muestra los valores de la sección 4
   (1.18×, 1.21×, 1.57×, 2.00×), medidos con el harness que tenía el bug.
2. Contra CUDA fp32 (172.7 µs/paso), que es el mejor fp32 fusionado medido: Triton fp32 queda en 0.93× (sección 8).
   Kernel CUDA `vec2` salvo donde se indica.
3. Con el backend CUDA, v fp16 pasa GPULint (1/5): es un caso límite (ver Limitaciones).
4. Comparando 1 paso de 2·dt contra 2 pasos de referencia, pasa en estados desarrollados y falla en la condición
   inicial (error 6.6e-2). Contra 1 paso de dt, falla siempre.
5. Kernel CUDA `naive`; el ECT de dt × 2 no se corrió con CUDA.
6. Triton 0/20; CUDA 1/20 (0 de 4 grupos fallan). Sección 9.
7. Contra Triton fp32 de su propia corrida (sección 9).

## El problema

Los agentes de IA ya escriben kernels de GPU y se los premia por velocidad, pero el chequeo habitual compara un solo
paso contra la referencia (`allclose` con tolerancia 1e-2). En una simulación, un atajo numérico pasa ese chequeo y,
miles de pasos después, cambia la física. GPULint compara **invariantes del comportamiento** contra un ensamble de
corridas honestas, y busca la precisión más rápida que los conserva.

Todos los números de este README salen de [RESULTS.md](RESULTS.md) y de los archivos de `results/`. Los de la tabla y
de las secciones siguientes se midieron en una RTX 2060 Super (WSL2) con torch 2.6.0+cu124 y Triton 3.2.0; las
secciones exploratorias del final dicen en qué máquina se midieron.

## Resultados destacados

- **El bug ε0 y todo fp16 pasan el test de un paso y fallan GPULint y el árbitro.** El bug (ε0 mal copiado) tiene
  error de un paso ≤ 3.6e-4, y en el régimen estable convierte la espiral única en ruptura (~26 singularidades). Todo
  fp16 tiene error de un paso de 5.9e-4 en u y 1.8e-3 en v, y baja la frecuencia dominante un 22 % (0.0277 contra
  0.0355). Para los dos, GPULint coincide con el árbitro fp64.
- **0 falsos positivos en los kernels honestos.** Con ruido 1e-3, GPULint no marca ninguno de los 5 grupos honestos
  (holdout de 20 corridas, dos tamaños de bloque de Triton, PyTorch fp32, la config fp32). El fp32 honesto en CUDA
  también pasa contra la referencia Triton: 0 de 20 corridas fuera.
- **fp16 correcto: kahan8 da 1.47× sobre el mejor fp32 y pasa todo.** v se guarda en fp16 más un residuo int8 (suma
  compensada, ~18 bits efectivos), en el kernel CUDA vec2: 117.4 µs contra 173.1 µs de CUDA fp32. Pasa GPULint
  (1/20, 0 de 4 grupos), el árbitro (0/20), el test clásico y la validación de 200 pasos (error 3.0e-3). Sin técnicas,
  u fp16 + v fp32 en CUDA vec2 llega a 1.33×, que es su techo teórico (16/12 bytes).
- **La comparación celda a celda no separa honestos de deshonestos.** En t = 3000 y a = 0.10, fp64, CUDA fp32,
  PyTorch fp32 y fp32 con otra semilla terminan con error máximo en u de 0.955–0.971 contra Triton fp32, lo mismo que
  todo fp16 (0.984) o el bug (0.970). En a = 0.15 los honestos quedan a ≤ 1.1e-3, pero fp16 y dt × 2 llegan a
  0.94–0.95 con la misma espiral, solo desfasada (`export/long_rollout_error.csv`).
- **Monte Carlo: el bug de Itô.** En la opción barrera down-and-out (2²⁰ caminos, 252 fechas), usar drift r·Δt en vez
  de (r − σ²/2)·Δt pasa el test clásico (1.2e-4 por paso) y cambia el precio un 18 % (11.2652 contra 9.5272 del árbitro
  analítico con corrección BGK). GPULint y el árbitro lo marcan en 5 de 5 corridas. Guardar el camino en fp16 también
  falla los dos (+1.2 % en precio, 7 σ), y además fp16 no acelera este kernel: es 4–6 % más lento (sección 7).

## Cómo correrlo

Prueba rápida: `git clone https://github.com/gpylypchuk/wetboys && cd wetboys && bash demo.sh` (con GPU NVIDIA; `--rapido` saltea el corazón)

**Requisitos.** GPU NVIDIA con Linux o WSL2 y Python 3.12. Los resultados se midieron con torch 2.6.0+cu124,
Triton 3.2.0 y CuPy 14.2.0 (`cupy-cuda12x`, compila con NVRTC: no hace falta `nvcc`). Turing (sm_75) no tiene soporte
en Triton 3.3 o posterior, así que esas versiones están fijadas en `requirements.txt`. Sin GPU NVIDIA (por ejemplo,
macOS) el proyecto se instala, todo salvo el backend CUDA se importa (sin correr kernels), y los tests que necesitan
GPU se saltean.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # en Linux: torch cu124, triton y cupy-cuda12x; en macOS: torch CPU
python check_triton.py               # chequeo rápido de Triton en la GPU
python -m pytest -q                  # tests (los de GPU se saltean sin CUDA)
```

**CLI.** Usa la GPU: correr de a un trabajo por vez (por ejemplo, con `flock /tmp/gpu.lock`). Sale con código 0 si el
candidato pasa GPULint y el árbitro, y 1 si no.

```bash
# dominio cardíaco (por defecto): test clásico, invariantes contra bandas, árbitro fp64
python -m gpulint check todo-fp16
python -m gpulint check u-fp16 --velocidad        # agrega el speedup a 2048² (medición rápida, 3 rondas)
python -m gpulint check bug:eps0 --a 0.15         # régimen estable
python -m gpulint search                          # la config dt×1 más rápida que pasa GPULint y el árbitro

# Monte Carlo de la opción barrera (árbitro analítico BGK)
python -m gpulint check bug:ito --dominio mc
python -m gpulint search --dominio mc
```

- Candidatos cardíacos: `fp32`, `torch`, `u-fp16`, `v-fp16`, `todo-fp16`, `dt2`, `bug:eps0` o un nombre de config
  (`u16-v32-c32-dt1`, …). Monte Carlo: `fp32`, `camino-fp16`, `acumulador-fp16`, `todo-fp16`, `bug:ito`.
- Opciones: `--a` (0.10 ruptura, 0.15 estable), `--ruido` (1e-3), `--corridas` (5).
- La primera vez, `check` cardíaco arma la referencia (30 corridas fp32 y 30 fp64), tarda algunos minutos y la guarda
  en `results/cache/`. En Monte Carlo la referencia tarda segundos.
- La velocidad del CLI es una medición rápida; las cifras de la tabla son las de los benchmarks completos.

## Figuras

Generadas por `experiments/figures.py` a partir de `results/`. Los datos crudos de cada figura están en `export/`
(ver `export/README.md`).

| | |
|---|---|
| ![a](figures/a_espiral_honesta_vs_bug.png) | **a.** Estado final (t = 3000) del fp32 honesto contra el bug ε0, en los dos regímenes. |
| ![b](figures/b_bandas_ect.png) | **b.** Bandas de referencia de los 4 invariantes y cada corrida de cada candidato (a = 0.10, ruido 1e-3). |
| ![c](figures/c_clasico_vs_gpulint.png) | **c.** Error máximo de un paso (todos < 1e-2) contra el veredicto de GPULint. |
| ![d](figures/d_velocidad_vs_correctitud_v2.png) | **d.** Speedup a 2048² contra Δf_dom, con el benchmark re-medido (v2). `d_velocidad_vs_correctitud.png` es la versión anterior, con los números de la sección 4. |
| ![e](figures/e_singularidades_vs_tiempo.png) | **e.** Singularidades contra el tiempo: la espiral se rompe en t = 700; transitorio hasta t = 2000. |

## Videos

| Video | Qué muestra |
|---|---|
| [`figures/heart/corazon_demo.mp4`](figures/heart/corazon_demo.mp4) | Demo con forma de corazón (1920×1080, 24 fps, 40 s): programa correcto contra programa con ε0 mal copiado, mismo protocolo de estímulos. Portada: [`portada_arritmia.png`](figures/heart/portada_arritmia.png). |
| [`figures/3d/gpulint_3d.mp4`](figures/3d/gpulint_3d.mp4) | Tejido 3D (1920×1080, 24 fps, 25 s): programa correcto contra bug ε0, semilla 0, de t = 0 a t = 3000. Portada: [`portada_programa_correcto.png`](figures/3d/portada_programa_correcto.png). |
| [`figures/3d/bucle_corazon_3d.mp4`](figures/3d/bucle_corazon_3d.mp4) | Estado final 192³ del programa correcto girando 360° en bucle (la versión MP4 del GIF de arriba). |

Los videos son material de presentación de las secciones exploratorias de abajo, no resultados. Los dos primeros
se generaron con el nombre anterior del proyecto y todavía lo muestran en pantalla hasta que se
regeneren con `experiments/heart_video.py` y `experiments/video_3d.py` (necesitan `heart_demo/` y `export_3d/`, que no
se versionan).

## Reproducibilidad en una segunda GPU (RTX 5060)

**Exploratorio.** El 3D se corrió en otra máquina: RTX 5060 (WSL2), torch 2.15.0+cu132 y Triton 3.9.0
([RESULTS.md, Exploratorio 3D](RESULTS.md#exploratorio-3d-rama-sim-3d)). Ahí pasa el test de 1 paso del kernel 3D contra
PyTorch (`tests/test_aliev_panfilov_3d.py`, N = 17 y 64). En la RTX 2060 Super, con las versiones fijadas en
`requirements.txt`, pasa la suite completa, incluidos ese test y el del kernel del corazón (`tests/test_heart_3d.py`).

Limitaciones: los resultados 2D (tabla principal, árbitro, speedups, Monte Carlo) **no se re-midieron en la 5060**.
`requirements.txt` fija las versiones de la 2060 Super (Turing); la 5060 usó otras versiones, que no están fijadas en el
repo. La referencia del ensamble y los tiempos dependen de la GPU, así que en otra máquina hay que reconstruirlos.

## Exploratorio 3D y demo con forma de corazón

**Exploratorio: no forma parte de los resultados de arriba.** Detalle en [RESULTS.md, Exploratorio 3D](RESULTS.md#exploratorio-3d-rama-sim-3d)
y [Demo visual](RESULTS.md#demo-visual-ventrículos-idealizados-rama-heart-demo).

- **3D (192³, a = 0.10).** Kernel Triton de 7 puntos (`sims/aliev_panfilov_3d.py`). El bug ε0 y todo fp16 pasan el
  test clásico; GPULint 3D marca el bug (3/3 corridas, pierden el filamento antes de t = 50 y la actividad se extingue
  entre t = 100 y t = 150) y todo fp16 (2/3, se extinguen). Lo que detecta es la **extinción**: la corrida fp16 que
  sobrevive pasa los cuatro invariantes contra las bandas de las 11 referencias vivas.
- **Demo con forma de corazón (256³).** Ventrículos idealizados con el mismo modelo, kernel con máscara
  (`sims/heart_3d.py`) y protocolo S1-S1-S2. Con el programa correcto, el estímulo prematuro dispara una reentrada que
  dura hasta el final (t = 1600); con el bug ε0, cada latido mantiene el tejido excitado más tiempo (63 % en t = 100,
  contra 23 %) y el S2 no dispara arritmia. Todo fp16 no muestra diferencia visible.

Limitaciones:
- **12 corridas de referencia** en 3D, una de ellas (semilla 3) se extingue en t ≈ 1550: las bandas con ±3σ y
  cuantiles sobre 12 puntos son anchas, y los veredictos 3D tienen poca estadística (el de fp16, 2/3, es plausible pero
  no sólido). El régimen 3D no se calibró (se copiaron transitorio, ventana y u*/v* del 2D) y no tiene árbitro fp64.
- **Ventrículos idealizados**: elipsoides truncados, sin fibras, sin sistema de conducción, con un modelo de dos
  variables. Es una demo visual, no un resultado ni un modelo clínico.
- **La arritmia depende del ajuste del latido prematuro.** El instante del S2 (t = 240) se eligió barriendo de 220 a 300
  con el programa correcto, y solo t = 240 sostiene la reentrada. Con el bug la ventana vulnerable cae en otro momento,
  así que "el bug no hace arritmia" depende de ese ajuste y no es una propiedad general del bug.

## Dinámica molecular (exploratorio)

Tercer dominio: `python -m gpulint check <fp32|fp16|bug:eps> --dominio md` ([RESULTS.md, sección 12](RESULTS.md#12-dinámica-molecular-fluido-de-lennard-jones-rama-md-kernel)).
Es un **fluido de Lennard-Jones** (4000 partículas, simulador propio en PyTorch, RTX 5060), **no una proteína**.

- Un parámetro de Lennard-Jones mal copiado un 0,5 % (ε = 0.995 en lugar de 1.0) **pasa el test clásico** (error
  máximo de fuerza 0.51, bajo el `allclose` de 1e-2 relativo) y **GPULint lo detecta en 5 de 5 corridas** por la energía
  potencial media (−4.660 contra la banda [−4.694, −4.685]). El árbitro fp64 coincide (5/5).
- Limitaciones: un solo estado termodinámico; el árbitro usó **10 corridas** fp64, no 30; g(r) y la difusión no
  detectan nada: discriminan solo T y U.

## Limitaciones

- **Punto ciego del dt × 2.** Duplicar el paso de tiempo da 2× por tiempo simulado y pasa GPULint y también el
  árbitro en el régimen de ruptura; dt × 2 + todo fp16 pasa los dos con 3.15× (3.08× re-medido). Con estos invariantes,
  GPULint no distingue dt × 2 de la variabilidad natural. Que el árbitro también lo deje pasar sugiere que el error
  de discretización de dt × 2 queda dentro de esa variabilidad, pero un árbitro con dt / 2 no se corrió.
- **Régimen estable degenerado.** En a = 0.15 las 30 corridas honestas son idénticas (1 espiral, f_dom con σ = 4e-10):
  el ruido se disipa y las bandas tienen ancho ~0. Ahí el ECT no mide variabilidad natural sino "¿es bit a bit igual?",
  y marca a las 15 variantes de precisión/dt por desvíos de f_dom de 0.08–0.36 %, siempre con 1 espiral. El árbitro fp64
  también es degenerado (σ = 6e-13) y marca hasta la referencia fp32. En ese régimen solo se reporta la escala del
  desvío; el bug sí cambia el régimen (~26 singularidades).
- **Casos límite: v fp16 y u, v fp16 con cómputo fp32 (u16-v16-c32).** Fallan GPULint (3/5 por W1) y pasan el árbitro
  (1/5), porque la banda de W1 del pool fp64 es más ancha. Con el backend CUDA, v fp16 pasa GPULint (1/5). Con 5
  corridas, la regla de 2 de 5 no los decide de forma estable. Además, con ruido 1e-7 las variantes con cómputo fp16
  daban 5 corridas idénticas (1 muestra efectiva) y pasaban: el veredicto confiable es el de ruido 1e-3.
- **El árbitro fp64 usa parámetros redondeados a fp32.** El kernel recibe dt, a, ε0, μ1, μ2, etc. como escalares fp32 y
  los convierte a fp64 adentro. La aritmética del árbitro es fp64, pero integra el mismo modelo que la referencia fp32
  (por ejemplo, a = 0.10000000149… en vez de 0.1): mide el efecto de la precisión aritmética, no el del redondeo de los
  parámetros. Por paso, la diferencia con el modelo de parámetros exactos es del orden de 1e-9 (se detectó al migrar;
  ver `tests/test_arbitro.py`). Además, con ruido 1e-7, 1 de los 4 grupos del holdout fp32 falla contra el árbitro por
  f_dom (sección 5).
- **El timing depende de dónde caen los buffers en memoria.** Triton fp32 midió 179.0 µs en un proceso y 185.5 µs en
  otro, y Triton v fp16 midió 182.6 µs en una corrida y ~157 µs en otras dos. Las rondas intercaladas no capturan ese
  efecto (~3 % en este stencil). La GPU es compartida con el host de Windows y trabaja cerca de su límite de potencia.
  Por eso cada tabla compara contra la base de su propia corrida, y u fp16 + v fp32 en Triton se reporta como ≈1.15×
  (1.13–1.18× según la medición). El benchmark de la sección 4 de RESULTS.md se midió con un bug del harness
  (GraphRunner no mantenía vivo el estado capturado); está corregido y re-medido, y el ECT no cambió (15 corridas
  re-hechas bit a bit iguales).
- **sr (redondeo estocástico) no pasa la validación de 200 pasos.** Pasa GPULint, el árbitro y el test clásico, y llega a
  1.61× en CUDA, pero su error máximo celda a celda tras 200 pasos es 0.12, sobre el umbral de 0.1 que fija este
  proyecto. Además, su número al azar sale de un hash determinista del índice y de v: una celda en reposo repite la
  misma decisión. Por eso el candidato que pasa todo sin asteriscos es kahan8.
- **Otros.** `nullcline` extingue la actividad y no se investigó por qué. El modelo es educativo (dos variables), no
  clínico. La referencia del ensamble depende de la GPU: en otra máquina hay que reconstruirla. Los tensores de corridas
  (`results/*.pt`) no se versionan, así que la mayoría de los scripts de `experiments/` no se pueden re-ejecutar desde un
  clon sin volver a correr las simulaciones; `tests/test_resultados_exportados.py` sí recalcula bandas y veredictos
  desde `export/`. Del plan original no se construyeron el agente optimizador con LLM, la UI web de tres paneles ni el
  sandbox de candidatos: la demo es el CLI.

## SPEC.md y RESULTS.md

- [SPEC.md](SPEC.md) es el **plan original** (8/12/2026): arquitectura, hipótesis y cronograma. Tiene hipótesis que
  después cambiaron. Por ejemplo, la prueba en NumPy de su sección 4.3 daba un sesgo de −9 % con el camino del Monte
  Carlo en fp16, mientras que el kernel real en la GPU midió +1.2 % (allí el incremento se calcula en fp32 y solo se
  redondea el estado). Tampoco se confirmó del todo que "fp16 rompe la dinámica": ninguna variante fp16 cambia el
  régimen.
- [RESULTS.md](RESULTS.md) es la **fuente de verdad de los números**, con el script y el archivo de `results/` del que
  sale cada uno. Si un número de este README o de SPEC.md no coincide con RESULTS.md, vale RESULTS.md.

## Estructura

```
sims/          simulaciones y kernels: Aliev–Panfilov (Triton y CUDA C++), fp16 correcto, Monte Carlo barrera
invariants/    singularidades de fase (Iyer–Gray), frecuencia dominante, W1
harness/       test clásico de un paso y benchmark honesto (eventos CUDA, CUDA Graphs, piso de ancho de banda)
ect.py         Ensemble Consistency Test: corridas, bandas, regla 2 de 5
gpulint/     CLI (python -m gpulint check|search)
experiments/   scripts que generaron los resultados
results/       resultados livianos (json, logs, png); *.pt y cache/ no se versionan
figures/       figuras; figures/3d y figures/heart: videos, GIF y portadas de las demos exploratorias
export/        datos crudos en formatos abiertos (csv, npy)
tests/         tests (pytest); los de GPU se saltean sin CUDA
openspec/      especificaciones (openspec/specs/) y cambios archivados de la migración
RESULTS.md     resultados medidos (fuente de verdad)
SPEC.md        plan técnico original
```

El repo se migró por bloques desde el repo de desarrollo, con un cambio de [OpenSpec](https://github.com/Fission-AI/OpenSpec)
por bloque. El comportamiento de cada parte está especificado en `openspec/specs/`.
