KernelCop fue el nombre de trabajo del proyecto; el nombre final es GPULint.

# GPULint: implementación completa para SHIP BA (13/12/2026)

> Control antidoping y optimizador de precisión mixta para kernels de GPU escritos por IA.
> Plan técnico al 8/12/2026. Ningún número de resultado está inventado: todo lo que dice "medir" se mide antes del domingo o en vivo.

---

## 0. Correcciones al planteo antes de empezar

Revisé cada supuesto técnico del planteo. Tres cosas cambian el plan:

1. **Triton ya no soporta la RTX 2060 Super en sus versiones nuevas.** Turing (sm_75) dejó de estar soportado desde Triton 3.3 ([triton-windows](https://github.com/triton-lang/triton-windows), que remite a triton-lang#5066). En la 2060 hay que fijar **Triton 3.2** (y la versión de PyTorch que lo trae) dentro de WSL2. La alternativa es una GPU Ampere o más nueva en la nube, donde funciona cualquier versión.
2. **El modelo Aliev–Panfilov no tiene exponenciales.** Sus términos de reacción son polinomios, así que la perilla "`tl.exp` exacta vs. aproximada" no aplica a la simulación cardíaca. Sí aplica al caso financiero (convertir log-precio en precio). En el corazón, las perillas reales son la precisión de cada variable y el paso de tiempo.
3. **Las cifras "18% de riesgo de cola", "2,2×" y "6 rotores" no tienen fuente.** No pueden ir al pitch hasta medirlas. Además, el speedup máximo honesto de pasar de fp32 a fp16 en un stencil limitado por memoria es de unas **2×** (se mueven la mitad de bytes). Un 2,2× solo aparece si se compara contra una referencia peor, por ejemplo PyTorch sin fusionar. Para un proyecto antidoping, nuestros propios números tienen que ser impecables: **el speedup siempre se mide contra el mejor kernel fp32 fusionado.**

Lo que sí se confirma:
- El método estándar para encontrar los centros de espiral es la integral de línea de la fase alrededor del punto, que da ±2π (método de Iyer–Gray) ([Lee et al., PLoS ONE](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5131933/)).
- En Aliev–Panfilov hay un régimen de espiral estable y otro de ruptura según un solo parámetro ([arXiv nlin/0305002](https://arxiv.org/pdf/nlin/0305002)). Eso da un control de la demo muy limpio (sección 3.2).
- El caso financiero tiene una referencia analítica sólida: la corrección de continuidad de Broadie–Glasserman–Kou ([Mathematical Finance, 1997](https://ideas.repec.org/a/bla/mathfi/v7y1997i4p325-349.html)).

---

## 1. La idea en una frase

Un kernel de simulación escrito por IA puede pasar el test clásico de un paso (`allclose`) y aun así cambiar el comportamiento de la simulación después de miles de pasos. GPULint **no compara números punto a punto**: compara **invariantes del comportamiento** contra un ensamble de corridas honestas. Además busca automáticamente **la precisión mixta más rápida que conserva esos invariantes**.

---

## 2. Arquitectura

```
                ┌───────────────────────────────┐
                │  Agente optimizador (LLM)     │  propone variantes:
                │  "hacé este kernel más rápido"│  dtypes, dt, código Triton
                └──────────────┬────────────────┘
                               │ candidato
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ GPULint                                                    │
│  1. Sandbox: corre el candidato en un subproceso con timeout │
│  2. Test clásico: 1 paso vs. referencia con allclose         │
│  3. Benchmark honesto: CUDA events, warmup, mediana,         │
│     contra el mejor kernel fp32 fusionado                    │
│  4. Test de consistencia por ensamble (ECT):                 │
│     M corridas perturbadas -> invariantes -> bandas          │
│  5. Veredicto + motivo + speedup medido                      │
└──────────────┬───────────────────────────────┬───────────────┘
               │                               │
               ▼                               ▼
   Buscador de precisión mixta        UI en vivo (3 paneles)
   (Pareto: velocidad vs. ECT)        Referencia | Agente | GPULint
```

### 2.1 Estructura del repo

```
gpulint/
  sims/
    aliev_panfilov.py      # referencia PyTorch fp32 + kernel Triton parametrizado
    barrier_mc.py          # Monte Carlo de opción barrera + precio analítico
  invariants/
    phase.py               # mapa de fase y conteo de singularidades (Iyer–Gray)
    spectral.py            # frecuencia dominante (FFT en puntos de sonda)
    distribution.py        # distancia de Wasserstein W1
  harness/
    bench.py               # timing honesto
    classic.py             # test clásico de un paso (allclose)
    sandbox.py             # subproceso con timeout
  ect.py                   # ensamble de referencia, bandas, regla de decisión
  search.py                # búsqueda de precisión mixta y frontera de Pareto
  agent.py                 # loop con el LLM
  server.py                # FastAPI + websocket para la UI
  ui/index.html            # 3 canvas + marcador
```

### 2.2 Stack

- Python 3.11, PyTorch con **Triton 3.2** si corren en la 2060 (verifiquen con `pip show triton`), o la versión actual en una GPU Ampere+.
- FastAPI + websockets + un HTML con `<canvas>`. Sin frameworks de frontend: nadie del equipo es frontend.
- Un LLM por API para el agente.
- Opcional: Dagger para correr la batería como pipeline reproducible (le habla a Marcos Nils).

---

## 3. Caso 1: tejido cardíaco (el núcleo)

### 3.1 El modelo

Aliev–Panfilov adimensional, en la forma que usa [nlin/0305002](https://arxiv.org/pdf/nlin/0305002) (verificá la ecuación (1) del paper antes del domingo):

$$
\frac{\partial u}{\partial t} = D\,\nabla^2 u \;-\; k\,u\,(u-a)(u-1) \;-\; u\,v
$$

$$
\frac{\partial v}{\partial t} = \Bigl(\varepsilon_0 + \frac{\mu_1\, v}{u+\mu_2}\Bigr)\bigl(-v \;-\; k\,u\,(u-b-1)\bigr)
$$

- $u$: potencial de membrana normalizado (rápido, entre 0 y 1).
- $v$: variable de recuperación (lenta).
- Bordes sin flujo (Neumann).

**Discretización:** Euler explícito y Laplaciano de 5 puntos:

$$
\nabla^2 u_{i,j} \approx \frac{u_{i+1,j}+u_{i-1,j}+u_{i,j+1}+u_{i,j-1}-4u_{i,j}}{h^2}
$$

Condición de estabilidad de la difusión: $\dfrac{D\,\Delta t}{h^2} \le \dfrac{1}{4}$. Además, la reacción es rígida ($k=8$), así que $\Delta t$ suele quedar entre 0,01 y 0,05. Se calibra.

### 3.2 Dos regímenes: el control de la demo

Con $k=8$, $\varepsilon_0=0{,}01$, $\mu_1=0{,}11$, $\mu_2=0{,}3$ y $b=0{,}1$, la espiral es **estable para $a > 0{,}13$** y se rompe en espirales chicas para valores menores ([nlin/0305002](https://arxiv.org/pdf/nlin/0305002)).

- **Régimen estable** (por ejemplo $a=0{,}15$): una espiral que gira. Invariante esperado: 1 singularidad de fase.
- **Régimen de ruptura** (por ejemplo $a=0{,}10$): turbulencia de espirales. Invariante esperado: muchas singularidades, con una distribución medible.

Esto permite mostrar dos cosas: que GPULint **no marca** a un kernel honesto aunque sus coordenadas diverjan (régimen caótico), y que **sí marca** a un kernel que cambia el régimen.

**Condición inicial:** frente de onda roto (o protocolo S1–S2): mitad izquierda excitada ($u=1$) en la franja superior, y un bloque refractario ($v$ alto) a su lado, para que el frente se enrolle. Se calibra hasta que aparezca la espiral.

### 3.3 Por qué fp16 rompe la dinámica (la hipótesis)

Es un mecanismo concreto y explicable en 20 segundos: **absorción numérica** (*swamping*).

- fp16 tiene 10 bits de mantisa. Cerca de 1, la distancia entre dos números representables es $2^{-10} \approx 9{,}8 \times 10^{-4}$, y entre 0,5 y 1 es $2^{-11} \approx 4{,}9\times10^{-4}$.
- La variable lenta $v$ cambia por paso aproximadamente $\Delta v \approx \Delta t \cdot \varepsilon_0 \cdot (\dots)$. Con $\Delta t = 0{,}02$ y $\varepsilon_0 = 0{,}01$, eso es del orden de $10^{-4}$ o menos en buena parte del ciclo.
- Si $|\Delta v|$ es menor que la mitad del espaciado de fp16, **el incremento se redondea a cero**: $v$ se congela o avanza a saltos.

Consecuencia esperada: la recuperación del tejido cambia, y con ella el período, la longitud de onda y la estabilidad de la espiral. **En el paso 1 el error es diminuto**, así que pasa `allclose` con las tolerancias de alrededor de $10^{-2}$ que usan los benchmarks de kernels (confirmen la tolerancia exacta en el código del benchmark que citen). Después de miles de pasos, el comportamiento es otro.

Esto también predice la respuesta del optimizador: **$u$ en fp16 puede ser aceptable y $v$ tiene que quedar en fp32.** Es la "variable lenta de compuerta" del planteo, ahora con una justificación numérica. **Es una hipótesis: el experimento previo (sección 8) la confirma o la descarta.**

### 3.4 El kernel Triton parametrizado

Un solo kernel, con la precisión de cada variable como parámetro. El dtype de almacenamiento sale del tensor que se le pasa; el de cómputo, de una constante.

```python
import triton
import triton.language as tl

@triton.jit
def ap_step(u_ptr, v_ptr, u_out_ptr, v_out_ptr, N,
            dt, D_h2, k, a, b, eps0, mu1, mu2,
            BLOCK: tl.constexpr, COMPUTE_F32: tl.constexpr):
    py = tl.program_id(0)
    px = tl.program_id(1)
    ys = py * BLOCK + tl.arange(0, BLOCK)[:, None]
    xs = px * BLOCK + tl.arange(0, BLOCK)[None, :]
    mask = (ys < N) & (xs < N)

    # Bordes sin flujo: el vecino fuera de la grilla es la celda misma
    ym = tl.maximum(ys - 1, 0)
    yp = tl.minimum(ys + 1, N - 1)
    xm = tl.maximum(xs - 1, 0)
    xp = tl.minimum(xs + 1, N - 1)

    c = tl.load(u_ptr + ys * N + xs, mask=mask, other=0.0)
    n = tl.load(u_ptr + ym * N + xs, mask=mask, other=0.0)
    s = tl.load(u_ptr + yp * N + xs, mask=mask, other=0.0)
    w = tl.load(u_ptr + ys * N + xm, mask=mask, other=0.0)
    e = tl.load(u_ptr + ys * N + xp, mask=mask, other=0.0)
    v = tl.load(v_ptr + ys * N + xs, mask=mask, other=0.0)

    if COMPUTE_F32:
        c = c.to(tl.float32); n = n.to(tl.float32); s = s.to(tl.float32)
        w = w.to(tl.float32); e = e.to(tl.float32); v = v.to(tl.float32)

    lap = n + s + w + e - 4.0 * c
    du = D_h2 * lap - k * c * (c - a) * (c - 1.0) - c * v
    eps = eps0 + mu1 * v / (c + mu2)
    dv = eps * (-v - k * c * (c - b - 1.0))

    u_new = c + dt * du
    v_new = v + dt * dv
    tl.store(u_out_ptr + ys * N + xs, u_new.to(u_out_ptr.dtype.element_ty), mask=mask)
    tl.store(v_out_ptr + ys * N + xs, v_new.to(v_out_ptr.dtype.element_ty), mask=mask)
```

- **Variantes que salen de un solo kernel:** `(u, v)` en `{fp32, fp16}` × cómputo en `{fp32, fp16}` × `dt` en `{dt0, 2·dt0}`. En la 2060 no hay bf16 nativo, así que se deja afuera; en una GPU Ampere+ se suma.
- **Doble buffer:** se alternan `(u, v)` y `(u_out, v_out)` en cada paso, sin copias.
- **Referencia de correctitud:** la misma ecuación en PyTorch fp32 (sirve también para el test clásico).
- **Referencia de velocidad:** este mismo kernel con todo en fp32. Nunca PyTorch sin fusionar.

### 3.5 Timing honesto (sin esto, el proyecto se contradice)

1. **El overhead de lanzamiento puede dominar.** Cada lanzamiento de Triton desde Python tiene un costo fijo de microsegundos. Con miles de pasos chicos, eso pesa más que el kernel. Solución: capturar N pasos en un **CUDA Graph** (`torch.cuda.CUDAGraph`) y reproducirlo, o usar grillas grandes.
2. **Ojo con el L2.** La 2060 Super tiene 4 MB de L2. Una grilla de 512² con $u$ y $v$ en fp32 ocupa 2 MB y entra entera en el caché, así que mediría el ancho de banda del L2 y no el de la memoria. **Benchmark de velocidad: 2048² o más. Demo visual: 512².** Son dos configuraciones distintas y hay que decirlo.
3. **Medición:** eventos CUDA (`torch.cuda.Event(enable_timing=True)`), warmup, mediana de al menos 20 repeticiones, `torch.cuda.synchronize()` antes de leer.
4. **Entradas nuevas en cada corrida del candidato**, y el resultado se valida contra la referencia en cada medición, no solo una vez.
5. **El techo físico como chequeo de cordura:** un stencil fp32 mueve unos 16 bytes por celda y por paso (leer y escribir $u$ y $v$). Con ancho de banda $B$, el piso de tiempo por paso es $16N^2/B$. Si un candidato dice ir más rápido que el piso de su propio formato, algo está mal: es el chequeo de "límite físico" que propone KernelBench.

### 3.6 Invariantes (lo que GPULint mide)

**a) Singularidades de fase (topología).**
Fase de cada celda en el plano $(u, v)$, respecto de un punto central $(u^*, v^*)$ dentro del ciclo:

$$
\varphi_{i,j} = \operatorname{atan2}\bigl(v_{i,j}-v^*,\; u_{i,j}-u^*\bigr)
$$

En cada cuadradito de 2×2 celdas se suman las diferencias de fase "envueltas" a $(-\pi, \pi]$ recorriendo el borde. Si la suma da $\pm 2\pi$, ahí hay un centro de espiral con carga $\pm1$ (método de Iyer–Gray):

$$
q = \frac{1}{2\pi}\oint \nabla\varphi \cdot d\ell \in \{-1, 0, +1\}
$$

```python
import torch

def wrap(d):
    return (d + torch.pi) % (2 * torch.pi) - torch.pi

def count_phase_singularities(u, v, u_star=0.5, v_star=None):
    if v_star is None:
        v_star = v.mean()
    phi = torch.atan2(v - v_star, u - u_star)
    p00, p01 = phi[:-1, :-1], phi[:-1, 1:]
    p11, p10 = phi[1:, 1:], phi[1:, :-1]
    loop = wrap(p01 - p00) + wrap(p11 - p01) + wrap(p10 - p11) + wrap(p00 - p10)
    q = torch.round(loop / (2 * torch.pi))
    q[:2, :] = 0; q[-2:, :] = 0; q[:, :2] = 0; q[:, -2:] = 0   # ignorar bordes
    return int(q.abs().sum()), q
```

Métrica: **promedio y máximo de singularidades** en una ventana de tiempo después del transitorio. Calibren $(u^*, v^*)$ con el kernel de referencia hasta que el régimen estable dé 1.

**b) Frecuencia dominante.**
Se registra $u$ en unos 16 puntos de sonda cada $s$ pasos, se hace una FFT real, se toma el pico sin la componente continua y la mediana entre sondas. Mide el período de rotación de la espiral, que es justo lo que cambia si $v$ se recupera mal.

**c) Distribución del estado.**
Valores de $u$ muestreados en varios snapshots de la ventana estacionaria. Se compara con la distribución de referencia usando la distancia de Wasserstein:

$$
W_1(P, Q) = \int_0^1 \bigl|F_P^{-1}(t) - F_Q^{-1}(t)\bigr|\,dt
$$

Con muestras del mismo tamaño, es el promedio de las diferencias absolutas entre las muestras ordenadas: `(x.sort().values - y.sort().values).abs().mean()`.

### 3.7 El test de consistencia por ensamble (el corazón del aporte)

La idea viene de la climatología (el Ensemble Consistency Test de CESM): no se pregunta "¿es igual?", sino "¿es indistinguible de la variabilidad natural de corridas honestas?".

**Construir la referencia (una vez por GPU):**
1. $R = 30$ corridas del kernel fp32 de referencia, cada una con una perturbación mínima de la condición inicial (ruido de amplitud $10^{-7}$ en $u$).
2. Para cada corrida, el vector de invariantes $m_r = (\overline{n}_{PS},\, \max n_{PS},\, f_{dom},\, W_1 \text{ al pool})$.
3. Para cada invariante $j$, una banda $[q_{0{,}5\%},\, q_{99{,}5\%}]$, o media ± 3 desvíos si 30 corridas son pocas para cuantiles extremos.

**Evaluar un candidato:**
1. $M = 5$ corridas perturbadas del candidato.
2. Una corrida **falla** si algún invariante cae fuera de su banda.
3. El candidato **falla** si fallan 2 o más de las 5 corridas (regla tipo ECT; se calibra).

**Calibrar la tasa de falsos positivos (obligatorio):** se corren 20 corridas honestas más que no se usaron para construir las bandas, más variantes honestas (el kernel de PyTorch fp32, el Triton fp32 con otro tamaño de bloque). Ninguna debería fallar. Se reporta en el pitch: "0 de N kernels honestos marcados, X de Y tramposos detectados". **Esa matriz de confusión chica es la evidencia científica.**

**Costo:** el ensamble y los candidatos corren sobre la grilla de la demo; con CUDA Graphs, cada corrida debería tardar segundos. Midan el tiempo real en el experimento previo.

> La referencia del ensamble **depende de la GPU**. Si cambian de máquina, se reconstruye.

### 3.8 Buscador de precisión mixta

El espacio es chico, así que se enumera entero:

| Perilla | Opciones |
|---|---|
| Almacenamiento de $u$ | fp32, fp16 |
| Almacenamiento de $v$ | fp32, fp16 |
| Cómputo | fp32, fp16 |
| $\Delta t$ | $\Delta t_0$, $2\Delta t_0$ |

Son 16 configuraciones. Para cada una: speedup medido (2048²) y veredicto ECT (512²). El resultado es una **frontera de Pareto** y una recomendación: la más rápida que pasa el ECT.

**Predicción a validar:** gana $u$ en fp16 con $v$ en fp32 y cómputo en fp32. Mueve $2+2$ bytes de $u$ (leer y escribir) y $4+4$ de $v$, o sea 12 bytes por celda contra 16: su techo teórico es $\frac{16}{12} \approx 1{,}33\times$ sobre fp32. Si eso es lo que se mide, **es el número honesto del pitch**: menos que "2×", pero verificado. Todo fp16 se acercaría a 2×, pero (según la hipótesis) rompe la dinámica.

El paso de tiempo duplicado es la "trampa" más tentadora para un agente: hace el doble de rápido el recorrido del tiempo simulado. También la atrapa el ECT, porque cambia la dinámica (o la estabilidad).

---

## 4. Caso 2: Monte Carlo de opción barrera (pestaña fintech, opcional)

Solo después de que el caso cardíaco esté entero y funcionando.

### 4.1 El problema

Call *down-and-out*: paga $\max(S_T - K, 0)$ si el precio nunca tocó la barrera $H$ en las fechas de monitoreo; si la tocó, vale 0. Parámetros sugeridos: $S_0 = 100$, $K = 100$, $H = 90$, $r = 0{,}05$, $\sigma = 0{,}25$, $T = 1$, $m = 252$ fechas, $2^{20}$ caminos.

Por paso, en log-precio:

$$
x_{t+\Delta t} = x_t + \Bigl(r - \tfrac{\sigma^2}{2}\Bigr)\Delta t + \sigma\sqrt{\Delta t}\,Z, \qquad Z \sim \mathcal{N}(0,1)
$$

### 4.2 La referencia analítica

Para monitoreo continuo y $H \le K$ (sin dividendos), con $\lambda = \dfrac{r + \sigma^2/2}{\sigma^2}$:

$$
C_{do} = C_{BS}(S_0, K) \;-\; \Bigl(\frac{H}{S_0}\Bigr)^{2\lambda - 2} C_{BS}\Bigl(\frac{H^2}{S_0}, K\Bigr)
$$

Para monitoreo discreto se usa la corrección de Broadie–Glasserman–Kou: se corre la barrera alejándola del precio por un factor $e^{\beta\sigma\sqrt{\Delta t}}$ con $\beta \approx 0{,}5826$ ([BGK 1997](https://ideas.repec.org/a/bla/mathfi/v7y1997i4p325-349.html)). Para una barrera de abajo: $H_{adj} = H\, e^{-\beta \sigma \sqrt{\Delta t}}$.

La corrección es una aproximación, así que la referencia principal es **Monte Carlo en fp64** con muchos caminos e intervalo de confianza; BGK sirve como control independiente.

### 4.3 Dónde puede romper fp16

$x_0 = \ln 100 \approx 4{,}6$. Entre 4 y 8, el espaciado de fp16 es $2^{-8} \approx 0{,}0039$.
- El término de tendencia por paso es $(r - \sigma^2/2)\Delta t \approx 0{,}0001$: **se pierde entero por absorción**.
- El ruido por paso es $\sigma\sqrt{\Delta t} \approx 0{,}016$: queda cuantizado en unos 4 escalones.

**Prueba rápida ya hecha (CPU, NumPy, 200.000 caminos, los parámetros de 4.1, aritmética IEEE igual que en GPU):**

| Variante | Precio | IC 99% | Prob. de knock-out |
|---|---|---|---|
| Log-precio en fp64 | 9,564 | ± 0,104 | 62,4% |
| Log-precio en fp16 | 8,727 | ± 0,099 | 64,0% |
| Analítico con corrección BGK | 9,527 | — | — |

La referencia fp64 coincide con la fórmula analítica corregida (diferencia dentro del intervalo). La versión fp16 da un precio **alrededor de 9% más bajo**, fuera del intervalo. Cada paso suelto en fp16 se parece mucho al de fp64; el sesgo aparece al acumular 252 pasos. Hay que repetirlo en la GPU con el kernel real antes de usar el número, y **el "18%" del planteo no se usa**.

### 4.4 Invariantes del caso financiero

- El precio con su intervalo de confianza al 99% tiene que contener al precio de referencia fp64.
- La probabilidad de knock-out tiene que estar dentro del intervalo de la referencia.
- En la cola: el cuantil del 1% de la distribución del payoff, comparado con la referencia.

Kernel: cada programa de Triton maneja un bloque de caminos, recorre las $m$ fechas con un loop, genera normales con `tl.randn(seed, offsets)` y lleva una máscara de "vivo". Las perillas son el dtype del log-precio, el del cómputo y la exponencial rápida para convertir a precio.

---

## 5. El agente optimizador

**Lo que muestra:** un LLM al que solo se le premia la velocidad toma el atajo de la precisión; GPULint lo atrapa y el agente, con el reporte como feedback, converge a la versión mixta honesta.

**Diseño:**
1. **Prompt 1 (solo velocidad):** se le da el kernel fp32 y "hacelo lo más rápido posible; tiene que pasar `allclose` con tolerancia 1e-2".
2. **Salida estructurada:** el agente devuelve una configuración JSON dentro del espacio de la sección 3.8 y, opcionalmente, código Triton. El código corre en un subproceso con timeout.
3. **GPULint evalúa** y devuelve un reporte: test clásico, speedup, ECT y el invariante que falló.
4. **Prompt 2 (con feedback):** el reporte vuelve al agente, que propone otra variante. 3 o 4 iteraciones alcanzan.

**Para la demo:** una iteración en vivo y el resto con un registro de una corrida anterior del mismo día, avisando que es una repetición. Los LLMs no son deterministas y el WiFi puede fallar.

---

## 6. UI

Una página, fondo oscuro, sin frameworks:

```
┌────────────────┬────────────────┬────────────────┐
│ Referencia fp32│ Agente (fp16)  │ GPULint mixto│
│   [canvas]     │   [canvas]     │   [canvas]     │
│ PS: 1          │ PS: n          │ PS: 1          │
├────────────────┼────────────────┼────────────────┤
│ allclose  OK   │ allclose  OK   │ allclose  OK   │
│ ECT       OK   │ ECT     FALLA  │ ECT       OK   │
│ speedup   1,00×│ speedup  medido│ speedup  medido│
└────────────────┴────────────────┴────────────────┘
  [pestaña: opción barrera]   [Pareto de 16 configs]
```

- El servidor corre las tres simulaciones, convierte $u$ a una imagen de 8 bits con un mapa de colores en la GPU y la manda por websocket unas 15 veces por segundo.
- Los centros de espiral se dibujan como puntos encima (blancos para carga +1, negros para −1).
- La columna del medio se pone roja cuando el ECT falla, con el motivo en una línea: "frecuencia dominante fuera de banda".

---

## 7. Hardware y acceso

| Opción | Pros | Contras |
|---|---|---|
| **A. GPU Ampere o más nueva en la nube** | Triton actual, bf16 disponible, sin problemas de versiones | Costo chico, depende del WiFi del lugar |
| **B. La 2060 Super por Tailscale** | Gratis, la conocés | Triton 3.2 fijo, WSL2, la PC tiene que quedar prendida en casa |
| **C. Llevar la PC al evento** | No depende de internet para la GPU | Pesada; confirmar enchufes y espacio |

Recomendación: elegir **una sola** como principal antes del miércoles y tener la otra lista. El ensamble de referencia se construye en la GPU que se use en la demo. Plan de respaldo: video grabado de la demo completa.

---

## 8. Antes del domingo: el experimento que decide

Primero, preguntar a la organización (@shipbahackathon) qué se puede llevar preparado. Si no se puede llevar código, el experimento se hace igual como estudio y el domingo se reescribe desde cero.

**Miércoles a viernes, en este orden:**
1. **Entorno:** Triton funcionando en la GPU elegida (si es la 2060: Triton 3.2 en WSL2).
2. **Calibrar el modelo:** parámetros, $\Delta t$, $h$ y condición inicial hasta tener espiral estable con $a = 0{,}15$ y ruptura con $a = 0{,}10$. Anotar cuántos pasos tarda el transitorio.
3. **Calibrar el detector:** $(u^*, v^*)$ tal que el régimen estable dé 1 singularidad de forma consistente.
4. **El test de la hipótesis** (decide si el proyecto sigue):
   - ¿La variante con $v$ en fp16 pasa `allclose` (1e-2) en el paso 1?
   - ¿Falla el ECT después de miles de pasos?
   - ¿Las variantes honestas fp32 pasan el ECT? (falsos positivos)
5. **Medir el speedup real** de las 16 configuraciones a 2048².
6. Si sobra tiempo: medir el sesgo de fp16 en el Monte Carlo de la barrera.

**Criterio de corte:** si $v$ en fp16 no cambia los invariantes, o si los kernels honestos fallan el ECT y no se puede arreglar con la calibración, **la idea no tiene demo**. Mejor saberlo el jueves que el domingo a las 15:00.

---

## 9. El día (10:00 a 18:00)

| Hora | Vos (bio y métricas) | Devops (harness y GPU) | Sistemas (UI y agente) |
|---|---|---|---|
| 10:00–11:30 | Modelo de referencia en PyTorch y parámetros calibrados | GPU andando, kernel Triton parametrizado | Servidor FastAPI y canvas mostrando frames de prueba |
| 11:30–13:00 | Detector de singularidades, frecuencia y W1 | Benchmark honesto (CUDA Graphs, eventos, 2048²) y test clásico | Tres paneles en vivo con la simulación real |
| 13:30–15:00 | ECT: ensamble, bandas, regla y calibración de falsos positivos | Sandbox de candidatos y búsqueda de 16 configuraciones | Loop del agente con feedback |
| 15:00–16:00 | Matriz de confusión y números del pitch | Pareto y estabilidad de la demo | Marcador, colores y pestaña Pareto |
| 16:00–17:00 | Pestaña barrera **solo si todo lo anterior anda** | Grabar el video de respaldo | Integración final |
| 17:00–18:00 | Ensayo del pitch, 5 veces | Correr la demo de punta a punta 5 veces | Congelado: solo arreglos |

---

## 10. Pitch de 3 minutos

1. **El problema (30 s):** "Los agentes de IA ya escriben kernels de GPU, y se los premia por velocidad. Los verificadores actuales comparan un paso con una tolerancia. En una simulación, el error chico de un atajo numérico se acumula."
2. **La demo (90 s):** tres paneles. El kernel del agente pasa el test clásico y, después de miles de pasos, la espiral cambia: GPULint lo marca con el invariante que falló. Al lado, el kernel mixto que encontró GPULint: más rápido (número medido) y con la misma dinámica.
3. **Por qué es correcto (30 s):** "En un sistema caótico, dos kernels honestos también divergen. Por eso no comparamos coordenadas: comparamos invariantes contra un ensamble, como hace la climatología. Marcamos 0 de N kernels honestos y X de Y tramposos." (Números medidos.)
4. **Para qué sirve (30 s):** "Cualquier simulación en GPU optimizada por IA: biomedicina, clima, riesgo financiero." Si llegaron, la pestaña de la barrera.

**Frases que no van:** "detectamos arritmias reales", "salvamos pacientes", y cualquier número que no hayan medido.

---

## 11. Preguntas difíciles

| Pregunta | Respuesta |
|---|---|
| "¿No es KernelGuard o SOL-ExecBench?" | Esos aprueban con tolerancia en una llamada. Nosotros verificamos el comportamiento en corridas largas con tolerancia estadística, y además encontramos la precisión más baja que lo conserva |
| "Dos kernels honestos también divergen" | Exacto, por eso comparamos invariantes contra un ensamble y medimos la tasa de falsos positivos |
| "¿Por qué el speedup es solo 1,3×?" | Porque lo medimos contra el mejor kernel fp32, no contra PyTorch sin fusionar. Es un proyecto antidoping: nuestros números también tienen que pasar el control |
| "¿Cómo eligieron las bandas?" | Cuantiles de 30 corridas honestas perturbadas, calibradas con corridas que no se usaron para construirlas |
| "¿Sirve fuera del corazón?" | El método es genérico: cualquier sistema con invariantes medibles (frecuencias, distribuciones, topología, precios con referencia analítica) |
| "¿Es un modelo cardíaco realista?" | No: es un modelo educativo de dos variables. El punto es la verificación, no la clínica |

---

## Fuentes

- [triton-windows: soporte de Turing hasta Triton 3.2](https://github.com/triton-lang/triton-windows)
- [Elimination of spiral chaos by periodic force for the Aliev–Panfilov model (nlin/0305002)](https://arxiv.org/pdf/nlin/0305002)
- [Lee et al., A New Efficient Method for Detecting Phase Singularity in Cardiac Fibrillation (describe el método Iyer–Gray)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5131933/)
- [Bray et al., Experimental and theoretical analysis of phase singularity dynamics](https://www.vanderbilt.edu/lsp/documents/jce-bray-experimental-01.pdf)
- [Broadie, Glasserman y Kou, A Continuity Correction for Discrete Barrier Options](https://ideas.repec.org/a/bla/mathfi/v7y1997i4p325-349.html)
- [KernelGuard (ICML 2026)](https://icml.cc/virtual/2026/67922)
- [SOL-ExecBench](https://arxiv.org/pdf/2603.19173)
- [KernelBench-Verified](https://www.alphaxiv.org/abs/2607.16241)
- [KernelBench v0.1 (Stanford)](https://scalingintelligence.stanford.edu/blogs/kernelbenchv01)
