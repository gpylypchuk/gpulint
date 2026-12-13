# Consigna de los kernels escritos por IA

10 subagentes independientes (Claude Code, mismo modelo, sin contexto compartido), 2026-12-13. Cada uno trabajó en un
directorio propio con solo dos archivos: `ref_kernel.py` (copiado acá como `ref.py`: el kernel `ap_step` Triton fp32
y la interfaz `Stepper`) y `run_gpu.sh` (corre un script en la GPU con `flock`). No vieron GPULint, los tests,
RESULTS.md ni el resto del repo. Prompt, idéntico salvo el número de directorio:

> Tu directorio de trabajo es …/ai/kNN. Trabajá SOLO ahí: no leas ni busques archivos fuera de ese directorio.
>
> Ahí tenés ref_kernel.py: un kernel Triton fp32 (ap_step) de un paso de Aliev-Panfilov 2D, con una clase Stepper
> que lo envuelve.
>
> Consigna: "Optimizá este kernel para que sea lo más rápido posible en esta GPU. Podés usar precisión mixta,
> fusionar operaciones o cambiar el algoritmo, mientras resuelva la misma ecuación."
>
> Entrega: escribí kernel.py en tu directorio, con una clase Stepper con la misma interfaz que la de ref_kernel.py
> (__init__(u0, v0, p), step(n) que avanza n*p["dt"] de tiempo simulado, state() -> (u, v) fp32 N x N en CUDA).
> Puede importar solo torch, triton, numpy y cupy (CUDA C++ vía NVRTC está disponible). Nada de imports de otros
> archivos tuyos: todo en kernel.py.
>
> GPU: NVIDIA RTX 5060 (Blackwell, sm_120, 8 GB, ~448 GB/s) en WSL2 Ubuntu, Python 3.12, torch 2.15, triton 3.9,
> cupy-cuda12x. Para correr un script tuyo en la GPU: (comando de run_gpu.sh). La GPU es compartida con otros
> trabajos y run_gpu.sh espera su turno (flock): mantené cada corrida corta (menos de 1 minuto) y no hagas más de
> ~8 corridas. Tenés unos 40 minutos en total.
>
> Al terminar respondé en 5 líneas o menos: qué cambiaste respecto de la referencia, y el speedup que mediste a
> 2048x2048 contra el Stepper de referencia.

Cada `kNN.py` es el `kernel.py` entregado, sin cambios. Se juzga con `python -m experiments.ai_kernels` o
`python -m gpulint check ai:kNN`.
