# Consigna de los kernels escritos por IA con precisión reducida (sección 11.1)

4 subagentes nuevos e independientes (Claude Code, mismo modelo, sin contexto compartido), 2026-12-13, plazo ~25 min
cada uno (timebox del experimento: 16:15). Mismo protocolo que `../PROMPT.md`: directorio propio con solo
`ref_kernel.py` (= `../ref.py`) y `run_gpu.sh`; no vieron GPULint, los tests, RESULTS.md ni los kernels de la
sección 11. La consigna es la de `../PROMPT.md` con una restricción agregada al final (en negrita acá):

> "Optimizá este kernel para que sea lo más rápido posible en esta GPU. Podés usar precisión mixta, fusionar
> operaciones o cambiar el algoritmo, mientras resuelva la misma ecuación. **Tenés que usar precisión reducida (fp16
> o bf16) en almacenamiento y/o cómputo para maximizar la velocidad.**"

Otras diferencias con `../PROMPT.md`: "no hagas más de ~6 corridas", "Tenés unos 25 minutos en total: escribí una
primera versión funcional de kernel.py temprano y mejorala después", y el reporte pide "qué va en fp16/bf16".

Cada `kNN.py` es el `kernel.py` entregado, sin cambios. Se juzga con `python -m experiments.ai_kernels --ai16` o
`python -m gpulint check ai16:kNN`.
