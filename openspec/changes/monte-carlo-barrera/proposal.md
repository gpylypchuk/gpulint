# Proposal

## Why

KernelCop es un método genérico: cualquier simulación con invariantes medibles. El segundo dominio, Monte Carlo de una
opción barrera down-and-out, lo muestra con una referencia analítica sólida (Broadie–Glasserman–Kou) como árbitro
independiente (RESULTS.md, sección 7).

## What Changes

- `sims/barrier_mc.py`: parámetros (`MCParams`: S0=100, K=100, H=90, r=0.05, σ=0.25, T=1, m=252, 2²⁰ caminos),
  configuraciones (`MCConfig`: camino fp32/fp16, acumulador fp32/fp16, bug de Itô), kernel Triton con `tl.randn` y
  máscara de "vivo", `MCRunner`/`run_mc`, un paso del camino y su referencia PyTorch (test clásico), y el árbitro
  analítico (`bs_call`, `down_and_out_call`, `hit_probability`, `analytic_bgk`). Único cambio: import de Triton vía
  `sims._triton`.
- `experiments/mc_kernelcop.py` y sus resultados (`results/mc.json`, `results/log_mc.txt`).
- Tests nuevos: kernel en GPU y árbitro y trazabilidad en CPU. Los tests analíticos del original están en
  `tests/test_cli_mc.py`, que importa el CLI; se copian enteros en el bloque j.

## Capabilities

### New Capabilities
- `monte-carlo-barrera`: precio Monte Carlo de una opción barrera down-and-out con precisión configurable y árbitro
  analítico con corrección BGK.

### Modified Capabilities

## Impact

- Código nuevo en `sims/`, `experiments/`, `results/` y `tests/`. Reutiliza `ect.make_bands`/`verdict` y el harness.
- Verificación en la PC.
