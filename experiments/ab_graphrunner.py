"""A/B del bug de GraphRunner en el mismo proceso y la misma sesión térmica.
"viejo": patrón de experiments/bench_2048.py: el estado capturado se libera después de capturar y el allocator
reutiliza esos bloques para el estado de validación del candidato siguiente (se mantiene vivo, así que no hay
acceso ilegal; los grafos de distintos candidatos terminan apuntando a memoria compartida).
"nuevo": harness corregido (el estado capturado queda vivo y es propio de cada grafo).
6 grafos (3 configs × 2 patrones), 7 rondas intercaladas al azar, mediana de 30 replays de 200 pasos.
Salida: results/ab_graphrunner.json. Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.ab_graphrunner"""
import gc, json, random, statistics
import torch
import ect
from harness.bench import GraphRunner, bench
from sims.aliev_panfilov import FP32, PrecisionConfig, initial_condition, triton_step

N, NSTEPS, ROUNDS = 2048, 200, 7
p = ect.params(0.15)
CFGS = {"u32-v32-c32-dt1": FP32, "u16-v32-c32-dt1": PrecisionConfig(torch.float16, torch.float32, True, 1),
        "u16-v16-c16-dt1": PrecisionConfig(torch.float16, torch.float16, False, 1)}


def make_state(cfg, seed=1):
    u0, v0 = initial_condition(N, seed=seed, noise=ect.NOISE)
    return dict(cur=0, bu=[u0.to(cfg.u_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.u_dtype)],
                bv=[v0.to(cfg.v_dtype).clone(), torch.empty(N, N, device="cuda", dtype=cfg.v_dtype)])


def stepper(st, cfg):
    def step_once():
        i, o = st["cur"], 1 - st["cur"]
        triton_step(st["bu"][i], st["bv"][i], st["bu"][o], st["bv"][o], p, cfg)
        st["cur"] = o
    return step_once


graphs, keep_alive = {}, []
for name, cfg in CFGS.items():
    keep_alive.append(make_state(cfg, 5))                 # "estado de validación" como en bench_2048
    g = GraphRunner(stepper(make_state(cfg), cfg), NSTEPS, warmup_iters=1)
    del g._step_once                                      # reproduce el bug: el estado capturado se libera
    gc.collect()
    graphs[("viejo", name)] = g
    keep_alive.append(make_state(cfg, 6))                 # reutiliza los bloques liberados (vivos: sin acceso ilegal)
for name, cfg in CFGS.items():
    graphs[("nuevo", name)] = GraphRunner(stepper(make_state(cfg), cfg), NSTEPS, warmup_iters=1)
ms = {k: [] for k in graphs}
rng = random.Random(1)
for _ in range(ROUNDS):
    order = list(graphs); rng.shuffle(order)
    for k in order:
        ms[k].append(bench(graphs[k].replay, warmup=3, reps=30)["median_ms"] / NSTEPS)
out = {}
for pat in ("viejo", "nuevo"):
    base = statistics.median(ms[(pat, "u32-v32-c32-dt1")])
    for name in CFGS:
        m = ms[(pat, name)]
        out[f"{pat}:{name}"] = dict(us_med=1e3 * statistics.median(m), us_min=1e3 * min(m), us_max=1e3 * max(m),
                                    speedup=base / statistics.median(m))
        print(f"{pat:5s} {name}: {1e3*statistics.median(m):.1f} µs/paso [{1e3*min(m):.1f}-{1e3*max(m):.1f}] "
              f"x{base/statistics.median(m):.3f}", flush=True)
json.dump(out, open("results/ab_graphrunner.json", "w"), indent=1)
