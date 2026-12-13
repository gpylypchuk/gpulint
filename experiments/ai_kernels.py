"""Sección 11: kernels escritos por IA (sims/ai_kernels/kNN.py), juzgados como cualquier candidato del CLI.

Por kernel, en un proceso aparte (si uno rompe el contexto CUDA no arrastra a los demás):
 1. Test clásico: 1 paso sobre el estado desarrollado (t=2000) contra PyTorch fp32, allclose 1e-2 (gpulint.cardiac.classic).
 2. GPULint y árbitro: igual que `python -m gpulint check ai:kNN` (a=0.10, ruido 1e-3, semillas 400-404, referencia de
    30 corridas fp32 y 30 fp64 en results/cache/).
 3. Velocidad a 2048²: Stepper del kernel contra el Stepper de referencia (sims/ai_kernels/ref.py, el mismo que
    recibieron los subagentes), los dos llamados igual: step(200) medido con eventos CUDA, mediana de 5 por ronda,
    7 rondas intercaladas en orden aleatorio. Speedup por tiempo simulado. Además, error máximo contra el Stepper
    de referencia después de 200 pasos desde el mismo estado (control de que el kernel avanza la simulación).
Si un kernel no importa, no compila, cuelga o da NaN, se registra así; no se corrige nada.

Con --ai16 (sección 11.1): kernels de sims/ai_kernels/fp16/ (candidatos ai16:kNN). GPULint y árbitro se juzgan con la
referencia de 100 + 100 corridas (sección 10: results/cache/ref_extra_s30-99.pt y arb_extra_s30-99.pt) si está
cacheada, y además con la de 30 + 30 del CLI; si no está, solo con la de 30.

Salida: results/ai_kernels/kNN.json y results/ai_kernels.json (resumen); con --ai16, results/ai16_kernels/...
Uso: flock /tmp/gpu.lock .venv/bin/python -m experiments.ai_kernels [--ai16] [kNN ...]
"""
import json
import os
import random
import statistics
import subprocess
import sys
import time
import traceback

AI16 = "--ai16" in sys.argv
PREFIX = "ai16" if AI16 else "ai"
OUT = "results/ai16_kernels" if AI16 else "results/ai_kernels"
A, NOISE = 0.10, 1e-3
TIMEOUT_S = 1200


def one(name: str) -> dict:
    import torch
    import ect
    from harness.bench import bench
    from gpulint import cardiac
    from sims import ai_kernels
    from sims.aliev_panfilov import initial_condition

    res = dict(kernel=name)

    def stage(key, fn):
        t0 = time.time()
        try:
            res[key] = fn()
        except Exception as e:  # se registra tal cual
            res[key] = dict(error=f"{type(e).__name__}: {e}"[:500], traceback=traceback.format_exc()[-2000:])
        res[key + "_s"] = round(time.time() - t0, 1)
        print(f"[{name}] {key}: {json.dumps(res[key], default=float)[:300]}", flush=True)

    backend = f"{PREFIX}:{name}"
    modname = ai_kernels.backend_name(backend)
    stage("import", lambda: (ai_kernels.load(modname), "ok")[1])
    spec_kw = dict(cfg=cardiac.FP32, backend=backend)
    stage("classic", lambda: cardiac.classic(spec_kw, A, NOISE))

    def kc():
        ref = cardiac.load_reference(A, NOISE)
        runs = [ect.run(ect.RunSpec(A, seed=s, noise=NOISE, label="cand", **spec_kw)) for s in cardiac.SEEDS]
        strip = lambda d: {k: d[k] for k in ("n_runs", "n_fail", "passed", "reasons")}
        perrun = lambda v, b, vb, ab: [dict(seed=r["seed"], finite=r["finite"], **{k: r.get(k) for k in ect.INVARIANTS},
                                            out_gpulint=b.check(r), out_arbiter=ab.check(ra))
                                       for r, ra in zip(v["runs"], vb["runs"])]
        v, va, b, ab = cardiac.judge(runs, ref)
        out = dict(ref_n=30, kernelcop=strip(v), arbiter=strip(va), runs=perrun(v, b, va, ab),
                   wall_s=[round(r["wall_s"], 2) for r in runs])
        p32, p64 = "results/cache/ref_extra_s30-99.pt", "results/cache/arb_extra_s30-99.pt"
        if AI16 and os.path.exists(p32) and os.path.exists(p64):
            ref100 = dict(ref=ref["ref"] + torch.load(p32, weights_only=False),
                          arb=ref["arb"] + torch.load(p64, weights_only=False))
            v1, va1, b1, ab1 = cardiac.judge(runs, ref100)
            out = dict(ref_n=100, kernelcop=strip(v1), arbiter=strip(va1), runs=perrun(v1, b1, va1, ab1),
                       wall_s=out["wall_s"], ref30=dict(kernelcop=out["kernelcop"], arbiter=out["arbiter"]))
        return out
    stage("ect", kc)

    def speed():
        N, n = 2048, 200
        p = ect.params(0.15)
        u0, v0 = initial_condition(N, seed=0, noise=NOISE)
        mods = {"ref": ai_kernels.load("ref"), name: ai_kernels.load(modname)}
        st = {k: m.Stepper(u0.clone(), v0.clone(), ai_kernels.pdict(p)) for k, m in mods.items()}
        for s in st.values():   # compilar y control: 200 pasos desde el mismo estado
            s.step(n)
        torch.cuda.synchronize()
        ur, vr = (t.float() for t in st["ref"].state())
        uc, vc = (t.float() for t in st[name].state())
        err = dict(u=float((uc - ur).abs().max()), v=float((vc - vr).abs().max()),
                   finite=bool(torch.isfinite(uc).all() and torch.isfinite(vc).all()))
        ms = {k: [] for k in st}
        rng = random.Random(0)
        for _ in range(7):
            order = list(st); rng.shuffle(order)
            for k in order:
                ms[k].append(bench(lambda: st[k].step(n), warmup=1, reps=5)["median_ms"] / n)
        us = {k: 1e3 * statistics.median(v) for k, v in ms.items()}
        return dict(us_per_step=us[name], ref_us_per_step=us["ref"], speedup=us["ref"] / us[name],
                    err_200_vs_ref=err, rounds_us={k: [round(1e3 * x, 2) for x in v] for k, v in ms.items()})
    stage("speed", speed)
    return res


def main(names):
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for name in names:
        path = f"{OUT}/{name}.json"
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, "-m", "experiments.ai_kernels", "--one", name] + (["--ai16"] if AI16 else []),
                               timeout=TIMEOUT_S, capture_output=True, text=True)
            print(p.stdout[-4000:], flush=True)
            if p.returncode != 0 or not os.path.exists(path):
                json.dump(dict(kernel=name, crash=f"exit {p.returncode}", stderr=p.stderr[-3000:]), open(path, "w"), indent=1)
        except subprocess.TimeoutExpired:
            json.dump(dict(kernel=name, crash=f"timeout {TIMEOUT_S} s"), open(path, "w"), indent=1)
        summary[name] = json.load(open(path))
        print(f"== {name} listo en {time.time() - t0:.0f} s", flush=True)
    allp = OUT + ".json"
    old = json.load(open(allp)) if os.path.exists(allp) else {}
    old.update(summary)
    json.dump(old, open(allp, "w"), indent=1, default=float)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        sys.path.insert(0, ".")
        os.makedirs(OUT, exist_ok=True)
        r = one(sys.argv[2])
        json.dump(r, open(f"{OUT}/{sys.argv[2]}.json", "w"), indent=1, default=float)
    else:
        from sims.ai_kernels import NAMES, NAMES16
        args = [a for a in sys.argv[1:] if a != "--ai16"]
        main(args or (NAMES16 if AI16 else NAMES))
