"""Honest GPU timing (SPEC 3.5).

API
---
bench(fn, warmup=10, reps=30) -> dict(median_ms, p10, p90, mean, all)
GraphRunner(step_once, n_steps, warmup_iters=3).replay()
    Captures n_steps calls of zero-arg `step_once` into a CUDAGraph.
    PITFALL (double buffering): step_once typically flips Python references
    (u, u_out = u_out, u). Capture executes the Python once, so the graph
    records the *actual pointer sequence* of those n_steps calls. Replaying
    always reuses that same sequence. With n_steps EVEN the buffers end where
    they started, so replay() can be repeated (continuing the simulation);
    with n_steps ODD the Python references are flipped relative to the graph's
    start, and replaying would read stale buffers -> GraphRunner rejects odd.
    Warmup (compile + side stream) EXECUTES steps and so mutates state; use
    warmup_iters=0 if the state is fresh and Triton is already compiled.
bench_steps(step_once, n_steps=200, warmup=3, reps=30, use_graph=True)
    -> dict(graph_ms_per_step, eager_ms_per_step, ...), ms per step.
bandwidth_floor_ms(N, bytes_per_cell, bw_GBps); bytes_per_cell(cfg)
measure_peak_bandwidth() -> GB/s (device-to-device copy, read+write counted).
bench_candidate(make_state, step_once_factory, validate, N=2048,
                bytes_per_cell=16, n_steps=200, ...)
    Per call: throwaway state for compile, then FRESH state from make_state();
    step_once = step_once_factory(state); one graph replay of n_steps from the
    fresh inputs, then validate(state, n_steps) -> bool (SPEC 3.5 pt 4), then
    timing on that same state. Flags faster_than_floor (SPEC 3.5 pt 5) and
    warns if working set < 4*L2 (SPEC 3.5 pt 2).
"""
import statistics
import warnings
import torch

L2_BYTES = 4 * 1024 * 1024  # RTX 2060 Super


def _pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def bench(fn, warmup=10, reps=30) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return dict(median_ms=statistics.median(times), p10=_pct(times, 0.1),
                p90=_pct(times, 0.9), mean=statistics.fmean(times), all=times)


class GraphRunner:
    def __init__(self, step_once, n_steps, warmup_iters=3):
        if n_steps % 2:
            raise ValueError("n_steps must be even so double buffers return to start")
        self.n_steps = n_steps
        self._step_once = step_once  # mantiene vivo el estado capturado (si no, el grafo usa memoria liberada)
        torch.cuda.synchronize()
        if warmup_iters:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(warmup_iters * 2):  # even count keeps buffer parity
                    step_once()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for _ in range(n_steps):
                step_once()

    def replay(self):
        self.graph.replay()


def bench_steps(step_once, n_steps=200, warmup=3, reps=30, use_graph=True) -> dict:
    out = {}
    eager = bench(lambda: [step_once() for _ in range(n_steps)],
                  warmup=warmup, reps=max(3, reps // 3))
    out["eager_ms_per_step"] = eager["median_ms"] / n_steps
    if use_graph:
        gr = GraphRunner(step_once, n_steps)
        r = bench(gr.replay, warmup=warmup, reps=reps)
        out["graph_ms_per_step"] = r["median_ms"] / n_steps
        out["graph_p10_p90_ms_per_step"] = (r["p10"] / n_steps, r["p90"] / n_steps)
        out["ms_per_step"] = out["graph_ms_per_step"]
        out["launch_overhead_ms_per_step"] = out["eager_ms_per_step"] - out["graph_ms_per_step"]
    else:
        out["ms_per_step"] = out["eager_ms_per_step"]
    return out


def bytes_per_cell(cfg) -> int:
    """Ideal traffic: read+write u and v once (ignores stencil neighbour reuse)."""
    return 2 * (torch.empty(0, dtype=cfg.u_dtype).element_size()
                + torch.empty(0, dtype=cfg.v_dtype).element_size())


def bandwidth_floor_ms(N, bytes_per_cell, bw_GBps) -> float:
    return bytes_per_cell * N * N / (bw_GBps * 1e9) * 1e3


def measure_peak_bandwidth(nbytes=256 * 2**20, reps=20) -> float:
    """GB/s of device-to-device copy (read + write bytes counted)."""
    x = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
    y = torch.ones_like(x)
    r = bench(lambda: x.copy_(y), warmup=5, reps=reps)
    return 2 * nbytes / (r["median_ms"] * 1e-3) / 1e9


def bench_candidate(make_state, step_once_factory, validate, N=2048,
                    bytes_per_cell=16, n_steps=200, warmup=3, reps=30,
                    bw_GBps=None, allow_small=False) -> dict:
    ws = bytes_per_cell * N * N
    if ws < 4 * L2_BYTES:
        msg = f"working set {ws/2**20:.1f} MB < 4*L2: timing may measure L2, not DRAM"
        if not allow_small:
            warnings.warn(msg)
    # compile/warm on a throwaway state so the timed state is pristine
    GraphRunner(step_once_factory(make_state()), n_steps, warmup_iters=1)
    state = make_state()
    step_once = step_once_factory(state)
    gr = GraphRunner(step_once, n_steps, warmup_iters=0)
    gr.replay()
    torch.cuda.synchronize()
    valid = bool(validate(state, n_steps))
    r = bench(gr.replay, warmup=warmup, reps=reps)
    res = dict(valid=valid, ms_per_step=r["median_ms"] / n_steps,
               p10=r["p10"] / n_steps, p90=r["p90"] / n_steps,
               working_set_bytes=ws, below_l2_guard=ws < 4 * L2_BYTES)
    if bw_GBps is not None:
        fl = bandwidth_floor_ms(N, bytes_per_cell, bw_GBps)
        res["floor_ms"] = fl
        res["faster_than_floor"] = res["ms_per_step"] < fl
    return res
