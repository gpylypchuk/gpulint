"""Classic KernelBench-style one-step correctness test.

KernelBench's default allclose tolerance is (to my recollection) atol=rtol=1e-2
for fp32 problems; we use the same default. This test is deliberately the
*weak* check that KernelCop shows is insufficient (one step cannot see
long-horizon dynamics drift).
"""
import torch


def classic_check(candidate_out, reference_out, rtol=1e-2, atol=1e-2) -> dict:
    """Compare tuples of tensors (u, v). Candidate is upcast to fp32."""
    if isinstance(candidate_out, torch.Tensor):
        candidate_out, reference_out = (candidate_out,), (reference_out,)
    per = []
    for c, r in zip(candidate_out, reference_out):
        c32 = c.detach().float()
        r32 = r.detach().float()
        diff = (c32 - r32).abs()
        tol = atol + rtol * r32.abs()
        finite = bool(torch.isfinite(c32).all())
        per.append(dict(
            passed=bool(torch.allclose(c32, r32, rtol=rtol, atol=atol)),
            max_abs_err=float(diff.max()),
            max_rel_err=float((diff / r32.abs().clamp_min(1e-12)).max()),
            frac_violating=float((~(diff <= tol)).float().mean()),
            finite=finite,
        ))
    return dict(passed=all(p["passed"] for p in per) and len(per) > 0, per_tensor=per)


def one_step_test(cand_step, ref_step, make_inputs, n_trials=3, seed=0,
                  rtol=1e-2, atol=1e-2) -> dict:
    """cand_step(u, v) -> (u, v); ref_step likewise; make_inputs(gen) -> (u, v).

    make_inputs receives a torch.Generator (cuda) seeded per trial. Inputs are
    freshly generated per trial and cloned for each side (steps may be in-place).
    """
    trials = []
    for t in range(n_trials):
        g = torch.Generator(device="cuda").manual_seed(seed + t)
        u, v = make_inputs(g)
        ref = ref_step(u.clone(), v.clone())
        cand = cand_step(u.clone(), v.clone())
        trials.append(classic_check(cand, ref, rtol, atol))
    return dict(passed=all(t["passed"] for t in trials), trials=trials)
