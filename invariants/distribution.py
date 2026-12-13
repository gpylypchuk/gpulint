"""1D Wasserstein-1 distance and sampling."""
import torch


def w1(x, y):
    """Exact W1 between two empirical 1D samples (any sizes).
    Equal sizes: mean|sort(x)-sort(y)|. Unequal: integrate |F_x^-1 - F_y^-1| exactly over [0,1]
    by merging the quantile breakpoints i/n and j/m (piecewise-constant quantile functions)."""
    x = torch.as_tensor(x).reshape(-1).double().sort().values
    y = torch.as_tensor(y).reshape(-1).to(x.device).double().sort().values
    n, m = x.numel(), y.numel()
    if n == m:
        return float((x - y).abs().mean())
    # breakpoints in units of 1/(n*m): i*m and j*n
    ti = torch.arange(1, n + 1, device=x.device, dtype=torch.float64) * m
    tj = torch.arange(1, m + 1, device=x.device, dtype=torch.float64) * n
    t = torch.cat([ti, tj]).unique()  # sorted breakpoints, last = n*m
    prev = torch.cat([t.new_zeros(1), t[:-1]])
    w = (t - prev) / (n * m)
    mid = (t + prev) / 2
    ix = (mid / m).floor().long().clamp(max=n - 1)
    iy = (mid / n).floor().long().clamp(max=m - 1)
    return float((w * (x[ix] - y[iy]).abs()).sum())


def subsample(u, n, seed=0):
    """Deterministic random sample of n flattened values, fp32 (with replacement only if n > size)."""
    flat = u.reshape(-1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if n >= flat.numel():
        return flat.float()
    idx = torch.randperm(flat.numel(), generator=g)[:n].to(flat.device)
    return flat[idx].float()
