"""Phase singularity counting (Iyer-Gray plaquette method). Device/dtype agnostic."""
import math
import torch
import torch.nn.functional as F

TWO_PI = 2 * math.pi


def wrap(d):
    """Wrap angle differences to (-pi, pi]."""
    w = (d + math.pi) % TWO_PI - math.pi
    # python-style modulo gives [-pi, pi); map -pi -> +pi
    return torch.where(w <= -math.pi, w + TWO_PI, w)


def phase_map(u, v, u_star, v_star):
    return torch.atan2(v - v_star, u - u_star)


def _blur(x, k):
    if k is None or k <= 1:
        return x
    pad = k // 2
    xp = F.pad(x[None, None], (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(xp, k, stride=1)[0, 0][: x.shape[0], : x.shape[1]]


def phase_singularities(u, v, u_star=0.5, v_star=None, border=2, smooth=0):
    """Return (n, q): n = number of nonzero plaquettes, q in {-1,0,1} of shape (N-1, M-1).
    Computed in fp32. `smooth` = box-blur kernel size applied to u and v first (0 = off).
    `border` plaquettes at each edge are zeroed."""
    u = u.detach().float()
    v = v.detach().float()
    if v_star is None:
        v_star = v.mean()
    u = _blur(u, smooth)
    v = _blur(v, smooth)
    phi = phase_map(u, v, u_star, v_star)
    p00, p01 = phi[:-1, :-1], phi[:-1, 1:]
    p11, p10 = phi[1:, 1:], phi[1:, :-1]
    loop = wrap(p01 - p00) + wrap(p11 - p01) + wrap(p10 - p11) + wrap(p00 - p10)
    q = torch.round(loop / TWO_PI)
    if border > 0:
        q[:border, :] = 0
        q[-border:, :] = 0
        q[:, :border] = 0
        q[:, -border:] = 0
    return int(q.abs().sum().item()), q


def singularity_positions(q):
    """List of (y, x, charge) for nonzero plaquettes."""
    idx = torch.nonzero(q, as_tuple=False).cpu()
    vals = q.cpu()[idx[:, 0], idx[:, 1]]
    return [(int(a), int(b), int(c)) for (a, b), c in zip(idx.tolist(), vals.tolist())]


def count_over_time(snapshots_u, snapshots_v, **kw):
    """Count PS for each (u, v) snapshot pair. Returns int64 tensor (T,)."""
    return torch.tensor([phase_singularities(a, b, **kw)[0]
                         for a, b in zip(snapshots_u, snapshots_v)], dtype=torch.int64)


def ps_stats(counts):
    c = torch.as_tensor(counts).float()
    return dict(mean=float(c.mean()), max=float(c.max()))
