"""Dominant-frequency estimation from probe time series."""
import math

import torch


def probe_points(N, n_probes=16, margin=0.1, seed=0):
    """Deterministic interior grid of probes. Returns (ys, xs) LongTensors (CPU).
    n_probes=16 -> 4x4 grid; otherwise ceil(sqrt) grid truncated to n_probes. `seed` kept for API
    compatibility (grid is deterministic)."""
    k = int(math.ceil(math.sqrt(n_probes)))
    lo, hi = margin * (N - 1), (1 - margin) * (N - 1)
    c = torch.linspace(lo, hi, k).round().long()
    ys, xs = torch.meshgrid(c, c, indexing="ij")
    return ys.reshape(-1)[:n_probes].clone(), xs.reshape(-1)[:n_probes].clone()


def dominant_frequency(series, sample_dt, window=True, interpolate=True, flat_tol=1e-6):
    """series: (T, P) samples of u every sample_dt time units. Returns median over probes of the
    peak (non-DC) frequency in cycles per time unit; 0.0 if all probes are flat."""
    s = torch.as_tensor(series).detach().double()
    if s.dim() == 1:
        s = s[:, None]
    T = s.shape[0]
    s = s - s.mean(0, keepdim=True)
    ok = s.std(0) > flat_tol
    if not bool(ok.any()) or T < 4:
        return 0.0
    s = s[:, ok]
    if window:
        s = s * torch.hann_window(T, periodic=True, dtype=s.dtype, device=s.device)[:, None]
    mag = torch.fft.rfft(s, dim=0).abs()
    mag[0] = 0
    k = mag.argmax(0)  # (P,)
    kf = k.double()
    if interpolate:
        cols = torch.arange(mag.shape[1], device=mag.device)
        km = (k - 1).clamp(min=0)
        kp = (k + 1).clamp(max=mag.shape[0] - 1)
        a, b, c = mag[km, cols], mag[k, cols], mag[kp, cols]
        den = a - 2 * b + c
        delta = torch.where(den.abs() > 1e-30, 0.5 * (a - c) / den, torch.zeros_like(den))
        delta = delta.clamp(-0.5, 0.5)
        delta = torch.where((k <= 1) | (k >= mag.shape[0] - 1), torch.zeros_like(delta), delta)
        kf = kf + delta
    f = kf / (T * sample_dt)
    return float(f.median().item())


class ProbeRecorder:
    """Records u at probe points without host sync; series() stacks to (T, P) fp32."""

    def __init__(self, ys, xs):
        self.ys, self.xs = ys, xs
        self._buf = []

    def record(self, u):
        if self.ys.device != u.device:
            self.ys, self.xs = self.ys.to(u.device), self.xs.to(u.device)
        self._buf.append(u[self.ys, self.xs].float().clone())

    def series(self):
        return torch.stack(self._buf) if self._buf else torch.empty(0, len(self.ys))
