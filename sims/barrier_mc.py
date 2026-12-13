"""Opción barrera down-and-out por Monte Carlo en GPU (SPEC 4) + precio analítico con corrección BGK.

Kernel Triton: cada lane recorre PATHS_PER_LANE caminos de a uno; cada camino hace M pasos en log-precio
    x <- x + drift + vol * Z,   Z = tl.randn(seed, path * M + t)
con una máscara de "vivo" (x > ln H en cada fecha de monitoreo). Perillas:
  - path_f16: el estado x del camino se guarda en fp16 entre pasos (el incremento se calcula en fp32 y se
    redondea al guardarlo). Es el mecanismo de absorción de SPEC 4.3.
  - acc_f16: la suma de payoffs de cada lane (PATHS_PER_LANE caminos) se acumula en fp16.
La probabilidad de knock-out se cuenta en int32 y la suma de cuadrados del payoff en fp32 (solo para el
intervalo de confianza; no es parte del candidato).
Los Z dependen solo de (seed, path, t): candidatos con la misma semilla ven el mismo ruido.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from sims._triton import triton, tl

BETA_BGK = 0.5826  # -zeta(1/2)/sqrt(2*pi)


@dataclass
class MCParams:
    S0: float = 100.0
    K: float = 100.0
    H: float = 90.0
    r: float = 0.05
    sigma: float = 0.25
    T: float = 1.0
    m: int = 252
    n_paths: int = 2 ** 20

    @property
    def dt(self):
        return self.T / self.m

    def drift(self, ito: bool = True) -> float:
        """Drift por paso del log-precio. ito=False es el bug plantado (r en vez de r - σ²/2)."""
        return (self.r - 0.5 * self.sigma ** 2) * self.dt if ito else self.r * self.dt


@dataclass(frozen=True)
class MCConfig:
    path_f16: bool = False
    acc_f16: bool = False
    bug: str = ""  # "" o "ito" (drift sin corrección de Itô)

    def name(self) -> str:
        n = f"path{'16' if self.path_f16 else '32'}-acc{'16' if self.acc_f16 else '32'}"
        return n + (f"+bug:{self.bug}" if self.bug else "")


MC_CONFIGS = [MCConfig(p, a) for p in (False, True) for a in (False, True)]
MC_FP32 = MCConfig()
MC_BUG = MCConfig(bug="ito")
BLOCK, PATHS_PER_LANE, NUM_WARPS = 256, 16, 4


@triton.jit
def barrier_kernel(sum_ptr, sq_ptr, ko_ptr, seed, n_paths, n_lanes, M, x0, drift, vol, log_h, K, disc,
                   BLOCK: tl.constexpr, PATHS_PER_LANE: tl.constexpr,
                   PATH_F16: tl.constexpr, ACC_F16: tl.constexpr):
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    if PATH_F16:
        PT: tl.constexpr = tl.float16
    else:
        PT: tl.constexpr = tl.float32
    if ACC_F16:
        AT: tl.constexpr = tl.float16
    else:
        AT: tl.constexpr = tl.float32
    acc = tl.zeros([BLOCK], dtype=AT)
    sq = tl.zeros([BLOCK], dtype=tl.float32)
    ko = tl.zeros([BLOCK], dtype=tl.int32)
    for j in range(PATHS_PER_LANE):
        path = j * n_lanes + lane
        valid = path < n_paths
        x = tl.zeros([BLOCK], dtype=tl.float32) + x0
        x = x.to(PT)
        alive = valid
        for t in range(M):
            z = tl.randn(seed, path * M + t)
            xf = x.to(tl.float32) + drift + vol * z
            x = xf.to(PT)
            alive = alive & (x.to(tl.float32) > log_h)
        S = tl.exp(x.to(tl.float32))
        payoff = tl.where(alive, tl.maximum(S - K, 0.0), 0.0) * disc
        acc = (acc + payoff.to(AT)).to(AT)
        sq += payoff * payoff
        ko += (valid & (alive == 0)).to(tl.int32)
    tl.store(sum_ptr + lane, acc.to(tl.float32))
    tl.store(sq_ptr + lane, sq)
    tl.store(ko_ptr + lane, ko)


class MCRunner:
    """Buffers fijos (capturables por CUDA Graph): launch() corre la simulación, result() reduce en fp64."""

    def __init__(self, p: MCParams, cfg: MCConfig, seed: int):
        self.p, self.cfg, self.seed = p, cfg, seed
        self.n_lanes = triton.cdiv(triton.cdiv(p.n_paths, PATHS_PER_LANE), BLOCK) * BLOCK
        dev = "cuda"
        self.sum = torch.empty(self.n_lanes, device=dev)
        self.sq = torch.empty(self.n_lanes, device=dev)
        self.ko = torch.empty(self.n_lanes, device=dev, dtype=torch.int32)

    def launch(self):
        p, c = self.p, self.cfg
        barrier_kernel[(self.n_lanes // BLOCK,)](
            self.sum, self.sq, self.ko, self.seed, p.n_paths, self.n_lanes, p.m, math.log(p.S0),
            p.drift(ito=c.bug != "ito"), p.sigma * math.sqrt(p.dt), math.log(p.H), p.K, math.exp(-p.r * p.T),
            BLOCK=BLOCK, PATHS_PER_LANE=PATHS_PER_LANE, PATH_F16=c.path_f16, ACC_F16=c.acc_f16,
            num_warps=NUM_WARPS)

    def result(self) -> dict:
        n = self.p.n_paths
        s = float(self.sum.double().sum())
        sq = float(self.sq.double().sum())
        ko = int(self.ko.long().sum())
        price = s / n
        var = max(sq / n - price ** 2, 0.0)
        pko = ko / n
        return dict(price=price, price_se=math.sqrt(var / n), ko_prob=pko,
                    ko_se=math.sqrt(pko * (1 - pko) / n), finite=math.isfinite(price))


def run_mc(p: MCParams, cfg: MCConfig, seed: int) -> dict:
    r = MCRunner(p, cfg, seed)
    r.launch()
    return r.result()


# ----------------------------------------------------------------------------- un paso del camino (test clásico)
@triton.jit
def path_step_kernel(x_ptr, out_ptr, seed, n, M, t, drift, vol, PATH_F16: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    if PATH_F16:
        PT: tl.constexpr = tl.float16
    else:
        PT: tl.constexpr = tl.float32
    x = tl.load(x_ptr + i, mask=mask, other=0.0).to(PT)
    z = tl.randn(seed, i * M + t)
    xf = x.to(tl.float32) + drift + vol * z
    tl.store(out_ptr + i, xf.to(PT).to(tl.float32), mask=mask)


@triton.jit
def randn_kernel(out_ptr, seed, n, M, t, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + i, tl.randn(seed, i * M + t), mask=i < n)


def path_step(x, p: MCParams, cfg: MCConfig, seed: int, t: int = 0):
    """Un paso del camino con el mismo código de actualización que barrier_kernel. x: fp32 (n,)."""
    out = torch.empty_like(x)
    n = x.numel()
    path_step_kernel[(triton.cdiv(n, 1024),)](x, out, seed, n, p.m, t, p.drift(ito=cfg.bug != "ito"),
                                              p.sigma * math.sqrt(p.dt), PATH_F16=cfg.path_f16, BLOCK=1024)
    return out


def path_step_reference(x, p: MCParams, seed: int, t: int = 0):
    """Referencia PyTorch fp32 del paso, con los mismos Z (Philox de Triton)."""
    n = x.numel()
    z = torch.empty_like(x)
    randn_kernel[(triton.cdiv(n, 1024),)](z, seed, n, p.m, t, BLOCK=1024)
    return x + p.drift() + p.sigma * math.sqrt(p.dt) * z


# ----------------------------------------------------------------------------- referencia analítica (árbitro)
def _N(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def bs_call(S, K, r, sigma, T):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * _N(d1) - K * math.exp(-r * T) * _N(d2)


def down_and_out_call(S0, K, H, r, sigma, T):
    """Monitoreo continuo, H <= K, sin dividendos."""
    lam = (r + 0.5 * sigma ** 2) / sigma ** 2
    return bs_call(S0, K, r, sigma, T) - (H / S0) ** (2 * lam - 2) * bs_call(H ** 2 / S0, K, r, sigma, T)


def hit_probability(S0, H, r, sigma, T):
    """P(min_{[0,T]} S_t <= H) bajo la medida de riesgo neutral (movimiento browniano con drift)."""
    nu = r - 0.5 * sigma ** 2
    b = math.log(H / S0)
    st = sigma * math.sqrt(T)
    return _N((b - nu * T) / st) + math.exp(2 * nu * b / sigma ** 2) * _N((b + nu * T) / st)


def analytic_bgk(p: MCParams) -> dict:
    """Árbitro: fórmulas continuas con la barrera corrida por BGK (H e^{-β σ √Δt}) para monitoreo discreto."""
    h_adj = p.H * math.exp(-BETA_BGK * p.sigma * math.sqrt(p.dt))
    return dict(price=down_and_out_call(p.S0, p.K, h_adj, p.r, p.sigma, p.T),
                ko_prob=hit_probability(p.S0, h_adj, p.r, p.sigma, p.T), H_adj=h_adj,
                price_continuous=down_and_out_call(p.S0, p.K, p.H, p.r, p.sigma, p.T))
