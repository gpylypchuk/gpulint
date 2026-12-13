"""Técnicas para guardar v (y u) en fp16 sin cambiar la dinámica (sección 9). Kernel Triton aparte; u siempre en fp16
(redondeo al más cercano), cómputo siempre en fp32, misma ecuación y discretización que sims/aliev_panfilov.py.

Modos de almacenamiento de v (bytes de v por celda, lectura + escritura):
  rn        v fp16, redondeo al más cercano (línea base: equivale a u16-v16-c32).          2 + 2
  sr        v fp16, redondeo estocástico al escribir. El número al azar sale de un hash del índice de la celda y de
            los bits de v_nuevo en fp32 (no hace falta pasar una semilla por paso, así que funciona dentro del
            CUDA Graph).                                                                   2 + 2
  scaled    v·S en fp16 con S = 2^SCALE_EXP (corre los valores chicos fuera de los subnormales).   2 + 2
  nullcline w = v − g(u) en fp16, con g(u) = k·u·(1 + b − u) (la nulclina hacia la que relaja v). Se decodifica
            con la u guardada (fp16) de la celda.                                          2 + 2
  kahan16   v = hi + lo, ambos fp16: suma compensada (el residuo del redondeo se arrastra al paso siguiente).  4 + 4
  kahan8    v = hi + r·unidad, hi fp16, r int8, unidad = max(|hi|, 2^-14)·2^-18: suma compensada con residuo de
            8 bits (~18 bits efectivos).                                                   3 + 3
"""
from __future__ import annotations

import torch

from sims._triton import triton, tl
from sims.aliev_panfilov import APParams, Sim

MODES = ("rn", "sr", "scaled", "nullcline", "kahan16", "kahan8")
_MODE_ID = {m: i for i, m in enumerate(MODES)}
SCALE_EXP = 8
V_BYTES = {"rn": 4, "sr": 4, "scaled": 4, "nullcline": 4, "kahan16": 8, "kahan8": 6}


def bytes_per_cell(mode: str) -> int:
    return 4 + V_BYTES[mode]   # u fp16: 2 + 2


@triton.jit
def _sr_f16(x, idx):
    """fp32 -> fp16 con redondeo estocástico (hash del índice y de los bits de x)."""
    bits = x.to(tl.uint32, bitcast=True)
    h = bits ^ (idx.to(tl.uint32) * 0x9E3779B1)
    h = h ^ (h >> 16)
    h = h * 0x85EBCA6B
    h = h ^ (h >> 13)
    h = h * 0xC2B2AE35
    h = h ^ (h >> 16)
    rnd = (h >> 8).to(tl.float32) * (1.0 / 16777216.0)        # [0, 1)
    ax = tl.abs(x)
    r = ax.to(tl.float16)
    rb = r.to(tl.int16, bitcast=True)
    lo_b = tl.where(r.to(tl.float32) > ax, rb - 1, rb)
    hi_b = lo_b + 1
    lo = lo_b.to(tl.float16, bitcast=True).to(tl.float32)
    hi = hi_b.to(tl.float16, bitcast=True).to(tl.float32)
    pr = (ax - lo) / (hi - lo)
    pick = tl.where(rnd < pr, hi_b, lo_b)
    pick = tl.where(x < 0, pick | -32768, pick)                 # bit de signo de fp16 (0x8000)
    return pick.to(tl.float16, bitcast=True)


@triton.jit
def trick_step(u_ptr, v_ptr, a_ptr, u_out, v_out, a_out, N,
               dt, D_h2, k, a, b, eps0, mu1, mu2, scale,
               BLOCK_Y: tl.constexpr, BLOCK_X: tl.constexpr, MODE: tl.constexpr):
    py = tl.program_id(0)
    px = tl.program_id(1)
    ys = py * BLOCK_Y + tl.arange(0, BLOCK_Y)[:, None]
    xs = px * BLOCK_X + tl.arange(0, BLOCK_X)[None, :]
    mask = (ys < N) & (xs < N)
    ym = tl.maximum(ys - 1, 0)
    yp = tl.minimum(ys + 1, N - 1)
    xm = tl.maximum(xs - 1, 0)
    xp = tl.minimum(xs + 1, N - 1)
    idx = ys * N + xs
    c = tl.load(u_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    n = tl.load(u_ptr + ym * N + xs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(u_ptr + yp * N + xs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(u_ptr + ys * N + xm, mask=mask, other=0.0).to(tl.float32)
    e = tl.load(u_ptr + ys * N + xp, mask=mask, other=0.0).to(tl.float32)
    vs = tl.load(v_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    # ---- decodificar v
    if MODE == 2:
        v = vs / scale
    elif MODE == 3:
        v = vs + k * c * (1.0 + b - c)
    elif MODE == 4:
        v = vs + tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    elif MODE == 5:
        unit = tl.maximum(tl.abs(vs), 6.103515625e-05) * 3.814697265625e-06      # 2^-14, 2^-18
        v = vs + tl.load(a_ptr + idx, mask=mask, other=0).to(tl.float32) * unit
    else:
        v = vs
    # ---- misma ecuación que ap_step
    lap = n + s + w + e - 4.0 * c
    du = D_h2 * lap - k * c * (c - a) * (c - 1.0) - c * v
    eps = eps0 + mu1 * v / (c + mu2)
    dv = eps * (-v - k * c * (c - b - 1.0))
    u_new = c + dt * du
    v_new = v + dt * dv
    u16 = u_new.to(tl.float16)
    tl.store(u_out + idx, u16, mask=mask)
    # ---- codificar v
    if MODE == 1:
        tl.store(v_out + idx, _sr_f16(v_new, idx), mask=mask)
    elif MODE == 2:
        tl.store(v_out + idx, (v_new * scale).to(tl.float16), mask=mask)
    elif MODE == 3:
        cu = u16.to(tl.float32)
        tl.store(v_out + idx, (v_new - k * cu * (1.0 + b - cu)).to(tl.float16), mask=mask)
    elif MODE == 4:
        hi = v_new.to(tl.float16)
        tl.store(v_out + idx, hi, mask=mask)
        tl.store(a_out + idx, (v_new - hi.to(tl.float32)).to(tl.float16), mask=mask)
    elif MODE == 5:
        hi = v_new.to(tl.float16)
        hf = hi.to(tl.float32)
        unit = tl.maximum(tl.abs(hf), 6.103515625e-05) * 3.814697265625e-06
        r = (v_new - hf) / unit
        r = tl.minimum(tl.maximum(r, -127.0), 127.0)
        r = tl.where(r >= 0, r + 0.5, r - 0.5).to(tl.int8)     # redondeo al más cercano
        tl.store(v_out + idx, hi, mask=mask)
        tl.store(a_out + idx, r, mask=mask)
    else:
        tl.store(v_out + idx, v_new.to(tl.float16), mask=mask)


def encode_v(v32: torch.Tensor, u16: torch.Tensor, p: APParams, mode: str):
    """Estado inicial: v fp32 -> (v almacenado, aux)."""
    if mode == "scaled":
        return (v32 * 2.0 ** SCALE_EXP).half(), None
    if mode == "nullcline":
        c = u16.float()
        return (v32 - p.k * c * (1 + p.b - c)).half(), None
    if mode == "kahan16":
        hi = v32.half()
        return hi, (v32 - hi.float()).half()
    if mode == "kahan8":
        hi = v32.half()
        unit = hi.float().abs().clamp_min(2.0 ** -14) * 2.0 ** -18
        return hi, ((v32 - hi.float()) / unit).round().clamp(-127, 127).to(torch.int8)
    return v32.half(), None


def decode_v(vs: torch.Tensor, aux, u16: torch.Tensor, p: APParams, mode: str) -> torch.Tensor:
    v = vs.float()
    if mode == "scaled":
        return v / 2.0 ** SCALE_EXP
    if mode == "nullcline":
        c = u16.float()
        return v + p.k * c * (1 + p.b - c)
    if mode == "kahan16":
        return v + aux.float()
    if mode == "kahan8":
        return v + aux.float() * (v.abs().clamp_min(2.0 ** -14) * 2.0 ** -18)
    return v


def trick_launch(u, v, a, uo, vo, ao, p: APParams, mode: str, dt_mult: int = 1, block=(4, 64), num_warps=2):
    N = u.shape[0]
    a = v if a is None else a      # puntero de relleno para los modos sin auxiliar (no se lee)
    ao = vo if ao is None else ao
    by, bx = block
    trick_step[(triton.cdiv(N, by), triton.cdiv(N, bx))](
        u, v, a, uo, vo, ao, N, float(p.dt * dt_mult), float(p.D_h2), float(p.k), float(p.a), float(p.b),
        float(p.eps0), float(p.mu1), float(p.mu2), float(2.0 ** SCALE_EXP),
        BLOCK_Y=by, BLOCK_X=bx, MODE=_MODE_ID[mode], num_warps=num_warps)


class TrickSim(Sim):
    """Como Sim (doble buffer + CUDA Graph), con u fp16 y v codificado según `mode`. .v devuelve v decodificado."""

    def __init__(self, u0, v0, p: APParams, mode: str, chunk: int = 10, backend: str = "triton"):
        """backend "triton" (todos los modos) o "cuda" (rn, sr, kahan8; kernel vec2 de sims/aliev_panfilov_cuda.py)."""
        assert mode in MODES and chunk % 2 == 0
        self.p, self.mode, self.chunk, self.backend = p, mode, chunk, backend
        self.trick_backend = backend
        u16 = u0.half().contiguous()
        vs, aux = encode_v(v0.float(), u16, p, mode)
        self._bu = [u16.clone(), torch.empty_like(u16)]
        self._bv = [vs.contiguous().clone(), torch.empty_like(vs)]
        self._ba = [aux.contiguous().clone(), torch.empty_like(aux)] if aux is not None else [None, None]
        self._cur, self._graph = 0, None

    @property
    def v(self):
        i = self._cur
        return decode_v(self._bv[i], self._ba[i], self._bu[i], self.p, self.mode)

    def _step_once(self):
        i, o = self._cur, 1 - self._cur
        if self.trick_backend == "cuda":
            from sims.aliev_panfilov_cuda import cuda_trick_step
            cuda_trick_step(self._bu[i], self._bv[i], self._ba[i], self._bu[o], self._bv[o], self._ba[o], self.p, self.mode)
        else:
            trick_launch(self._bu[i], self._bv[i], self._ba[i], self._bu[o], self._bv[o], self._ba[o], self.p, self.mode)
        self._cur = o

    def _capture(self):
        assert self._cur == 0
        saved = [t.clone() for t in (self._bu[0], self._bv[0], self._ba[0]) if t is not None]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._step_once(); self._step_once()
        torch.cuda.current_stream().wait_stream(s)
        self._cur = 0
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(self.chunk):
                self._step_once()
        self._cur = 0
        for dst, src in zip([t for t in (self._bu[0], self._bv[0], self._ba[0]) if t is not None], saved):
            dst.copy_(src)
        self._graph = g
