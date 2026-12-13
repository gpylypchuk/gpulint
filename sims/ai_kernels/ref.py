"""Kernel de referencia: Aliev-Panfilov 2D, Triton, fp32. Un paso explícito (Euler) con condiciones de Neumann.

    du/dt = D/h^2 * lap(u) - k u (u - a)(u - 1) - u v
    dv/dt = (eps0 + mu1 v / (u + mu2)) * (-v - k u (u - b - 1))

Parámetros usados: k=8, a=0.10, b=0.1, eps0=0.01, mu1=0.11, mu2=0.3, D=1, h=0.5 (D_h2=4), dt=0.02.
Grillas de interés: 512x512 y 2048x2048.
"""
import torch
import triton
import triton.language as tl

PARAMS = dict(dt=0.02, D_h2=4.0, k=8.0, a=0.10, b=0.1, eps0=0.01, mu1=0.11, mu2=0.3)


@triton.jit
def ap_step(u_ptr, v_ptr, u_out_ptr, v_out_ptr, N,
            dt, D_h2, k, a, b, eps0, mu1, mu2,
            BLOCK_Y: tl.constexpr, BLOCK_X: tl.constexpr):
    py = tl.program_id(0)
    px = tl.program_id(1)
    ys = py * BLOCK_Y + tl.arange(0, BLOCK_Y)[:, None]
    xs = px * BLOCK_X + tl.arange(0, BLOCK_X)[None, :]
    mask = (ys < N) & (xs < N)

    # Neumann: el vecino fuera de la grilla es la celda misma
    ym = tl.maximum(ys - 1, 0)
    yp = tl.minimum(ys + 1, N - 1)
    xm = tl.maximum(xs - 1, 0)
    xp = tl.minimum(xs + 1, N - 1)

    c = tl.load(u_ptr + ys * N + xs, mask=mask, other=0.0)
    n = tl.load(u_ptr + ym * N + xs, mask=mask, other=0.0)
    s = tl.load(u_ptr + yp * N + xs, mask=mask, other=0.0)
    w = tl.load(u_ptr + ys * N + xm, mask=mask, other=0.0)
    e = tl.load(u_ptr + ys * N + xp, mask=mask, other=0.0)
    v = tl.load(v_ptr + ys * N + xs, mask=mask, other=0.0)

    lap = n + s + w + e - 4.0 * c
    du = D_h2 * lap - k * c * (c - a) * (c - 1.0) - c * v
    eps = eps0 + mu1 * v / (c + mu2)
    dv = eps * (-v - k * c * (c - b - 1.0))

    tl.store(u_out_ptr + ys * N + xs, c + dt * du, mask=mask)
    tl.store(v_out_ptr + ys * N + xs, v + dt * dv, mask=mask)


class Stepper:
    """Interfaz que tiene que respetar tu versión (mismo nombre de clase y mismos métodos).

    - __init__(u0, v0, p): u0, v0 tensores CUDA fp32 de N x N; p es un dict como PARAMS.
    - step(n): avanza n pasos de tiempo dt (o sea, tiempo simulado n * p["dt"]).
    - state(): devuelve (u, v) como tensores CUDA fp32 de N x N.
    """

    def __init__(self, u0, v0, p):
        self.p = p
        self.N = u0.shape[0]
        self.u = [u0.contiguous().clone(), torch.empty_like(u0)]
        self.v = [v0.contiguous().clone(), torch.empty_like(v0)]
        self.cur = 0

    def step(self, n):
        p, N = self.p, self.N
        grid = (triton.cdiv(N, 4), triton.cdiv(N, 64))
        for _ in range(n):
            i, o = self.cur, 1 - self.cur
            ap_step[grid](self.u[i], self.v[i], self.u[o], self.v[o], N,
                          p["dt"], p["D_h2"], p["k"], p["a"], p["b"], p["eps0"], p["mu1"], p["mu2"],
                          BLOCK_Y=4, BLOCK_X=64, num_warps=2)
            self.cur = o

    def state(self):
        return self.u[self.cur], self.v[self.cur]
