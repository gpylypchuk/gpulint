"""Kernels escritos por IA (sección 11 de RESULTS.md, experiments/ai_kernels.py).

Cada kNN.py es el kernel.py que entregó un subagente, copiado sin cambios. ref.py es lo único que recibieron
(el kernel ap_step fp32 y la interfaz Stepper); la consigna está en PROMPT.md. fp16/kNN.py: lo mismo con la
consigna que obliga a usar precisión reducida (sección 11.1, fp16/PROMPT.md). Interfaz:
    Stepper(u0, v0, p: dict) · step(n) avanza n·p["dt"] de tiempo simulado · state() -> (u, v) fp32 N×N
"""
from __future__ import annotations

import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = [f"k{i:02d}" for i in range(1, 11)]
NAMES16 = [f"k{i:02d}" for i in range(1, 5)]   # sección 11.1: consigna con precisión reducida obligatoria (fp16/)
PREFIX_DIR = {"ai": "", "ai16": "fp16/"}


def backend_name(backend: str) -> str:
    """'ai:k03' -> 'k03', 'ai16:k02' -> 'fp16/k02' (ruta relativa a sims/ai_kernels, sin .py)."""
    pre, name = backend.split(":", 1)
    return PREFIX_DIR[pre] + name


def is_ai(backend: str) -> bool:
    return backend.split(":", 1)[0] in PREFIX_DIR and ":" in backend


def load(name: str):
    """Importa sims/ai_kernels/<name>.py, con name 'k03' o 'fp16/k02' (puede fallar: el error se reporta tal cual)."""
    path = os.path.join(HERE, *f"{name}.py".split("/"))
    spec = importlib.util.spec_from_file_location("sims.ai_kernels." + name.replace("/", "."), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pdict(p) -> dict:
    return dict(dt=float(p.dt), D_h2=float(p.D_h2), k=float(p.k), a=float(p.a), b=float(p.b),
                eps0=float(p.eps0), mu1=float(p.mu1), mu2=float(p.mu2))


class AISim:
    """Adaptador a la interfaz de Sim que usa ect.run (step(n), .u, .v)."""

    def __init__(self, name: str, u0, v0, p):
        self.st = load(name).Stepper(u0.contiguous().clone(), v0.contiguous().clone(), pdict(p))

    def step(self, n: int):
        if n > 0:
            self.st.step(n)

    @property
    def u(self):
        return self.st.state()[0].float()

    @property
    def v(self):
        return self.st.state()[1].float()
