"""Figuras del pitch (figures/*.png, 200 dpi, fondo blanco). Solo lee datos de results/ (CPU, sin GPU).
Uso: .venv/bin/python -m experiments.figures"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

import ect
from invariants import phase_singularities, singularity_positions

os.makedirs("figures", exist_ok=True)
GOOD, BAD = "#0aac23", "#dc3c3d"          # estado: pasa / falla (siempre con forma + texto)
TXT, TXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"        # categóricos slot 1 y 2
BAND = "#e3e3e3"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False,
})
DPI = 200
NAMES = {
    "holdout": "fp32 honesto (holdout)", "honest:torch-fp32": "PyTorch fp32",
    "honest:triton-b32x32-w4": "fp32 bloque 32×32", "honest:triton-b1x512-w8": "fp32 bloque 1×512",
    "cfg:u16-v32-c32-dt1": "u fp16 + v fp32", "cfg:u32-v16-c32-dt1": "v fp16",
    "cfg:u16-v16-c32-dt1": "u, v fp16 (cómputo fp32)", "cfg:u16-v16-c16-dt1": "todo fp16",
    "cfg:u32-v32-c32-dt2": "dt×2", "cfg:u16-v16-c16-dt2": "dt×2 + todo fp16", "bug:eps0": "bug ε0 = 0.002",
}
NOISE = json.load(open("results/ect_noise1e-3.json"))
VERD = {g["label"]: g for g in NOISE["groups"]}


def mark(passed):
    return dict(color=GOOD if passed else BAD, marker="o" if passed else "X")


def status_legend(ax, loc="lower right", **kw):
    h = [Line2D([], [], ls="", ms=8, **mark(True), label="pasa GPULint"),
         Line2D([], [], ls="", ms=8, **mark(False), label="falla GPULint")]
    ax.legend(handles=h, loc=loc, **kw)


def save(fig, name):
    fig.savefig(f"figures/{name}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("figures/" + name)


# ----------------------------------------------------------------------------- a) honesto vs bug
def fig_a():
    fig, ax = plt.subplots(2, 2, figsize=(8, 8.4))
    for i, a in enumerate((0.15, 0.10)):
        runs = torch.load(f"results/runs_a{a:.2f}.pt", weights_only=False)
        bug = torch.load(f"results/runs_bug_a{a:.2f}.pt", weights_only=False)
        honest = next(r for r in runs if r["label"] == "ref" and r["seed"] == 0)
        buggy = next(r for r in bug if r["seed"] == 500)
        for j, (r, title) in enumerate(((honest, "Kernel honesto (fp32)"), (buggy, "Bug plantado: ε0 = 0.002"))):
            u, v = r["_final"]
            n, q = phase_singularities(u, v, ect.U_STAR, ect.V_STAR)
            A = ax[i, j]
            A.imshow(u, vmin=0, vmax=1, cmap="inferno")
            for y, x, c in singularity_positions(q):
                A.plot(x + .5, y + .5, "o", ms=4, mfc="white" if c > 0 else "black", mec="#00b894", mew=0.8)
            A.set_xticks([]); A.set_yticks([]); A.grid(False)
            for s in A.spines.values():
                s.set_visible(False)
            reg = "espiral estable" if a == 0.15 else "ruptura"
            A.set_title(f"{title}\na = {a} ({reg}): {n} singularidad{'es' if n != 1 else ''}", fontsize=10)
    fig.suptitle("Mismo test clásico aprobado, otra dinámica (t = 3000)", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.015, "Color: potencial u. Puntos: centros de espiral (blanco +1, negro −1). "
             "Ambos kernels pasan allclose de 1 paso (error ≤ 3.6e-4).", ha="center", fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    save(fig, "a_espiral_honesta_vs_bug.png")


# ----------------------------------------------------------------------------- b) bandas del ECT
def fig_b():
    runs = torch.load("results/runs_noise1e-3_a0.10.pt", weights_only=False)
    runs = [r for r in runs if r["label"] != "fp64"]
    ref = [r for r in runs if r["label"] == "ref"]
    ect.add_w1(runs, ref)
    bands = ect.make_bands(ref)
    order = ["holdout", "honest:triton-b32x32-w4", "honest:triton-b1x512-w8", "honest:torch-fp32",
             "cfg:u16-v32-c32-dt1", "cfg:u32-v16-c32-dt1", "cfg:u16-v16-c32-dt1", "cfg:u16-v16-c16-dt1",
             "cfg:u32-v32-c32-dt2", "cfg:u16-v16-c16-dt2", "bug:eps0"]
    titles = {"ps_mean": "Singularidades (media)", "ps_max": "Singularidades (máx.)",
              "f_dom": "Frecuencia dominante", "w1": "Distancia W1 de u"}
    fig, axs = plt.subplots(1, 4, figsize=(15, 6.2), sharey=True)
    ys = np.arange(len(order))[::-1]
    for A, k in zip(axs, ect.INVARIANTS):
        lo, hi = bands.lo[k], bands.hi[k]
        A.axvspan(max(lo, 0) if k == "w1" else lo, hi, color=BAND, zorder=0, lw=0)
        A.axvline(bands.stats[k]["mean"], color=TXT2, lw=1, ls="--", zorder=1)
        for y, lab in zip(ys, order):
            g = [r[k] for r in runs if r["label"] == lab]
            ok = VERD[lab]["ect"]["passed"]
            jit = np.linspace(-0.18, 0.18, len(g)) if len(g) > 1 else [0]
            A.scatter(g, y + np.asarray(jit), s=26, zorder=3, edgecolors="white", linewidths=0.5,
                      **{"c": mark(ok)["color"], "marker": mark(ok)["marker"]})
        A.set_title(titles[k])
        A.grid(axis="y", visible=False)
        if k == "w1":
            A.set_xlim(left=0)
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels([NAMES[l] for l in order])
    for y, lab in zip(ys, order):
        v = VERD[lab]["ect"]
        axs[-1].annotate(f"{'PASA' if v['passed'] else 'FALLA'}  ({v['n_fail']}/{v['n_runs']} fuera)",
                         xy=(1.02, y), xycoords=("axes fraction", "data"), va="center", fontsize=9,
                         color=TXT, fontweight="bold" if not v["passed"] else "normal")
    status_legend(axs[0], loc="upper left", bbox_to_anchor=(0, -0.06), ncol=2)
    fig.suptitle("Bandas del ECT: régimen de ruptura (a = 0.10), ruido 1e-3, 30 corridas de referencia fp32",
                 fontsize=13, fontweight="bold")
    fig.text(0.5, -0.03, "Gris: banda [min(q0.5%, μ−3σ), max(q99.5%, μ+3σ)]; línea punteada: media de referencia. "
             "Cada punto es una corrida. Un candidato falla si ≥ 2 de 5 corridas salen de alguna banda.",
             ha="center", fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0, 0.93, 0.95))
    save(fig, "b_bandas_ect.png")


# ----------------------------------------------------------------------------- c) clásico vs GPULint
def fig_c():
    c1 = json.load(open("results/classic_step1.json"))
    c2 = json.load(open("results/classic_dt2.json"))
    dev = ("t2000_a0.15", "t2000_a0.1")

    def err(cfg, bug=""):
        src = c2 if cfg.endswith("dt2") else c1
        return max(max(o["u_maxabs"], o["v_maxabs"]) for o in src
                   if o.get("cfg") == cfg and o.get("bug", "") == bug and o["state"] in dev)
    rows = [("fp32 honesto", err("u32-v32-c32-dt1"), "holdout"),
            ("u fp16 + v fp32", err("u16-v32-c32-dt1"), "cfg:u16-v32-c32-dt1"),
            ("v fp16", err("u32-v16-c32-dt1"), "cfg:u32-v16-c32-dt1"),
            ("u, v fp16 (cómputo fp32)", err("u16-v16-c32-dt1"), "cfg:u16-v16-c32-dt1"),
            ("todo fp16", err("u16-v16-c16-dt1"), "cfg:u16-v16-c16-dt1"),
            ("dt×2*", err("u32-v32-c32-dt2"), "cfg:u32-v32-c32-dt2"),
            ("dt×2 + todo fp16*", err("u16-v16-c16-dt2"), "cfg:u16-v16-c16-dt2"),
            ("bug ε0 = 0.002", err("u32-v32-c32-dt1", "eps0"), "bug:eps0")]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ys = np.arange(len(rows))[::-1]
    ax.axvspan(1e-2, 1, color="#f6dede", zorder=0, lw=0)
    ax.axvline(1e-2, color=BAD, lw=1.2)
    ax.text(1.3e-2, ys[-1] - 0.1, "allclose falla\n(tolerancia 1e-2)", fontsize=8.5, color=TXT2, va="center")
    for y, (name, e, lab) in zip(ys, rows):
        ok = VERD[lab]["ect"]["passed"]
        ax.hlines(y, 1e-8, e, color=AXIS, lw=2, zorder=1)
        ax.scatter([e], [y], s=70, zorder=3, edgecolors="white", linewidths=0.8,
                   c=mark(ok)["color"], marker=mark(ok)["marker"])
        ax.text(e / 1.6, y + 0.22, f"{e:.1e}", va="bottom", ha="right", fontsize=8.5, color=TXT2)
        ax.annotate(f"GPULint: {'PASA' if ok else 'FALLA'}", xy=(1.01, y), xycoords=("axes fraction", "data"),
                    va="center", fontsize=9, fontweight="normal" if ok else "bold")
    ax.set_xscale("log"); ax.set_xlim(1e-8, 1)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Error máximo de 1 paso contra la referencia PyTorch fp32 (u y v, estados desarrollados)")
    ax.set_title("Test clásico vs. GPULint: todos pasan allclose, no todos conservan la dinámica", loc="left")
    status_legend(ax, loc="lower left", bbox_to_anchor=(0, -0.32), ncol=2)
    fig.text(0.01, -0.06, "* dt×2: 1 paso de 2·dt contra 2 pasos de referencia (mismo tiempo simulado). "
             "Veredicto GPULint: a = 0.10, ruido 1e-3.", fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    save(fig, "c_clasico_vs_gpulint.png")


# ----------------------------------------------------------------------------- d) velocidad vs correctitud
def fig_d(bench_path="results/bench_2048.json", out="d_velocidad_vs_correctitud.png", note=""):
    bench = json.load(open(bench_path))["results"]
    sx = {("holdout" if b["cfg"] == "u32-v32-c32-dt1" and b["backend"] == "triton" else
           "honest:torch-fp32" if b["backend"] == "torch" else "cfg:" + b["cfg"]): b["speedup_per_sim_time"] for b in bench}
    f0 = NOISE["ref_stats"]["f_dom"]["mean"]
    lo, hi = NOISE["bands"]["f_dom"]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.axhspan(100 * (lo - f0) / f0, 100 * (hi - f0) / f0, color="#f3f3f3", zorder=0, lw=0)
    ax.text(0.052, 100 * (lo - f0) / f0 + 0.6, "banda de f_dom de la referencia (gris)", fontsize=8.5, color=TXT2, va="bottom")
    ax.axhline(0, color=TXT2, lw=0.8, ls="--")
    pts = []
    for b in bench:
        lab = "honest:torch-fp32" if b["backend"] == "torch" else "cfg:" + b["cfg"]
        if lab == "cfg:u32-v32-c32-dt1":
            lab = "holdout"
        g = VERD[lab]
        df = 100 * (g["mean"]["f_dom"] - f0) / f0
        ok = g["ect"]["passed"]
        pts.append((b["speedup_per_sim_time"], df, ok, lab, b))
        ax.scatter([b["speedup_per_sim_time"]], [df], s=70, zorder=3, edgecolors="white", linewidths=0.8,
                   c=mark(ok)["color"], marker=mark(ok)["marker"])
    labels = {"holdout": ("Triton fp32 (base): 1.00×", (-150, -4)),
              "honest:torch-fp32": (f"PyTorch fp32: {sx['honest:torch-fp32']:.3f}×", (8, 8)),
              "cfg:u16-v16-c16-dt1": (f"todo fp16: {sx['cfg:u16-v16-c16-dt1']:.2f}×", (8, -4)),
              "cfg:u32-v32-c32-dt2": (f"dt×2: {sx['cfg:u32-v32-c32-dt2']:.2f}×", (-30, -22)),
              "cfg:u16-v16-c16-dt2": (f"dt×2 + todo fp16: {sx['cfg:u16-v16-c16-dt2']:.2f}×", (-110, 16)),
              "cfg:u32-v16-c32-dt1": (f"v fp16: {sx['cfg:u32-v16-c32-dt1']:.2f}×", (8, -12))}
    for x, y, ok, lab, b in pts:
        if lab in labels:
            t, off = labels[lab]
            ax.annotate(t, (x, y), xytext=off, textcoords="offset points", fontsize=8.5, color=TXT)
    x, y = next((p[0], p[1]) for p in pts if p[3] == "cfg:u16-v32-c32-dt1")
    ax.annotate(f"u fp16 + v fp32: {sx['cfg:u16-v32-c32-dt1']:.2f}×\nla más rápida con dt×1 que pasa\nGPULint y el árbitro fp64",
                (x, y), xytext=(x * 0.33, 9), fontsize=9.5, fontweight="bold", color=TXT,
                arrowprops=dict(arrowstyle="->", color=TXT, lw=1))
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 3]); ax.set_xticklabels(["0.05×", "0.1×", "0.2×", "0.5×", "1×", "2×", "3×"])
    ax.set_xlabel("Speedup medido a 2048² contra Triton fp32 fusionado (por tiempo simulado)")
    ax.set_ylabel("Δ frecuencia dominante vs. referencia (%)")
    ax.set_title("Velocidad vs. correctitud (a = 0.10, ruido 1e-3)", loc="left")
    status_legend(ax, loc="upper left")
    fig.text(0.01, -0.02, "Las 16 configuraciones de precisión/dt y PyTorch fp32. Las 4 con cómputo fp16 y dt×1 "
             "dan la misma dinámica (−22 %). El bug ε0 no está: no se midió su velocidad (mismo kernel que fp32)." + note,
             fontsize=8.5, color=TXT2)
    fig.tight_layout()
    save(fig, out)


# ----------------------------------------------------------------------------- e) singularidades vs tiempo
def fig_e():
    d = json.load(open("results/ps_series.json"))["series"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.axvspan(0, ect.T_TRANSIENT, color="#f3f3f3", zorder=0, lw=0)
    ax.text(ect.T_TRANSIENT / 2, 150, "transitorio (descartado)", ha="center", fontsize=9, color=TXT2)
    ax.text(ect.T_TRANSIENT + ect.T_WINDOW / 2, 150, "ventana de medición", ha="center", fontsize=9, color=TXT2)
    for key, col, name in (("0.1", ORANGE, "a = 0.10 (ruptura)"), ("0.15", BLUE, "a = 0.15 (espiral estable)")):
        t, ps = d[key]["t"], d[key]["ps"]
        ax.plot(t, ps, color=col, lw=2)
        ax.text(t[-1] + 30, ps[-1], name, va="center", fontsize=9.5, color=TXT)
    tb = next(t for t, c in zip(d["0.1"]["t"], d["0.1"]["ps"]) if c > 1)
    ax.axvline(tb, color=TXT2, lw=1, ls=":")
    ax.annotate(f"ruptura: t ≈ {tb:.0f}", (tb, 3), xytext=(tb + 80, 2.2), fontsize=9.5, color=TXT,
                arrowprops=dict(arrowstyle="->", color=TXT2))
    ax.set_yscale("log"); ax.set_ylim(0.8, 220); ax.set_xlim(0, 3000)
    ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"])
    ax.set_xlabel("Tiempo (unidades del modelo)"); ax.set_ylabel("Número de singularidades de fase")
    ax.set_title("Singularidades de fase vs. tiempo (Triton fp32, N = 512)", loc="left")
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    save(fig, "e_singularidades_vs_tiempo.png")


def fig_d_v2():
    """Figura d con el benchmark re-medido después del arreglo del GraphRunner (RESULTS.md, "Verificación del bug")."""
    fig_d("results/bench_2048_v2_run1.json", "d_velocidad_vs_correctitud_v2.png",
          note="\nSpeedups re-medidos con el harness corregido (results/bench_2048_v2_run1.json).")


if __name__ == "__main__":
    fig_a(); fig_b(); fig_c(); fig_d(); fig_d_v2(); fig_e()
