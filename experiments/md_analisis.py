"""Análisis de la dinámica molecular (experiments/md_openmm.py): invariantes, bandas (ect.make_bands, regla 2 de 5),
árbitro double, tabla y figura de Ramachandran. Solo CPU.
Entrada: results/md_runs.json, results/md_dihedrals.npz, results/md_classic.json.
Salida: results/md_analisis.json, figures/md/ramachandran.png, figures/md/tabla.png.
Uso: python -m experiments.md_analisis
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

import ect

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("pop_c7eq", "pop_ar", "pop_c7ax", "hist_dist", "epot_mean", "temp_mean")
NAMES = {"pop_c7eq": "población C7eq", "pop_ar": "población αR", "pop_c7ax": "población C7ax",
         "hist_dist": "distancia de histograma (φ, ψ)", "epot_mean": "energía potencial media",
         "temp_mean": "temperatura media"}
BINS = np.linspace(-180, 180, 37)   # 10°


# Cuencas (grados). C7eq: φ<0, ψ≥50 o ψ<−150 (incluye β/PII). αR: φ<0, −150≤ψ<50. C7ax: φ>0, ψ<0 (αL: φ>0, ψ≥0).
def basins(phi, psi):
    neg = phi < 0
    c7eq = neg & ((psi >= 50) | (psi < -150))
    ar = neg & (psi >= -150) & (psi < 50)
    c7ax = (~neg) & (psi < 0)
    return dict(pop_c7eq=float(c7eq.mean()), pop_ar=float(ar.mean()), pop_c7ax=float(c7ax.mean()),
                pop_al=float(((~neg) & (psi >= 0)).mean()))


def hist(phi, psi):
    h, _, _ = np.histogram2d(phi, psi, bins=[BINS, BINS])
    return h / h.sum()


def main():
    meta_runs = json.load(open(ROOT / "results" / "md_runs.json"))
    runs, meta = meta_runs["runs"], meta_runs["meta"]
    dih = np.load(ROOT / "results" / "md_dihedrals.npz")
    for r in runs:
        r["phi"] = dih[f"{r['label']}|{r['seed']}|phi"].astype(float)
        r["psi"] = dih[f"{r['label']}|{r['seed']}|psi"].astype(float)
        r.update(basins(r["phi"], r["psi"]))
        r["_h"] = hist(r["phi"], r["psi"])
    ref = [r for r in runs if r["label"] == "ref"]
    pool = sum(r["_h"] for r in ref)
    for r in runs:   # distancia de variación total contra el pool de referencia (sin la propia corrida si es ref)
        p = pool - r["_h"] if r["label"] == "ref" else pool
        r["hist_dist"] = float(0.5 * np.abs(r["_h"] - p / p.sum()).sum())
    bands = ect.make_bands(ref, keys=KEYS)
    by = {}
    for r in runs:
        by.setdefault(r["label"], []).append(r)
    arb_runs = by.get("double", [])
    abands = ect.make_bands(arb_runs, keys=KEYS) if len(arb_runs) >= 3 else None
    classic = json.load(open(ROOT / "results" / "md_classic.json"))
    out = dict(meta=meta, keys=KEYS,
               bands={k: [bands.lo[k], bands.hi[k]] for k in KEYS},
               ref_stats={k: bands.stats[k] for k in KEYS},
               ref_out=sum(1 for r in ref if bands.check(r)),
               arbiter_bands={k: [abands.lo[k], abands.hi[k]] for k in KEYS} if abands else None,
               candidates={})
    for lab in ("single", "bug:phi_k2", "double"):
        g = by.get(lab, [])
        if not g:
            continue
        v = ect.verdict(g, bands)
        va = ect.verdict(g, abands) if abands and lab != "double" else None
        out["candidates"][lab] = dict(
            classic=classic.get(lab), gpulint=v, arbiter=va,
            fuera=[bands.check(r) for r in g],
            mean={k: float(np.mean([r[k] for r in g])) for k in KEYS + ("pop_al",)})
    out["ref_mean"] = {k: float(np.mean([r[k] for r in ref])) for k in KEYS + ("pop_al",)}
    out["runs"] = [{k: v for k, v in r.items() if k not in ("phi", "psi", "_h")} for r in runs]
    json.dump(out, open(ROOT / "results" / "md_analisis.json", "w"), indent=1, default=float)

    print(f"referencia: {len(ref)} corridas, {sum(1 for r in ref if bands.check(r))} fuera de sus propias bandas")
    for k in KEYS:
        s = bands.stats[k]
        print(f"  {k:10s} {s['mean']:.4f} ± {s['std']:.4f}  banda [{bands.lo[k]:.4f}, {bands.hi[k]:.4f}]")
    for lab, c in out["candidates"].items():
        cl = c["classic"]
        print(f"{lab:11s} clásico={'PASA' if cl and cl['passed'] else 'FALLA' if cl else '-'} "
              f"GPULint={'PASA' if c['gpulint']['passed'] else 'FALLA'} ({c['gpulint']['n_fail']}/{c['gpulint']['n_runs']}, "
              f"{c['gpulint']['reasons']}) árbitro={c['arbiter'] and ('PASA' if c['arbiter']['passed'] else 'FALLA')} "
              + " ".join(f"{k}={c['mean'][k]:.4f}" for k in KEYS))
    figure(by, out)


def figure(by, out):
    (ROOT / "figures" / "md").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 16, "figure.facecolor": "white", "axes.facecolor": "white"})
    panels = [("ref", "Referencia (mixed, 30 corridas)"), ("bug:phi_k2", "Bug: torsión φ mal copiada"),
              ("single", "Precisión single")]
    panels = [(l, t) for l, t in panels if l in by]
    fig, axs = plt.subplots(1, len(panels), figsize=(7 * len(panels), 7.4), sharey=True)
    for ax, (lab, title) in zip(np.atleast_1d(axs), panels):
        phi = np.concatenate([r["phi"] for r in by[lab]]); psi = np.concatenate([r["psi"] for r in by[lab]])
        h, _, _ = np.histogram2d(phi, psi, bins=[np.linspace(-180, 180, 73)] * 2)
        ax.imshow(np.log10(h.T + 1), origin="lower", extent=(-180, 180, -180, 180), cmap="Blues", aspect="equal")
        b = basins(phi, psi)
        for (x0, x1, y0, y1) in ((-180, 0, 50, 180), (-180, 0, -180, -150)):
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#1b7837", lw=1.5, ls="--"))
        ax.add_patch(patches.Rectangle((-180, -150), 180, 200, fill=False, ec="#b2182b", lw=1.5, ls="--"))
        ax.add_patch(patches.Rectangle((0, -180), 180, 180, fill=False, ec="#762a83", lw=1.5, ls="--"))
        ax.text(-170, 160, f"C7eq {100 * b['pop_c7eq']:.1f} %", color="#1b7837", fontsize=17, fontweight="bold", va="top")
        ax.text(-170, -10, f"αR {100 * b['pop_ar']:.1f} %", color="#b2182b", fontsize=17, fontweight="bold")
        ax.text(10, -170, f"C7ax {100 * b['pop_c7ax']:.2f} %", color="#762a83", fontsize=17, fontweight="bold")
        v = out["candidates"].get(lab, {}).get("gpulint")
        sub = "" if v is None else (f"\nGPULint: {'PASA' if v['passed'] else 'FALLA'} ({v['n_fail']}/{v['n_runs']} fuera)")
        ax.set_title(title + sub, fontsize=17)
        ax.set_xlabel("φ (grados)"); ax.set_xlim(-180, 180); ax.set_ylim(-180, 180)
        ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-180, -90, 0, 90, 180])
    np.atleast_1d(axs)[0].set_ylabel("ψ (grados)")
    meta = out["meta"]
    fig.suptitle(f"Dipéptido de alanina, OpenMM (amber14 + GBn2, 300 K): {meta['prod_ps']:g} ps por corrida",
                 fontsize=20, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ROOT / "figures" / "md" / "ramachandran.png", dpi=110, facecolor="white")
    plt.close(fig)

    rows = []
    for lab, name in (("single", "Precisión single"), ("bug:phi_k2", "Bug: torsión φ mal copiada"),
                      ("double", "Precisión double (árbitro)")):
        c = out["candidates"].get(lab)
        if not c:
            continue
        cl = c["classic"]
        f = lambda v: "—" if v is None else f"{'PASA' if v['passed'] else 'FALLA'} ({v['n_fail']}/{v['n_runs']})"
        rows.append([name, "PASA" if cl and cl["passed"] else ("FALLA" if cl else "—"), f(c["gpulint"]),
                     "—" if lab == "double" else f(c["arbiter"])])
    fig, ax = plt.subplots(figsize=(13, 0.9 + 0.8 * len(rows)))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["Candidato", "Test clásico (fuerzas)", "GPULint", "Árbitro double"],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(16); t.scale(1, 2.2)
    for (i, j), cell in t.get_celld().items():
        if i == 0:
            cell.set_text_props(fontweight="bold")
        txt = cell.get_text().get_text()
        if txt.startswith("FALLA"):
            cell.set_text_props(color="#b2182b", fontweight="bold")
    fig.savefig(ROOT / "figures" / "md" / "tabla.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("figures/md/ramachandran.png, figures/md/tabla.png")


if __name__ == "__main__":
    main()
