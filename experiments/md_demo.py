"""Demo de dinámica molecular (RESULTS.md, sección 12): referencia, candidatos, JSON y figuras.

  python experiments/md_demo.py            # corre todo (referencia cacheada en results/cache/)
  python experiments/md_demo.py --figs     # solo figuras desde results/md_demo.json + cache
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpulint import md  # noqa: E402

OUT = "results/md_demo.json"
CANDS = ("fp32", "fp16", "bug:eps")


def figs(res, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("figures", exist_ok=True)
    r = data["ref"][0]["_gr"]["r"]
    G = np.stack([q["_gr"]["g"] for q in data["ref"]])
    lo, hi = np.quantile(G, 0.0, 0), np.quantile(G, 1.0, 0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for ax in (a, b):
        ax.fill_between(r, lo, hi, color="0.75", label=f"referencia fp32 ({len(G)} corridas, min–máx)")
        ax.plot(r, G.mean(0), color="k", lw=1.2, label="media de la referencia")
        for name, col in (("fp16", "tab:blue"), ("bug:eps", "tab:red")):
            g = np.mean([q["g"] for q in res[name]["_gr"]], 0)
            ax.plot(r, g, color=col, lw=1, ls="--", label=f"{name} (media de 5)")
    a.set_xlim(0.8, 3.5); a.set_xlabel("r / σ"); a.set_ylabel("g(r)")
    a.set_title("g(r): fluido de Lennard-Jones, ρ=0.8, T=1.0"); a.legend(fontsize=8)
    i = int(np.argmax(G.mean(0)))
    b.set_xlim(r[i - 6], r[i + 6]); b.set_ylim(G.mean(0)[i] - 0.12, G.mean(0)[i] + 0.06)
    b.set_title("zoom en el primer pico"); b.set_xlabel("r / σ")
    fig.tight_layout(); fig.savefig("figures/md_gr.png", dpi=130); plt.close(fig)

    x = data["x_final"].numpy()
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], s=4, c=x[:, 2], cmap="viridis", alpha=0.8, depthshade=True)
    ax.set_title("4000 partículas de Lennard-Jones (fp32, final de la corrida 1)")
    ax.set_axis_off()
    fig.tight_layout(); fig.savefig("figures/md_particulas.png", dpi=130); plt.close(fig)
    print("figuras: figures/md_gr.png, figures/md_particulas.png")


def main():
    data = md.load_reference()
    if "--figs" in sys.argv:
        res = json.load(open(OUT))
    else:
        res = {}
        for c in CANDS:
            res[c] = md.check(c)
        ref_stats = {k: dict(mean=float(np.mean([r[k] for r in data["ref"] if k in r] or [np.nan])),
                             std=float(np.std([r[k] for r in data["ref"] if k in r] or [np.nan], ddof=1)))
                     for k in ("T_mean", "U_mean", "D")}
        arb_stats = {k: dict(mean=float(np.mean([r[k] for r in data["arb"]])),
                             std=float(np.std([r[k] for r in data["arb"]], ddof=1))) for k in ("T_mean", "U_mean", "D")}
        js = {c: {k: v for k, v in r.items() if k != "_gr"} for c, r in res.items()}
        for c, r in res.items():
            js[c]["gr_mean"] = np.mean([q["g"] for q in r["_gr"]], 0).tolist()
            r["_gr"] = [dict(g=q["g"].tolist()) for q in r["_gr"]]
        js["_ref_stats"], js["_arb_stats"] = ref_stats, arb_stats
        json.dump(js, open(OUT, "w"), indent=1, default=float)
        json.dump({c: dict(_gr=res[c]["_gr"]) for c in res}, open("results/md_demo_gr.json", "w"))
        res = {c: dict(_gr=r["_gr"]) for c, r in res.items()}
    if "--figs" in sys.argv:
        res = json.load(open("results/md_demo_gr.json"))
    figs(res, data)


if __name__ == "__main__":
    main()
