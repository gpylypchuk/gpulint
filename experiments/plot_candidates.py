"""Estado final u (t=3000) de cada candidato, ambos regímenes, desde las corridas guardadas (CPU).
Salida: results/candidates_final.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import ect
from invariants import phase_singularities

CANDS = [("Triton fp32", "cfg:u32-v32-c32-dt1", 400), ("PyTorch fp32", "honest:torch-fp32", 200),
         ("u fp16 + v fp32", "cfg:u16-v32-c32-dt1", 400), ("v fp16 (cómputo fp32)", "cfg:u32-v16-c32-dt1", 400),
         ("todo fp16", "cfg:u16-v16-c16-dt1", 400), ("dt duplicado", "cfg:u32-v32-c32-dt2", 400),
         ("bug ε0=0.002", "bug:eps0", 500)]
fig, ax = plt.subplots(2, len(CANDS), figsize=(2.4 * len(CANDS), 5.2))
for i, a in enumerate((0.15, 0.10)):
    runs = torch.load(f"results/runs_a{a:.2f}.pt", weights_only=False)
    runs += torch.load(f"results/runs_bug_a{a:.2f}.pt", weights_only=False)
    for j, (name, lab, seed) in enumerate(CANDS):
        r = next(r for r in runs if r["label"] == lab and r["seed"] == seed)
        u, v = r["_final"]
        n, _ = phase_singularities(u, v, ect.U_STAR, ect.V_STAR)
        ax[i, j].imshow(u, vmin=0, vmax=1, cmap="inferno"); ax[i, j].axis("off")
        ax[i, j].set_title(f"{name}\na={a} PS={n} f={r['f_dom']:.4f}", fontsize=7)
plt.tight_layout(); plt.savefig("results/candidates_final.png", dpi=85)
