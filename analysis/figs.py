"""Figures 1-2 from runs/new.jsonl.

    python3 analysis/figs.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import D, ROOT, TASKS, FREE, S, pairs

FD = os.path.join(ROOT, "figs"); os.makedirs(FD, exist_ok=True)
COL = {"reach": "#2563eb", "rooms": "#0891b2", "push": "#c2410c", "wind": "#9333ea"}
AR = [(0, "W"), (0.5, "A5"), (0.7, "A7"), (0.9, "A9"), (0.95, "A95"), (1.0, "A1")]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
for i, (pl, name) in enumerate((("rs", "random shooting, K 512"), ("cem", "CEM, 2 x K 256"))):
    for t in TASKS:
        ax[i].plot([x for x, _ in AR], [S(f"{t}-d300-{pl}-{n}") for _, n in AR], "o-", ms=3, lw=1.2, color=COL[t], label=t)
        ax[i].plot([x for x, _ in AR], [S(f"{t}-true-{pl}-{n}") for _, n in AR], "--", lw=1, color=COL[t], alpha=0.7)
    ax[i].set_title(f"({'ab'[i]}) {name}", fontsize=9); ax[i].set_xlabel("AR coefficient (1 = constant)"); ax[i].set_ylim(0, 1.03)
ax[0].set_ylabel("planning success")
ax[1].plot([], [], "k-", lw=1, label="learned (300 traj.)"); ax[1].plot([], [], "k--", lw=1, label="true dynamics")
h, l = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels()
fig.legend(h + h2[-2:], l + l2[-2:], fontsize=7, frameon=False, loc="lower center", ncol=6)
for x, y, t, n in pairs:
    ax[2].scatter(x, y, s=7, color=COL[t], alpha=0.7, lw=0)
ax[2].plot([-0.8, 0.8], [-0.8, 0.8], ":", color="#6b7280", lw=1)
ax[2].set_title("(c) change from base noise", fontsize=9); ax[2].set_xlabel("learned model"); ax[2].set_ylabel("true model")
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FD, "fig1_main.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
offs = (25, 50, 75)
for t in TASKS:
    for n, st in (("U", ":"), ("A1", "-")):
        ys = [S(f"{t}-d300-rs-{n}" + ("" if o == 50 else f"-o{o}")) for o in offs]
        ax[0].plot(offs, ys, st, marker="o", ms=3, lw=1.2, color=COL[t], label=t if n == "A1" else None)
ax[0].set_title("(a) uniform (dotted), constant (solid)", fontsize=9); ax[0].set_xlabel("goal offset (steps)"); ax[0].set_ylabel("planning success")
ax[0].set_ylim(0, 1.03); ax[0].legend(fontsize=6, frameon=False, loc="center left")
Ks = (64, 128, 256, 512, 1024)
for t in TASKS:
    for n, st in (("U", ":"), ("A9", "-")):
        ys = [S(f"{t}-d300-rs-{n}" if K == 512 else f"{t}-d300-rsK{K}-{n}") for K in Ks]
        ax[1].plot(Ks, ys, st, marker="o", ms=3, lw=1.2, color=COL[t])
ax[1].set_xscale("log", base=2); ax[1].set_title("(b) uniform (dotted), AR 0.9 (solid)", fontsize=9)
ax[1].set_xlabel("plans per search K"); ax[1].set_ylim(0, 1.03)
fig.tight_layout(); fig.savefig(os.path.join(FD, "fig2_offset_K.png"), dpi=150); plt.close(fig)
print("figs written")
