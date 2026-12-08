"""Figures 1-2 from runs/new.jsonl (first test-episode set, so every point uses the same episodes).

    python3 analysis/figs.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import s, D, ROOT, TASKS, LEARNED, R, K

F = os.path.join(ROOT, "figs"); os.makedirs(F, exist_ok=True)
CR = {1: "#111827", 2: "#2563eb", 3: "#0d9488", 5: "#dc2626"}
CT = {"tau0.1": "#f59e0b", "tau0.2": "#a855f7", "tau0.4": "#9ca3af"}
g = lambda t, m, a, k="success": s(t, m, a, k, both=False)
GRP = {"learned": [(t, m) for t in TASKS for m in LEARNED], "true": [(t, "true") for t in TASKS]}

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for j, (grp, ss) in enumerate(GRP.items()):
    for r in R:
        x = [np.mean([g(t, m, f"r{r}-k{k}", "plans") * k for t, m in ss]) for k in K]
        y = [np.mean([g(t, m, f"r{r}-k{k}") for t, m in ss]) for k in K]
        ax[j].plot(x, y, "o-", ms=3, color=CR[r], label=f"replan every {r} block{'s' if r > 1 else ''}")
    if grp == "learned":
        for a, c in CT.items():
            x = [np.mean([g(t, m, f"{a}-k{k}", "plans") * k for t, m in ss]) for k in (256, 1024)]
            y = [np.mean([g(t, m, f"{a}-k{k}") for t, m in ss]) for k in (256, 1024)]
            ax[j].plot(x, y, "s--", ms=4, color=c, label=f"error trigger {a[3:]}")
    ax[j].set_xscale("log"); ax[j].set_xlabel("sampled plans per episode")
    ax[j].set_title(f"({'ab'[j]}) {'learned models (6)' if grp == 'learned' else 'true dynamics (2)'}", fontsize=9)
ax[0].set_ylabel("planning success"); ax[0].legend(fontsize=5.5, frameon=False, loc="upper left")
ax[0].set_ylim(0.3, 1.12); ax[1].set_ylim(0.3, 1.0)
w = 0.38; M = ("t30", "t100", "t300", "true")
for i, (t, c) in enumerate((("push", "#2563eb"), ("wind", "#dc2626"))):
    v = [np.mean([s(t, m, f"r1-k{k}") - s(t, m, f"r5-k{k}") for k in (256, 1024)]) for m in M]
    ax[2].bar(np.arange(4) + (i - 0.5) * w, v, w, color=c, label=t)
ax[2].axhline(0, color="k", lw=0.6); ax[2].set_xticks(range(4)); ax[2].set_xticklabels(["30 traj", "100", "300", "true"], fontsize=7.5)
ax[2].set_ylabel("success lost by replanning\nevery 5 blocks", fontsize=8); ax[2].set_title("(c) loss from committing", fontsize=9); ax[2].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_main.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
for i, t in enumerate(TASKS):
    for j, m in enumerate(LEARNED):
        a = ax[i, j]
        a.plot([g(t, m, f"r{r}-k1024", "plans") for r in R], [g(t, m, f"r{r}-k1024") for r in R], "o-", color="#111827", ms=3.5, label="fixed interval 1, 2, 3, 5")
        for tt, c in CT.items():
            a.plot([g(t, m, f"{tt}-k1024", "plans")], [g(t, m, f"{tt}-k1024")], "s", color=c, ms=5, label=f"error trigger {tt[3:]}")
        a.set_title(f"{t}, {m[1:]} trajectories", fontsize=8.5)
        if i == 1: a.set_xlabel("plans per episode")
        if j == 0: a.set_ylabel("success")
ax[0, 0].legend(fontsize=6, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_trigger.png"), dpi=150); plt.close(fig)
print("figs written")
