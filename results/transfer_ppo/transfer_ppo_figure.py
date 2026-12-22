"""Transfer from CISO to ERCO (PPO): gap closed vs. months of ERCO data, fine-tuned vs. scratch.

Reads transfer_ppo_stage_results.csv (one row per agent, seed and stage) from this folder and
writes transfer_gap_closed.png next to it, in the team's figure style (ppo_experiment.ipynb).
Pass another CSV path as the first argument.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
csv = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].endswith(".csv") else HERE / "transfer_ppo_stage_results.csv"
df = pd.read_csv(csv)

ORANGE, PURPLE, GRAY, INK = "#f47230", "#7b4fc9", "#6b6b6b", "#333333"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2})
months = [0, 1, 3, 6, 12, 24, 60]
COL = {"finetune": ORANGE, "scratch": PURPLE}
SHORT = {"finetune": "Fine-tuned", "scratch": "Scratch"}
LONG = {"finetune": "Fine-tuned from CISO, mean of 5 seeds", "scratch": "Trained from scratch, mean of 5 seeds"}
NUDGE = {"finetune": -6, "scratch": 6}
NOBAT = {"test_gap": -27.7, "stress_gap": -8.2}  # no-battery gap closed (%) on the same hours

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, col, title in ((axes[0], "test_gap", "ERCO test hours"), (axes[1], "stress_gap", "ERCO hardest test weeks")):
    x = np.arange(len(months))
    for init in ("finetune", "scratch"):
        by = df[df.init == init].groupby("months")[col]
        mean, low, high = (by.mean() * 100).reindex(months), (by.min() * 100).reindex(months), (by.max() * 100).reindex(months)
        ax.fill_between(x, low, high, color=COL[init], alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=COL[init], marker="o", ms=4, label=LONG[init])
        ax.annotate(SHORT[init], (x[-1], mean.iloc[-1]), xytext=(6, NUDGE[init]), textcoords="offset points",
                    va="center", fontsize=10, color=INK)
    for value, style, label in ((100, ":", "Perfect foresight"), (0, "--", "Simple rule"), (NOBAT[col], (0, (1, 3)), "No battery")):
        ax.axhline(value, color=GRAY, linestyle=style, linewidth=1.2, zorder=1)
        ax.annotate(label, (len(months) - 1, value), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["0\n(zero-shot)"] + [str(m) for m in months[1:]])
    ax.set_xlim(-0.3, len(months))
    ax.set_xlabel("Months of ERCO training data")
    ax.set_title(title)
axes[0].set_ylabel("Gap closed (%)")
axes[0].set_ylim(-38, 108)
axes[1].fill_between([], [], [], color=GRAY, alpha=0.18, linewidth=0, label="Lowest to highest seed")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
fig.suptitle("Transfer from CISO to ERCO: fine-tuned vs. trained from scratch (PPO)")
plt.tight_layout()
fig.savefig(csv.parent / "transfer_gap_closed.png", dpi=200, bbox_inches="tight")
