"""Fine-tuning CISO PPO policies on ERCO months with and without shortfall.

Reads mechanism_checkpoints.csv (one row per set, seed and checkpoint; made by mechanism.py) from
this folder and writes mechanism_quiet_vs_rich.png next to it, in the team's figure style
(ppo_experiment.ipynb). Pass another CSV path as the first argument.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
csv = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].endswith(".csv") else HERE / "mechanism_checkpoints.csv"
m = pd.read_csv(csv)

GRAY, INK, TEAL, GOLD = "#6b6b6b", "#333333", "#1b9e77", "#c9a227"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2})
COL = {"rich": TEAL, "quiet": GOLD}
SHORT = {"rich": "Shortfall-rich", "quiet": "No shortfall"}
LONG = {"rich": "6 shortfall-rich ERCO months, mean of 5 seeds", "quiet": "6 ERCO months without shortfall, mean of 5 seeds"}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col, scale, title, ylabel in ((axes[0], "test_gap", 100, "Gap closed on ERCO test hours", "Gap closed (%)"),
                                      (axes[1], "test_soc_short", 1, "Battery charge when shortfalls begin", "State of charge at start of shortfall")):
    for s in ("rich", "quiet"):
        by = m[m.set == s].groupby("step")[col]
        x = by.mean().index / 1000
        ax.fill_between(x, by.min() * scale, by.max() * scale, color=COL[s], alpha=0.18, linewidth=0)
        ax.plot(x, by.mean() * scale, color=COL[s], marker="o", ms=4, label=LONG[s])
        ax.annotate(SHORT[s], (x[-1], by.mean().iloc[-1] * scale), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10, color=INK)
    ax.set_xlabel("Fine-tuning steps (thousands of hours)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, 328 * 1.36)
for value, style, label, xpos, ha in ((100, ":", "Perfect foresight", 328, "right"), (0, "--", "Simple rule", 328, "right"),
                                      (-27.7, (0, (1, 3)), "No battery", 4, "left")):
    axes[0].axhline(value, color=GRAY, linestyle=style, linewidth=1.2, zorder=1)
    axes[0].annotate(label, (xpos, value), xytext=(0, 4), textcoords="offset points", ha=ha, fontsize=9, color=INK)
axes[0].set_ylim(-38, 108)
axes[1].set_ylim(-0.06, 1.02)
axes[1].fill_between([], [], [], color=GRAY, alpha=0.18, linewidth=0, label="Lowest to highest seed")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
fig.suptitle("Fine-tuning CISO policies on ERCO months with and without shortfall (PPO)")
plt.tight_layout(w_pad=2.5)
fig.savefig(csv.parent / "mechanism_quiet_vs_rich.png", dpi=200, bbox_inches="tight")
