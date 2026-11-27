# Usage: python docs/figures/make_phase2a_summary.py  (run from the repository root)
# Figure built only from values printed in notebooks/10_phase2a_torb.ipynb (executed 2026-04-21).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

strategies = ["TORB\n(M1)", "Perfect\nConfluence", "Random\ncalibrated", "ORB\nvanilla"]
expectancy = [-17.97, -15.41, -20.84, -11.57]
n_trades = [2284, 856, 833, 2197]
torb_ci = (-47.07, 12.12)

folds = ["fold 1", "fold 2", "fold 3", "fold 4"]
mes = [-12080.55, 4860.45, -5516.65, -5720.80]
mnq = [-12964.30, -2665.80, 17294.60, 1454.20]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
colors = ["#1f6feb", "#8b949e", "#8b949e", "#8b949e"]
bars = ax1.bar(strategies, expectancy, color=colors)
ax1.errorbar(0, expectancy[0], yerr=[[expectancy[0] - torb_ci[0]], [torb_ci[1] - expectancy[0]]],
             fmt="none", ecolor="black", capsize=6, lw=1.2)
ax1.axhline(0, color="black", lw=0.8)
ax1.axhline(5, color="#2ea043", lw=1, ls="--")
ax1.text(3.45, 6.5, "gate: +$5", color="#2ea043", ha="right", fontsize=9)
for b, n in zip(bars, n_trades):
    ax1.text(b.get_x() + b.get_width() / 2, -2, f"n={n:,}", ha="center", va="top", fontsize=8, color="white")
ax1.set_ylabel("Net expectancy per trade (USD)")
ax1.set_title("Pooled MES+MNQ, walk-forward 2020-01 → 2024-06\nTORB with 95 % bootstrap CI (10k resamples)", fontsize=10)

x = np.arange(len(folds)); w = 0.38
ax2.bar(x - w / 2, np.array(mes) / 1000, w, label="MES", color="#1f6feb")
ax2.bar(x + w / 2, np.array(mnq) / 1000, w, label="MNQ", color="#f0883e")
ax2.axhline(0, color="black", lw=0.8)
ax2.set_xticks(x, folds)
ax2.set_ylabel("TORB net P&L per fold (kUSD)")
ax2.set_title("Walk-forward stability: 3 of 8 cells positive", fontsize=10)
ax2.legend(frameon=False)

for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Lokus Phase 2a — TORB replication (Wang et al. 2019): verdict PIVOT", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig("docs/figures/phase2a_torb_summary.png", dpi=150, bbox_inches="tight")
