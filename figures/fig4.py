"""Figure 4: what long-term survival curves of modern cancer drugs look like."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *

style()
fig = plt.figure(figsize=(FULL, 118 * MM))
AX = {"a": [0.07, 0.58, 0.38, 0.36], "b": [0.62, 0.58, 0.27, 0.36],
      "c": [0.07, 0.09, 0.30, 0.34], "d": [0.50, 0.09, 0.49, 0.34]}
ICI, OTH = BLUE, AQUA

# ---------------- a: pooled hazard ratio by interval (random effects) ----------------
ax = fig.add_axes(AX["a"])
ints = ["0–6", "6–12", "12–24", "24–36", "36–60", "60–120"]
# mechanisms.log: 127 randomized comparisons, 122 trials
hr = {"ici": [(0.77, 0.71, 0.83, 58), (0.69, 0.65, 0.73, 58), (0.70, 0.66, 0.75, 59), (0.77, 0.70, 0.85, 57),
              (0.75, 0.68, 0.83, 47), (0.77, 0.65, 0.91, 18)],
      "oth": [(0.68, 0.61, 0.76, 55), (0.77, 0.71, 0.84, 65), (0.79, 0.75, 0.83, 67), (0.81, 0.75, 0.88, 61),
              (0.80, 0.75, 0.85, 50), (0.83, 0.74, 0.94, 31)]}
for k, (key, col, lab) in enumerate([("ici", ICI, "Immune checkpoint inhibitors"), ("oth", OTH, "Other drug classes")]):
    v = np.array(hr[key])
    x = np.arange(6) + (k - 0.5) * 0.22
    ax.vlines(x, v[:, 1], v[:, 2], color=col, lw=0.8)
    ax.plot(x, v[:, 0], "o-", color=col, ms=3.6, lw=0.9, mec="white", mew=0.4, label=lab)
ax.axhline(1, color=INK2, lw=0.5)
ax.set_yscale("log")
ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0, 1.2]); ax.set_yticklabels(["0.6", "0.7", "0.8", "0.9", "1.0", "1.2"])
ax.minorticks_off()
ax.set_ylim(0.58, 1.25)
ax.set_xticks(range(6)); ax.set_xticklabels(ints)
ax.set_xlabel("Months since randomization")
ax.set_ylabel("Pooled hazard ratio\n(experimental vs control)")
ax.legend(loc="upper left", fontsize=5.8)
ax.text(0.99, 0.02, "127 comparisons, 122 trials, most mature data cut", transform=ax.transAxes, ha="right",
        fontsize=5.4, color=INK2)
panel(ax, "a", x=-0.15)

# ---------------- b: is the ICI effect waning? ----------------
ax = fig.add_axes(AX["b"])
rows = [("All ICI comparisons", 1.04, 0.93, 1.15, 57, INK),
        ("Intervals with ≥10 deaths", 1.02, 0.91, 1.14, 47, INK),
        ("Crossover not permitted", 0.98, 0.85, 1.12, 41, BLUE),
        ("Crossover permitted", 1.17, 1.01, 1.35, 16, VIOLET),
        ("Other drug classes", 1.08, 0.96, 1.21, 59, AQUA)]
for i, (lab, v, lo, hi, k, col) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([lo, hi], [y, y], color=col, lw=0.9)
    ax.plot(v, y, "s", color=col, ms=4, mec="white", mew=0.4)
    ax.text(1.58, y, f"{v:.2f} ({lo:.2f}–{hi:.2f})", va="center", fontsize=5.6, color=INK2)
    ax.text(1.86, y, f"{k}", va="center", fontsize=5.6, color=INK2, ha="right")
ax.text(1.58, len(rows) - 0.35, "Ratio (95% CI)", fontsize=5.6, color=INK2, fontweight="bold")
ax.text(1.86, len(rows) - 0.35, "n", fontsize=5.6, color=INK2, fontweight="bold", ha="right")
ax.axvline(1, color=INK2, lw=0.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(0.8, 1.55); ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_xlabel("Late (≥24 months) ÷ early (0–12 months) hazard ratio")
ax.text(0.81, -0.55, "Effect\nstrengthens", fontsize=5.2, color=INK2, va="bottom")
ax.text(1.54, -0.55, "Effect\nwanes", fontsize=5.2, color=INK2, va="bottom", ha="right")
ax.axhline(2.5, color=GREY_L, lw=0.4)
panel(ax, "b", x=-0.62)

# ---------------- c: which arm moves? ----------------
ax = fig.add_axes(AX["c"])
arm = {"Crossover\npermitted": [(0.44, 0.33, 0.59), (0.51, 0.39, 0.68)],
       "Crossover not\npermitted": [(0.66, 0.57, 0.77), (0.65, 0.55, 0.78)]}
for i, (lab, vals) in enumerate(arm.items()):
    for j, (col, nm) in enumerate([(GREY, "Control arm"), (BLUE, "ICI arm")]):
        v, lo, hi = vals[j]
        x = i + (j - 0.5) * 0.28
        ax.bar(x, v, width=0.24, color=col if j else GREY_L, lw=0)
        ax.plot([x, x], [lo, hi], color=INK, lw=0.6)
        ax.text(x, hi + 0.025, f"{v:.2f}", ha="center", fontsize=5.6, color=INK2)
ax.axhline(1, color=INK2, lw=0.5, ls=(0, (3, 1.5)))
ax.set_xticks([0, 1]); ax.set_xticklabels(list(arm))
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 1.2)
ax.set_ylabel("Late ÷ early hazard\nwithin each arm")
ax.legend(handles=[Line2D([], [], marker="s", ls="", color=GREY_L, ms=4.5, label="Control arm"),
                   Line2D([], [], marker="s", ls="", color=BLUE, ms=4.5, label="ICI arm")],
          loc="upper left", fontsize=5.6, ncol=2, bbox_to_anchor=(0, 1.06))
panel(ax, "c", x=-0.26, y=1.04)

# ---------------- d: excess mortality of long-term survivors ----------------
ax = fig.add_axes(AX["d"])
smr_e = [(35.9, 30.6, 42.1, 59), (33.1, 27.9, 39.2, 59), (22.1, 18.7, 26.1, 58), (14.4, 12.2, 17.1, 54),
         (8.7, 7.2, 10.5, 39), (7.2, 5.5, 9.4, 29), (4.0, 2.3, 6.8, 12), (2.7, 1.5, 5.1, 5), (2.5, 1.6, 4.1, 5),
         (3.2, 2.1, 4.7, 5)]
smr_c = [(49.5, 42.6, 57.4, 59), (47.1, 39.5, 56.2, 59), (27.3, 22.4, 33.2, 55), (18.1, 14.8, 21.9, 50),
         (12.2, 9.7, 15.4, 35), (8.0, 5.9, 10.8, 22), (7.2, 5.4, 9.7, 8), (4.8, 2.2, 10.5, 6), (5.8, 4.0, 8.2, 5)]
mel = [28.5, 21.5, 11.6, 8.3, 5.7, 3.5, 2.3, 2.2, 2.2, 3.0]
yrs = np.arange(1, 11)
ax.axvspan(7.5, 10.5, color=GREY_XL, lw=0, zorder=0)
ax.text(9.0, 70, "Few arms\n(5 per year)", ha="center", fontsize=5.4, color=INK2, va="top")
v = np.array(smr_e)
ax.fill_between(yrs, v[:, 1], v[:, 2], color=BLUE, alpha=0.15, lw=0)
ax.plot(yrs, v[:, 0], "o-", color=BLUE, ms=3.6, lw=1.2, mec="white", mew=0.4, label="ICI arms, all tumours")
vc = np.array(smr_c)
ax.plot(yrs[:len(vc)], vc[:, 0], "o-", color=GREY, ms=2.8, lw=0.8, mec="white", mew=0.4, label="Control arms of ICI trials")
ax.plot(yrs, mel, "s--", color=VIOLET, ms=2.8, lw=0.8, mec="white", mew=0.4, label="ICI arms, melanoma")
ax.axhline(1, color=INK, lw=0.6)
ax.text(10.4, 1.08, "General population", fontsize=5.6, ha="right", va="bottom")
ax.set_yscale("log")
ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"]); ax.minorticks_off()
ax.set_ylim(0.8, 80)
ax.set_xticks(yrs); ax.set_xlim(0.5, 10.5)
ax.set_xlabel("Year since randomization")
ax.set_ylabel("Mortality relative to the\nage- and sex-matched population")
ax.annotate("Five-year survivors\n7.2 (5.5–9.4)", xy=(6, 7.2), xytext=(2.6, 3.6), fontsize=5.8, color=BLUE,
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5))
ax.legend(loc="upper right", fontsize=5.6, bbox_to_anchor=(0.62, 1.02))
panel(ax, "d", x=-0.14, y=1.04)

save(fig, "fig4_mechanisms")
