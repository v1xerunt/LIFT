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
hr = {"ici": [(0.73, 0.68, 0.80, 57), (0.70, 0.66, 0.75, 58), (0.71, 0.67, 0.76, 58), (0.79, 0.71, 0.87, 56),
              (0.78, 0.70, 0.86, 41), (0.77, 0.65, 0.91, 14)],
      "oth": [(0.67, 0.59, 0.76, 51), (0.77, 0.71, 0.83, 57), (0.79, 0.75, 0.83, 61), (0.82, 0.75, 0.89, 54),
              (0.81, 0.73, 0.90, 44), (0.98, 0.79, 1.21, 27)]}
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
ax.text(0.99, 0.02, "121 comparisons, 109 trials, most mature data cut", transform=ax.transAxes, ha="right",
        fontsize=5.4, color=INK2)
panel(ax, "a", x=-0.15)

# ---------------- b: is the ICI effect waning? ----------------
ax = fig.add_axes(AX["b"])
rows = [("All ICI comparisons", 1.08, 0.97, 1.22, 55, INK),
        ("Intervals with ≥10 deaths", 1.07, 0.96, 1.20, 45, INK),
        ("Crossover not permitted", 1.01, 0.86, 1.18, 36, BLUE),
        ("Crossover permitted", 1.21, 1.04, 1.40, 19, VIOLET),
        ("Other drug classes", 1.06, 0.94, 1.20, 51, AQUA)]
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
arm = {"Crossover\npermitted": [(0.51, 0.39, 0.66), (0.62, 0.46, 0.83)],
       "Crossover not\npermitted": [(0.75, 0.64, 0.87), (0.76, 0.63, 0.92)]}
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
smr_e = [(32.4, 27.9, 37.6, 58), (31.5, 26.8, 37.1, 58), (22.7, 19.5, 26.5, 57), (14.2, 12.2, 16.6, 50),
         (9.6, 8.1, 11.5, 36), (8.1, 6.3, 10.6, 24), (3.8, 2.0, 7.1, 8), (2.7, 1.5, 5.1, 5), (2.5, 1.6, 4.1, 5),
         (3.2, 2.1, 4.7, 5)]
smr_c = [(45.8, 39.9, 52.5, 58), (45.3, 38.2, 53.7, 58), (27.3, 22.7, 32.8, 54), (17.2, 14.5, 20.3, 46),
         (13.7, 11.0, 17.0, 31), (9.4, 6.9, 12.8, 17), (7.2, 5.3, 9.9, 7), (4.8, 2.2, 10.5, 6), (5.8, 4.0, 8.2, 5)]
mel = [28.8, 28.1, 19.5, 13.6, 7.4, 3.7, 2.0, 2.2, 2.2, 3.0]
yrs = np.arange(1, 11)
ax.axvspan(6.5, 10.5, color=GREY_XL, lw=0, zorder=0)
ax.text(8.5, 70, "Few trials\n(5–8 per year)", ha="center", fontsize=5.4, color=INK2, va="top")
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
ax.annotate("Year 5, 9.6 (8.1–11.5)", xy=(5, 9.6), xytext=(2.6, 4.0), fontsize=5.8, color=BLUE,
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5))
ax.legend(loc="upper right", fontsize=5.6, bbox_to_anchor=(0.62, 1.02))
panel(ax, "d", x=-0.14, y=1.04)

save(fig, "fig4_mechanisms")
