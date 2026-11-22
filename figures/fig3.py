"""Figure 3: decision consequences and when early data are enough."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *

style()
fig = plt.figure(figsize=(FULL, 138 * MM))
AX = {"a": [0.07, 0.62, 0.36, 0.33], "b": [0.52, 0.62, 0.15, 0.33], "c": [0.76, 0.62, 0.23, 0.33],
      "e1": [0.07, 0.10, 0.17, 0.36], "e2": [0.27, 0.10, 0.17, 0.36]}
M5 = ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "std_aic"]

# ---------------- a: decision errors (trial-cluster bootstrap, stats_cluster.txt) ----------------
ax = fig.add_axes(AX["a"])
imp = {  # (estimate, lo, hi) in %
    "ours_unk": [(11, 5, 18), (28, 18, 38), (10, 4, 16)],
    "spline_rel_aic": [(23, 15, 32), (52, 41, 63), (33, 22, 43)],
    "survextrap": [(21, 13, 30), (50, 38, 61), (27, 16, 39)],
    "std_avg": [(23, 15, 32), (49, 39, 60), (25, 15, 34)],
    "std_aic": [(25, 16, 35), (49, 40, 59), (27, 18, 35)],
}
groups = ["Wrong side of the\n3-month threshold", "Gain error above 20%\nof the true gain", "Value-based price\nunderstated by >20%"]
w = 0.15
for gi, g in enumerate(groups):
    if gi % 2 == 0:
        ax.axvspan(gi - 0.45, gi + 0.45, color=GREY_XL, lw=0, zorder=0)
    for k, m in enumerate(M5):
        v, lo, hi = imp[m][gi]
        x = gi + (k - 2) * w
        ax.bar(x, v, width=w * 0.86, color=METHOD_COLOR[m], lw=0, alpha=1 if m == "ours_unk" else 0.8)
        ax.plot([x, x], [lo, hi], color=INK, lw=0.5)
    ax.text(gi - 2 * w, imp["ours_unk"][gi][2] + 2.0, f"{imp['ours_unk'][gi][0]}%", ha="center", fontsize=5.8,
            color=BLUE, fontweight="bold")
ax.set_xticks(range(3)); ax.set_xticklabels(groups)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Forecast tests (%)")
ax.set_ylim(0, 68); ax.set_xlim(-0.5, 2.5)
hs = [Line2D([], [], marker="s", ls="", color=METHOD_COLOR[m], ms=4, label=METHOD_LABEL[m]) for m in M5]
fig.legend(handles=hs, loc="upper center", ncol=5, fontsize=6, handletextpad=0.3, columnspacing=1.6,
           bbox_to_anchor=(0.53, -0.005))
panel(ax, "a", x=-0.13, y=1.08)

# ---------------- b: probabilistic decision support (Brier skill) ----------------
ax = fig.add_axes(AX["b"])
skill = {"ours_unk": (0.55, 0.58), "survextrap": (0.22, 0.41), "spline_rel_aic": (0.07, 0.39),
         "std_avg": (0.13, 0.41), "std_aic": (-0.02, 0.42)}
for gi, lab in enumerate(["Gain ≥3 months", "Gain ≥6 months"]):
    for k, m in enumerate(M5):
        x = gi + (k - 2) * 0.16
        ax.bar(x, skill[m][gi], width=0.14, color=METHOD_COLOR[m], lw=0, alpha=1 if m == "ours_unk" else 0.8)
ax.axhline(0, color=INK2, lw=0.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Gain ≥3\nmonths", "Gain ≥6\nmonths"])
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Brier skill score\n(vs base rate)")
ax.set_ylim(-0.1, 0.7)
panel(ax, "b", x=-0.55, y=1.08)

# ---------------- c: follow-up needed to match accuracy ----------------
ax = fig.add_axes(AX["c"])
fits = {"ours_unk": (1.57, 0.44), "spline_rel_aic": (1.77, 0.70), "std_aic": (2.41, 0.75),
        "std_avg": (2.16, 0.76), "survextrap": (1.86, 0.70)}   # exponent, error at ratio 1.5 (decisive.txt)
fu = np.linspace(28, 100, 200)
for m in M5:
    b, e15 = fits[m]
    a = e15 / 1.5 ** b
    err = a * (120 / fu) ** b
    ax.plot(fu, err, color=METHOD_COLOR[m], lw=1.4 if m == "ours_unk" else 0.9)
b, e15 = fits["ours_unk"]; a0 = e15 / 1.5 ** b
target = a0 * 3 ** b
b2, e2 = fits["std_aic"]; a2 = e2 / 1.5 ** b2
fu_eq = 120 / ((target / a2) ** (1 / b2))
ax.annotate("", xy=(fu_eq, target), xytext=(40, target),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7))
ax.plot([40], [target], "o", color=BLUE, ms=3.5, mec="white", mew=0.4)
ax.plot([fu_eq], [target], "o", color=VIOLET, ms=3.5, mec="white", mew=0.4)
ax.text((40 + fu_eq) / 2, target + 0.25, f"+{fu_eq - 40:.0f} months", ha="center", fontsize=5.8, color=INK)
ax.set_xlabel("Follow-up at the data cut (months)")
ax.set_ylabel("Expected absolute error of\n10-year gain (months)")
ax.set_xlim(28, 100); ax.set_ylim(0, 4.6)
ax.set_xticks([30, 40, 60, 80, 100])
panel(ax, "c", x=-0.32, y=1.08)
print("equivalent follow-up", fu_eq)

# ---------------- e: when early data are enough ----------------
mm = pd.read_csv(RES / "m3_maturity_rows.csv")
M4 = ["ours_unk", "survextrap", "spline_rel_aic", "std_aic"]
for key, col, bins, xlab, letter in [("e1", "ratio_bin", ["<=1.5x", "1.5-2.5x", ">2.5x"],
                                      "Extrapolation ratio", "d"),
                                     ("e2", "ev_bin", ["<40% events", "40-55%", ">55%"],
                                      "Deaths at the data cut", None)]:
    ax = fig.add_axes(AX[key])
    for k, m in enumerate(M4):
        x = mm[mm.method == m]
        v = [x[x[col] == b].big.mean() * 100 for b in bins]
        ax.plot(range(3), v, "-o", color=METHOD_COLOR[m], lw=1.4 if m == "ours_unk" else 0.8,
                ms=3.6 if m == "ours_unk" else 2.8, mec="white", mew=0.4)
    n = [mm[(mm.method == "ours_unk") & (mm[col] == b)].shape[0] for b in bins]
    labs = {"<=1.5x": "≤1.5×", "1.5-2.5x": "1.5–2.5×", ">2.5x": ">2.5×",
            "<40% events": "<40%", "40-55%": "40–55%", ">55%": ">55%"}
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{labs[b]}\n(n={k})" for b, k in zip(bins, n)])
    ax.set_xlim(-0.3, 2.3); ax.set_ylim(0, 100)
    ax.set_xlabel(xlab)
    if letter:
        ax.set_ylabel("Forecast tests with gain error\nabove 20% of the true gain (%)")
        panel(ax, letter, x=-0.42, y=1.04)
    else:
        ax.set_yticklabels([])

# ---------------- f: convergence across successive data cuts ----------------
traj = {
    "CheckMate 9LA\nlung": [(21.2, -6.23, -4.35, -5.26, -0.75), (38.6, -0.21, -2.97, -3.36, -0.23),
                                                   (62.1, 0.41, -0.05, -0.26, 0.48)],
    "KEYNOTE-407\nlung": [(18.4, -4.79, -3.47, -1.05, -0.86), (30.5, -3.06, -1.48, -2.80, -0.40)],
    "CheckMate 214\nkidney": [(43.2, -6.63, -2.69, -8.25, -2.82), (62.1, 0.23, 2.86, 0.42, 0.66),
                                                   (73.5, -1.90, -2.82, -1.71, -1.50)],
    "CheckMate 067\nmelanoma": [(45.5, -4.48, -5.61, -2.19, -3.32), (86.1, -0.64, -0.23, -0.55, -0.85)],
}
x0, wd, gap = 0.535, 0.098, 0.017
for i, (name, pts) in enumerate(traj.items()):
    ax = fig.add_axes([x0 + i * (wd + gap), 0.10, wd, 0.36])
    pts = np.array(pts)
    ax.axhspan(-1, 1, color=GREY_XL, lw=0, zorder=0)
    ax.axhline(0, color=INK2, lw=0.5)
    for j, m in enumerate(["std_aic", "survextrap", "spline_rel_aic", "ours_unk"]):
        ax.plot(pts[:, 0], pts[:, j + 1], "-o", color=METHOD_COLOR[m], lw=1.4 if m == "ours_unk" else 0.8,
                ms=3.4 if m == "ours_unk" else 2.6, mec="white", mew=0.4, zorder=3 if m == "ours_unk" else 2)
    ax.set_ylim(-9, 4)
    ax.set_title(name, fontsize=5.6, color=INK2, pad=2)
    lo, hi = pts[:, 0].min(), pts[:, 0].max()
    ax.set_xlim(lo - 0.15 * (hi - lo) - 3, hi + 0.15 * (hi - lo) + 3)
    ax.set_xticks(pts[:, 0].round())
    ax.set_xticklabels([f"{v:.0f}" for v in pts[:, 0]])
    if i == 0:
        ax.set_ylabel("Error of forecast gain (months)")
        panel(ax, "e", x=-0.70, y=1.04)
    else:
        ax.set_yticklabels([])
    if i == 1:
        ax.text(1.06, -0.20, "Follow-up of the input data cut (months)", transform=ax.transAxes, ha="center",
                fontsize=6.5)

save(fig, "fig3_decisions")
