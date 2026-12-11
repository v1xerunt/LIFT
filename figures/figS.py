"""Supplementary figures."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

style()

# ---------- S1: consistency of successive data cuts ----------
c = pd.read_csv(RES / "crosscut.csv")
trial_means = c.groupby("trial").D_end.mean() * 100
mean = trial_means.mean()
rng = np.random.default_rng(7)
samples = rng.choice(trial_means, size=(4000, len(trial_means))).mean(axis=1)
lo, hi = np.percentile(samples, [2.5, 97.5])
fig, axs = plt.subplots(1, 2, figsize=(FULL, 62 * MM), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.35))
ax = axs[0]
d = (c.D_end * 100).clip(-8, 8)
ax.hist(d, bins=np.arange(-8, 8.5, 0.5), color=BLUE, lw=0, alpha=0.85)
ax.axvline(0, color=INK2, lw=0.6)
ax.axvline(mean, color=VIOLET, lw=0.8, ls=(0, (3, 1.5)))
ax.text(mean - 0.25, ax.get_ylim()[1] * 0.92, f"Mean across trials\n{mean:.2f} pp ({lo:.2f} to {hi:.2f})", ha="right", va="top",
        fontsize=5.8, color=VIOLET)
ax.set_xlabel("Survival at end of shared follow-up, earlier − later data cut\n(percentage points, truncated at ±8)")
ax.set_ylabel("Arm pairs")
ax.text(0.99, 0.97, f"{len(c)} arm pairs\n{c.trial.nunique()} trials", transform=ax.transAxes, ha="right", va="top",
        fontsize=5.8, color=INK2)
panel(ax, "a", x=-0.14)
ax = axs[1]
pt = trial_means.sort_values().reset_index(drop=True)
ax.scatter(pt.index, pt.clip(-8, 8), s=5, color=np.where(pt < 0, BLUE, GREY), lw=0)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xlabel("Trials, ordered")
ax.set_ylabel("Mean difference per trial (pp)")
ax.text(0.03, 0.95, f"{(pt < 0).mean():.0%} of trials lower\nat the earlier data cut", transform=ax.transAxes,
        va="top", fontsize=5.8, color=BLUE)
panel(ax, "b", x=-0.2)
save(fig, "figS1_datacut_consistency")

# ---------- S2: arm-level accuracy by input maturity ----------
lm = pd.read_csv(RES / "landmark_e3_sx.csv")
lm["fu_bin"] = pd.cut(lm.fu, [0, 20, 30, 1e3], labels=["≤20 months", "20–30 months", ">30 months"])
lm["mult_bin"] = pd.cut(lm.mult, [0, 1.5, 2.5, 1e3], labels=["≤1.5×", "1.5–2.5×", ">2.5×"])
cols = {"ours_unk": "err_ours", "survextrap": "err_survextrap", "spline_rel_aic": "err_spline_rel_aic", "std_avg": "err_std_avg", "std_aic": "err_std_aic"}
fig, axs = plt.subplots(1, 2, figsize=(FULL, 62 * MM), gridspec_kw=dict(wspace=0.25))
for ax, b, lab, letter in [(axs[0], "fu_bin", "Follow-up of the input data cut", "a"),
                           (axs[1], "mult_bin", "Extrapolation ratio (landmark ÷ follow-up)", "b")]:
    cats = lm[b].cat.categories
    for k, (m, cc) in enumerate(cols.items()):
        v = [lm[lm[b] == ct][cc].abs().mean() for ct in cats]
        x = np.arange(3) + (k - 2) * 0.16
        ax.bar(x, v, width=0.14, color=METHOD_COLOR[m], lw=0)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{ct}\n(n={(lm[b] == ct).sum()})" for ct in cats])
    ax.set_xlabel(lab)
    ax.set_ylabel("Mean absolute error of arm survival (pp)")
    ax.tick_params(axis="x", length=0)
    panel(ax, letter, x=-0.12)
from matplotlib.lines import Line2D
axs[1].legend(handles=[Line2D([], [], marker="s", ls="", color=METHOD_COLOR[m], ms=4.5, label=METHOD_LABEL[m]) for m in cols],
              fontsize=5.8, loc="upper left", handletextpad=0.3)
save(fig, "figS2_arm_maturity")
print(lm.groupby("fu_bin").apply(lambda d: d[list(cols.values())].abs().mean()).round(1))
