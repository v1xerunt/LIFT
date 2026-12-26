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

# ---------- S2 in the manuscript: tumour type ----------
import re


def disease(c):
    """Tumour group of a trial (as src/disease_map.py)."""
    c = str(c).lower()
    if "uveal" in c: return "other"
    if "melanoma" in c: return "melanoma"
    if re.search(r"nsclc|non-small|sclc|lung", c): return "lung"
    if re.search(r"breast|mbc|her2|hr\+", c): return "breast"
    if re.search(r"rcc|renal", c): return "kidney"
    if re.search(r"prostate|hspc|crpc|mcspc", c): return "prostate"
    if re.search(r"urothelial|bladder", c): return "urothelial"
    if re.search(r"oesophag|esophag|gastric|gej|hcc|hepato|biliary|colorectal|pancrea", c): return "GI"
    return "other"


NAME = {"lung": "Lung", "melanoma": "Melanoma", "breast": "Breast", "kidney": "Kidney", "GI": "Gastrointestinal",
        "prostate": "Prostate", "urothelial": "Urothelial", "other": "Other tumours"}
# joint two-arm survextrap by tumour group (output of src/disease_eval.py)
JOINT = {"lung": 1.19, "melanoma": 1.43, "breast": 0.75, "kidney": 1.59, "GI": 0.39, "prostate": 0.54, "other": 3.59, "urothelial": 0.47}
# change in error when the tumour type is supplied, against the same procedure without it (outputs of src/disease_eval.py and src/finetune_disease.py)
CHANGE = [("Correction by the mean\nerror of other trials", (0.078, -0.089, 0.247), (-0.043, -0.526, 0.466)),
          ("Simulator settings learned\nfrom other trials", (-0.040, -0.153, 0.062), (-0.06, -0.43, 0.31)),
          ("Additional network input\nlearned from real trials", (-0.018, -0.068, 0.031), (-0.02, -0.16, 0.13))]

mt = pd.read_csv(RES / "real_pairs_syn_v4_meta.csv")
rw = pd.read_csv(RES / "real_pairs_syn_v4_rows.csv")
rw["ae"] = (rw.d_est - rw.d_true).abs()
w = rw.pivot_table(index="id", columns="method", values="ae").reindex(mt.id).reset_index()
w["dis"], w["trial"] = mt.cancer.map(disease).values, mt.trial.values
order = w[w.dis != "other"].groupby("dis").ours_unk.mean().sort_values(ascending=False).index.tolist() + ["other"]

fig = plt.figure(figsize=(FULL, 78 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 0.8, 0.8], wspace=0.12, left=0.13, right=0.99, top=0.86, bottom=0.14)
ax = fig.add_subplot(gs[0])
y = np.arange(len(order))[::-1]
for yy, g in zip(y, order):
    d = w[w.dis == g]
    lo, hi = cluster_boot(d, lambda s: s.ours_unk.mean())
    pts = [d.survextrap.mean(), d.std_avg.mean(), JOINT[g], d.ours_unk.mean()]
    ax.plot([min(pts), max(pts)], [yy, yy], color=GREY_L, lw=0.8, zorder=1)
    ax.plot([lo, hi], [yy, yy], color=BLUE, lw=1.3, zorder=2)
    ax.scatter(pts[1], yy, s=20, color=METHOD_COLOR["std_avg"], lw=0, zorder=3)
    ax.scatter(pts[0], yy, s=20, color=AQUA, lw=0, zorder=3)
    ax.scatter(pts[2], yy, s=17, facecolor="white", edgecolor=AQUA, lw=0.9, zorder=3)
    ax.scatter(pts[3], yy, s=26, color=BLUE, edgecolor="white", lw=0.5, zorder=4)
    print(g, len(d), d.trial.nunique(), [round(float(p), 2) for p in pts], round(lo, 2), round(hi, 2))
ax.set_yticks(y)
ax.set_yticklabels([f"{NAME[g]}\n{(w.dis == g).sum()} tests, {w[w.dis == g].trial.nunique()} trials" for g in order], linespacing=1.15)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 4.4); ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlabel("Mean absolute error of the forecast gain (months)")
h = [Line2D([], [], marker="o", ls="-", lw=1.3, color=BLUE, ms=4.6, mec="white", mew=0.5, label="LIFT (95% CI)"),
     Line2D([], [], marker="o", ls="", color=AQUA, mew=0, ms=4.4, label="survextrap"),
     Line2D([], [], marker="o", ls="", mfc="white", mec=AQUA, mew=0.9, ms=4, label="survextrap, joint fit"),
     Line2D([], [], marker="o", ls="", color=METHOD_COLOR["std_avg"], mew=0, ms=4.4, label="Parametric (averaged)")]
ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 0.13), fontsize=5.8, handletextpad=0.5, labelspacing=0.45)
fig.text(0.005, 0.89, "a", fontsize=8.5, fontweight="bold", va="bottom")
# room for the row labels of panel b
bb = gs[1].get_position(fig); right = gs[2].get_position(fig).x1
L0, W0 = bb.x0 + 0.135, (right - bb.x0 - 0.135 - 0.03) / 2
yb = [2, 1, 0]
for k, (letter, unit) in enumerate([("b", "Forecast gain\n(months)"), ("c", "Arm survival\n(percentage points)")]):
    a = fig.add_axes([L0 + k * (W0 + 0.03), 0.32, W0, 0.54])
    a.axvline(0, color=INK2, lw=0.6)
    for yy, row in zip(yb, CHANGE):
        m, lo, hi = row[1 + k]
        a.plot([lo, hi], [yy, yy], color=BLUE, lw=1.3)
        a.scatter(m, yy, s=24, color=BLUE, edgecolor="white", lw=0.5, zorder=3)
    lim = 0.32 if k == 0 else 0.68
    a.set_xlim(-lim, lim); a.set_ylim(-0.6, 2.6)
    a.set_xticks([-0.2, 0, 0.2] if k == 0 else [-0.5, 0, 0.5])
    a.set_yticks(yb); a.set_yticklabels([r[0] for r in CHANGE] if k == 0 else [], linespacing=1.15)
    a.tick_params(axis="y", length=0)
    a.set_xlabel(unit)
    fig.text(bb.x0 + 0.02 if k == 0 else L0 + W0 + 0.03, 0.89, letter, fontsize=8.5, fontweight="bold", va="bottom")
fig.text(right, 0.10, "Change in mean absolute error when the tumour type is supplied", ha="right", va="top", fontsize=6.5)
save(fig, "figS_tumour_type")
