"""Figure 2: prospective validation on successive data cuts."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

style()
r = pd.read_csv(RES / "real_pairs_syn_v4_rows.csv")
meta = pd.read_csv(RES / "real_pairs_syn_v4_meta.csv")
r = r.merge(meta[["id", "trial"]], on="id")
r["err"] = r.d_est - r.d_true
r["ae"] = r.err.abs()

fig = plt.figure(figsize=(FULL, 132 * MM))
AX = {"a": [0.075, 0.60, 0.22, 0.36], "b": [0.455, 0.60, 0.19, 0.36],
      "c0": [0.705, 0.635, 0.135, 0.29], "c1": [0.855, 0.635, 0.135, 0.29],
      "d": [0.165, 0.08, 0.30, 0.40], "e": [0.585, 0.08, 0.405, 0.40]}

# ---------------- a: disagreement between candidate models ----------------
ax = fig.add_axes(AX["a"])
d1 = pd.read_csv(RES / "d1_oracle.csv")
above = d1.spread > d1.true_gain.abs()
ax.scatter(d1.true_gain.abs()[~above], d1.spread[~above], s=7, color=GREY, lw=0, alpha=0.8)
ax.scatter(d1.true_gain.abs()[above], d1.spread[above], s=7, color=VIOLET, lw=0, alpha=0.9)
lim = 22
ax.plot([0, lim], [0, lim], color=INK2, lw=0.5, ls=(0, (3, 1.5)))
ax.set_xlim(0, 20); ax.set_ylim(0, lim); ax.set_yticks([0, 5, 10, 15, 20])
ax.set_xlabel("Observed gain (months)")
ax.set_ylabel("Range of gains across 18\ncandidate models (months)")
ax.text(0.5, 20.5, f"Disagreement exceeds\nthe gain itself in {above.mean():.0%}\nof forecast tests",
        color=VIOLET, fontsize=5.8, va="top")
ax.text(19.5, 17.0, "Equality", color=INK2, fontsize=5.5, ha="right", rotation=40)
panel(ax, "a", x=-0.30)
print("spread median", d1.spread.median(), "share above", above.mean())

# ---------------- b: error of the forecast gain ----------------
ax = fig.add_axes(AX["b"])
order = ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "spline_aic", "std_aic", "mixcure_aic", "survivalpfn"]
rows = []
for m in order:
    x = r[r.method == m]
    lo, hi = cluster_boot(x, lambda d: d.ae.mean(), B=2000)
    rows.append((m, x.ae.mean(), lo, hi))
tab = pd.DataFrame(rows, columns=["m", "mae", "lo", "hi"])
print(tab)
y = np.arange(len(tab))[::-1]
for yi, (_, t) in zip(y, tab.iterrows()):
    col = BLUE if t.m == "ours_unk" else GREY_L
    ax.barh(yi, t.mae, color=col, height=0.62, lw=0)
    ax.plot([t.lo, t.hi], [yi, yi], color=INK if t.m == "ours_unk" else INK2, lw=0.7)
    ax.text(t.hi + 0.08 if t.m != "ours_unk" else 0.08, yi, f"{t.mae:.2f}", va="center", fontsize=5.6,
            color="white" if t.m == "ours_unk" else INK2, fontweight="bold" if t.m == "ours_unk" else "normal")
d1med = d1.median_cand.mean()
ax.axvline(d1med, color=VIOLET, lw=0.6, ls=(0, (3, 1.5)))
ax.text(d1med + 0.05, -1.05, "Typical candidate\nmodel", color=VIOLET, fontsize=5.3, va="bottom")
ax.set_yticks(y); ax.set_yticklabels([METHOD_LABEL[m] for m in tab.m])
for tl in ax.get_yticklabels():
    if tl.get_text() == "LIFT":
        tl.set_color(BLUE); tl.set_fontweight("bold")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(0, 4.2); ax.set_ylim(-1.1, len(tab) - 0.4)
ax.set_xlabel("Mean absolute error of gain (months)")
panel(ax, "b", x=-0.72)

# ---------------- c: forecast vs observed ----------------
for k, m in enumerate(["ours_unk", "std_aic"]):
    ax = fig.add_axes(AX[f"c{k}"])
    x = r[r.method == m]
    ax.plot([-6, 26], [-6, 26], color=INK2, lw=0.5, ls=(0, (3, 1.5)), zorder=0)
    ax.scatter(x.d_true, x.d_est, s=5, color=BLUE if m == "ours_unk" else VIOLET, lw=0, alpha=0.75)
    ax.set_xlim(-5, 25); ax.set_ylim(-5, 25)
    ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20])
    ax.set_aspect("equal")
    ax.set_title(METHOD_LABEL[m], fontsize=6.2, color=BLUE if m == "ours_unk" else VIOLET, pad=2,
                 fontweight="bold" if m == "ours_unk" else "normal")
    rr = np.corrcoef(x.d_true, x.d_est)[0, 1]
    ax.text(0.04, 0.96, f"MAE {x.ae.mean():.2f}", transform=ax.transAxes, fontsize=5.5, va="top", color=INK2)
    if k == 0:
        ax.set_ylabel("Forecast gain (months)")
        fig.text(0.624, AX["a"][1] + AX["a"][3] * 1.06, "c", fontsize=8.5, fontweight="bold", va="bottom", ha="left")
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Observed (months)", fontsize=6)

# ---------------- d: robustness across subsets ----------------
ax = fig.add_axes(AX["d"])
# trial-cluster bootstrap values reported in robustness analyses (robustness_final.txt)
sub = {
    "All forecast tests\n(126 tests, 72 trials)": {"ours_unk": (0.95, 0.72, 1.20)},
    "Immune checkpoint inhibitors\n(81 tests, 40 trials)": {"ours_unk": (0.98, 0.68, 1.29), "survextrap": (1.45, 1.01, 1.80),
        "spline_rel_aic": (1.44, 0.96, 1.84), "std_avg": (1.66, 1.22, 2.12), "std_aic": (2.00, 1.48, 2.63)},
    "Other drug classes\n(45 tests, 32 trials)": {"ours_unk": (0.91, 0.55, 1.30), "survextrap": (2.21, 1.36, 3.40),
        "spline_rel_aic": (2.88, 1.65, 4.67), "std_avg": (2.46, 1.64, 3.60), "std_aic": (2.43, 1.62, 3.60)},
    "No curve flagged by\nquality checks (68, 46)": {"ours_unk": (0.79, 0.50, 1.06), "survextrap": (1.36, 1.01, 1.75),
        "spline_rel_aic": (1.42, 0.98, 1.88), "std_avg": (1.66, 1.16, 2.25), "std_aic": (1.87, 1.27, 2.63)},
}
for m in ["survextrap", "spline_rel_aic", "std_avg", "std_aic"]:
    t = tab.set_index("m").loc[m]
    sub["All forecast tests\n(126 tests, 72 trials)"][m] = (t.mae, t.lo, t.hi)
# all eligible trials including those outside the sampling frame
ra = pd.read_csv(RES / "real_pairs_syn_v4_all_rows.csv")
ma = pd.read_csv(RES / "real_pairs_syn_v4_all_meta.csv")
ra = ra.merge(ma[["id", "trial"]], on="id"); ra["ae"] = (ra.d_est - ra.d_true).abs()
key = f"Adding trials outside\nthe frame ({ra[ra.method=='ours_unk'].shape[0]}, {ma.trial.nunique()})"
sub[key] = {}
for m in ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "std_aic"]:
    x = ra[ra.method == m].dropna(subset=["ae"])
    lo, hi = cluster_boot(x, lambda d: d.ae.mean(), B=1000)
    sub[key][m] = (x.ae.mean(), lo, hi)
ms = ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "std_aic"]
off = np.linspace(0.28, -0.28, len(ms))
for i, (lab, dd) in enumerate(sub.items()):
    yb = len(sub) - 1 - i
    if i % 2 == 0:
        ax.axhspan(yb - 0.45, yb + 0.45, color=GREY_XL, lw=0, zorder=0)
    for o, m in zip(off, ms):
        v, lo, hi = dd[m]
        ax.plot([lo, hi], [yb + o, yb + o], color=METHOD_COLOR[m], lw=0.8 if m == "ours_unk" else 0.6)
        ax.plot(v, yb + o, "o", ms=3.4 if m == "ours_unk" else 2.8, color=METHOD_COLOR[m], mec="white", mew=0.4)
ax.set_yticks(range(len(sub))); ax.set_yticklabels(list(sub)[::-1], fontsize=5.6)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 4.8); ax.set_ylim(-0.55, len(sub) - 0.45)
ax.set_xlabel("Mean absolute error of gain (months, 95% CI)")


ax.spines["left"].set_visible(False)
panel(ax, "d", x=-0.50, y=1.01)

# ---------------- e: arm-level long-term survival ----------------
ax = fig.add_axes(AX["e"])
lm = pd.read_csv(RES / "landmark_e3.csv")
lm["Lcat"] = lm.landmark.astype(str)
cats = [("24", "24 months"), ("36", "36 months"), ("60", "60 months"), ("tau", "Horizon")]
ms2 = ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "std_aic", "mixcure_aic"]
errcol = {"ours_unk": "err_ours", "std_aic": "err_std_aic", "std_avg": "err_std_avg",
          "spline_rel_aic": "err_spline_rel_aic", "mixcure_aic": "err_mixcure_aic"}
ms2 = ["ours_unk", "spline_rel_aic", "std_avg", "std_aic", "mixcure_aic"]
off = np.linspace(-0.3, 0.3, len(ms2))
for i, (c, lab) in enumerate(cats):
    x = lm[lm.Lcat == c]
    if i % 2 == 0:
        ax.axvspan(i - 0.45, i + 0.45, color=GREY_XL, lw=0, zorder=0)
    for o, m in zip(off, ms2):
        v = x[errcol[m]].mean()
        lo, hi = cluster_boot(x, lambda d: d[errcol[m]].mean(), B=600, seed=3)
        col = METHOD_COLOR[m] if m != "mixcure_aic" else "#7a7974"
        ax.plot([i + o, i + o], [lo, hi], color=col, lw=0.8 if m == "ours_unk" else 0.6)
        mk = "o" if m != "mixcure_aic" else "D"
        ax.plot(i + o, v, mk, ms=3.6 if m == "ours_unk" else 2.8, color=col, mec="white", mew=0.4)
    cats[i] = (c, lab + f"\n(n={len(x)})")
ax.axhline(0, color=INK2, lw=0.5)
ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[1] for c in cats])
ax.set_ylim(-9.5, 8)
ax.set_ylabel("Mean error of arm survival\n(percentage points, 95% CI)")
ax.set_xlim(-0.55, len(cats) - 0.45)
from matplotlib.lines import Line2D
hs = [Line2D([], [], marker="o", color=METHOD_COLOR[m], ms=3.2, lw=0.7, label=METHOD_LABEL[m])
      for m in ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "std_aic"]]
hs.append(Line2D([], [], marker="D", color="#7a7974", ms=2.8, lw=0.7, label="Mixture cure (panel e)"))
fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.55, -0.005), ncol=6, fontsize=5.6, handletextpad=0.3, columnspacing=1.4)
ax.tick_params(axis="x", length=0)
panel(ax, "e", x=-0.15, y=1.01)

save(fig, "fig2_validation")
