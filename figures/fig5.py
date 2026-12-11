"""Figure 5: how appraisal predictions erred."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *

style()
n = pd.read_csv(RES / "nice_landmarks_scored.csv")
s = n[(n.scored == True) & (n.adjusted == False)].copy()
print(len(s), s.ta.nunique(), s.trial.nunique())

fig = plt.figure(figsize=(FULL, 70 * MM))
AX = {"a": [0.08, 0.17, 0.40, 0.74], "b": [0.69, 0.17, 0.30, 0.74]}
SRC = {"company": ("Company", BLUE), "erg": ("Evidence review group", AQUA), "committee": ("Committee", VIOLET)}

# ---------------- a: arm-level errors of appraisal predictions ----------------
ax = fig.add_axes(AX["a"])
rng = np.random.default_rng(1)
for i, side in enumerate(["control", "experimental"]):
    x = s[s.side == side]
    for j, (src, (lab, col)) in enumerate(SRC.items()):
        xs = x[x.source == src]
        xx = i + (j - 1) * 0.22 + rng.uniform(-0.05, 0.05, len(xs))
        ax.scatter(xx, xs.err_nice, s=10, color=col, lw=0.3, edgecolor="white", alpha=0.9, zorder=3)
    m = x.err_nice.mean()
    # trial-appraisal clustered CI as reported
    ci = {"control": (-6.1, -2.8), "experimental": (-5.1, 3.6)}[side]
    ax.plot([i - 0.42, i + 0.42], [m, m], color=INK, lw=1.0)
    ax.add_patch(plt.Rectangle((i - 0.42, ci[0]), 0.84, ci[1] - ci[0], color=GREY_L, alpha=0.6, lw=0, zorder=1))
    share = (x.err_nice < 0).mean()
    ax.text(i, 15.5, f"mean {m:+.1f} pp\n{share:.0%} below observed", ha="center", fontsize=5.8, color=INK, va="top")
ax.axhline(0, color=INK2, lw=0.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Control arm\n(24 predictions)", "Experimental arm\n(24 predictions)"])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.55, 1.55); ax.set_ylim(-16, 16)
ax.set_ylabel("Predicted − observed landmark\nsurvival (percentage points)")
hs = [Line2D([], [], marker="o", ls="", color=c, ms=4, label=l) for l, c in SRC.values()]
ax.legend(handles=hs, loc="lower center", ncol=3, fontsize=5.6, bbox_to_anchor=(0.5, -0.02), handletextpad=0.1)
panel(ax, "a", x=-0.17, y=1.0)
for side in ["control", "experimental"]:
    x = s[s.side == side]
    print(side, x.err_nice.mean(), (x.err_nice < 0).mean(), len(x), x.groupby("source").err_nice.agg(["mean", "count"]).round(1).to_dict())

# ---------------- b: survival benefit implied by the same model ----------------
ax = fig.add_axes(AX["b"])
# nice_landmarks.txt section C; labels give appraisal, source, submitted model and landmark
ben = pd.DataFrame([("TA581 company, 60 mo", "company", 3.955, 0.212), ("TA581 ERG, 60 mo", "erg", 7.755, 0.212),
                    ("TA600 company, 24 mo", "company", 17.869, 8.437),
                    ("TA650 company base case, 24 mo", "company", 4.832, 2.862),
                    ("TA650 company base case, 36 mo", "company", 9.500, 5.595),
                    ("TA650 company exponential, 24 mo", "company", 4.832, 2.862),
                    ("TA650 company exponential, 36 mo", "company", 9.600, 5.595),
                    ("TA650 company exponential, 60 mo", "company", 15.912, 8.669),
                    ("TA683 company, 60 mo", "company", 2.794, 6.469), ("TA683 ERG, 60 mo", "erg", -4.206, 6.469)],
                   columns=["ta", "src", "nice", "ours"])
ben = ben.sort_values("nice").reset_index(drop=True)
for i, r in ben.iterrows():
    ax.plot([r.nice, r.ours], [i, i], color=GREY_L, lw=0.8, zorder=1)
    ax.plot(r.nice, i, "o", color=SRC[r.src][1], ms=3.8, mec="white", mew=0.4, zorder=3)
    ax.plot(r.ours, i, "D", color=INK, ms=3.0, mfc="white", mew=0.7, zorder=3)
ax.axvline(0, color=INK2, lw=0.5)
ax.axvline(ben.nice.mean(), color=BLUE, lw=0.7, ls=(0, (3, 1.5)))
ax.axvline(ben.ours.mean(), color=INK, lw=0.7, ls=(0, (1, 1.2)))
ax.text(ben.nice.mean() + 0.3, 9.75, f"Appraisal mean\n+{ben.nice.mean():.1f} pp", fontsize=5.5, color=BLUE, va="bottom")
ax.text(ben.ours.mean() - 0.3, 9.75, f"LIFT mean\n+{ben.ours.mean():.1f} pp", fontsize=5.5, color=INK, va="bottom", ha="right")
ax.set_yticks(range(len(ben))); ax.set_yticklabels(ben.ta, fontsize=5.4)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Error of the landmark survival benefit\n(percentage points)")
ax.set_xlim(-6, 20); ax.set_ylim(-0.7, len(ben) + 0.9)
ax.spines["left"].set_visible(False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="Appraisal prediction"),
                   Line2D([], [], marker="D", ls="", color=INK, mfc="white", ms=3.4, label="LIFT")],
          loc="center right", fontsize=5.6, bbox_to_anchor=(1.0, 0.42))
panel(ax, "b", x=-0.62, y=1.0)

save(fig, "fig5_appraisals")
