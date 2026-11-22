"""Extended Data Fig. 1: construction of the evidence base (PRISMA-style flow), composition and reconstruction accuracy."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import *

style()
W, H = 180, 178
fig = plt.figure(figsize=(W * MM, H * MM))
cv = fig.add_axes([0, 0, 1, 1])
cv.set_xlim(0, W); cv.set_ylim(0, H); cv.axis("off")
PHASE = "#dbe7f6"
INC = "#e8f0fa"


def A(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def box(x, y, w, h, text, fc="white", ec=GREY, ls="-", fs=5.6, bold_first=False, ha="center"):
    cv.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec,
                                lw=0.6, ls=ls, zorder=2))
    lines = text.split("\n")
    if bold_first:
        top = lines[0]; rest = "\n".join(lines[1:])
        n = len(lines)
        lh = fs * 0.42
        y0 = y + (n - 1) * lh / 2
        xt = x + w / 2 if ha == "center" else x + 1.6
        cv.text(xt, y0, top, ha=ha, va="center", fontsize=fs, fontweight="bold", zorder=3)
        if rest:
            cv.text(xt, y0 - lh * 0.55, rest, ha=ha, va="top", fontsize=fs - 0.4, color=INK2, zorder=3,
                    linespacing=1.2)
    else:
        cv.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.2)


def down(x, y0, y1):
    cv.annotate("", xy=(x, y1), xytext=(x, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))


def side(x0, x1, y):
    cv.annotate("", xy=(x1, y), xytext=(x0, y), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))


def phase(y_top, y_bot, label):
    cv.add_patch(FancyBboxPatch((3.5, y_bot), 4.2, y_top - y_bot, boxstyle="round,pad=0,rounding_size=1.0",
                                fc=PHASE, ec="none", zorder=1))
    cv.text(5.6, (y_top + y_bot) / 2, label, rotation=90, ha="center", va="center", fontsize=5.6,
            fontweight="bold", color=BLUE)


# ---------------- a: trials ----------------
cv.text(2.5, 175, "a", fontsize=8.5, fontweight="bold", va="center")
cv.text(7.5, 175, "Trials", fontsize=6.8, fontweight="bold", va="center")
MX, MW = 11, 42            # main column
EX, EW = 60, 56            # exclusion column
lv = {1: 167, 2: 154, 3: 141, 4: 128, 5: 115, 6: 96, 7: 82, 8: 68}
BH = 8
main = {1: "NICE technology appraisals\nscreened (n = 851)",
        2: "Solid-tumour drug appraisals,\n2015–2025 (n = 254)",
        3: "Appraisals in the sampling\nframe (n = 251)",
        4: "Pivotal trials named in\nthese appraisals (n = 237)",
        5: "Randomized phase 3 or 2/3\ntrials of systemic drugs (n = 184)",
        6: "Trials included\n(n = 123, 637 survival curves)",
        7: "Trials with two or more\ndata cuts (n = 95)",
        8: "Trials with forecast tests\n(n = 72, 126 tests)"}
for k, t in main.items():
    inc = k >= 6
    box(MX, lv[k], MW, BH, t, fc=INC if inc else "white", ec=BLUE if inc else GREY, fs=5.6)
    if k < 8:
        down(MX + MW / 2, lv[k] - BH / 2, lv[k + 1] + BH / 2)
excl = {1: ("Excluded (n = 597)", "published before 2015, terminated, or not\nfor a solid-tumour indication", 8),
        2: ("Excluded (n = 3)", "not a systemic anticancer drug", 6),
        4: ("Excluded (n = 53)", "single-arm trial (33), indirect comparison only (9),\nrandomized phase 2 (8), "
                                 "not a systemic drug (3)", 8),
        5: ("Not included (n = 61)", "one data cut with follow-up below 48 months (47),\nno published intention-to-"
                                     "treat overall survival curve (11),\nnot randomized on full-text review (3)", 10.5),
        6: ("One long-term data cut only (n = 28)", "used in the long-term analyses", 6),
        7: ("No forecast test (n = 23)", "later data cut did not extend the evaluation\nhorizon by at least 6 months",
            8)}
for k, (t1, t2, h) in excl.items():
    ym = (lv[k] + lv[k + 1]) / 2
    side(MX + MW / 2, EX, ym)
    box(EX, ym, EW, h, t1 + "\n" + t2, fc="white", ec=GREY_L, fs=5.4, bold_first=True, ha="left")
# out-of-frame sensitivity set
box(EX, lv[6], EW, 6, "Eligible trials outside the frame (n = 10)\nsensitivity analyses only", fc="white",
    ec=GREY, ls=(0, (2.5, 1.5)), fs=5.4, bold_first=True, ha="left")
cv.annotate("", xy=(MX + MW, lv[6]), xytext=(EX, lv[6]), zorder=1,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6, ls=(0, (2.5, 1.5)), shrinkA=0, shrinkB=0))
phase(lv[1] + BH / 2 + 1, lv[3] - BH / 2 - 1, "Identification")
phase(lv[4] + BH / 2 + 1, lv[5] - BH / 2 - 1, "Screening")
phase(lv[6] + BH / 2 + 1, lv[8] - BH / 2 - 1, "Included")

# ---------------- b: appraisal predictions ----------------
cv.text(121.5, 175, "b", fontsize=8.5, fontweight="bold", va="center")
cv.text(126.5, 175, "Appraisal predictions", fontsize=6.8, fontweight="bold", va="center")
BX, BW = 124, 44
lb = {1: 166, 2: 147, 3: 120, 4: 88}
mb = {1: "Appraisal documents of trials in\nthe evidence base (n = 32 appraisals)",
      2: "Survival predictions extracted\n(n = 1,305)",
      3: "Predictions matched to a trial,\npopulation and arm (n = 316)",
      4: "Predictions scored (n = 48,\n12 appraisals, 11 trials)"}
for k, t in mb.items():
    inc = k == 4
    box(BX, lb[k], BW, BH, t, fc=INC if inc else "white", ec=BLUE if inc else GREY, fs=5.6)
    if k < 4:
        down(BX + BW / 2, lb[k] - BH / 2, lb[k + 1] + BH / 2)
for k, (t1, t2) in {2: ("Excluded (n = 989)", "not matched to the"+"\n"+"evidence base"),
                    3: ("Excluded (n = 268)", "within observed follow-up,\nno later observation, or\nadjusted for switching")}.items():
    ym = (lb[k] + lb[k + 1]) / 2
    h = 7.5 if k == 2 else 10.5
    xo = BX + BW / 2 + 3
    cv.plot([BX + BW / 2, xo], [ym, ym], color=INK2, lw=0.6, zorder=1)
    box(xo, ym, 178 - xo, h, t1 + "\n" + t2, fc="white", ec=GREY_L, fs=5.2, bold_first=True, ha="left")
cv.text(BX, 78, "Company submissions, evidence review group reports\nand committee documents. Predictions for the "
                "intention-\nto-treat population beyond the follow-up available to\nthe appraisal were compared "
                "with later observed data.", fontsize=5.0, color=INK2, va="top", linespacing=1.25)

# ---------------- c: composition ----------------
ax = A(22, 8, 50, 44)
cvs = pd.read_csv(DATA / "curves.csv")
ts = pd.read_csv(DATA / "trial_sets.csv")
mset = set(ts[ts.set == "main"].trial)
c = cvs[cvs.trial.isin(mset)].copy()
gtr = c.groupby("trial").agg(cancer=("cancer", "first"), cls=("drug_class", "first"))
gtr["grp"] = gtr.cancer.map(tumour_group)
gtr["ici"] = gtr.cls.astype(str).str.contains("IO")
tab = gtr.groupby(["grp", "ici"]).size().unstack(fill_value=0)
tab["tot"] = tab.sum(1)
tab = tab.sort_values("tot")
y = np.arange(len(tab))
ax.barh(y, tab[True], color=BLUE, height=0.66, lw=0, label="Immune checkpoint inhibitor")
ax.barh(y, tab[False], left=tab[True], color=GREY_L, height=0.66, lw=0, label="Other systemic therapy")
for yi, tot in zip(y, tab.tot):
    ax.text(tot + 0.6, yi, str(tot), va="center", fontsize=5.6)
ax.set_yticks(y); ax.set_yticklabels(tab.index, fontsize=5.8)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Trials")
ax.legend(loc="lower right", fontsize=5.4, handlelength=1, handleheight=0.8)
ax.set_xlim(0, tab.tot.max() + 5)
ax.text(-0.42, 1.06, "c", transform=ax.transAxes, fontsize=8.5, fontweight="bold")

# ---------------- d, e: reconstruction accuracy ----------------
q = pd.read_csv(DATA / "qc_facts.csv")
ax = A(95, 8, 36, 44)
lm = q[q.field.isin(["S12", "S24", "S36", "S48", "S60"])]
ax.plot([0, 1], [0, 1], color=GREY, lw=0.5, zorder=0)
ax.scatter(lm.reported, lm.reconstructed, s=4, color=BLUE, alpha=0.55, lw=0)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("Reported milestone survival"); ax.set_ylabel("Reconstructed")
d90 = np.percentile(lm["diff"].abs(), 90) * 100
ax.text(0.04, 0.96, f"{len(lm)} milestones (12–60 months)\n90% within {d90:.1f} percentage points",
        transform=ax.transAxes, va="top", fontsize=5.3, color=INK2)
ax.text(-0.3, 1.06, "d", transform=ax.transAxes, fontsize=8.5, fontweight="bold")

ax = A(141, 8, 36, 44)
md = q[q.field == "median_OS"].dropna(subset=["reported", "reconstructed"])
mx = np.nanmax(md[["reported", "reconstructed"]].values)
ax.plot([0, mx], [0, mx], color=GREY, lw=0.5, zorder=0)
ax.scatter(md.reported, md.reconstructed, s=4, color=BLUE, alpha=0.55, lw=0)
ax.set_xlim(0, mx * 1.03); ax.set_ylim(0, mx * 1.03)
ax.set_xlabel("Reported median survival (months)"); ax.set_ylabel("Reconstructed")
m90 = np.percentile(md["diff"].abs(), 90)
ax.text(0.04, 0.96, f"{len(md)} medians\n90% within {m90:.2f} months", transform=ax.transAxes, va="top",
        fontsize=5.3, color=INK2)
ax.text(-0.3, 1.06, "e", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
print("milestones", len(lm), d90, "medians", len(md), m90, "N exact", (q[q.field == "N"]["diff"] == 0).sum())

save(fig, "figED1_evidence_base")
