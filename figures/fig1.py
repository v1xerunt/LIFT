"""Figure 1: study design, the LIFT architecture and the map of validation analyses.

Drawn on a single canvas in millimetre coordinates, with small data axes placed on top.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from common import *

style()
sys.path.insert(0, str(ROOT / "src"))

W, H = 180, 214
fig = plt.figure(figsize=(W * MM, H * MM))
cv = fig.add_axes([0, 0, 1, 1])
cv.set_xlim(0, W); cv.set_ylim(0, H); cv.axis("off")

PANEL_BG = "#f4f4f2"
TRAIN = "#efedfb"       # violet tint for the training path
TRAIN_EC = VIOLET
BLUE_T = "#e8f0fa"


def A(x, y, w, h):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.patch.set_alpha(0)
    return ax


def rbox(x, y, w, h, fc="white", ec="none", lw=0.6, ls="-", r=1.6, z=1):
    cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))


def T(x, y, s, **k):
    k.setdefault("fontsize", 5.6); k.setdefault("color", INK); k.setdefault("zorder", 5)
    return cv.text(x, y, s, **k)


def arrow(x0, y0, x1, y1, col=GREY, lw=0.8, ls="-", rad=0.0, ms=6):
    cv.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, mutation_scale=ms, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))


def header(y, letter, title):
    T(4.0, y, letter, fontsize=9, fontweight="bold", va="center")
    T(9.0, y, title, fontsize=7.4, fontweight="bold", va="center")


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def thin(ax):
    ax.tick_params(labelsize=4.4, length=1.2, pad=0.8, width=0.4)
    for s in ["left", "bottom"]:
        ax.spines[s].set_linewidth(0.4)


# band geometry
rbox(1.5, 151, W - 3, 61.5, fc=PANEL_BG, r=2.2, z=0)
rbox(1.5, 78, W - 3, 70.5, fc=PANEL_BG, r=2.2, z=0)
rbox(1.5, 1.5, W - 3, 74, fc=PANEL_BG, r=2.2, z=0)

# =====================================================================================
# a  Study design
# =====================================================================================
header(208.5, "a", "Study design")

# headline numbers
T(5, 202.5, "NICE appraisals of solid-tumour\ndrugs, 2015–2025", fontsize=5.8, color=INK2, va="top", linespacing=1.25)
T(5, 195.2, "forecasts made from an earlier data\ncut and scored against a later one", fontsize=5.4,
  color=BLUE, va="top", style="italic", linespacing=1.25)
stats = [("251", "appraisals"), ("123", "pivotal trials"), ("637", "survival curves"),
         ("72", "trials with forecast tests"), ("126", "forecast tests"), ("46%", "immune checkpoint\ninhibitor trials")]
for i, (v, lab) in enumerate(stats):
    xx = 5 + (i % 2) * 20
    yy = 184.5 - (i // 2) * 11.2
    T(xx, yy, v, fontsize=11, fontweight="bold", va="baseline")
    T(xx, yy - 1.6, lab, fontsize=5.2, color=INK2, va="top", linespacing=1.15)

# CheckMate 9LA timeline: data cut lane + Kaplan-Meier curves
ipd = IPD / "checkmate9la"
arms = {"exp": ("early_nivolumab_plus_ipilimumab_with_chemother__pdf.csv", "late_nivo_ipi_chemo__pdf.csv", BLUE),
        "ctl": ("early_chemotherapy__pdf.csv", "late_chemo__pdf.csv", INK2)}
t_dec, tau, XMAX = 21.2, 75.0, 88
cuts = [(21.2, "2021"), (38.6, "2021"), (62.1, "2024"), (72.2, "2024"), (83.5, "2025")]
T(54, 206.5, "CheckMate 9LA, first-line non-small-cell lung cancer", fontsize=6.0, fontweight="bold", va="center")
lane = A(54, 194.5, 64, 8.5)
lane.set_xlim(0, XMAX); lane.set_ylim(0, 1); bare(lane)
lane.axhline(0.35, color=GREY_L, lw=0.6, zorder=0)
for k, (fu, yr) in enumerate(cuts):
    first = k == 0
    lane.plot(fu, 0.35, "o", ms=4.2 if first else 3.4, color=BLUE if first else "white",
              mec=BLUE if first else GREY, mew=0.8, zorder=3)
    lane.text(fu, 0.72, yr, ha="center", va="center", fontsize=4.8, color=BLUE if first else INK2)
lane.text(-1, 0.35, "Published\ndata cuts", ha="right", va="center", fontsize=4.8, color=INK2, linespacing=1.1)
lane.text(t_dec + 2.2, 0.02, "used at the NICE appraisal", fontsize=4.6, color=BLUE, va="center")

ax = A(54, 157, 64, 35)
ax.axvspan(t_dec, XMAX, color="#e6e5e1", lw=0, zorder=0)
for k, (fe, fl, col) in arms.items():
    de, dl = pd.read_csv(ipd / fe), pd.read_csv(ipd / fl)
    t, s = km(dl.time.values, dl.event.values)
    ax.step(t, s, where="post", color=col, lw=0.8, alpha=0.5, ls=(0, (2.4, 1.2)))
    t, s = km(de.time.values, de.event.values)
    t = np.append(t, de.time.max()); s = np.append(s, s[-1])
    ax.step(t, s, where="post", color=col, lw=1.3)
ax.axvline(t_dec, color=BLUE, lw=0.6)
ax.axvline(tau, color=INK2, lw=0.5, ls=":")
ax.text(t_dec + 1.5, 0.95, "Later data, hidden from every method", fontsize=4.9, color=INK2, va="top")
ax.text(tau - 0.8, 0.80, "Evaluation\nhorizon", fontsize=4.7, color=INK2, va="top", ha="right", linespacing=1.1)
ax.text(t_dec - 1, 0.03, "Input", fontsize=4.9, color=BLUE, ha="right", va="bottom", fontweight="bold")
ax.text(40, 0.33, "Nivolumab + ipilimumab\n+ chemotherapy", color=BLUE, fontsize=4.9, linespacing=1.1)
ax.text(40, 0.035, "Chemotherapy", color=INK2, fontsize=4.9)
ax.set_xlim(0, XMAX); ax.set_ylim(0, 1)
ax.set_xticks([0, 12, 24, 36, 48, 60, 72, 84]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("Months since randomization", fontsize=5.4, labelpad=1.5)
ax.set_ylabel("Overall survival", fontsize=5.4, labelpad=1.5)
thin(ax); ax.tick_params(labelsize=4.8)

# forecasts from the first data cut
r = pd.read_csv(RES / "real_pairs_syn_v4_rows.csv")
pid = "CheckMate-9LA-NIVO-IPI-chemo-vs-Chemo-early-late"
order = ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "spline_aic", "std_aic", "survivalpfn", "mixcure_aic"]
xr = r[(r.id == pid)].set_index("method")
truth = xr.loc["ours_unk", "d_true"]
T(126, 206.5, "Forecast gain from the 21-month data cut", fontsize=6.0, fontweight="bold", va="center")
ax = A(153, 165, 24, 37)
LO, HI = -11, 15
for i, m in enumerate(order):
    e, lo, hi = xr.loc[m, ["d_est", "d_lo", "d_hi"]]
    col = BLUE if m == "ours_unk" else GREY
    y = len(order) - 1 - i
    ax.plot([max(lo, LO), min(hi, HI)], [y, y], color=col, lw=1.0 if m == "ours_unk" else 0.6)
    ax.plot(e, y, "o", ms=3.8 if m == "ours_unk" else 2.8, color=col, mec="white", mew=0.4, zorder=3)
    for edge, d in ((hi, 1), (lo, -1)):
        if (d == 1 and edge > HI) or (d == -1 and edge < LO):
            xe = HI if d == 1 else LO
            ax.annotate("", xy=(xe + 0.6 * d, y), xytext=(xe - 0.6 * d, y),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.5, mutation_scale=4))
ax.axvline(truth, color=INK, lw=0.6, ls=(0, (2.5, 1.2)))
ax.text(truth - 0.6, len(order) - 0.35, f"Observed {truth:.1f}", fontsize=4.7, va="bottom", ha="right", color=INK)
ax.axvline(0, color=GREY_L, lw=0.5, zorder=0)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([METHOD_LABEL[m] for m in order][::-1], fontsize=5.0)
for tl in ax.get_yticklabels():
    if tl.get_text() == "LIFT":
        tl.set_color(BLUE); tl.set_fontweight("bold")
ax.set_xlim(LO - 1, HI + 1); ax.set_xticks([-10, 0, 10])
ax.set_ylim(-0.7, len(order) + 0.5)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Months, with 95% interval", fontsize=5.2, labelpad=1.5)
thin(ax); ax.tick_params(axis="y", length=0, labelsize=5.0); ax.tick_params(axis="x", labelsize=4.8)

# =====================================================================================
# b  LIFT architecture
# =====================================================================================
header(144.5, "b", "LIFT, a forecaster trained only on simulated trials")
cv.plot([138, 143], [144.5, 144.5], color=GREY, lw=0.8)
T(144, 144.5, "forecasting", fontsize=4.9, color=INK2, va="center")
cv.plot([158, 163], [144.5, 144.5], color=VIOLET, lw=0.8, ls=(0, (2.5, 1.5)))
T(164, 144.5, "training only", fontsize=4.9, color=INK2, va="center")

# --- forecasting input: a real trial ---
rbox(4, 115.5, 52, 24.5, fc="white", ec=GREY_L, lw=0.5)
T(6, 137.6, "A new trial at its data cut", fontsize=6.0, fontweight="bold", va="center")
T(7.5, 133.4, "Both arms to the data cut", fontsize=4.8, color=INK2, va="center")
T(33.5, 133.4, "Matched population mortality", fontsize=4.8, color=INK2, va="center")
ax = A(8, 118.5, 21, 13)
for k, (fe, fl, col) in arms.items():
    de = pd.read_csv(ipd / fe)
    t, s = km(de.time.values, de.event.values)
    ax.step(t, s, where="post", color=col, lw=0.9)
ax.set_xlim(0, 24); ax.set_ylim(0, 1); ax.set_xticks([0, 12, 24]); ax.set_yticks([0, 1]); thin(ax)
ax = A(35, 118.5, 18, 13)
tm = np.arange(0, 241)
age0 = 64
h_bg = np.exp(-10.3 + 0.093 * (age0 + tm / 12))
ax.plot(tm, h_bg, color=AQUA, lw=0.9)
ax.set_yscale("log"); ax.set_xlim(0, 240); ax.set_xticks([0, 120, 240]); ax.set_yticks([]); ax.minorticks_off()
thin(ax)
ax.text(238, h_bg[5], "UK life tables\nby age and sex", fontsize=4.3, color=AQUA, ha="right", va="bottom",
        linespacing=1.05)

# --- training input: the simulator ---
rbox(4, 80.5, 52, 32, fc=TRAIN, ec="none")
T(6, 110.1, "Training on simulated trials", fontsize=6.0, fontweight="bold", va="center")
T(6, 106.6, "a simulator of two-arm trials encodes how\ncancer survival curves behave", fontsize=4.8,
  color=INK2, va="top", linespacing=1.15)
tt = np.linspace(0, 60, 200)
icons = [("Prognostic\nsubgroups", 6.5, 95.0), ("Cured\nfraction", 21.0, 95.0),
         ("Delayed or\nwaning effect", 6.5, 85.0), ("Survivors'\nbackground risk", 21.0, 85.0)]
for k, (lab, x0, y0) in enumerate(icons):
    ia = A(x0, y0, 11, 5.0); bare(ia)
    ia.spines["left"].set_visible(True); ia.spines["bottom"].set_visible(True)
    for s in ["left", "bottom"]:
        ia.spines[s].set_linewidth(0.4); ia.spines[s].set_color(GREY)
    if k == 0:
        for sc_, col in ((5, VIOLET), (18, "#8f83e4"), (60, "#bdb5f0")):
            ia.plot(tt, np.exp(-tt / sc_), color=col, lw=0.8)
    elif k == 1:
        ia.plot(tt, 0.3 + 0.7 * np.exp(-tt / 8), color=VIOLET, lw=0.9)
    elif k == 2:
        hr = 1 - 0.45 * (1 - np.exp(-tt / 3)) + 0.25 * np.clip((tt - 25) / 35, 0, 1)
        ia.plot(tt, hr, color=VIOLET, lw=0.9); ia.axhline(1, color=GREY, lw=0.4, ls=":")
        ia.set_ylim(0.4, 1.1)
    else:
        ia.plot(tt, np.exp(0.045 * tt), color=VIOLET, lw=0.9)
    ia.set_xlim(0, 60)
    T(x0, y0 - 0.6, lab, fontsize=4.3, color=INK2, va="top", linespacing=1.05)
# prior draws
import torch
from sim import sample_lam, sample_scenarios, arm_survival
g = torch.Generator().manual_seed(3)
B = 24
lam = sample_lam(B, "cpu", g)
sc = sample_scenarios(B, "cpu", g, lam=lam)
tq = torch.arange(0, 120.25, 0.5)
S, Sx, Sbg = arm_survival(sc, tq)
ax = A(37.5, 85, 16.5, 14)
for b in range(B):
    ax.plot(tq.numpy(), S[b, 1].numpy(), color=VIOLET, lw=0.4, alpha=0.6)
ax.set_xlim(0, 120); ax.set_ylim(0, 1); ax.set_xticks([0, 60, 120]); ax.set_yticks([0, 1]); thin(ax)
T(45.7, 100.8, "about 10 million\nsimulated trials", fontsize=4.6, color=VIOLET, ha="center", va="bottom",
  linespacing=1.1, fontweight="bold")

# --- tokens ---
T(61, 140.0, "Monthly tokens", fontsize=6.0, fontweight="bold", va="center")
T(61, 136.6, "life-table entries of both arms\nfor each month up to the data cut", fontsize=4.8, color=INK2,
  va="top", linespacing=1.15)
rows = [BLUE] * 3 + [GREY] * 3 + [AQUA]
ncol, cw, rh = 10, 2.25, 2.55
gx, gy = 66.4, 107.5
rng = np.random.default_rng(4)
for j in range(ncol):
    for i, col in enumerate(rows):
        a_ = 0.25 + 0.65 * rng.random()
        cv.add_patch(Rectangle((gx + j * cw, gy + (len(rows) - 1 - i) * rh), cw * 0.86, rh * 0.84, fc=col,
                               alpha=a_, lw=0, zorder=3))
# trial-level token
cv.add_patch(Rectangle((62.3, gy), cw * 0.86, len(rows) * rh - rh * 0.16, fc=VIOLET, alpha=0.55, lw=0, zorder=3))
cv.add_patch(Rectangle((62.3, gy), cw * 0.86, len(rows) * rh - rh * 0.16, fc="none", ec=VIOLET, lw=0.4,
                       hatch="//////", zorder=3))
plt.rcParams["hatch.linewidth"] = 0.3
T(gx, gy - 1.6, "month 1", fontsize=4.4, color=INK2, va="center")
T(gx + ncol * cw - 0.3, gy - 1.6, "data cut", fontsize=4.4, color=INK2, va="center", ha="right")
for lab, col, yy in [("experimental arm", BLUE, 101.6), ("control arm", GREY, 98.6), ("population mortality, time",
                                                                                         AQUA, 95.6),
                     ("trial token, age and arm sizes", VIOLET, 92.6)]:
    cv.add_patch(Rectangle((62.3, yy - 0.9), 1.8, 1.8, fc=col, alpha=0.75, lw=0, zorder=3))
    T(65.2, yy, lab, fontsize=4.6, color=INK2, va="center")

# arrows into the tokens
arrow(56.3, 127.5, 61.6, 121.0, col=GREY, lw=0.8)
arrow(56.3, 99.0, 61.6, 111.0, col=VIOLET, lw=0.8, ls=(0, (2.5, 1.5)))

# --- transformer encoder ---
EX0, EX1 = 91.5, 119.0
rbox(EX0, 95.0, EX1 - EX0, 43.5, fc="white", ec=GREY, lw=0.5, ls=(0, (3, 2)))
T((EX0 + EX1) / 2, 136.2, "Transformer encoder", fontsize=6.0, fontweight="bold", ha="center", va="center")
CX = 103.0                                   # centre line of the block
LN_FC, LN_EC = "#f1f1ef", GREY


def sub(y0, y1, text, fc, ec, col, fs=4.8, bold=False, x0=95.5, x1=110.5, ha="center"):
    rbox(x0, y0, x1 - x0, y1 - y0, fc=fc, ec=ec, lw=0.45, r=0.7, z=5)
    xt = (x0 + x1) / 2 if ha == "center" else x0 + 0.9
    T(xt, (y0 + y1) / 2, text, fontsize=fs, ha=ha, va="center", color=col, zorder=6, linespacing=1.0,
      fontweight="bold" if bold else None)


def vline(y0, y1, col=INK2, lw=0.5):
    cv.plot([CX, CX], [y0, y1], color=col, lw=lw, zorder=4, solid_capstyle="butt")


def oplus(y):
    cv.add_patch(Circle((CX, y), 0.95, fc="white", ec=INK2, lw=0.5, zorder=6))
    cv.plot([CX - 0.6, CX + 0.6], [y, y], color=INK2, lw=0.5, zorder=7)
    cv.plot([CX, CX], [y - 0.6, y + 0.6], color=INK2, lw=0.5, zorder=7)


def residual(y_from, y_to, xr):
    cv.plot([CX, xr, xr, CX - 0.95], [y_from, y_from, y_to, y_to], color=INK2, lw=0.45, zorder=4)
    cv.annotate("", xy=(CX - 0.95, y_to), xytext=(CX - 2.0, y_to), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.45, mutation_scale=3.5, shrinkA=0, shrinkB=0))


# token embedding
sub(99.6, 103.2, "Token embedding", BLUE_T, BLUE, BLUE, fs=4.7)
vline(103.2, 105.4)
# stacked layers (two shadow cards suggest depth)
for off, a in ((1.4, 0.35), (0.7, 0.6)):
    rbox(93.6 + off, 105.4 + off, 19.0, 25.0, fc="white", ec=BLUE, lw=0.4, r=1.0, z=2)
    cv.patches[-1].set_alpha(a)
rbox(93.6, 105.4, 19.0, 25.0, fc="white", ec=BLUE, lw=0.6, r=1.0, z=3)
vline(105.4, 106.6)
sub(106.6, 108.6, "Layer norm", LN_FC, LN_EC, INK2, fs=4.2)
vline(108.6, 109.6)
sub(109.6, 114.6, "Multi-head\nself-attention", BLUE_T, BLUE, BLUE, fs=4.5, ha="left")
# eight-head glyph: small attention maps
rg_h = np.random.default_rng(5)
for h in range(2):
    for i in range(4):
        for j in range(4):
            v = rg_h.random() * (0.4 if i != j else 1.0) + (0.25 if j <= i else 0.0)
            cv.add_patch(Rectangle((105.7 + h * 2.1 + j * 0.45, 113.3 - i * 0.45), 0.4, 0.4, fc=BLUE,
                                   alpha=min(0.15 + 0.7 * v, 0.95), lw=0, zorder=6))
vline(114.6, 115.55)
oplus(116.5)
residual(105.95, 116.5, 94.5)
vline(117.45, 118.4)
sub(118.4, 120.4, "Layer norm", LN_FC, LN_EC, INK2, fs=4.2)
vline(120.4, 121.4)
sub(121.4, 125.4, "Feed-forward", BLUE_T, BLUE, BLUE, fs=4.6)
vline(125.4, 126.35)
oplus(127.3)
residual(117.95, 127.3, 95.1)
vline(128.25, 130.9)
# layer bracket
cv.plot([114.4, 115.2, 115.2, 114.4], [130.4, 130.4, 105.4, 105.4], color=INK2, lw=0.5, zorder=4)
T(115.7, 117.9, "×6", fontsize=5.8, color=INK2, va="center", fontweight="bold")
# summary token out of the top
cv.add_patch(Rectangle((CX - 1.0, 130.9), 2.0, 2.0, fc=BLUE, lw=0, zorder=6))
T(CX + 1.8, 131.9, "summary token", fontsize=4.3, color=INK2, va="center")
T((EX0 + EX1) / 2, 97.0, "8 heads, width 256", fontsize=4.4, color=INK2, ha="center", va="center")
# tokens enter the embedding
arrow(90.0, 107.0, 95.4, 101.4, col=GREY)

# --- generator ---
rbox(121.0, 110.5, 15.5, 13, fc=BLUE_T, ec=BLUE, lw=0.5, r=1.2)
T(128.75, 118.9, "Generator", fontsize=5.6, fontweight="bold", ha="center", va="center", color=BLUE)
T(128.75, 114.5, "one forecast per\nrandom draw", fontsize=4.4, ha="center", va="center", color=INK2,
  linespacing=1.05)
cv.annotate("", xy=(124.0, 123.6), xytext=(104.4, 133.9), zorder=4,
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0,
                            connectionstyle="angle,angleA=0,angleB=90,rad=2"))
# random vector
for k in range(4):
    cv.add_patch(Rectangle((124.75 + k * 2.0, 104.6), 1.7, 1.7, fc=GREY_L, ec=GREY, lw=0.3, zorder=3))
T(128.75, 102.6, "random vector", fontsize=4.6, color=INK2, ha="center", va="center")
arrow(128.75, 106.5, 128.75, 110.4, col=GREY, lw=0.6, ms=4.5)

# --- outputs ---
T(141.5, 140.0, "Excess hazard", fontsize=5.6, fontweight="bold", va="center")
T(141.5, 136.9, "both arms, 26 knots", fontsize=4.6, color=INK2, va="center")
knots = np.array([0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 30, 36, 42, 48, 60, 72, 84, 96, 120, 150, 180, 210, 240])
rg = np.random.default_rng(11)
ax = A(142, 117, 15, 17)
for m in range(14):
    for col, base, dec in ((BLUE, 0.05, 11), (GREY, 0.075, 9)):
        a1 = base * np.exp(rg.normal(0, 0.15))
        tail = 0.006 * np.exp(rg.normal(0, 0.7)) if col == BLUE else 0.012 * np.exp(rg.normal(0, 0.5))
        lh = np.log(a1 * np.exp(-knots / (dec * np.exp(rg.normal(0, 0.15)))) + tail * np.exp(-knots / 120))
        ax.plot(knots, np.exp(lh), color=col, lw=0.35, alpha=0.55)
ax.set_yscale("log"); ax.set_xlim(0, 240); ax.set_xticks([0, 120, 240]); ax.set_yticks([]); ax.minorticks_off()
thin(ax)
ax.set_xlabel("Months", fontsize=4.4, labelpad=0.8)
arrow(137.0, 116.5, 141.6, 121.0, col=GREY)

# plus population hazard
cv.add_patch(Circle((160.0, 125.5), 1.7, fc="white", ec=AQUA, lw=0.7, zorder=4))
T(160.0, 125.55, "+", fontsize=7, color=AQUA, ha="center", va="center", fontweight="bold")
T(160.0, 128.0, "population\nhazard", fontsize=4.2, color=AQUA, ha="center", va="bottom", linespacing=1.05)
arrow(157.6, 125.5, 158.2, 125.5, col=GREY, lw=0.6, ms=4)

T(163.2, 140.0, "Survival", fontsize=5.6, fontweight="bold", va="center")
T(163.2, 136.9, "joint samples", fontsize=4.6, color=INK2, va="center")
ax = A(164, 117, 13, 17)
mt = np.arange(0, 121)
for m in range(14):
    for col, base, dec, cure in ((BLUE, 0.05, 11, 0.25), (GREY, 0.075, 9, 0.12)):
        c = np.clip(cure + rg.normal(0, 0.04), 0.02, 0.6)
        d = dec * np.exp(rg.normal(0, 0.12))
        s = (c + (1 - c) * np.exp(-mt / d)) * np.exp(-np.cumsum(np.exp(-10.3 + 0.093 * (64 + mt / 12))))
        ax.plot(mt, s, color=col, lw=0.35, alpha=0.55)
ax.set_xlim(0, 120); ax.set_ylim(0, 1); ax.set_xticks([0, 60, 120]); ax.set_yticks([0, 1]); thin(ax)
ax.set_xlabel("Months", fontsize=4.4, labelpad=0.8)
arrow(161.7, 125.5, 163.9, 125.5, col=GREY, lw=0.6, ms=4)

# decision quantities
T(141.5, 108.0, "Gain and decision probabilities", fontsize=5.4, fontweight="bold", va="center")
ax = A(146, 95.5, 30, 9.5)
e, lo, hi = xr.loc["ours_unk", ["d_est", "d_lo", "d_hi"]]
sd = (hi - lo) / 3.92
xg = np.linspace(-8, 20, 400)
dens = np.exp(-0.5 * ((xg - e) / sd) ** 2)
ax.fill_between(xg, dens, color=BLUE_L, lw=0, alpha=0.55)
ax.fill_between(xg, dens, where=xg >= 3, color=BLUE, lw=0, alpha=0.75)
ax.plot(xg, dens, color=BLUE, lw=0.6)
ax.axvline(3, color=INK2, lw=0.5, ls=":")
ax.set_xlim(-8, 20); ax.set_ylim(0, 1.15); ax.set_yticks([]); ax.set_xticks([0, 3, 10, 20])
ax.spines["left"].set_visible(False); thin(ax)
ax.annotate("probability that\ngain ≥ 3 months", xy=(e + sd * 0.8, 0.45), xytext=(11.0, 0.78), fontsize=4.3,
            color=INK2, va="center", linespacing=1.05, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4))
ax.set_xlabel("Months", fontsize=4.4, labelpad=0.8)

# --- training signal ---
rbox(116.5, 81.5, 25, 12.5, fc=TRAIN, ec="none")
T(129.0, 90.8, "Proper scoring rules", fontsize=5.2, fontweight="bold", ha="center", va="center", color=VIOLET)
T(129.0, 86.2, "compare forecast samples\nwith the simulated future", fontsize=4.4, ha="center", va="center",
  color=INK2, linespacing=1.05)
arrow(56.2, 84.0, 116.4, 84.0, col=VIOLET, lw=0.7, ls=(0, (2.5, 1.5)))
T(86, 85.0, "simulated future of each trial", fontsize=4.5, color=VIOLET, ha="center", va="bottom")
arrow(150.0, 94.5, 141.6, 89.5, col=VIOLET, lw=0.7, ls=(0, (2.5, 1.5)), ms=4.5)
arrow(135.0, 94.2, 135.0, 110.4, col=VIOLET, lw=0.7, ls=(0, (2.5, 1.5)), ms=4.5)
arrow(118.5, 94.2, 114.5, 95.0, col=VIOLET, lw=0.7, ls=(0, (2.5, 1.5)), ms=4.5)

# =====================================================================================
# c  Validation and evaluation
# =====================================================================================
header(71.5, "c", "Validation and evaluation")
cw4 = (W - 8 - 3 * 2.5) / 4
cards = [("Forecast tests", "earlier data cut as input,\nlater data cut as the answer"),
         ("Seven comparator methods", "as used in NICE submissions,\n18 candidate models in all"),
         ("Simulated trials", "true long-term survival known,\nSupplementary Note 1"),
         ("Appraisal predictions", "company, review group and\ncommittee documents")]
for k, (ttl, sub) in enumerate(cards):
    x0 = 4 + k * (cw4 + 2.5)
    rbox(x0, 46.5, cw4, 20.5, fc="white", ec=GREY_L, lw=0.5)
    T(x0 + 2, 64.4, ttl, fontsize=6.0, fontweight="bold", va="center")
    T(x0 + 2, 61.4, sub, fontsize=4.8, color=INK2, va="top", linespacing=1.15)


def chip(x, y, s, fc=GREY_XL, col=INK2, w=None, bold=False):
    w = w or (0.86 * len(s) + 2.0)
    rbox(x, y, w, 3.6, fc=fc, ec="none", r=0.9, z=2)
    T(x + w / 2, y + 1.8, s, fontsize=4.6, color=col, ha="center", va="center", fontweight="bold" if bold else None)
    return x + w + 1.0


x0 = 4 + 2
rbox(x0, 49.5, 12.5, 3.6, fc=BLUE, r=0.6, z=2); T(x0 + 6.25, 51.3, "earlier cut", fontsize=4.6, color="white",
                                                    ha="center", va="center", fontweight="bold")
rbox(x0 + 12.8, 49.5, 22.5, 3.6, fc=GREY_L, r=0.6, z=2); T(x0 + 24.05, 51.3, "later cut, 126 tests", fontsize=4.6,
                                                             color=INK, ha="center", va="center")
x1 = 4 + cw4 + 2.5 + 2
xx = chip(x1, 53.6, "Parametric")
xx = chip(xx, 53.6, "Splines")
chip(xx, 53.6, "Relative survival")
xx = chip(x1, 49.2, "Cure models")
xx = chip(xx, 49.2, "survextrap")
chip(xx, 49.2, "SurvivalPFN")
x2 = 4 + 2 * (cw4 + 2.5) + 2
xx = chip(x2, 49.5, "300 held-out trials")
x3 = 4 + 3 * (cw4 + 2.5) + 2
xx = chip(x3, 49.5, "48 predictions")
chip(xx, 49.5, "12 appraisals")

# six result thumbnails
cw6 = (W - 8 - 5 * 2.2) / 6
thumbs = [("Accuracy", "error of the forecast\nsurvival gain", "Figure 2"),
          ("Decisions", "wrong side of a\n3-month threshold", "Figure 3"),
          ("Follow-up", "data needed for the\nsame accuracy", "Figure 3"),
          ("Effect over time", "hazard ratio of immune\ncheckpoint inhibitors", "Figure 4"),
          ("Long-term survivors", "mortality relative to\nthe population", "Figure 4"),
          ("Appraisals", "errors of NICE\npredictions by arm", "Figure 5")]
for k, (ttl, sub, tag) in enumerate(thumbs):
    x0 = 4 + k * (cw6 + 2.2)
    rbox(x0, 4, cw6, 40, fc="white", ec=GREY_L, lw=0.5)
    T(x0 + cw6 - 1.5, 41.6, tag, fontsize=4.6, color=INK2, ha="right", va="center", fontweight="bold")
    T(x0 + 1.8, 12.2, ttl, fontsize=6.0, fontweight="bold", va="center")
    T(x0 + 1.8, 9.6, sub, fontsize=4.7, color=INK2, va="top", linespacing=1.15)
    ax = A(x0 + 4.5, 18.5, cw6 - 7, 19)
    thin(ax); ax.tick_params(labelsize=4.2)
    if k == 0:
        mae = [0.95, 1.72, 1.94, 1.95, 2.11, 2.16, 2.16, 2.84]
        cols = [BLUE] + [GREY_L] * 7
        ax.barh(np.arange(8)[::-1], mae, color=cols, height=0.7, lw=0)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 3); ax.set_xticks([0, 1, 2, 3])
        ax.text(1.05, 7, "LIFT", fontsize=4.6, color=BLUE, va="center", fontweight="bold")
        ax.text(0.08, 3, "current methods", fontsize=4.4, color=INK, va="center")
        ax.set_xlabel("Months", fontsize=4.4, labelpad=0.8)
    elif k == 1:
        ax.bar([0], [11], color=BLUE, width=0.6, lw=0)
        ax.bar([1], [23], color=GREY_L, width=0.6, lw=0)
        ax.plot([1, 1], [21, 25], color=INK2, lw=0.6)
        ax.text(0, 12.5, "11%", ha="center", fontsize=4.8, color=BLUE, fontweight="bold")
        ax.text(1, 26.5, "21–25%", ha="center", fontsize=4.8, color=INK2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["LIFT", "current"], fontsize=4.6)
        ax.set_ylim(0, 32); ax.set_yticks([0, 10, 20, 30])
        ax.tick_params(axis="x", length=0)
    elif k == 2:
        fu = np.linspace(20, 90, 100)
        ax.plot(fu, 2.6 * (120 / fu) ** 0.9 / 2.6, color=BLUE, lw=0.9)
        ax.plot(fu, 4.1 * (120 / fu) ** 0.9 / 2.6, color=GREY, lw=0.9)
        yv = 2.6 * (120 / 40) ** 0.9 / 2.6
        x2_ = 120 / (yv * 2.6 / 4.1) ** (1 / 0.9)
        ax.annotate("", xy=(x2_, yv), xytext=(40, yv),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=4))
        ax.text((40 + x2_) / 2, yv + 0.25, "+24 months", fontsize=4.4, ha="center", va="bottom")
        ax.set_xlim(20, 90); ax.set_ylim(0, 5); ax.set_yticks([])
        ax.set_xticks([24, 48, 72])
        ax.set_xlabel("Follow-up (months)", fontsize=4.4, labelpad=0.8)
        ax.set_ylabel("Error", fontsize=4.4, labelpad=0.8)
    elif k == 3:
        v = [0.73, 0.70, 0.71, 0.79, 0.78, 0.77]
        ax.plot(range(6), v, "o-", color=BLUE, ms=2.0, lw=0.8)
        ax.axhline(1, color=INK2, lw=0.4)
        ax.set_ylim(0.55, 1.08); ax.set_yticks([0.6, 0.8, 1.0])
        ax.set_xticks([0, 5]); ax.set_xticklabels(["0–6", "60–120"], fontsize=4.2)
        ax.set_xlabel("Months", fontsize=4.4, labelpad=0.8)
    elif k == 4:
        smr = [32.4, 31.5, 22.7, 14.2, 9.6, 8.1]
        ax.plot(range(1, 7), smr, "o-", color=BLUE, ms=2.0, lw=0.8)
        ax.axhline(1, color=INK2, lw=0.4)
        ax.set_yscale("log"); ax.minorticks_off()
        ax.set_yticks([1, 10]); ax.set_yticklabels(["1", "10"]); ax.set_ylim(0.8, 50)
        ax.set_xticks([1, 3, 5]); ax.set_xlabel("Year", fontsize=4.4, labelpad=0.8)
        ax.text(5.2, 13, "9.6", fontsize=4.6, color=BLUE, fontweight="bold")
    else:
        n = pd.read_csv(RES / "nice_landmarks_scored.csv")
        s = n[(n.scored == True) & (n.adjusted == False)]
        rg2 = np.random.default_rng(2)
        for i, side in enumerate(["control", "experimental"]):
            e_ = s[s.side == side].err_nice.values
            ax.scatter(i + rg2.uniform(-0.18, 0.18, len(e_)), e_, s=2.5, color=[GREY, BLUE][i], lw=0, alpha=0.8)
            ax.plot([i - 0.3, i + 0.3], [e_.mean()] * 2, color=INK, lw=0.8)
        ax.axhline(0, color=INK2, lw=0.4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["control", "experimental"], fontsize=4.2)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, 1.6); ax.set_ylim(-16, 16); ax.set_yticks([-10, 0, 10])

save(fig, "fig1_overview")
