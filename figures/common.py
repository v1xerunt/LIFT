"""Shared style, paths and helpers for the manuscript figures."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SUP = ROOT / "results" / "supporting"
DATA = ROOT / "data" / "real"
IPD = DATA
OUT = ROOT / "figures" / "out"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
FULL = 180 * MM
HALF = 88 * MM

# palette (validated: no orange / yellow)
BLUE = "#1c5cab"      # proposed method
BLUE_L = "#9ec5f4"
AQUA = "#12936a"
VIOLET = "#6250d6"
MAGENTA = "#c94f7c"
RED = "#c23b3b"
INK = "#1d1d1b"
INK2 = "#52514e"
GREY = "#9a9994"
GREY_L = "#d9d8d4"
GREY_XL = "#efeeeb"

METHOD_LABEL = {
    "ours_unk": "LIFT",
    "survextrap": "survextrap",
    "spline_rel_aic": "Relative-survival spline",
    "std_avg": "Parametric (averaged)",
    "spline_aic": "Royston–Parmar spline",
    "std_aic": "Parametric (AIC)",
    "mixcure_aic": "Mixture cure",
    "survivalpfn": "SurvivalPFN",
}
BASELINES = ["survextrap", "spline_rel_aic", "std_avg", "spline_aic", "std_aic", "mixcure_aic", "survivalpfn"]
METHOD_COLOR = {
    "ours_unk": BLUE, "std_aic": VIOLET, "survextrap": AQUA, "spline_rel_aic": MAGENTA,
    "std_avg": "#7a7974", "spline_aic": GREY, "mixcure_aic": GREY, "survivalpfn": GREY,
}


def style():
    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 6.5,
        "axes.titlesize": 7,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
        "lines.solid_capstyle": "round",
    })


def panel(ax, letter, x=-0.18, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def km(time, event):
    """Kaplan-Meier step function: returns (t, S)."""
    o = np.argsort(time)
    t, e = np.asarray(time)[o], np.asarray(event)[o]
    ut = np.unique(t)
    n = len(t)
    S, ts, ss = 1.0, [0.0], [1.0]
    i = 0
    for u in ut:
        d = ((t == u) & (e == 1)).sum()
        c = (t == u).sum()
        if d:
            S *= 1 - d / n
            ts.append(u); ss.append(S)
        n -= c
    return np.array(ts), np.array(ss)


def cluster_boot(df, stat, B=2000, seed=7, cluster="trial"):
    """trial-cluster bootstrap percentile CI of stat(df)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = np.array(list(groups))
    vals = []
    for _ in range(B):
        pick = rng.choice(keys, len(keys), replace=True)
        vals.append(stat(pd.concat([groups[k] for k in pick])))
    return np.percentile(vals, [2.5, 97.5])


def trial_of(pid, trials):
    for t in sorted(trials, key=len, reverse=True):
        if pid.startswith(t + "-"):
            return t
    return pid.split("-")[0]


def tumour_group(s):
    s = str(s).lower()
    rules = [
        ("Melanoma", ["melanoma"]),
        ("Lung", ["nsclc", "lung", "sclc", "mesothelioma"]),
        ("Kidney", ["rcc", "renal"]),
        ("Breast", ["breast", "mbc", "tnbc"]),
        ("Prostate", ["prostate", "crpc", "hspc", "cspc"]),
        ("Urothelial", ["urothelial"]),
        ("Gastrointestinal", ["oesophag", "esophag", "gastric", "gej", "colorectal", "mcrc", "crc", "hcc",
                              "hepato", "biliary", "cholangio", "pancrea"]),
        ("Gynaecological", ["ovarian", "cervical", "endometrial"]),
        ("Head and neck", ["hnscc", "head and neck"]),
    ]
    for g, keys in rules:
        if any(k in s for k in keys):
            return g
    return "Other"
