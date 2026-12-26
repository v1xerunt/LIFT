"""Shared helpers: per-pair rows, trial-cluster bootstrap, decision metrics and survival curves of the comparators.

Pairs, truth, observation-noise widening and trial clustering are those of stats_cluster.py:
truth and sampling SDs come from results/real_pairs_syn_v4_rows.csv, intervals from evaluate.collect (widened by the
sampling SD of the later-cut RMST), and every CI is a percentile trial-cluster bootstrap with 4,000 draws.
One set of resampling weights is shared by all methods of a table, so paired differences use the same draws.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

B = 4000
LIFT = "ours_unk"
# (label, method) of the comparators
CMP = [("survextrap", "survextrap"), ("relative-survival spline", "spline_rel_aic"), ("parametric, AIC-weighted average", "std_avg"),
       ("parametric, AIC", "std_aic"), ("RP spline, AIC", "spline_aic"), ("mixture cure, AIC", "mixcure_aic")]
SINGLE = [s for _, s in CMP]
S_DIR = {"survextrap": "sx_real_s"}                                                  # S(t) of the comparators; others: r_real
LABEL = {LIFT: "LIFT", **{s: l for l, s in CMP}}
S_CACHE = {}


def load_rows():
    """per-pair rows of LIFT and the comparators (official intervals), plus the pair metadata."""
    r = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv")
    meta = pd.read_csv(ROOT / "results/real_pairs_syn_v4_meta.csv")
    r = r.drop(columns=[c for c in ("trial",) if c in r.columns]).merge(meta[["id", "trial", "fu_early", "ratio"]], on="id")
    base = r[r.method == LIFT].set_index("id").loc[meta.id]; ids = list(base.index)
    d = r
    # stop if the inputs are not the expected ones
    e = (d.d_est - d.d_true).abs().groupby(d.method).mean()
    assert len(ids) == 126 and meta.trial.nunique() == 72, (len(ids), meta.trial.nunique())
    for m, v in ((LIFT, 1.019), ("survextrap", 1.724), ("std_aic", 2.155)):
        assert abs(e[m] - v) < 0.001, (m, e[m], v)
    return d, meta


def wide(d, col, methods, ids):
    return d[d.method.isin(methods)].pivot(index="id", columns="method", values=col).loc[ids]


class Boot:
    """trial-cluster bootstrap weights: W (B, n) = how often each row's trial was drawn."""
    def __init__(self, trials, seed=2026, B=B):
        codes = pd.Series(np.asarray(trials)).astype("category").cat.codes.values; self.k = codes.max() + 1
        rng = np.random.default_rng(seed)
        cnt = np.stack([np.bincount(rng.integers(0, self.k, self.k), minlength=self.k) for _ in range(B)])
        self.W = cnt[:, codes].astype(np.float64); self.n = len(codes)

    def mean(self, x):
        x = np.asarray(x, float); ok = np.isfinite(x)
        return (self.W[:, ok] @ x[ok]) / self.W[:, ok].sum(1)

    def median(self, x):
        """median of each expanded resample (same definition as numpy: midpoint of the two central order statistics)."""
        x = np.asarray(x, float); o = np.argsort(x); xs = x[o]; c = np.cumsum(self.W[:, o], 1); N = c[:, -1]
        lo = (c > np.floor((N - 1) / 2)[:, None]).argmax(1); hi = (c > np.floor(N / 2)[:, None]).argmax(1)
        return 0.5 * (xs[lo] + xs[hi])


def ci(v): return tuple(np.nanpercentile(v, [2.5, 97.5]))


# ----------------------------------------------------------------- point metrics, definitions of impact.py / decisive.py
def decision_arrays(est, lo, hi, true):
    est, lo, hi, true = [np.asarray(a, float) for a in (est, lo, hi, true)]
    sd = np.clip((hi - lo) / 3.92, 1e-6, None); z = (true - est) / sd; big = np.abs(true) > 0.5
    a = dict(mae=np.abs(est - true), bias=est - true, misclass_3mo=((est >= 3) != (true >= 3)).astype(float),
             err_gt_20pct=((np.abs(est - true) > 0.2 * np.abs(true)) & big).astype(float),
             undervalued_gt_20pct=(big & ((est - true) / np.where(big, true, 1.0) < -0.2)).astype(float),
             coverage_50=(np.abs(z) <= norm.ppf(.75)).astype(float), coverage_80=(np.abs(z) <= norm.ppf(.90)).astype(float),
             coverage_95=(np.abs(z) <= norm.ppf(.975)).astype(float))
    for thr in (3.0, 6.0):
        a[f"brier_ge{thr:.0f}mo"] = (1 - norm.cdf(thr, est, sd) - (true >= thr)) ** 2
    return a, hi - lo


def decision_metrics(bt, est, lo, hi, true):
    """{metric: (point, bootstrap draws)}; skill = 1 - Brier / Brier of the prevalence forecast in the same (re)sample."""
    a, width = decision_arrays(est, lo, hi, true); out = {k: (np.nanmean(v), bt.mean(v)) for k, v in a.items()}
    for thr in (3, 6):
        y = (np.asarray(true) >= thr).astype(float); p, pb = y.mean(), bt.mean(y); br, bb = out[f"brier_ge{thr}mo"]
        out[f"brier_skill_ge{thr}mo"] = (1 - br / (p * (1 - p)), 1 - bb / np.where(pb * (1 - pb) > 0, pb * (1 - pb), np.nan))
    out["median_width_95"] = (np.median(width), bt.median(width))
    return out


# ----------------------------------------------------------------- survival curves
def s_curve(method, pid, arm):
    """point-estimate S(t) on months 0..240 of a comparator, None if not available."""
    f = ROOT / "results" / S_DIR.get(method, "r_real") / f"{pid}.csv"
    if f not in S_CACHE:
        if f.exists():
            R = pd.read_csv(f); R = R[R.stat == "S"]
            S_CACHE[f] = {k: np.interp(np.arange(241.0), g.sort_values("tau").tau, g.sort_values("tau").est) for k, g in R.groupby(["method", "arm"])}
        else: S_CACHE[f] = {}
    return S_CACHE[f].get((method, arm))


def rmst_grid(S, tau):
    """trapezoid RMST on the monthly grid up to tau (realdata.rmst_np), last axis = months 0..240."""
    S = np.asarray(S); n = S.shape[-1]; fr = np.clip(tau - np.arange(n - 1), 0, 1); w = np.zeros(n); w[1:] += fr / 2; w[:-1] += fr / 2
    return S @ w                                          # float64 weights: same value as the explicit trapezoid sum
