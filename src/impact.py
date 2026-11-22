"""Pre-registered phenomenon + impact analyses on real early -> later pairs (E3/E4).

Input: results/real_pairs_<tag>_rows.csv from run_real.py (one row per pair x method, with c/t/d estimates,
intervals and truth), and the pair metadata (drug class, extrapolation multiple).

A. Systematic bias (signed error) of each method, pooled by random effects, separately for IO and non-IO, and
   split into control / treatment arm; trend with the extrapolation multiple (tau / early follow-up).
B. Decision impact:
   - MAE / signed bias of the between-arm RMST gain (months);
   - NICE end-of-life style criterion: is the mean gain >= 3 months? share of pairs misclassified vs the truth;
   - share of pairs where |error| > 20% of the true gain;
   - value-based pricing at threshold: price ∝ estimated gain, so the over/under-valuation of a drug is
     (est - true) / true; report mean and the share over-/under-valued by > 20%.

python src/impact.py syn_v4
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
IO = ("IO", "IO+chemo", "IO+TKI")
CURRENT = ["std_aic", "std_avg", "spline_aic", "spline_rel_aic", "mixcure_aic", "nmixcure_aic", "survextrap", "all_aic", "all_avg"]


def re_mean(y, v):
    """DerSimonian-Laird random-effects mean, 95% CI, tau^2."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    if len(y) < 2: return np.nan, np.nan, np.nan, np.nan
    w = 1 / v; mf = (w * y).sum() / w.sum(); Q = (w * (y - mf) ** 2).sum()
    t2 = max(0, (Q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (v + t2); m = (wr * y).sum() / wr.sum(); se = np.sqrt(1 / wr.sum())
    return m, m - 1.96 * se, m + 1.96 * se, t2


def main(tag="syn_v4", subset="all"):
    """subset: all | conf (trials not in the frozen discovery set) | disc (discovery-set trials only)."""
    r = pd.read_csv(ROOT / f"results/real_pairs_{tag}_rows.csv")
    meta = pd.read_csv(ROOT / f"results/real_pairs_{tag}_meta.csv")       # id, drug_class, ratio, fu_early, tau
    if subset != "all":
        disc = set(pd.read_csv(ROOT / "results/discovery_real_pairs_meta.csv").trial)
        meta = meta[~meta.trial.isin(disc)] if subset == "conf" else meta[meta.trial.isin(disc)]
        print(f"subset={subset}: {len(meta)} pairs from {meta.trial.nunique()} trials")
    r = r.merge(meta, on="id", how="inner")
    r["io"] = r.drug_class.astype(str).str.contains("IO")
    r["d_err"] = r.d_est - r.d_true
    r["c_err"] = r.c_est - r.c_true; r["t_err"] = r.t_est - r.t_true
    # sampling variance of the truth (later KM) as the within-pair variance for pooling the signed error
    r["v_d"] = r.sd_c ** 2 + r.sd_t ** 2
    methods = [m for m in r.method.unique() if m in CURRENT or m.startswith("ours")]
    out = []
    for m in methods:
        g = r[r.method == m]
        for io, gg in [("all", g), ("IO", g[g.io]), ("non-IO", g[~g.io])]:
            if len(gg) == 0: continue
            mb, lo, hi, t2 = re_mean(gg.d_err, gg.v_d)
            mt = re_mean(gg.t_err, gg.sd_t ** 2)[0]; mc = re_mean(gg.c_err, gg.sd_c ** 2)[0]
            true_gain = gg.d_true
            mis_eol = ((gg.d_est >= 3) != (true_gain >= 3)).mean()
            big = ((gg.d_err.abs() > 0.2 * true_gain.abs()) & (true_gain.abs() > 0.5)).mean()
            val = (gg.d_est - true_gain) / true_gain.where(true_gain.abs() > 0.5)
            out.append(dict(method=m, group=io, n=len(gg), mae_gain=gg.d_err.abs().mean(), bias_gain=mb, bias_lo=lo, bias_hi=hi,
                            bias_trt_arm=mt, bias_ctrl_arm=mc, share_underestimated=(gg.d_err < 0).mean(),
                            eol3_misclassified=mis_eol, err_gt_20pct=big,
                            undervalued_gt20=(val < -0.2).mean(), overvalued_gt20=(val > 0.2).mean(),
                            mean_rel_valuation_err=val.mean()))
    res = pd.DataFrame(out)
    res.to_csv(ROOT / f"results/impact_{tag}_{subset}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string())
    # trend of signed error with extrapolation multiple (current practice pooled vs ours)
    r["ratio_bin"] = pd.cut(r.ratio, [0, 1.5, 2.5, 4, 99], labels=["<1.5x", "1.5-2.5x", "2.5-4x", ">4x"])
    tr = r[r.method.isin(["std_aic", "spline_aic", "survextrap", "ours_gb_cls_cal"])].pivot_table(
        index=["io", "ratio_bin"], columns="method", values="d_err", aggfunc="mean", observed=True)
    print("\nmean signed error of the gain by extrapolation multiple:\n", tr.round(2).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
