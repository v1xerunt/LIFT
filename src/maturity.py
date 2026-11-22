"""M3: when are early data reliable enough?  M4: how do estimates converge as data mature?

Uses the final E3 per-pair results (results/real_pairs_syn_v4_rows.csv / _meta.csv) and recomputes the maturity
of each pair's input cut: event fraction, maximum follow-up, extrapolation multiple (tau / input follow-up).

python src/maturity.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_real import build_items, pair_id

METHODS = {"std_aic": "standard parametric (AIC)", "survextrap": "survextrap", "spline_rel_aic": "relative-survival spline",
           "ours_unk": "ours"}


def main():
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    pairs, _ = build_items(cv, np.random.default_rng(0))
    m = pd.DataFrame([dict(id=pair_id(p), trial=p["trial"], early=p["early_cut"], late=p["late_cut"],
                           ev_frac=p["df"].event.mean(), fu=p["fu_early"], tau=p["tau"], ratio=p["tau"] / p["fu_early"],
                           io="IO" in str(p["drug_class"])) for p in pairs])
    r = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv")
    r = r[r.method.isin(METHODS)].drop(columns=[c for c in ("tau", "trial") if c in r.columns]).merge(m, on="id")
    r["abs_err"] = (r.d_est - r.d_true).abs()
    r["rel_err"] = r.abs_err / r.d_true.abs().clip(lower=1.0)
    r["big"] = r.rel_err > 0.2
    pd.set_option("display.width", 220)
    print(f"{m.shape[0]} pairs; event fraction median {m.ev_frac.median():.2f}; extrapolation multiple median {m.ratio.median():.2f}")
    # M3 by extrapolation multiple
    r["ratio_bin"] = pd.cut(r.ratio, [0, 1.5, 2.5, 99], labels=["<=1.5x", "1.5-2.5x", ">2.5x"])
    r["ev_bin"] = pd.cut(r.ev_frac, [0, 0.4, 0.55, 1], labels=["<40% events", "40-55%", ">55%"])
    for by in ("ratio_bin", "ev_bin"):
        t = r.pivot_table(index=by, columns="method", values="big", aggfunc="mean", observed=True)[list(METHODS)]
        t2 = r.pivot_table(index=by, columns="method", values="abs_err", aggfunc="median", observed=True)[list(METHODS)]
        n = r[r.method == "ours_unk"].groupby(by, observed=True).size()
        print(f"\nM3 share of pairs with error > 20% of the true gain, by {by} (n pairs: {n.to_dict()})")
        print(t.rename(columns=METHODS).round(2).to_string())
        print("   median absolute error (months):"); print(t2.rename(columns=METHODS).round(2).to_string())
    r.to_csv(ROOT / "results/m3_maturity_rows.csv", index=False)
    # M4 convergence: trials with >= 3 cuts predicting the SAME final cut
    print("\nM4 convergence: error of the predicted gain for the final cut, by input cut (months)")
    last = m.groupby("trial").late.agg(lambda s: s.iloc[-1])
    for trial, g in r.groupby("trial"):
        gl = g[g.late == g.sort_values("tau").late.iloc[-1]]
        cuts = gl.drop_duplicates("early")
        if cuts.shape[0] < 2: continue
        print(f"  {trial}: true gain at tau={gl.tau.iloc[0]:.0f} mo = {gl.d_true.iloc[0]:.2f}")
        for e, ge in gl.sort_values("fu").groupby("early", sort=False):
            vals = {METHODS[k]: round(float(ge[ge.method == k].d_est.iloc[0] - ge[ge.method == k].d_true.iloc[0]), 2)
                    for k in METHODS if (ge.method == k).any()}
            print(f"     input {e:6s} (FU {ge.fu.iloc[0]:5.1f} mo, x{ge.ratio.iloc[0]:.1f}): {vals}")


if __name__ == "__main__":
    main()
