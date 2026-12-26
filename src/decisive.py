"""Decisive comparisons (beyond 'a few points better').

D1  Oracle test: for each real pair, the error of the BEST of ~17 standard candidate models chosen with hindsight
    (knowing the truth) -- unattainable in practice -- vs our single automatic prediction; plus the spread of the
    candidate models' predictions (the model-choice space committees argue over).
D2  Decision-grade probabilities: P(true gain >= 3 months) and P(true gain >= half the estimated gain) from each
    method's predictive distribution (normal approximation from the reported 95% interval, applied identically to
    all methods); Brier score, calibration slope, coverage of 50/80/95% intervals.
D3  Follow-up saved: error vs extrapolation multiple for each method; the extrapolation multiple at which current
    methods reach the error our method attains, converted to months of additional follow-up.

python src/decisive.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
rng = np.random.default_rng(7)
CUR = ["std_aic", "std_avg", "spline_rel_aic", "survextrap"]


def boot_trial(df, f, B=3000):
    ids = df.trial.unique(); G = {k: g for k, g in df.groupby("trial")}
    v = [f(pd.concat([G[k] for k in rng.choice(ids, len(ids))])) for _ in range(B)]
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def main():
    rows = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv")
    meta = pd.read_csv(ROOT / "results/real_pairs_syn_v4_meta.csv")
    rows = rows.drop(columns=[c for c in ("trial", "tau") if c in rows.columns]).merge(meta[["id", "trial", "tau", "fu_early", "ratio"]], on="id")
    truth = rows.groupby("id").d_true.first()
    # Saved intervals include the sampling SD of the observed gain. Early and later cuts share patients, so that noise is
    # already part of the forecast error and is removed here before intervals are scored.
    z = 1.96 * np.hypot(rows.sd_c, rows.sd_t)
    lo = rows.d_est - np.sqrt(((rows.d_est - rows.d_lo) ** 2 - z ** 2).clip(lower=0))
    hi = rows.d_est + np.sqrt(((rows.d_hi - rows.d_est) ** 2 - z ** 2).clip(lower=0))
    rows["d_lo"], rows["d_hi"] = lo, hi
    # ---------------- D1 oracle ----------------
    cand_rows = []
    for pid in truth.index:
        f = ROOT / "results/r_real" / f"{pid}.csv"
        if not f.exists(): continue
        r = pd.read_csv(f); tau = rows[rows.id == pid].tau.iloc[0]
        r = r[(r.stat == "dRMST") & (r.arm == 9) & r.method.str.contains(":")]          # individual candidate models
        for m, g in r.groupby("method"):
            g = g.sort_values("tau"); cand_rows.append(dict(id=pid, model=m, d_est=float(np.interp(tau, g.tau, g.est))))
    sx = ROOT / "results/sx_real"
    for pid in truth.index:
        f = sx / f"{pid}.csv"
        if f.exists():
            r = pd.read_csv(f); r = r[(r.stat == "dRMST") & (r.arm == 9)].sort_values("tau"); tau = rows[rows.id == pid].tau.iloc[0]
            cand_rows.append(dict(id=pid, model="survextrap", d_est=float(np.interp(tau, r.tau, r.est))))
    C = pd.DataFrame(cand_rows); C["err"] = (C.d_est - C.id.map(truth)).abs()
    o = C.groupby("id").agg(oracle=("err", "min"), n_cand=("model", "nunique"), spread=("d_est", lambda s: s.max() - s.min()),
                            median_cand=("err", "median"))
    ours = rows[rows.method == "ours_unk"].set_index("id")
    o = o.join(ours[["d_est", "trial"]]); o["ours"] = (o.d_est - truth.reindex(o.index)).abs()
    o["ours_beats_oracle"] = o.ours <= o.oracle
    o["true_gain"] = truth.reindex(o.index); o = o.reset_index()
    print(f"D1 oracle test ({len(o)} pairs, median {o.n_cand.median():.0f} candidate models per pair)")
    print(f"   MAE: hindsight-best candidate (oracle) {o.oracle.mean():.3f} | median candidate {o.median_cand.mean():.3f} | ours {o.ours.mean():.3f}")
    print(f"   ours <= oracle in {100 * o.ours_beats_oracle.mean():.0f}% of pairs; trial-cluster CI of (ours - oracle) MAE: "
          f"{o.ours.mean() - o.oracle.mean():+.3f} {tuple(np.round(boot_trial(o, lambda d: d.ours.mean() - d.oracle.mean()), 3))}")
    print(f"   spread of candidate-model gains (max - min): median {o.spread.median():.1f} months, "
          f"{100 * (o.spread > o.true_gain.abs()).mean():.0f}% of pairs wider than the true gain itself")
    o.to_csv(ROOT / "results/d1_oracle.csv", index=False)
    # ---------------- D2 calibration of decision probabilities ----------------
    print("\nD2 decision-grade probabilities (normal approx. from each method's 95% interval)")
    W = rows[rows.method.isin(CUR + ["ours_unk"])].copy()
    W["sd"] = (W.d_hi - W.d_lo) / 3.92
    for thr_name, thr in (("gain >= 3 months", lambda d: 3.0), ("gain >= 6 months", lambda d: 6.0)):
        print(f"   event: true {thr_name}")
        for m, g in W.groupby("method"):
            p = 1 - norm.cdf(thr(g), g.d_est, g.sd.clip(lower=1e-6)); y = (g.d_true >= thr(g)).astype(float)
            brier = np.mean((p - y) ** 2)
            base = np.mean((y.mean() - y) ** 2)
            print(f"      {m:15s} Brier {brier:.3f} (skill vs prevalence {1 - brier / base:+.2f})")
    print("   central-interval coverage (nominal 50% / 80% / 95%)")
    for m, g in W.groupby("method"):
        z = (g.d_true - g.d_est) / g.sd.clip(lower=1e-6)
        cov = [np.mean(np.abs(z) <= norm.ppf(0.5 + q / 2)) for q in (0.5, 0.8, 0.95)]
        print(f"      {m:15s} {cov[0]:.2f} / {cov[1]:.2f} / {cov[2]:.2f}   median 95% width {(g.d_hi - g.d_lo).median():.1f}")
    # ---------------- D3 follow-up saved ----------------
    print("\nD3 error vs extrapolation multiple (log-log regression of |error| on tau/FU), equivalent follow-up")
    R = rows[rows.method.isin(CUR + ["ours_unk"])].copy(); R["ae"] = (R.d_est - R.d_true).abs()
    fits = {}
    for m, g in R.groupby("method"):
        x = np.log(g.ratio); y = np.log(g.ae.clip(lower=0.05))
        b1, b0 = np.polyfit(x, y, 1); fits[m] = (b0, b1)
        print(f"      {m:15s} |err| ~ ratio^{b1:.2f} (at ratio 1.5: {np.exp(b0 + b1 * np.log(1.5)):.2f} mo; at 3: {np.exp(b0 + b1 * np.log(3)):.2f} mo)")
    b0o, b1o = fits["ours_unk"]
    for r_o in (2.0, 3.0):
        target = np.exp(b0o + b1o * np.log(r_o))
        for m in CUR:
            b0, b1 = fits[m]
            if b1 <= 0: continue
            r_c = np.exp((np.log(target) - b0) / b1)
            # same horizon tau: FU needed = tau / r_c vs tau / r_o; express per 10 years of horizon
            tau = 120.0
            print(f"      ours at {r_o:.0f}x ({tau / r_o:.0f} mo FU for a 10-y horizon) ~ {m} at {r_c:.2f}x -> "
                  f"{tau / r_c - tau / r_o:+.0f} months of extra follow-up needed by {m}")

    # 95% CI (trial-cluster bootstrap) of the extra follow-up when LIFT has 40 months for a 10-year horizon
    G = {m: {t: x[["ratio", "ae"]].values for t, x in R[R.method == m].groupby("trial")} for m in CUR + ["ours_unk"]}
    ids = R.trial.unique()

    def extra(ts, m, fu=40.0, tau=120.0):
        k = [np.polyfit(np.log(a[:, 0]), np.log(a[:, 1].clip(0.05)), 1)
             for a in (np.vstack([G[q][t] for t in ts if t in G[q]]) for q in ("ours_unk", m))]
        return tau / np.exp((np.polyval(k[0], np.log(tau / fu)) - k[1][1]) / k[1][0]) - fu if k[1][0] > 0 else np.nan
    for m in CUR:
        v = [extra(rng.choice(ids, len(ids)), m) for _ in range(1000)]
        print(f"      extra follow-up {m:15s} {extra(ids, m):.0f} months ({np.nanpercentile(v, 2.5):.0f} to {np.nanpercentile(v, 97.5):.0f})")


if __name__ == "__main__":
    main()
