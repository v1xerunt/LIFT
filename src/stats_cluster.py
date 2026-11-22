"""Trial-clustered inference for the headline results (pairs / arm-pairs within a trial are not independent).

1. E3 accuracy: MAE per method and the relative reduction of ours vs each baseline, trial-cluster bootstrap CI.
2. Finding A: mean signed error of the gain, trial-cluster bootstrap CI.
3. Decision impact: misclassification (gain >= 3 mo), error > 20% of true gain, undervalued > 20%.
4. Finding B: early-minus-late survival at the shared window end, trial-cluster bootstrap CI.
5. M1 mechanism: arm-specific late/early hazard ratios (crossover vs not), to locate the source of apparent waning.
6. M2 sensitivity: SMR at years 3-6 under background mortality x0.8 / x1.2.

python src/stats_cluster.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
rng = np.random.default_rng(2026)
B = 4000
BASE = ["spline_rel_aic", "survextrap", "std_avg", "std_aic", "spline_aic", "mixcure_aic", "survivalpfn"]


def cluster_boot(df, cl, stat):
    """percentile CI of stat(df) resampling clusters with replacement."""
    ids = df[cl].unique(); groups = {k: g for k, g in df.groupby(cl)}
    vals = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids), replace=True)
        vals.append(stat(pd.concat([groups[k] for k in pick])))
    vals = np.array(vals, float)
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)


def main():
    r = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv")
    meta = pd.read_csv(ROOT / "results/real_pairs_syn_v4_meta.csv")[["id", "trial", "drug_class"]]
    r = r.drop(columns=[c for c in ("trial", "drug_class") if c in r.columns]).merge(meta, on="id")
    r["err"] = r.d_est - r.d_true; r["ae"] = r.err.abs()
    w = r.pivot_table(index=["id", "trial"], columns="method", values="err").reset_index()
    print(f"E3: {w.shape[0]} pairs from {w.trial.nunique()} trials")
    print("\n1. MAE (months) and relative reduction of ours vs baseline, trial-cluster bootstrap 95% CI")
    m_ours = w["ours_unk"].abs().mean()
    print(f"   ours: {m_ours:.3f} {cluster_boot(w, 'trial', lambda d: d['ours_unk'].abs().mean())}")
    for b in BASE:
        if b not in w: continue
        ww = w.dropna(subset=[b, "ours_unk"])
        red = lambda d: 1 - d["ours_unk"].abs().mean() / d[b].abs().mean()
        lo, hi = cluster_boot(ww, "trial", red)
        print(f"   {b:15s} MAE {ww[b].abs().mean():.3f}; reduction {100 * red(ww):.0f}% (95% CI {100 * lo:.0f} to {100 * hi:.0f}%)")
    print("\n2. Finding A: mean signed error of the gain (months), trial-cluster bootstrap 95% CI")
    for k in ["ours_unk", "spline_rel_aic", "survextrap", "std_avg", "std_aic"]:
        lo, hi = cluster_boot(w, "trial", lambda d: d[k].mean())
        print(f"   {k:15s} {w[k].mean():+.2f} ({lo:+.2f} to {hi:+.2f})")
    print("\n3. Decision impact, trial-cluster bootstrap 95% CI")
    t = r.pivot_table(index=["id", "trial"], columns="method", values="d_est").reset_index()
    truth = r.groupby("id").d_true.first(); t["truth"] = t.id.map(truth)
    for k in ["ours_unk", "spline_rel_aic", "survextrap", "std_avg", "std_aic"]:
        f1 = lambda d: ((d[k] >= 3) != (d.truth >= 3)).mean()
        f2 = lambda d: (((d[k] - d.truth).abs() > 0.2 * d.truth.abs()) & (d.truth.abs() > 0.5)).mean()
        f3 = lambda d: (((d[k] - d.truth) / d.truth.where(d.truth.abs() > 0.5)) < -0.2).mean()
        out = []
        for f in (f1, f2, f3):
            lo, hi = cluster_boot(t, "trial", f); out.append(f"{100 * f(t):.0f}% ({100 * lo:.0f}-{100 * hi:.0f})")
        print(f"   {k:15s} misclass(>=3mo) {out[0]} | error>20% {out[1]} | undervalued>20% {out[2]}")
    print("\n4. Finding B: S_early - S_late at window end (percentage points), trial-cluster bootstrap")
    cc = pd.read_csv(ROOT / "results/crosscut.csv"); cc = cc[~cc.qc_flag]
    lo, hi = cluster_boot(cc, "trial", lambda d: d.D_end.mean())
    print(f"   mean {100 * cc.D_end.mean():+.2f} pp ({100 * lo:+.2f} to {100 * hi:+.2f}); {len(cc)} arm-pairs, {cc.trial.nunique()} trials; "
          f"trials with mean D<0: {(cc.groupby('trial').D_end.mean() < 0).mean():.2f}")
    print("\n5. M1 mechanism: arm-specific late (>=24 mo) / early (0-12 mo) hazard ratio, IO comparisons")
    hr = pd.read_csv(ROOT / "results/m1_piecewise_hr.csv")
    st = pd.read_csv(ROOT / "data/real/subsequent_therapy.csv"); st["trial"] = st.trial.str.replace("_", " ")
    xo = st.groupby("trial").crossover_permitted.apply(lambda s: (s.astype(str).str.lower() == "yes").any())
    from mechanisms import comparisons, events_pt
    comps = [c for c in comparisons() if c["io"]]
    rows = []
    for c in comps:
        for arm, d in (("control", c["ctrl"]), ("experimental", c["trt"])):
            e1, p1 = events_pt(d, 0, 12); e2, p2 = events_pt(d, 24, 240)
            if min(e1, e2) < 5: continue
            if c["trial"] not in xo.index: continue          # crossover status not annotated (new NICE-frame trials)
            rows.append(dict(trial=c["trial"], arm=arm, xover=bool(xo.get(c["trial"], False)),
                             log_late_early=np.log((e2 / p2) / (e1 / p1)), v=1 / e1 + 1 / e2))
    a = pd.DataFrame(rows)
    from mechanisms import re_pool
    for x in (True, False):
        for arm in ("control", "experimental"):
            g = a[(a.xover == x) & (a.arm == arm)]; p = re_pool(g.log_late_early, g.v)
            print(f"   crossover={'yes' if x else 'no ':3s} {arm:12s}: late/early hazard {np.exp(p['est']):.2f} "
                  f"({np.exp(p['lo']):.2f}-{np.exp(p['hi']):.2f}) k={p['k']}")
    print("\n6. M2 sensitivity: IO experimental-arm SMR under background mortality x0.8 / x1.0 / x1.2")
    sm = pd.read_csv(ROOT / "results/m2_smr.csv"); g = sm[(sm.io) & (sm.arm == "experimental")]
    for y in (3, 4, 5, 6):
        x = g[g.year == y]
        if len(x) < 3: continue
        base = np.exp(re_pool(x.logsmr, x.v)["est"])
        print(f"   year {y}: SMR {base / 0.8:.1f} / {base:.1f} / {base / 1.2:.1f}  (k={len(x)})")


if __name__ == "__main__":
    main()
