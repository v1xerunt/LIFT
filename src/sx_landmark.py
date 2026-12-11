"""survextrap at arm level (Fig. 2e / S2): S(t) from the seeded rerun (scripts/survextrap_bl_S.R -> results/sx_real_s)
on the same arm-landmark targets as landmark_e3.py, next to LIFT and the flexsurv methods.
Also checks that the rerun reproduces the original survextrap dRMST (results/sx_real) on the main E3 pairs.

python src/sx_landmark.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate
from evaluate import collect

rng = np.random.default_rng(5)


def boot(df, f, B=3000):
    ids = df.trial.unique(); G = {k: g for k, g in df.groupby("trial")}
    v = [f(pd.concat([G[k] for k in rng.choice(ids, len(ids))])) for _ in range(B)]
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def main():
    # 1. reproduction check of the RMST outputs
    r = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv")
    base = r[r.method == "ours_unk"].set_index("id")
    evaluate.BASE = ["survextrap"]
    new = pd.DataFrame(collect(list(base.index), base.tau.values, base[["c_true", "t_true"]].values, None,
                               ROOT / "results/sx_real_s", "x", base[["sd_c", "sd_t"]].values))
    old = r[r.method == "survextrap"]
    m = old.merge(new, on="id", suffixes=("_old", "_new"))
    print(f"1. survextrap rerun vs original, {len(m)} main E3 pairs")
    print(f"   dRMST MAE original {np.mean(np.abs(m.d_est_old - m.d_true_old)):.3f} | rerun {np.mean(np.abs(m.d_est_new - m.d_true_new)):.3f}")
    print(f"   |rerun - original| dRMST: median {np.median(np.abs(m.d_est_new - m.d_est_old)):.3f}, max {np.max(np.abs(m.d_est_new - m.d_est_old)):.3f} months; "
          f"arm RMST: median {np.median(np.abs(np.r_[m.c_est_new - m.c_est_old, m.t_est_new - m.t_est_old])):.3f} months")

    # 2. arm-level landmark error
    lm = pd.read_csv(ROOT / "results/landmark_e3.csv")
    err = []
    for _, t in lm.iterrows():
        f = ROOT / "results/sx_real_s" / f"{t.id}.csv"
        if not f.exists(): err.append(np.nan); continue
        R = pd.read_csv(f); x = R[(R.stat == "S") & (R.arm == (0 if t.arm == "control" else 1))].sort_values("tau")
        err.append(100 * (float(np.interp(t.L, x.tau, x.est)) - t.obs) if len(x) else np.nan)
    lm["err_survextrap"] = err
    lm.to_csv(ROOT / "results/landmark_e3_sx.csv", index=False)
    cols = ["ours", "std_aic", "std_avg", "spline_rel_aic", "spline_aic", "mixcure_aic", "survextrap"]
    d = lm.dropna(subset=["err_survextrap"])
    print(f"\n2. Arm-level landmark survival error (pp), {len(d)} of {len(lm)} targets, {d.trial.nunique()} trials; MAE (95% CI), bias")
    d = d.assign(fu_bin=pd.cut(d.fu, [0, 20, 30, 300], labels=["FU<=20", "20-30", ">30"]))
    groups = [(f"L={l}", d[d.landmark == l]) for l in ("24", "36", "60", "tau")] + [("all", d)] + \
             [(str(v), g) for v, g in d.groupby("fu_bin", observed=True)] + [(a, g) for a, g in d.groupby("arm")]
    for lab, x in groups:
        out = []
        for c in cols:
            y = x.dropna(subset=[f"err_{c}"]); lo, hi = boot(y, lambda z: z[f"err_{c}"].abs().mean())
            out.append(f"{c} {y[f'err_{c}'].abs().mean():.1f} ({lo:.1f}-{hi:.1f}) {y[f'err_{c}'].mean():+.1f}")
        print(f"   {lab:13s} n={len(x):3d} | " + " | ".join(out))


if __name__ == "__main__":
    main()
