"""Single-arm vs joint two-arm baselines on the main E3 pairs, next to LIFT (reviewer question on fairness of the
comparison; user decision 2026-12-10/11: every baseline also fitted jointly, arm as covariate, no informative HR prior).

Joint fits:  scripts/joint_flex.R  -> results/joint_flex_real  (all flexsurv families; fsj_<family>_aic / _avg)
             scripts/joint_bl.R    -> results/joint_real       (sxj_vague = survextrap ~ arm, default priors; the HR-prior
                                                                variants sxj_hr / sxj_hr_ph are fitted there but not reported)
             scripts/pfn_joint.py  -> results/pfn_joint_real   (SurvivalPFN, both arms in one context, arm as covariate)
Single-arm:  results/real_pairs_syn_v4_rows.csv (dRMST, as in stats_cluster.py); S(t) from results/r_real, results/sx_real_s
             (seeded survextrap rerun; the original sx_real has no S), results/pfn_real.
Same pairs, truth, observation-noise widening and trial-cluster bootstrap as stats_cluster.py (section 1); arm-level
landmark targets as landmark_e3.py.

python src/joint_eval.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate
from evaluate import collect

# (label, single-arm method, joint method)
PAIRS = [("survextrap", "survextrap", "sxj_vague"),
         ("parametric, AIC", "std_aic", "fsj_std_aic"),
         ("parametric, AIC-weighted average", "std_avg", "fsj_std_avg"),
         ("RP spline, AIC", "spline_aic", "fsj_spline_aic"),
         ("relative-survival spline, AIC", "spline_rel_aic", "fsj_spline_rel_aic"),
         ("mixture cure, AIC", "mixcure_aic", "fsj_mixcure_aic"),
         ("non-mixture cure, AIC", "nmixcure_aic", "fsj_nmixcure_aic"),
         ("all families, AIC", "all_aic", "fsj_all_aic"),
         ("all families, AIC-weighted average", "all_avg", "fsj_all_avg"),
         ("SurvivalPFN", "survivalpfn", "survivalpfn_joint")]
JOINT_DIR = {"sxj_vague": "joint_real", "survivalpfn_joint": "pfn_joint_real"}       # others: joint_flex_real
S_DIR = {"survextrap": "sx_real_s", "survivalpfn": "pfn_real"}                      # single-arm S; others: r_real
B = 4000
rng = np.random.default_rng(11)


def cl_boot(trial, num, den=None):
    """trial-cluster bootstrap of sum(num)/sum(den) (den=1 -> mean); vectorised over trials."""
    t = pd.Series(trial).astype("category").cat.codes.values; k = t.max() + 1
    sn = np.bincount(t, num, k); sd = np.bincount(t, np.ones_like(num) if den is None else den, k)
    idx = rng.integers(0, k, size=(B, k))
    return np.nanpercentile(sn[idx].sum(1) / sd[idx].sum(1), [2.5, 97.5])


def red_boot(trial, a_ours, a_base):
    t = pd.Series(trial).astype("category").cat.codes.values; k = t.max() + 1
    so = np.bincount(t, a_ours, k); sb = np.bincount(t, a_base, k)
    idx = rng.integers(0, k, size=(B, k))
    return np.nanpercentile(1 - so[idx].sum(1) / sb[idx].sum(1), [2.5, 97.5])


def main():
    r = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv")
    meta = pd.read_csv(ROOT / "results/real_pairs_syn_v4_meta.csv")[["id", "trial", "fu_early"]]
    r = r.drop(columns=[c for c in ("trial",) if c in r.columns]).merge(meta, on="id")
    base = r[r.method == "ours_unk"].set_index("id"); ids = list(base.index)
    rows = [r[r.method.isin(["ours_unk"] + [s for _, s, _ in PAIRS])]]
    for _, _, jm in PAIRS:
        evaluate.BASE = [jm]
        rows.append(pd.DataFrame(collect(ids, base.tau.values, base[["c_true", "t_true"]].values, None,
                                         ROOT / "results" / JOINT_DIR.get(jm, "joint_flex_real"), "x",
                                         base[["sd_c", "sd_t"]].values)).merge(meta, on="id"))
    d = pd.concat(rows, ignore_index=True); d["ae"] = (d.d_est - d.d_true).abs()
    allm = ["ours_unk"] + [m for _, s, j in PAIRS for m in (s, j)]
    have = {m: set(d[d.method == m].id) for m in allm}
    common = set(ids).intersection(*have.values())
    print(f"E3 main pairs: {len(ids)} pairs / {meta[meta.id.isin(ids)].trial.nunique()} trials; common to all methods: {len(common)}")
    for m in allm:
        miss = sorted(set(ids) - have[m])
        if miss: print(f"   {m} missing: {', '.join(miss)}")

    # ---------- 1. dRMST ----------
    dc = d[d.id.isin(common)]; o = dc[dc.method == "ours_unk"].set_index("id")
    def line(m):
        x = dc[dc.method == m].set_index("id").loc[o.index]
        lo, hi = cl_boot(x.trial.values, x.ae.values)
        cov = ((x.d_lo <= x.d_true) & (x.d_true <= x.d_hi)).mean(); wid = (x.d_hi - x.d_lo).median()
        rel = pd.concat([(x.c_est - x.c_true).abs() / x.c_true, (x.t_est - x.t_true).abs() / x.t_true]).mean()
        if m == "ours_unk": red = "-"
        else:
            a, b = red_boot(x.trial.values, o.ae.values, x.ae.values); red = f"{100 * (1 - o.ae.mean() / x.ae.mean()):.0f}% ({100 * a:.0f} to {100 * b:.0f})"
        return f"{x.ae.mean():.2f} ({lo:.2f}-{hi:.2f}) | {red} | {(x.d_est - x.d_true).mean():+.2f} | {cov:.2f} | {wid:.1f} | {rel:.3f}"
    print(f"\n1. Benefit (dRMST, months), {len(common)} pairs / {dc.trial.nunique()} trials; trial-cluster bootstrap 95% CI")
    print("   columns: MAE (CI) | LIFT reduction (CI) | bias | coverage | median width | arm RMST relative error")
    print(f"   {'LIFT':36s} {line('ours_unk')}")
    for lab, s, j in PAIRS:
        print(f"   {lab + ', single-arm':36s} {line(s)}")
        print(f"   {lab + ', joint':36s} {line(j)}")
    print("\n   dRMST MAE by early-cut follow-up: single-arm / joint")
    dc = dc.assign(fu_bin=pd.cut(dc.fu_early, [0, 20, 30, 999], labels=["FU<=20", "20-30", ">30"]))
    for v, x in dc.groupby("fu_bin", observed=True):
        print(f"   {v:7s} n={x.id.nunique():3d} | LIFT {x[x.method == 'ours_unk'].ae.mean():.2f} | " +
              " | ".join(f"{s} {x[x.method == s].ae.mean():.2f}/{x[x.method == j].ae.mean():.2f}" for _, s, j in PAIRS))

    # ---------- 2. arm-level landmark ----------
    lm = pd.read_csv(ROOT / "results/landmark_e3.csv")[["id", "trial", "io", "arm", "landmark", "L", "fu", "obs", "err_ours"]]
    cache = {}
    def S_of(dirname, pid, m, arm):
        f = ROOT / "results" / dirname / f"{pid}.csv"
        if f not in cache: cache[f] = pd.read_csv(f) if f.exists() else None
        R = cache[f]
        if R is None: return None
        x = R[(R.method == m) & (R.stat == "S") & (R.arm == arm)].sort_values("tau")
        return x if len(x) else None
    for _, s, j in PAIRS:
        for m, dirname in ((s, S_DIR.get(s, "r_real")), (j, JOINT_DIR.get(j, "joint_flex_real"))):
            e = []
            for t in lm.itertuples():
                x = S_of(dirname, t.id, m, 0 if t.arm == "control" else 1)
                e.append(np.nan if x is None else 100 * (float(np.interp(t.L, x.tau, x.est)) - t.obs))
            lm[f"err_{m}"] = e
    lm.to_csv(ROOT / "results/joint_landmark.csv", index=False)
    cols = ["ours"] + [m for _, s, j in PAIRS for m in (s, j)]
    lmc = lm.dropna(subset=[f"err_{c}" for c in cols])
    print(f"\n2. Arm-level landmark survival error (pp): {len(lmc)} of {len(lm)} arm-landmark targets "
          f"({lmc.trial.nunique()} trials) where every method has S(t); MAE (95% CI) bias")
    lmc = lmc.assign(fu_bin=pd.cut(lmc.fu, [0, 20, 30, 300], labels=["FU<=20", "20-30", ">30"]))
    groups = [("all", lmc)] + [(f"L={l}", lmc[lmc.landmark == l]) for l in ("24", "36", "60", "tau")] + \
             [(str(v), g) for v, g in lmc.groupby("fu_bin", observed=True)] + [(a, g) for a, g in lmc.groupby("arm")]
    for lab, x in groups:
        print(f"   [{lab}] n={len(x)}")
        for c in cols:
            e = x[f"err_{c}"].values; lo, hi = cl_boot(x.trial.values, np.abs(e))
            print(f"      {c:20s} {np.abs(e).mean():5.1f} ({lo:.1f}-{hi:.1f}) {e.mean():+5.1f}")


if __name__ == "__main__":
    main()
