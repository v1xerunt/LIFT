"""Robustness of the E3 headline on the final data (2026-11-22), trial-cluster bootstrap throughout.

(a) Pairs whose early or late curves carry no automatic QC flag (curves.csv qc_flag: weak axis calibration, curve vs
    at-risk inconsistency, few events for the drop, ...), i.e. meta.qc == False, vs all pairs.
(b) IO / non-IO strata: gain MAE and signed bias of the gain with trial-cluster CIs (impact.py reports pair-level
    DerSimonian-Laird CIs for the strata).
Writes results/robustness_final.txt.

python src/robustness_final.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_real import is_io

METHODS = ["ours_unk", "survextrap", "spline_rel_aic", "std_avg", "std_aic", "spline_aic", "mixcure_aic", "survivalpfn"]
B = 4000


def load(tag="syn_v4"):
    r = pd.read_csv(ROOT / f"results/real_pairs_{tag}_rows.csv")
    m = pd.read_csv(ROOT / f"results/real_pairs_{tag}_meta.csv")
    r = r[r.method.isin(METHODS)].merge(m[["id", "trial", "drug_class", "qc"]], on="id")
    r["err"] = r.d_est - r.d_true
    r["io"] = r.drug_class.map(is_io)
    return r


def cluster_boot(trial_of_row, mats, rng):
    """trial-cluster bootstrap: mats = dict name -> (rows x k) array; returns dict name -> (B x k) column means"""
    trials = np.unique(trial_of_row); idx = {t: np.where(trial_of_row == t)[0] for t in trials}
    out = {k: [] for k in mats}
    for _ in range(B):
        rows = np.concatenate([idx[t] for t in rng.choice(trials, len(trials))])
        for k, M in mats.items(): out[k].append(np.nanmean(M[rows], axis=0))
    return {k: np.array(v) for k, v in out.items()}


def ci(a): return np.nanpercentile(a, 2.5, axis=0), np.nanpercentile(a, 97.5, axis=0)


def mae_table(r, rng, label):
    ids = set.intersection(*[set(r[r.method == mm].id) for mm in METHODS])   # pairs with every method available
    r = r[r.id.isin(ids)]
    E = r.pivot_table(index="id", columns="method", values="err", aggfunc="first")[METHODS]
    T = r.pivot_table(index="id", columns="method", values="d_true", aggfunc="first")[METHODS]
    D = r.pivot_table(index="id", columns="method", values="d_est", aggfunc="first")[METHODS]
    tr = r.drop_duplicates("id").set_index("id").loc[E.index, "trial"].values
    A = E.abs().values; MC = ((D.values >= 3) != (T.values >= 3)).astype(float)
    bs = cluster_boot(tr, {"A": A, "MC": MC}, rng)
    out = [f"{label}: {len(E)} pairs from {len(set(tr))} trials"]
    pt = A.mean(0); lo, hi = ci(bs["A"]); red = 1 - bs["A"][:, [0]] / bs["A"]; rlo, rhi = ci(red)
    for k, mm in enumerate(METHODS):
        line = f"   {mm:15s} MAE {pt[k]:.2f} ({lo[k]:.2f}-{hi[k]:.2f})"
        if k: line += f" | ours relative reduction {100 * (1 - pt[0] / pt[k]):.0f}% ({100 * rlo[k]:.0f} to {100 * rhi[k]:.0f}%)"
        out.append(line)
    pm = MC.mean(0); mlo, mhi = ci(bs["MC"])
    out.append("   misclassified (gain >= 3 mo): " + "; ".join(f"{mm} {100 * pm[k]:.0f}% ({100 * mlo[k]:.0f}-{100 * mhi[k]:.0f})" for k, mm in enumerate(METHODS[:5])))
    return out


def strata(r, rng):
    out = ["(b) IO / non-IO strata, trial-cluster bootstrap 95% CI (gain MAE | signed bias of the gain, months)"]
    for io, name in ((True, "IO"), (False, "non-IO")):
        x = r[r.io == io]
        E = x.pivot_table(index="id", columns="method", values="err", aggfunc="first")[METHODS[:5]]
        tr = x.drop_duplicates("id").set_index("id").loc[E.index, "trial"].values
        bs = cluster_boot(tr, {"A": E.abs().values, "S": E.values}, rng)
        alo, ahi = ci(bs["A"]); slo, shi = ci(bs["S"])
        out.append(f"  {name}: {len(E)} pairs from {len(set(tr))} trials")
        for k, mm in enumerate(METHODS[:5]):
            out.append(f"     {mm:15s} MAE {np.nanmean(E.abs().values[:, k]):.2f} ({alo[k]:.2f}-{ahi[k]:.2f}) | bias {np.nanmean(E.values[:, k]):+.2f} ({slo[k]:+.2f} to {shi[k]:+.2f})")
    return out


def main():
    rng = np.random.default_rng(2026)
    r = load()
    lines = ["E3 robustness on the final data (trial-cluster bootstrap, B=%d)" % B, ""]
    lines += mae_table(r, rng, "(a0) all pairs")
    lines += [""] + mae_table(r[~r.qc.astype(bool)], rng, "(a1) pairs without any QC-flagged curve")
    lines += [""] + strata(r, rng)
    txt = "\n".join(lines); print(txt)
    (ROOT / "results/robustness_final.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
