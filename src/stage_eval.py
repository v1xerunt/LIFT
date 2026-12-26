"""Results by disease stage: forecast error of the 126 forecast tests and standardized mortality ratios of ICI arms.

Stage is assigned from the indication of each trial (disease_map.setting) and written to data/real/trial_stage.csv.
Uses saved forecasts (results/real_pairs_syn_v4_*.csv) and results/m2_smr.csv (src/mechanisms.py); no GPU needed.

python src/stage_eval.py > results/stage_eval.log
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from disease_map import setting
from mechanisms import re_pool

STAGE_FIX = {"KEYNOTE-564": "non-metastatic"}          # adjuvant trial whose label names only the tumour
COMP = ["ours_unk", "survextrap", "std_avg", "std_aic"]


def main(B=4000):
    meta = pd.read_csv(ROOT / "results/real_pairs_syn_v4_meta.csv"); sm = pd.read_csv(ROOT / "results/m2_smr.csv")
    lab = pd.concat([sm[["trial", "cancer"]], meta[["trial", "cancer"]]]).drop_duplicates("trial").sort_values("trial")
    lab["stage"] = [STAGE_FIX.get(t, setting(c)) for t, c in zip(lab.trial, lab.cancer)]
    lab.to_csv(ROOT / "data/real/trial_stage.csv", index=False); st = lab.set_index("trial").stage

    r = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv"); r["ae"] = (r.d_est - r.d_true).abs()
    W = r.pivot_table(index="id", columns="method", values="ae").reindex(meta.id); W["trial"] = meta.trial.values
    g = np.random.default_rng(0)
    print("Forecast gain, mean absolute error (months), LIFT with 95% CI from a trial-level bootstrap")
    for s, d in W.groupby(W.trial.map(st)):
        gs = [x[COMP].values for _, x in d.groupby("trial")]; a = np.vstack(gs).mean(0); b = []
        for _ in range(B):
            m = np.vstack([gs[j] for j in g.integers(0, len(gs), len(gs))]).mean(0); b.append((m[0], 1 - m[0] / m[1]))
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        print(f"  {s:20s} {len(d)} tests, {len(gs)} trials | LIFT {a[0]:.2f} ({lo[0]:.2f}-{hi[0]:.2f}) | survextrap {a[1]:.2f} | "
              f"std_avg {a[2]:.2f} | std_aic {a[3]:.2f} | reduction vs survextrap {1 - a[0] / a[1]:.0%} ({lo[1]:.0%} to {hi[1]:.0%})")

    i = sm[sm.io & (sm.arm == "experimental")]
    groups = {"all": i, "outside melanoma": i[~i.cancer.str.contains("melanoma", case=False) | i.cancer.str.contains("uveal", case=False)],
              **{s: x for s, x in i.groupby(i.trial.map(st))}}
    print("\nStandardized mortality ratio of ICI arms by year since randomization")
    for s, d in groups.items():
        for y in (1, 3, 5, 6):
            h = d[d.year == y]; p = re_pool(h.logsmr, h.v)
            print(f"  {s:20s} year {y}: {np.exp(p['est']):.1f} ({np.exp(p['lo']):.1f}-{np.exp(p['hi']):.1f}), {len(h)} arms, {h.trial.nunique()} trials")


if __name__ == "__main__":
    main()
