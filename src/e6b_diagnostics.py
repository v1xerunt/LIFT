"""E6b diagnostics (2026-11-22): where does our excess error against NICE appraisal predictions come from?

Input: results/nice_landmarks_scored.csv (src/nice_landmarks.py), data/real/curves.csv.
One row per scored target (TA x arm x landmark; genuine extrapolation, ITT estimand): NICE mean |error| over the
company / ERG / committee predictions of that target, our error, standard-method errors, input maturity.
Reports: per-target table; target-weighted and trial-equal-weighted MAE (trial-cluster bootstrap of ours - NICE);
excluding KEYNOTE-189/426; same-data vs less-data targets; post-hoc input-maturity sensitivity (input deaths < 20%).
Writes results/e6b_target_diagnostics.csv and results/e6b_diagnostics.txt.

python src/e6b_diagnostics.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def input_event_fraction():
    """min over arms of deaths / N in the cut each E6b case uses as input (nice_landmarks.CASES)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("nl", ROOT / "src/nice_landmarks.py"); nl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nl)
    cv = pd.read_csv(ROOT / "data/real/curves.csv"); out = {}
    for c in nl.CASES:
        if isinstance(c["inp"], tuple):
            fr = [pd.read_csv(ROOT / "data/real" / f).event.mean() for f in c["inp"]]
        else:
            g = cv[(cv.trial == c["trial"]) & (cv.cut == c["inp"])]
            g = g[g.comparison == g.comparison.iloc[0]]
            fr = list(g.events / g.n)
        out[c["ta"]] = float(min(fr))
    return out


def main():
    d = pd.read_csv(ROOT / "results/nice_landmarks_scored.csv")
    d = d[d.scored.astype(bool) & ~d.adjusted.astype(bool)]
    t = d.groupby(["ta", "trial", "io", "side", "landmark"]).agg(
        multiple=("multiple", "first"), ta_fu=("ta_fu", "first"), our_fu=("ours_input_fu", "first"), obs=("observed", "first"),
        ours=("ours", "first"), nice_mae=("err_nice", lambda z: z.abs().mean()), err_ours=("err_ours", "first"),
        err_std_avg=("err_std_avg", "first"), err_spl=("err_spline_rel_aic", "first")).reset_index()
    t["abs_ours"] = t.err_ours.abs(); t["abs_std"] = t.err_std_avg.abs(); t["excess"] = t.abs_ours - t.nice_mae
    evf = input_event_fraction(); t["input_event_frac"] = t.ta.map(evf)
    t = t.sort_values("excess", ascending=False)
    t.to_csv(ROOT / "results/e6b_target_diagnostics.csv", index=False)
    L = [f"E6b diagnostics: {len(t)} targets, {t.trial.nunique()} trials, {t.ta.nunique()} TAs (TRIAL-weighting below gives each trial equal weight)", ""]
    L.append(t[["ta", "trial", "side", "landmark", "ta_fu", "our_fu", "input_event_frac", "obs", "ours", "err_ours", "nice_mae", "err_std_avg", "excess"]]
             .round(2).to_string(index=False))
    L.append("\ntargets per trial: " + str(t.groupby("trial").size().sort_values(ascending=False).to_dict()))

    def summ(x, label):
        per = x.groupby("trial")[["abs_ours", "nice_mae", "abs_std"]].mean()
        rng = np.random.default_rng(0); tr = per.index.values
        bs = [per.loc[rng.choice(tr, len(tr))].mean() for _ in range(4000)]
        diff = np.array([b.abs_ours - b.nice_mae for b in bs])
        return (f"{label}: n={len(x)} targets / {len(per)} trials | target-weighted MAE ours {x.abs_ours.mean():.1f}, NICE {x.nice_mae.mean():.1f}, "
                f"std_avg {x.abs_std.mean():.1f} | trial-weighted ours {per.abs_ours.mean():.1f}, NICE {per.nice_mae.mean():.1f}, std_avg {per.abs_std.mean():.1f}; "
                f"ours - NICE (trial-weighted) {per.abs_ours.mean() - per.nice_mae.mean():+.1f} ({np.percentile(diff, 2.5):+.1f} to {np.percentile(diff, 97.5):+.1f})")
    L += ["", summ(t, "all targets"),
          summ(t[~t.trial.isin(["KEYNOTE-189", "KEYNOTE-426"])], "excluding KEYNOTE-189/426"),
          summ(t[t.our_fu >= t.ta_fu - 1], "same-data targets (our input FU >= appraisal FU - 1 mo)"),
          summ(t[t.our_fu < t.ta_fu - 1], "less-data targets"),
          summ(t[t.input_event_frac >= 0.20], "POST HOC: input deaths >= 20% in every arm")]
    for k in (2, 3):
        r = t.iloc[k:]
        L.append(f"dropping the {k} largest-excess targets: ours {r.abs_ours.mean():.1f}, NICE {r.nice_mae.mean():.1f}, std_avg {r.abs_std.mean():.1f}")
    txt = "\n".join(L); print(txt); (ROOT / "results/e6b_diagnostics.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
