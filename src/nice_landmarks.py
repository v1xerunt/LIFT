"""E6b: NICE appraisal landmark OS predictions vs later observed survival of the same trial arm, head-to-head with
our model and the standard methods fitted to (at most) the same data.

data/nice/landmarks.csv (verbatim values from the appraisal documents; see data/nice/README.md) is mapped by hand
(CASES below) to the same trial / population / arm in data/real/curves.csv.  Rules:
  * only non-redacted company / ERG(EAG) / committee-preferred predictions (trial-KM rows are not predictions);
  * only landmarks beyond the follow-up of the data the appraisal used (ta_fu, months; genuine extrapolations)
    and inside the later cut's follow-up (>= max(10, 5% N) still at risk, the E3 truth rule);
  * predictions of a switching/crossover-ADJUSTED control arm target a counterfactual estimand and are reported
    separately (flag `adjusted`), never mixed with ITT predictions;
  * our model and the standard methods use our earliest cut that is not later than the appraisal's data cut
    (often LESS data than the appraisal had; `ours_input_fu` records it), prospective by construction.
Error = predicted - observed (percentage points); positive = over-estimated survival.

python src/nice_landmarks.py
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_real import control_flags, load_curve, demographics, arm_key
from realdata import km_grid, trial_inputs
from eb import load, Bank

rng = np.random.default_rng(11)
ADJ = r"crossover-adjust|adjusted for cross|switch|2-stage|ipcw|rpsft|novel-therapy/crossover|crossover adjust"
CI4 = "checkmate214/early_imdc_intermediate_and_poor_ris_"
CL4 = "checkmate214/late_intermediate_poor_risk_imdc_"
# ta, trial (ours), regex on NICE population, input/truth cut (or (ctrl_file, exp_file)), arms [(regex on NICE arm, side 0/1)],
# ta_fu: max follow-up of the appraisal's data (months; per data-cut regex where an appraisal used several cuts),
# r_file: standard-method fits on the same input (results/r_real or r_e6v2)
CASES = [
    dict(ta="TA384", trial="CheckMate 066", pop=r"BRAF mutation-negative|population not stated", inp="early", tru="late",
         arms=[(r"^nivolumab$", 1), (r"dacarbazine", 0)], ta_fu=[(r".*", 16)], io=True),
    dict(ta="TA447", trial="KEYNOTE-024", pop=r"TPS>=50", inp="early", tru="late", arms=[(r"standard of care", 0)], ta_fu=[(r".*", 18)], io=True),
    dict(ta="TA531", trial="KEYNOTE-024", pop=r"TPS>=50", inp="early", tru="late",
         arms=[(r"standard of care", 0), (r"^pembrolizumab$", 1)], ta_fu=[(r".*", 31)], io=True),
    dict(ta="TA557", trial="KEYNOTE-189", pop=r"ITT", inp="early", tru="late",
         arms=[(r"\(control\)", 0), (r"^pembrolizumab", 1)], ta_fu=[(r".*", 19)], io=True),
    dict(ta="TA683", trial="KEYNOTE-189", pop=r"ITT", inp="early", tru="late",
         arms=[(r"\(control\)", 0), (r"^pembrolizumab", 1)], ta_fu=[(r".*", 39)], io=True),
    dict(ta="TA581", trial="CheckMate 214", pop=r"intermediate/poor", inp=(CI4 + "sunitinib__pdf.csv", CI4 + "nivolumab_ipilimumab__pdf.csv"),
         tru=(CL4 + "sun__pdf.csv", CL4 + "nivo_ipi__pdf.csv"), arms=[(r"^sunitinib", 0), (r"nivolumab \+ ipilimumab", 1)],
         ta_fu=[(r"Aug 2018", 44), (r".*", 32)], io=True, r_file="results/r_e6v2/TA581-CheckMate-214-IMDC-intermediate-poor.csv"),
    dict(ta="TA780", trial="CheckMate 214", pop=r"intermediate/poor", inp=(CI4 + "sunitinib__pdf.csv", CI4 + "nivolumab_ipilimumab__pdf.csv"),
         tru=(CL4 + "sun__pdf.csv", CL4 + "nivo_ipi__pdf.csv"), arms=[(r"^sunitinib", 0), (r"nivolumab \+ ipilimumab", 1)],
         ta_fu=[(r".*", 78)], io=True, r_file="results/r_e6v2/TA581-CheckMate-214-IMDC-intermediate-poor.csv"),
    dict(ta="TA600", trial="KEYNOTE-407", pop=r"ITT", inp="early", tru="late",
         arms=[(r"^placebo", 0), (r"^pembrolizumab", 1)], ta_fu=[(r".*", 18)], io=True),
    dict(ta="TA770", trial="KEYNOTE-407", pop=r"ITT", inp="early", tru="late",
         arms=[(r"^placebo", 0), (r"^pembrolizumab", 1)], ta_fu=[(r"Sep 2020", 47), (r".*", 31)], io=True),
    dict(ta="TA638", trial="IMpower133", pop=r"ITT", inp="early", tru="late",
         arms=[(r"comparator", 0), (r"^atezolizumab", 1)], ta_fu=[(r"Jan 2019", 31), (r".*", 21)], io=True,
         r_file="results/r_e6v2/TA638-IMpower133.csv"),
    dict(ta="TA650", trial="KEYNOTE-426", pop=r"ITT", inp="early", tru="late",
         arms=[(r"^sunitinib", 0), (r"pembrolizumab \+ axitinib", 1)], ta_fu=[(r".*", 21)], io=True),
    dict(ta="TA666", trial="IMbrave150", pop=r"ITT", inp="early", tru="late", arms=[(r"^sorafenib", 0)], ta_fu=[(r".*", 16)], io=True),
    dict(ta="TA692", trial="KEYNOTE-045", pop=r"ITT", inp="mid", tru="late",
         arms=[(r"UK SoC", 0), (r"^pembrolizumab", 1)], ta_fu=[(r".*", 48)], io=True),
    dict(ta="TA724", trial="CheckMate 9LA", pop=r"all-comers|not specified", inp="early", tru="late",
         arms=[(r"\(PDC\)", 0), (r"nivolumab \+ ipilimumab", 1)], ta_fu=[(r".*", 31)], io=True,
         r_file="results/r_e6v2/TA724-CheckMate-9LA-all-randomised.csv"),
    dict(ta="TA788", trial="JAVELIN Bladder 100", pop=r"FAS", inp="early", tru="mid",
         arms=[(r"best supportive", 0), (r"^avelumab", 1)], ta_fu=[(r".*", 37)], io=True,
         r_file="results/r_e6v2/TA788-JAVELIN-Bladder-100.csv"),
    dict(ta="TA483", trial="CheckMate 017", pop=r"ITT", inp="early", tru="late", arms=[(r"^nivolumab$", 1)], ta_fu=[(r".*", 51)], io=True),
    dict(ta="TA484", trial="CheckMate 057", pop=r"all-comers", inp="early", tru="late", arms=[(r"^nivolumab$", 1)], ta_fu=[(r".*", 51)], io=True),
    dict(ta="TA741", trial="TITAN", pop=r"ITT", inp="early", tru="late",
         arms=[(r"ADT alone", 0), (r"apalutamide", 1)], ta_fu=[(r"final", 55), (r".*", 32)], io=False),
    dict(ta="TA740", trial="SPARTAN", pop=r"ITT", inp="early", tru="late",
         arms=[(r"ADT alone", 0), (r"apalutamide", 1)], ta_fu=[(r".*", 61)], io=False),
]


def pair(trial, cut):
    """(control df, experimental df) of the first comparison of a trial at a cut."""
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    g = cv[(cv.trial == trial) & (cv.cut == cut)]
    comp = g.comparison.iloc[0]; g = g[g.comparison == comp]
    fl = np.array(control_flags(trial, list(g.arm), list(g.is_control)))
    return load_curve(g[fl].file.iloc[0]), load_curve(g[~fl].file.iloc[0])


def curves(spec, trial):
    if isinstance(spec, tuple): return tuple(load_curve(f) for f in spec)
    return pair(trial, spec)


def at_risk_ok(d, L):
    n = len(d); return (d.time.values >= L).sum() >= max(10, 0.05 * n)


def km_se(d, L):
    """Greenwood SE of KM at L."""
    t, e = d.time.values, d.event.values; S = 1.0; v = 0.0
    for u in np.unique(t[(e == 1) & (t <= L)]):
        r = (t >= u).sum(); k = ((t == u) & (e == 1)).sum(); S *= 1 - k / r
        if r > k: v += k / (r * (r - k))
    return S * np.sqrt(v)


@torch.no_grad()
def ours_S(items, M=1000):
    """survival samples (n, M, 2, 241) from the frozen v4 model with lambda unknown (no historical borrowing)."""
    model = load(ROOT / "runs/syn_v4/model.pt")
    bank = Bank(items, [[0.0, 0.0]] * len(items), [60.0] * len(items))
    torch.manual_seed(0)
    return model(bank.f, bank.pad, bank.meta(None), bank.Sbg, M=M).cpu().numpy()


def r_file_for(c):
    if "r_file" in c: return ROOT / c["r_file"]
    slug = re.sub(r"[^A-Za-z0-9]+", "-", c["trial"])
    hits = sorted((ROOT / "results/r_real").glob(f"{slug}-*-{c['inp']}-*.csv"))
    return hits[0] if hits else None


def main():
    lm = pd.read_csv(ROOT / "data/nice/landmarks.csv").fillna({"population": "", "model": "", "data_cut_used": "", "arm": ""})
    lm = lm[(lm.redacted.astype(str).str.lower() != "true") & lm.predicted_os.notna() & (lm.source != "trial KM in TA")]
    # model inputs
    items, ins, trus = [], [], []
    for c in CASES:
        e0, e1 = curves(c["inp"], c["trial"]); l0, l1 = curves(c["tru"], c["trial"])
        age, male = demographics(c["trial"])
        df = pd.concat([e0.assign(arm=0), e1.assign(arm=1)])
        items.append(trial_inputs(df, age=age, male_frac=male)); ins.append((e0, e1)); trus.append((l0, l1))
    S = ours_S(items)
    rows = []
    for k, c in enumerate(CASES):
        g = lm[(lm.ta == c["ta"]) & lm.population.str.contains(c["pop"], case=False, regex=True)]
        rf = r_file_for(c); R = pd.read_csv(rf) if rf is not None and rf.exists() else None
        for _, r in g.iterrows():
            side = [s for rx, s in c["arms"] if re.search(rx, r.arm, re.I)]
            if len(side) != 1: continue
            side = side[0]; L = float(r.landmark_months)
            ta_fu = next(v for rx, v in c["ta_fu"] if re.search(rx, r.data_cut_used, re.I))
            truth = trus[k][side]
            scored = (L > ta_fu) and at_risk_ok(truth, L)
            pred = float(r.predicted_os); pred = pred / 100 if pred > 1.5 else pred
            obs = float(km_grid(truth.time.values, truth.event.values, np.array([L]))[0])
            src = re.search(r"company|ERG|EAG|committee", r.source, re.I).group(0).lower().replace("eag", "erg")
            row = dict(ta=c["ta"], trial=c["trial"], io=c["io"], side="experimental" if side else "control", arm=r.arm,
                       source=src, model=r.model[:90], data_cut=r.data_cut_used[:50], landmark=L, ta_fu=ta_fu,
                       ours_input_fu=round(float(ins[k][side].time.max()), 1), multiple=round(L / ta_fu, 2),
                       adjusted=bool(re.search(ADJ, r.model, re.I)) and not re.search(r"unadjusted", r.model, re.I),
                       scored=scored, predicted=pred, observed=obs, obs_se=km_se(truth, L), err_nice=100 * (pred - obs))
            Li = min(int(round(L)), S.shape[-1] - 1); s = S[k, :, side, Li]
            row.update(ours=float(np.median(s)), ours_lo=float(np.quantile(s, .025)), ours_hi=float(np.quantile(s, .975)),
                       err_ours=100 * (float(np.median(s)) - obs))
            if R is not None:
                for m in ("std_aic", "std_avg", "spline_rel_aic", "mixcure_aic"):
                    x = R[(R.method == m) & (R.stat == "S") & (R.arm == side)].sort_values("tau")
                    if len(x): row[f"err_{m}"] = 100 * (float(np.interp(L, x.tau, x.est)) - obs)
            rows.append(row)
    d = pd.DataFrame(rows).drop_duplicates(["ta", "side", "source", "model", "landmark", "predicted"])
    d.to_csv(ROOT / "results/nice_landmarks_scored.csv", index=False)
    report(d)


def boot(df, f, cl="ta", B=4000):
    ids = df[cl].unique(); G = {k: g for k, g in df.groupby(cl)}
    v = [f(pd.concat([G[k] for k in rng.choice(ids, len(ids))])) for _ in range(B)]
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def report(d):
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
    s = d[d.scored & ~d.adjusted].copy()
    print(f"{len(d)} mapped predictions; scored (genuine extrapolation, ITT estimand): {len(s)} from {s.ta.nunique()} TAs / "
          f"{s.trial.nunique()} trials; adjusted-control predictions set aside: {int((d.scored & d.adjusted).sum())}")
    print(f"median landmark {s.landmark.median():.0f} mo; median multiple of the appraisal's follow-up {s.multiple.median():.2f}")
    print("\nA. NICE predictions: signed error (pp), TA-cluster bootstrap 95% CI")
    for name, q in (("all", s), ("experimental arms", s[s.side == "experimental"]), ("control arms", s[s.side == "control"])):
        for src in ("all", "company", "erg", "committee"):
            x = q if src == "all" else q[q.source == src]
            if x.ta.nunique() < 2: continue
            lo, hi = boot(x, lambda z: z.err_nice.mean())
            print(f"   {name:18s} {src:9s} n={len(x):3d} TAs={x.ta.nunique():2d}  mean {x.err_nice.mean():+5.1f} ({lo:+.1f} to {hi:+.1f})  "
                  f"MAE {x.err_nice.abs().mean():4.1f}  over-est {100 * (x.err_nice > 0).mean():3.0f}%")
    print("\nB. Head-to-head on the same scored landmarks (ours/standard methods use <= the appraisal's data)")
    one = s.groupby(["ta", "side", "landmark"]).agg(nice_mean=("err_nice", "mean"), nice_best=("err_nice", lambda z: z.abs().min()),
                                                     nice_worst=("err_nice", lambda z: z.abs().max()), n_nice=("err_nice", "size"),
                                                     **{c: (c, "first") for c in s.columns if c.startswith("err_") and c != "err_nice"},
                                                     obs=("observed", "first"), ours=("ours", "first"), lo=("ours_lo", "first"),
                                                     hi=("ours_hi", "first"), multiple=("multiple", "first")).reset_index()
    one["nice_mae"] = s.groupby(["ta", "side", "landmark"]).err_nice.apply(lambda z: z.abs().mean()).values
    print(f"   {len(one)} distinct (TA, arm, landmark) targets from {one.ta.nunique()} TAs")
    for col in ["nice_mae", "nice_best", "nice_worst", "err_ours", "err_std_aic", "err_std_avg", "err_spline_rel_aic", "err_mixcure_aic"]:
        if col not in one: continue
        x = one.dropna(subset=[col]); v = x[col].abs()
        lo, hi = boot(x, lambda z: z[col].abs().mean())
        sg = "" if col.startswith("nice_") else f" signed {x[col].mean():+.1f}"
        print(f"   {col:20s} n={len(x):3d} MAE {v.mean():5.1f} pp ({lo:.1f}-{hi:.1f}){sg}")
    lo, hi = boot(one, lambda z: z.nice_mae.mean() - z.err_ours.abs().mean())
    print(f"   NICE MAE - ours MAE: {one.nice_mae.mean() - one.err_ours.abs().mean():+.1f} pp ({lo:+.1f} to {hi:+.1f}); "
          f"ours within its 95% PI: {100 * ((one.obs >= one.lo) & (one.obs <= one.hi)).mean():.0f}%; "
          f"ours better than the NICE mean prediction in {100 * (one.err_ours.abs() < one.nice_mae).mean():.0f}% of targets")
    print("\nC. Benefit: experimental - control landmark survival, same TA/source/model/landmark (pp)")
    b = s.pivot_table(index=["ta", "source", "model", "landmark"], columns="side", values=["predicted", "observed", "ours"]).dropna()
    if len(b):
        bb = pd.DataFrame({"pred": b["predicted"]["experimental"] - b["predicted"]["control"],
                           "obs": b["observed"]["experimental"] - b["observed"]["control"],
                           "ours": b["ours"]["experimental"] - b["ours"]["control"]}).reset_index()
        bb["err_nice"] = 100 * (bb.pred - bb.obs); bb["err_ours"] = 100 * (bb.ours - bb.obs)
        lo, hi = boot(bb, lambda z: z.err_nice.mean())
        print(f"   n={len(bb)} from {bb.ta.nunique()} TAs: NICE gain error mean {bb.err_nice.mean():+.1f} pp ({lo:+.1f} to {hi:+.1f}), "
              f"MAE {bb.err_nice.abs().mean():.1f}; ours gain error mean {bb.err_ours.mean():+.1f}, MAE {bb.err_ours.abs().mean():.1f}")
        print(bb[["ta", "source", "landmark", "pred", "obs", "ours", "err_nice", "err_ours"]].round(3).to_string(index=False))
    print("\nD. Adjusted-control predictions (counterfactual estimand; expected below ITT observed)")
    a = d[d.scored & d.adjusted]
    if len(a): print(a[["ta", "source", "arm", "landmark", "predicted", "observed", "err_nice"]].round(3).to_string(index=False))
    print("\nE. Per-target detail")
    cols = ["ta", "side", "source", "landmark", "multiple", "predicted", "observed", "ours", "err_nice", "err_ours", "err_std_aic", "err_spline_rel_aic"]
    print(s[[c for c in cols if c in s]].sort_values(["ta", "side", "landmark"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
