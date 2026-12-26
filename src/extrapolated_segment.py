"""Error on the extrapolated segment only, and on the data cut available at the time of appraisal.

Truth: difference between the later-cut KM curves integrated over (fu_early, tau] = dRMST(tau) - dRMST(fu_early), monthly grid
and trapezoid of run_real.py. Every method's own curves are integrated over the same interval: LIFT per posterior sample
(eb.main_S, same seeds as the main rows) then median; R methods from their S rows; survextrap from results/sx_real_s
(the seeded rerun with S(t); its FULL-horizon error is therefore given twice, official run and rerun).
fu_early = longest follow-up over both arms of the early cut (as in the pair metadata).
Subsets: earliest cut with latest later cut (one pair per trial); newest cut published by the year of the first NICE appraisal
(trial_sets.csv frame_tas, census_frame_tas.csv year); extrapolation multiple; input follow-up.
Trials with two comparisons (5) contribute the comparison with the larger early N (then alphabetical), fixed before looking at errors.
python src/extrapolated_segment.py  -> results/extrapolated_segment.csv, results/extrapolated_segment_summary.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from eval_common import ROOT, LIFT, SINGLE, LABEL, Boot, ci, load_rows, rmst_grid, s_curve
from run_real import CUT_ORDER, bank_of, build_items, pair_id, set_filter
from realdata import km_grid
from eb import load, main_S

METHODS = [LIFT] + SINGLE


def pair_rows(d, meta):
    cv = pd.read_csv(ROOT / "data/real/curves.csv"); pairs, _ = build_items(cv, np.random.default_rng(0))
    assert [pair_id(p) for p in pairs] == list(meta.id)
    S = main_S(load(ROOT / "runs/syn_v4/model.pt"), bank_of(pairs), M=400, seed=0).cpu().numpy()      # (n, 400, 2, 241), = main_samples
    off = d.set_index(["id", "method"]); rows = []; g = np.arange(241.0)
    for i, p in enumerate(pairs):
        pid = pair_id(p); fu, tau = p["fu_early"], p["tau"]
        km = [km_grid(x.time.values, x.event.values, g) for x in p["late"]]
        tr = [(rmst_grid(k, tau), rmst_grid(k, fu)) for k in km]; tseg = [a - b for a, b in tr]
        assert abs((tr[1][0] - tr[0][0]) - off.loc[(pid, LIFT)].d_true) < 1e-6
        base = dict(id=pid, trial=p["trial"], early_cut=p["early_cut"], late_cut=p["late_cut"], n_early=len(p["df"]), fu_early=fu, tau=tau, ratio=tau / fu,
                    gain_true=tr[1][0] - tr[0][0], seg_gain_true=tseg[1] - tseg[0], seg_c_true=tseg[0], seg_t_true=tseg[1])
        R = np.stack([rmst_grid(S[i], tau), rmst_grid(S[i], fu)]); seg = R[0] - R[1]                      # (400, 2)
        med = lambda x: float(np.median(x))
        rows.append(dict(base, method=LIFT, gain_est=off.loc[(pid, LIFT)].d_est, gain_from_S=med(R[0][:, 1] - R[0][:, 0]),
                         seg_gain_est=med(seg[:, 1] - seg[:, 0]), seg_c_est=med(seg[:, 0]), seg_t_est=med(seg[:, 1])))
        for m in SINGLE:
            c, t = s_curve(m, pid, 0), s_curve(m, pid, 1)
            if c is None or t is None or (pid, m) not in off.index: continue
            e = [(rmst_grid(x, tau), rmst_grid(x, fu)) for x in (c, t)]; s = [a - b for a, b in e]
            rows.append(dict(base, method=m, gain_est=off.loc[(pid, m)].d_est, gain_from_S=e[1][0] - e[0][0], seg_gain_est=s[1] - s[0], seg_c_est=s[0], seg_t_est=s[1]))
    return pd.DataFrame(rows)


def subsets(meta, t):
    """named subsets of pair ids."""
    m = meta.copy(); m["comp"] = [i[: -len(f"-{e}-{l}")] for i, e, l in zip(m.id, m.early_cut, m.late_cut)]
    m["n_early"] = m.id.map(t.drop_duplicates("id").set_index("id").n_early); m["eo"] = m.early_cut.map(CUT_ORDER); m["lo"] = m.late_cut.map(CUT_ORDER)
    pick_comp = lambda g: g[g.comp == g.sort_values(["n_early", "comp"], ascending=[False, True]).comp.iloc[0]]
    first = [pick_comp(g).sort_values(["eo", "lo"], ascending=[True, False]).id.iloc[0] for _, g in m.groupby("trial")]
    cv = set_filter(pd.read_csv(ROOT / "data/real/curves.csv")); cv = cv[cv.file.notna()]
    ts = pd.read_csv(ROOT / "data/real/trial_sets.csv").set_index("trial").frame_tas
    yr = pd.read_csv(ROOT / "data/nice/census_frame_tas.csv").set_index("ta").year
    nice, relaxed, notes = [], [], []
    for trial, g in m.groupby("trial"):
        tas = [a.strip() for a in str(ts.get(trial, "")).split(";") if a.strip() in yr.index]
        if not tas: notes.append((trial, "no NICE appraisal with a year in the census")); continue
        y = int(min(yr[a] for a in tas)); g = pick_comp(g)
        # published cuts of this trial that exist in the dataset, by publication year
        cuts = cv[cv.trial == trial].groupby("cut").year_pub.min(); by = cuts[cuts <= y]
        if len(by) == 0: notes.append((trial, f"first appraisal {y} ({'/'.join(tas)}): no digitised cut published by then (first {int(cuts.min())})")); continue
        new = max(by.index, key=lambda c: CUT_ORDER.get(c, 9)); x = g[g.early_cut == new]
        ok = g[g.early_cut.isin(by.index)]
        if len(ok): relaxed.append(ok.sort_values(["eo", "lo"], ascending=[False, False]).id.iloc[0])
        if len(x) == 0:
            notes.append((trial, f"first appraisal {y}: newest cut then published ({new}, {int(by[new])}) has no later cut >= 6 months beyond its follow-up in the dataset"
                          + (" [an older cut has: in the relaxed subset]" if len(ok) else ""))); continue
        nice.append(x.sort_values("lo", ascending=False).id.iloc[0])
    print(f"\nNICE-time subset: {len(nice)} trials; not eligible {len(notes)}:")
    for a, b in notes: print(f"   {a}: {b}")
    S = {"all pairs": list(m.id), "earliest cut x latest cut (1 per trial)": first, "newest cut at first NICE appraisal x latest cut (1 per trial)": nice,
         "as above, relaxed: newest usable cut published by then": relaxed}
    for lab, q in (("multiple <=1.5", m.ratio <= 1.5), ("multiple 1.5-2.5", (m.ratio > 1.5) & (m.ratio <= 2.5)), ("multiple >2.5", m.ratio > 2.5),
                   ("input follow-up <36 mo", m.fu_early < 36), ("input follow-up 36-60 mo", (m.fu_early >= 36) & (m.fu_early < 60)), ("input follow-up >=60 mo", m.fu_early >= 60)):
        S[lab] = list(m[q].id)
    return S


def main():
    d, meta = load_rows(); t = pair_rows(d, meta); t.to_csv(ROOT / "results/extrapolated_segment.csv", index=False)
    # survextrap: forecast gain of the main run minus its gain inside the follow-up (from the rerun that stored S(t))
    w = t.copy(); k = w.method == "survextrap"
    w.loc[k, "seg_gain_est"] = w.gain_est[k] - (w.gain_from_S[k] - w.seg_gain_est[k])
    w["e"] = (w.seg_gain_est - w.seg_gain_true).abs(); w = w.pivot(index="id", columns="method", values="e")
    print("Gain after the input data cut, all methods from their main run: MAE (months), reduction by LIFT")
    for m in w: print(f"   {m:15s} {w[m].mean():.2f}  {1 - w[LIFT][w[m].notna()].sum() / w[m].sum():.0%}")
    o = t[t.method == LIFT].set_index("id")
    chk = t.assign(x=(t.gain_est - t.gain_from_S).abs()).groupby("method").x.max()
    print("Consistency: largest |full gain of the official row - full gain integrated from S(t)| per method (survextrap differs by design: rerun)")
    print("   " + ", ".join(f"{k} {v:.2f}" for k, v in chk.items()))
    sh = o.seg_gain_true / o.gain_true
    big = o.gain_true.abs() > 0.5
    print(f"\nExtrapolated segment (early follow-up to tau): median length {(o.tau - o.fu_early).median():.1f} months; true gain in it: median {o.seg_gain_true.median():.2f} months "
          f"(IQR {o.seg_gain_true.quantile(.25):.2f} to {o.seg_gain_true.quantile(.75):.2f}); share of the total gain: median {100 * sh.median():.0f}% "
          f"(IQR {100 * sh.quantile(.25):.0f} to {100 * sh.quantile(.75):.0f}%, {len(sh)} pairs); excluding |total gain| <= 0.5 months: median {100 * sh[big].median():.0f}% "
          f"(IQR {100 * sh[big].quantile(.25):.0f} to {100 * sh[big].quantile(.75):.0f}%, {big.sum()} pairs)")
    out = []
    t["e_full"] = t.gain_est - t.gain_true; t["e_full_S"] = t.gain_from_S - t.gain_true; t["e_seg"] = t.seg_gain_est - t.seg_gain_true
    t["e_segc"] = t.seg_c_est - t.seg_c_true; t["e_segt"] = t.seg_t_est - t.seg_t_true
    cols = [("full gain", "e_full"), ("segment gain", "e_seg"), ("segment RMST, control", "e_segc"), ("segment RMST, experimental", "e_segt")]
    for name, ids in subsets(meta, t).items():
        x = {q: t.pivot(index="id", columns="method", values=q).loc[ids] for _, q in cols + [("", "e_full_S")]}
        n_tr = meta.set_index("id").trial.loc[ids]; bt = Boot(n_tr.values)
        print(f"\n[{name}] {len(ids)} pairs / {n_tr.nunique()} trials; true gain median {o.gain_true.loc[ids].median():.1f}, in the segment {o.seg_gain_true.loc[ids].median():.1f} months")
        print("   method: " + " || ".join(f"{l}: MAE (CI), LIFT reduction % (CI)" for l, _ in cols[:2]) + " || segment RMST MAE control / experimental || n pairs/trials")
        for m in METHODS + ["survextrap (rerun)"]:
            line = []; rec = dict(subset=name, method=m, label=LABEL.get(m, "survextrap, seeded rerun (full gain from its S(t))"))
            mm = "survextrap" if m == "survextrap (rerun)" else m
            for lab, q in cols:
                qq = "e_full_S" if m == "survextrap (rerun)" and q == "e_full" else q
                e = x[qq][mm].abs().values; ok = np.isfinite(e); L = np.where(ok, x[q][LIFT].abs().values, np.nan)
                a, b = bt.mean(e), bt.mean(L); lo, hi = ci(a); r = 1 - np.nanmean(L) / np.nanmean(e); rl, rh = ci(1 - b / a); dl, dh = ci(a - b)
                k = q[2:]
                rec.update({f"{k}_mae": np.nanmean(e), f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_bias": np.nanmean(x[qq][mm]), f"{k}_red": r, f"{k}_red_lo": rl, f"{k}_red_hi": rh,
                            f"{k}_diff": np.nanmean(e) - np.nanmean(L), f"{k}_diff_lo": dl, f"{k}_diff_hi": dh})
                line.append(f"{np.nanmean(e):.2f} ({lo:.2f}-{hi:.2f})" + ("" if m == LIFT else f", {100 * r:.0f}% ({100 * rl:.0f} to {100 * rh:.0f})") if q in ("e_full", "e_seg") else f"{np.nanmean(e):.2f}")
            rec.update(n_pairs=int(ok.sum()), n_trials=n_tr[ok].nunique()); out.append(rec)
            print(f"   {rec['label'][:58]:58s} {line[0]:38s} || {line[1]:38s} || {line[2]} / {line[3]} || {rec['n_pairs']}/{rec['n_trials']}")
    pd.DataFrame(out).to_csv(ROOT / "results/extrapolated_segment_summary.csv", index=False)


if __name__ == "__main__":
    main()
