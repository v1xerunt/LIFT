"""Cross-cut consistency of KM curves (dataset QC + 'early-cut bias' analysis).

For each trial/comparison/arm with >= 2 data cuts, compare the early-cut KM with the later-cut KM over the
window where the early cut is still informative (t <= time with >= 20% of the arm at risk in the early cut).
Same patients, more follow-up: differences beyond sampling noise indicate digitisation errors (QC) or a
systematic early-cut bias (e.g. deaths reported with delay, informative censoring at the cutoff).

Outputs results/crosscut.csv (one row per arm-pair) and prints a summary with a random-effects mean.

python src/crosscut.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from realdata import km_grid, rmst_np
from run_real import CUT_ORDER, arm_key


def km_var(time, event, grid):
    """KM and Greenwood variance on grid."""
    o = np.argsort(time, kind="stable"); t, e = time[o], event[o]
    ut = np.unique(t[e == 1]); S, gw = 1.0, 0.0; st, ss, vv = [0.0], [1.0], [0.0]
    for u in ut:
        r = (t >= u).sum(); d = ((t == u) & (e == 1)).sum()
        S *= 1 - d / r
        if r > d: gw += d / (r * (r - d))
        st.append(u); ss.append(S); vv.append(S * S * gw)
    i = np.searchsorted(np.array(st), grid, side="right") - 1
    return np.array(ss)[i], np.array(vv)[i]


def t_atrisk(time, frac):
    t = np.sort(time); return t[int((1 - frac) * len(t))]


def main(frac=0.2):
    from run_real import set_filter
    cv = set_filter(pd.read_csv(ROOT / "data/real/curves.csv"))
    cv = cv[cv.file.notna() & cv.is_control.notna()]
    rows = []
    for (trial, comp), g in cv.groupby(["trial", "comparison"]):
        cuts = sorted(g.cut.unique(), key=lambda c: CUT_ORDER.get(c, 9))
        if len(cuts) < 2: continue
        for _, a in g[g.cut == cuts[0]].iterrows():
            ea = pd.read_csv(ROOT / "data/real" / a.file)
            for cl in cuts[1:]:
                cand = g[(g.cut == cl) & (g.is_control == a.is_control)]
                cand = cand[cand.arm.map(arm_key) == arm_key(a.arm)] if (cand.arm.map(arm_key) == arm_key(a.arm)).any() else cand
                if len(cand) == 0: continue
                b = cand.iloc[(cand.n - a.n).abs().argsort().iloc[0]]
                la = pd.read_csv(ROOT / "data/real" / b.file)
                w = min(t_atrisk(ea.time.values, frac), t_atrisk(la.time.values, frac))
                if w < 6: continue
                grid = np.arange(0, np.floor(w) + 1.0)
                Se, Ve = km_var(ea.time.values, ea.event.values.astype(int), grid)
                Sl, Vl = km_var(la.time.values, la.event.values.astype(int), grid)
                # the early-cut deaths are a subset of the later-cut deaths: Var(Se - Sl) <= Ve (conservative: Ve)
                D = Se - Sl
                z = D[-1] / np.sqrt(max(Ve[-1], 1e-8))
                rows.append(dict(trial=trial, comparison=comp, arm=a.arm, is_control=a.is_control, early=cuts[0], late=cl,
                                 n_early=len(ea), n_late=len(la), window=w, S_early_end=Se[-1], S_late_end=Sl[-1],
                                 D_end=D[-1], se_end=np.sqrt(Ve[-1]), z_end=z, D_max=D[np.argmax(np.abs(D))],
                                 dRMST_window=rmst_np(Se, w) - rmst_np(Sl, w),
                                 qc_flag=bool(abs(z) > 3 or abs(D[np.argmax(np.abs(D))]) > 0.08)))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/crosscut.csv", index=False)
    if len(df) == 0:
        print("no multi-cut arms yet"); return
    pd.set_option("display.width", 220)
    print(df[["trial", "arm", "early", "late", "window", "S_early_end", "S_late_end", "D_end", "z_end", "dRMST_window", "qc_flag"]].round(3).to_string())
    # DerSimonian-Laird random-effects mean of D_end (early minus late survival at the window end)
    ok = df.se_end > 0                                   # an arm-pair with identical estimates has se 0 (infinite weight)
    y, v = df.D_end.values[ok], df.se_end.values[ok] ** 2
    wf = 1 / v; mf = (wf * y).sum() / wf.sum(); Q = (wf * (y - mf) ** 2).sum()
    tau2 = max(0, (Q - (len(y) - 1)) / (wf.sum() - (wf ** 2).sum() / wf.sum()))
    wr = 1 / (v + tau2); mr = (wr * y).sum() / wr.sum(); se = np.sqrt(1 / wr.sum())
    print(f"\n{len(df)} arm-pairs; random-effects mean (S_early - S_late) at window end = {mr:.4f} "
          f"(95% CI {mr - 1.96 * se:.4f} to {mr + 1.96 * se:.4f}); tau^2 = {tau2:.5f}; "
          f"share with early > late: {(y > 0).mean():.2f}; QC-flagged: {df.qc_flag.sum()}")


if __name__ == "__main__":
    main()
