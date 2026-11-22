"""E2: artificial early data cuts on KMDATA reconstructed IPD.

For each two-arm curve we simulate entry times consistent with the published follow-up
(censored subjects are assumed administratively censored at the original cut D, so their
entry = D - c; events get entry ~ U(0, min(A, D - t))), then apply an earlier cut D' chosen so
that the early cut has a target fraction of the observed events (default 50%).
Truth = the full published curve (KM), evaluated up to the last time with >= 10% at risk.
"""
import re, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
UNIT = {"months": 1.0, "years": 12.0, "weeks": 12 / 52.18, "days": 12 / 365.25}
CTRL_PAT = re.compile(r"placebo|pbo|plac|observ|^obs|control|bsc|best_supp|standard|^sc$|^std|chemo$|^chemo|watch", re.I)


def control_index(names):
    a, b = names
    if a.lower() in b.lower() and a != b: return 0
    if b.lower() in a.lower() and a != b: return 1
    ca, cb = bool(CTRL_PAT.search(a)), bool(CTRL_PAT.search(b))
    if ca and not cb: return 0
    if cb and not ca: return 1
    return -1


def km(time, event, grid):
    o = np.argsort(time); t, e = time[o], event[o]
    n = len(t); S = 1.0; out = np.ones_like(grid, dtype=float); j = 0
    ut = np.unique(t[e == 1])
    surv_t, surv_s = [0.0], [1.0]
    for u in ut:
        r = (t >= u).sum(); d = ((t == u) & (e == 1)).sum(); S *= 1 - d / r
        surv_t.append(u); surv_s.append(S)
    idx = np.searchsorted(np.array(surv_t), grid, side="right") - 1
    return np.array(surv_s)[idx]


def early_cut(df, frac_events, rng, accrual_frac=(0.3, 0.7)):
    D = df.time.max() * 1.0001
    A = rng.uniform(*accrual_frac) * D
    entry = np.where(df.event == 0, np.clip(D - df.time, 0, None), 0.0)
    ev = df.event.values == 1
    hi = np.minimum(A, D - df.time.values[ev])
    entry[ev] = rng.uniform(0, 1, ev.sum()) * np.clip(hi, 1e-6, None)
    cal_event = entry + df.time.values
    # cut D' such that frac_events of events have happened in calendar time
    Dp = np.quantile(cal_event[ev], frac_events)
    keep = entry < Dp
    t2 = np.minimum(df.time.values, Dp - entry)
    e2 = (ev & (cal_event <= Dp)).astype(int)
    return pd.DataFrame(dict(time=t2[keep], event=e2[keep], arm=df.arm.values[keep])), Dp


def main(frac=0.5, seed=0, endpoints=("OS",)):
    rng = np.random.default_rng(seed)
    key = pd.read_csv(ROOT / "data/raw/kmdata_key.csv")
    key = key[key.file.notna()]
    out_dir = ROOT / f"data/proc/e2_f{int(frac*100)}"
    (out_dir / "early").mkdir(parents=True, exist_ok=True)
    recs = []
    for _, r in key.iterrows():
        df = pd.read_csv(ROOT / r.file)
        df["time"] = df.time * UNIT[r.Units]
        df = df[df.time > 0]
        names = r.arm_names.split(" | ")
        ci = control_index(names)
        if ci == 1: df["arm"] = 1 - df.arm
        e, Dp = early_cut(df, frac, rng)
        idn = re.sub(r"[^A-Za-z0-9]", "_", r["name"])
        e.to_csv(out_dir / "early" / f"{idn}.csv", index=False)
        df.to_csv(out_dir / "early" / f"{idn}_full.csv", index=False)
        # truth horizon: last time both arms have >=10% at risk
        tau = min(np.quantile(df.time[df.arm == a], 0.9) if False else
                  np.sort(df.time[df.arm == a].values)[int(0.9 * (df.arm == a).sum())] for a in (0, 1))
        recs.append(dict(id=idn, name=r["name"], trial=r.ClinicalTrial, year=r.Year, cancer=r.Cancer,
                         cls=r.InterventionClass, endpoint=r.Outcome, metastatic=r.Metastatic, ctrl_known=ci >= 0,
                         n=len(df), n_early=len(e), events=int(df.event.sum()), events_early=int(e.event.sum()),
                         cut_full=df.time.max(), cut_early=Dp, maxfu_early=e.time.max(), tau_truth=tau))
    meta = pd.DataFrame(recs)
    meta.to_csv(out_dir / "meta.csv", index=False)
    print(meta.groupby("endpoint").size(), meta[["cut_full", "maxfu_early", "tau_truth"]].describe())


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.5)
