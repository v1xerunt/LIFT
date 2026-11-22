"""Inter-reader reliability (dataset QC): first read (*_read.json, haiku or escalated) vs blind second read
(*_read2.json, sonnet) on a random sample of OS panels.

Field agreement: x ticks, x unit, number of arms, at-risk times, at-risk cells (exact), and the effect on the
reconstruction: RMST (to the shorter of the two curves' horizons) of each arm reconstructed from each read.

python src/double_read.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/digitize"))
sys.path.insert(0, str(ROOT / "src"))
import reconstruct as RC
from realdata import km_grid, rmst_np


def cells(rd):
    return [[c for c in r.get("n", [])] for r in rd.get("risk_rows", [])]


def main():
    b = pd.read_csv(ROOT / "data/raw/figs/batch_doubleread.csv")
    tasks = pd.concat([pd.read_csv(ROOT / "data/raw/figs/user_tasks.csv"), pd.read_csv(ROOT / "data/raw/figs/reading_tasks.csv")])
    tasks = tasks.drop_duplicates("task_id").set_index("task_id")
    rows, cell_rows = [], []
    for _, r in b.iterrows():
        p2 = ROOT / r.out_json2
        if not p2.exists(): continue
        t = tasks.loc[r.task_id]
        r1, r2 = json.load(open(ROOT / t.out_json)), json.load(open(p2))
        rec = dict(task_id=r.task_id, src=r.src,
                   xticks_equal=r1.get("x_ticks") == r2.get("x_ticks"),
                   xunit_equal=r1.get("x_unit") == r2.get("x_unit"),
                   narms_equal=len(r1.get("arms", [])) == len(r2.get("arms", [])),
                   risk_times_equal=r1.get("risk_times") == r2.get("risk_times"))
        c1, c2 = cells(r1), cells(r2)
        if rec["risk_times_equal"] and len(c1) == len(c2):
            # match rows by first value (N), order otherwise
            for a in c1:
                bb = min(c2, key=lambda x: abs((x[0] or 0) - (a[0] or 0)))
                for u, v in zip(a, bb):
                    if u is None or v is None: continue
                    cell_rows.append(dict(task_id=r.task_id, a=u, b=v))
        # reconstruction from both reads
        try:
            pdf = t.get("pdf") if isinstance(t.get("pdf"), str) else None
            o1, o2 = RC.process_task(t, r1, pdf), RC.process_task(t, r2, pdf)
        except Exception as e:
            o1 = o2 = dict(status=f"error {e}")
        if o1.get("status") == "ok" and o2.get("status") == "ok":
            tau = min(min(a["time"].max() for a in o1["arms"]), min(a["time"].max() for a in o2["arms"]))
            g = np.arange(0, tau + 1.0)
            rm = lambda a: rmst_np(km_grid(a["time"], a["event"], g), tau)
            R1 = {a["name"]: rm(a) for a in o1["arms"]}; R2 = {a["name"]: rm(a) for a in o2["arms"]}
            # curve level: same set of curves regardless of labels (sorted RMSTs)
            s1, s2 = sorted(R1.values()), sorted(R2.values())
            k = min(len(s1), len(s2))
            curve = max(abs(x - y) / max(x, 1e-6) for x, y in zip(s1[:k], s2[:k]))
            # label level: arms matched by name tokens (which curve is which arm)
            import re
            key = lambda n: frozenset(w[:3] for w in re.sub(r"[^a-z0-9 ]", " ", str(n).lower()).split() if w not in ("plus", "and", "alone", "with"))
            # optimal one-to-one assignment by Jaccard similarity of name tokens
            from itertools import permutations
            n1s, n2s = list(R1), list(R2)
            jac = lambda a, b: len(key(a) & key(b)) / max(1, len(key(a) | key(b)))
            best, bestp = -1, None
            if len(n2s) >= len(n1s):
                for perm in permutations(n2s, len(n1s)):
                    sc = sum(jac(a, b) for a, b in zip(n1s, perm))
                    if sc > best: best, bestp = sc, perm
            lab = [abs(R1[a] - R2[b]) / max(R1[a], 1e-6) for a, b in zip(n1s, bestp)] if bestp else []
            rec["arms_read1"] = json.dumps({k: round(v, 3) for k, v in R1.items()})
            rec["arms_read2"] = json.dumps({k: round(v, 3) for k, v in R2.items()})
            rec.update(rmst_reldiff_max=curve, label_reldiff_max=max(lab) if lab else np.nan,
                       label_swap=bool(lab and max(lab) > 0.05 and curve < 0.02), recon_both=True)
        else:
            rec.update(recon_both=False)
        rows.append(rec)
    d = pd.DataFrame(rows); c = pd.DataFrame(cell_rows)
    d.to_csv(ROOT / "results/double_read.csv", index=False)
    print(f"panels compared: {len(d)}")
    for k in ("xticks_equal", "xunit_equal", "narms_equal", "risk_times_equal"):
        print(f"  {k}: {d[k].mean():.3f}")
    if len(c):
        print(f"  at-risk cells: n={len(c)}, exact agreement {np.mean(c.a == c.b):.3f}, |diff|<=1: {np.mean((c.a - c.b).abs() <= 1):.3f}")
    rr = d[d.recon_both == True].rmst_reldiff_max
    print(f"  reconstructions from both reads: {len(rr)}; curve-level max-arm RMST rel. diff median {rr.median():.4f}, 90% {rr.quantile(.9):.4f}, max {rr.max():.4f}")
    lb = d[d.recon_both == True]
    print(f"  label-level max-arm RMST rel. diff median {lb.label_reldiff_max.median():.4f}; arm-label swaps between readers: {int(lb.label_swap.sum())}")
    print(lb[(lb.rmst_reldiff_max > 0.03) | (lb.label_reldiff_max > 0.03)][["task_id", "rmst_reldiff_max", "label_reldiff_max", "label_swap"]].round(3).to_string())


if __name__ == "__main__":
    main()
