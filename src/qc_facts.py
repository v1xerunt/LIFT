"""Concordance of reconstructed curves with statistics reported in the source paper (dataset QC).

For every curve in data/real/curves.csv, match the paper's reported values (data/real/paper_facts.csv, same
trial + cut + arm) and compare: randomised N, deaths, median OS, landmark OS (12/24/36/48/60 months).
Writes data/real/qc_facts.csv (one row per curve x field) and prints summary distributions.

python src/qc_facts.py
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from realdata import km_grid
from run_real import arm_key

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def num(v):
    m = NUM.search(str(v).replace(",", ""))
    return float(m.group()) if m else np.nan


# fallback population match (2026-11-22): facts of one paper often label the same ITT population differently per field
# ("ITT (all randomised)" for N, "ITT, extended OS analysis" for the median); a field missing under the N-fact's own
# label is taken from the same arm under another primary-population label, only if those labels agree on one value
PRIM = r"\bitt\b|intention|all[ -](randomi|patients|treated)|overall population|full analysis|whole population"
SUBG = r"pd-l1|subgroup|braf|stage|liver|respon|landmark|\bby\b|cohort|positive|negative|mutat|wild|crossover|adjust|interim"


def prim_like(p):
    p = str(p).lower()
    return bool(re.search(PRIM, p)) and not re.search(SUBG, p)


def km_median(t, e):
    grid = np.arange(0, 240.01, 0.05)
    S = km_grid(t, e, grid)
    below = np.where(S <= 0.5)[0]
    return grid[below[0]] if len(below) else np.nan


def main():
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    cv = cv[cv.file.notna()]
    pf = pd.read_csv(ROOT / "data/real/paper_facts.csv")
    pf = pf[pf.arm.notna() & (pf.arm.astype(str).str.lower() != "all")]
    pf["akey"] = pf.arm.map(arm_key)
    rows = []
    for _, c in cv.iterrows():
        fp = ROOT / "data/real" / c.file
        if not fp.exists(): continue
        d = pd.read_csv(fp)
        t, e = d.time.values, d.event.values.astype(int)
        f = pf[(pf.trial == c.trial) & (pf.cut == c.cut)]
        # strict matching: the (arm, population) whose reported randomised N equals this curve's N (+-2);
        # all other facts are taken from that same arm and population only
        nr = f[f.field == "n_randomised"].copy()
        nr["nv"] = nr.value.map(num)
        hit = nr[(nr.nv - len(d)).abs() <= 2]
        k = arm_key(c.arm)
        jac = hit.akey.map(lambda x: len(x & k) / max(1, len(x | k)))
        # accept: similar arm names (Jaccard >= 0.5), or an exact and unique N match; otherwise no comparison
        # (e.g. multi-arm platform trials: 'SOC + ZA' n=593 must not inherit facts of 'SOC + Doc' n=592)
        good = hit[(hit.akey == k) | ((jac >= 0.5) & (hit.nv == len(d)))]
        if len(good) == 0:
            exact = hit[hit.nv == len(d)]
            good = exact if len(exact) == 1 else exact.iloc[:0]
        hit = good
        if len(hit) != 1: continue
        h = hit.iloc[0]
        fa = f[(f.arm == h.arm) & (f.population.astype(str) == str(h.population))]
        fb = f[(f.arm == h.arm) & f.population.map(prim_like)] if prim_like(h.population) else f.iloc[:0]

        def rec(field):
            r = fa[fa.field == field]
            if len(r): return r
            r = fb[fb.field == field]
            return r if r.value.map(num).nunique() == 1 else r.iloc[:0]
        base = dict(trial=c.trial, comparison=c.comparison, cut=c.cut, arm=c.arm, origin=c.get("origin", ""),
                    task_id=c.get("task_id", ""))   # panel-level, so the facts gate excludes only the mismatching panel
        r = rec("n_randomised")
        if len(r): rows.append(dict(base, field="N", reported=num(r.value.iloc[0]), reconstructed=len(d)))
        r = rec("deaths")
        if len(r): rows.append(dict(base, field="deaths", reported=num(r.value.iloc[0]), reconstructed=int(e.sum())))
        r = rec("median_os_months")
        if len(r):
            rep = num(r.value.iloc[0])
            rows.append(dict(base, field="median_OS", reported=rep, reconstructed=km_median(t, e)))
        for m in (12, 24, 36, 48, 60):
            r = rec(f"os_rate_{m}mo")
            if len(r):
                rep = num(r.value.iloc[0]); rep = rep / 100 if rep > 1.5 else rep
                rows.append(dict(base, field=f"S{m}", reported=rep, reconstructed=float(km_grid(t, e, np.array([float(m)]))[0])))
    q = pd.DataFrame(rows)
    q["diff"] = q.reconstructed - q.reported
    q["rel"] = q["diff"] / q.reported.replace(0, np.nan)
    q.to_csv(ROOT / "data/real/qc_facts.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(q)} comparisons over {q.groupby(['trial','cut','arm']).ngroups} curves")
    for fld, g in q.groupby("field"):
        x = g["diff"].abs()
        print(f"{fld:10s} n={len(g):4d}  median|diff|={x.median():.3f}  90%={x.quantile(.9):.3f}  max={x.max():.3f}"
              + (f"  exact={np.mean(g['diff'] == 0):.2f}" if fld in ("N", "deaths") else ""))
    bad = q[((q.field == "N") & (q["diff"].abs() > 2)) | ((q.field == "deaths") & (q.rel.abs() > 0.05))
            | ((q.field == "median_OS") & (q.rel.abs() > 0.08)) | (q.field.str.startswith("S") & (q["diff"].abs() > 0.03))]
    print(f"\nflagged ({len(bad)}):")
    print(bad[["trial", "cut", "arm", "field", "reported", "reconstructed"]].round(3).to_string())


if __name__ == "__main__":
    main()
