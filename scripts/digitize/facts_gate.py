#!/usr/bin/env python3
"""Facts gate (2026-11-22): panels whose reconstruction disagrees badly with the paper's own numbers are taken out of
the analysis until re-read. Reads data/real/qc_facts.csv (from src/qc_facts.py) and data/real/curves.csv.
Severe = deaths |diff| > max(10, 15% of reported); landmark survival |diff| > 0.05; median OS |diff| > max(1.5 mo,
15% of reported); N |diff| > 2. Writes data/real/pending_reread.csv and adds 'PENDING RE-READ' rows to
data/real/exclude_tasks.csv (idempotent; rows with that prefix are rebuilt each run).
usage: python facts_gate.py"""
import csv, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "data/real"
q = pd.read_csv(REAL / "qc_facts.csv")
cv = pd.read_csv(REAL / "curves.csv")


def severe(r):
    rep, rec = float(r.reported), float(r.reconstructed)
    d = abs(rec - rep)
    if r.field == "N": return d > 2
    if r.field == "deaths": return d > max(10, 0.15 * rep)
    if r.field == "median_OS": return d > max(1.5, 0.15 * rep)
    if re.fullmatch(r"S\d+", str(r.field)): return d > 0.05
    return False


bad = q[q.apply(severe, axis=1)]
rows = []
for _, r in bad.iterrows():
    # the mismatching panel only (2026-11-22: matching on trial/cut/arm also excluded a correct duplicate panel)
    tids = [r.task_id] if isinstance(r.get("task_id"), str) and r.task_id else \
        cv[(cv.trial == r.trial) & (cv.cut == r.cut) & (cv.arm == r.arm)].task_id.dropna().unique()
    for tid in tids:
        rows.append(dict(task_id=tid, trial=r.trial, cut=r.cut, arm=r.arm, field=r.field, reported=r.reported,
                         reconstructed=round(float(r.reconstructed), 3)))
pr = pd.DataFrame(rows).drop_duplicates()
pr.to_csv(REAL / "pending_reread.csv", index=False)
ex = [e for e in csv.DictReader(open(REAL / "exclude_tasks.csv", encoding="utf-8")) if not e["reason"].startswith("PENDING RE-READ")]
have = {e["task_id"] for e in ex}
for tid, g in pr.groupby("task_id"):
    if tid in have: continue
    why = "; ".join(f"{a} {f} {rep:g} vs {rec:g}" for a, f, rep, rec in zip(g.arm, g.field, g.reported, g.reconstructed))
    ex.append(dict(task_id=tid, reason=f"PENDING RE-READ (facts gate 2026-11-22): {why}"))
with open(REAL / "exclude_tasks.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["task_id", "reason"], quoting=csv.QUOTE_ALL); w.writeheader(); w.writerows(ex)
print(f"{len(bad)} severe mismatches -> {pr.task_id.nunique()} panels pending re-read; exclude_tasks now {len(ex)}")
print(pr.groupby(["trial", "cut"]).task_id.nunique().to_string())
