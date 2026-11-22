#!/usr/bin/env python3
"""Merge data/nice/landmarks_parts/*.csv -> data/nice/landmarks.csv and print coverage summary. usage: python3 -I merge_landmarks.py"""
import csv, glob, collections
R = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/data/nice/"
COLS = ["ta","year","trial","population","arm","source","model","data_cut_used","landmark_months","predicted_os","page","quote","redacted"]
rows = []
for fn in sorted(glob.glob(R + "landmarks_parts/*.csv")):
    for r in csv.DictReader(open(fn, encoding="utf-8")): rows.append(r)
seen = set(); out = []
for r in rows:
    k = tuple(r[c] for c in COLS)
    if k in seen: continue
    seen.add(k); out.append(r)
out.sort(key=lambda r: (int(r["ta"][2:]), r["trial"], r["population"], r["source"], r["model"], r["arm"], int(float(r["landmark_months"]))))
with open(R + "landmarks.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, COLS, quoting=csv.QUOTE_ALL); w.writeheader(); w.writerows(out)
print("rows", len(out))
tas = sorted({r["ta"] for r in out}, key=lambda t: int(t[2:]))
print("TAs with >=1 row:", len(tas), tas)
base = [r for r in out if r["source"] != "trial KM in TA"]
bytasrc = collections.defaultdict(lambda: [0, 0])
for r in base: bytasrc[r["ta"]][r["redacted"].lower() == "true"] += 1
print("base-case rows non-redacted / redacted by TA:", {t: tuple(v) for t, v in sorted(bytasrc.items(), key=lambda x: int(x[0][2:]))})
# both-arm non-redacted base-case per (ta, population, source)
g = collections.defaultdict(set)
for r in base:
    if r["redacted"].lower() != "true": g[(r["ta"], r["population"], r["source"], r["model"], r["landmark_months"])].add(r["arm"])
both = collections.defaultdict(set)
for (ta, pop, src, model, lm), arms in g.items():
    if len(arms) >= 2: both[ta].add(src)
print("TAs with non-redacted both-arm base-case landmarks (any source):", len(both), {t: sorted(s) for t, s in sorted(both.items(), key=lambda x: int(x[0][2:]))})
c = collections.Counter(src for s in both.values() for src in s)
print("source counts among TAs with both-arm non-redacted:", c)
c2 = collections.Counter(); 
for ta in tas:
    for src in {r["source"] for r in base if r["ta"] == ta and r["redacted"].lower() != "true"}: c2[src] += 1
print("TAs with any non-redacted value by source:", c2)
print("redaction share among base-case rows:", sum(1 for r in base if r["redacted"].lower()=="true"), "/", len(base))
