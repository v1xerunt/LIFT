#!/usr/bin/env python3
"""Validate subagent census rows: every evidence_quote must be a verbatim substring (whitespace-collapsed,
case-insensitive) of data/raw/nice_census/chapters/<TA>.txt; vocabularies checked; every frame TA covered once.
usage: python3 -I scripts/nice/validate_census.py data/nice/census_parts/*.csv"""
import csv, json, re, sys
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/"
COLS = ["ta", "pivotal_trials", "trial_design", "comparator", "os_evidence", "setting", "intervention_type", "evidence_quote", "notes"]
DESIGN = {"randomised phase 3", "randomised phase 2/3", "randomised phase 2", "single-arm", "non-randomised comparative",
          "indirect comparison only", "no clinical evidence"}
OS = {"yes", "immature", "no"}
SET = {"advanced/metastatic", "early/perioperative", "other"}
INT = {"systemic drug", "radiopharmaceutical", "other"}
norm = lambda s: re.sub(r"\s+", " ", s.replace("‑", "-")).strip().lower()
frame = [json.loads(l)["ta"] for l in open(ROOT + "data/nice/census_snippets.jsonl", encoding="utf-8")]
seen, bad = {}, 0
for fn in sys.argv[1:]:
    rows = list(csv.DictReader(open(fn, encoding="utf-8")))
    if rows and list(rows[0].keys()) != COLS: print(fn, "HEADER", list(rows[0].keys())); bad += 1; continue
    for i, r in enumerate(rows, 2):
        e = []
        if r["ta"] in seen: e.append("duplicate TA (also in %s)" % seen[r["ta"]])
        seen[r["ta"]] = fn
        if r["trial_design"] not in DESIGN: e.append("trial_design '%s'" % r["trial_design"])
        if r["os_evidence"] not in OS: e.append("os_evidence '%s'" % r["os_evidence"])
        if r["setting"] not in SET: e.append("setting '%s'" % r["setting"])
        if r["intervention_type"] not in INT: e.append("intervention_type '%s'" % r["intervention_type"])
        try:
            t = norm(open(ROOT + f"data/raw/nice_census/chapters/{r['ta']}.txt", encoding="utf-8").read())
            if r["evidence_quote"] and norm(r["evidence_quote"]) not in t: e.append("quote not verbatim")
            if not r["evidence_quote"] and r["trial_design"] != "no clinical evidence": e.append("missing quote")
        except FileNotFoundError: e.append("no text file")
        if e: bad += 1; print(f"{fn}:{i} {r['ta']}: " + "; ".join(e))
miss = [t for t in frame if t not in seen]
print(f"checked {len(seen)} TAs, {bad} with problems; frame TAs missing: {len(miss)} {miss[:20]}")
