#!/usr/bin/env python3
"""Validate landmark rows against the pdftotext pages they cite.
usage: python3 -I validate_landmarks.py PART.csv [PART2.csv ...]
Checks: header; source vocabulary; page ref '<TAdir>/<file stem>:p<N>' resolves to data/nice/txt/<TAdir>/<stem>.txt page N;
quote is a verbatim substring of that page (whitespace collapsed, case-insensitive); non-redacted rows: predicted_os in [0,1]
and a numeric token in the quote equals predicted_os*100 (+-0.051) or predicted_os (+-0.0006); redacted rows: predicted_os empty."""
import csv, re, sys, os
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/data/nice/txt"
COLS = ["ta","year","trial","population","arm","source","model","data_cut_used","landmark_months","predicted_os","page","quote","redacted"]
SRC = {"company base case","ERG base case","committee preferred","trial KM in TA"}
_cache = {}
def pages(path):
    if path not in _cache:
        _cache[path] = open(path, encoding="utf-8", errors="replace").read().split("\f")
    return _cache[path]
def norm(s): return re.sub(r"\s+", " ", s).strip().lower()
def nums(q):
    out = []
    for m in re.finditer(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%?", q): out.append(float(m.group(1)))
    return out
bad = 0; tot = 0
for fn in sys.argv[1:]:
    rows = list(csv.DictReader(open(fn, encoding="utf-8")))
    if not rows: print(fn, "EMPTY"); continue
    if list(rows[0].keys()) != COLS: print(fn, "HEADER MISMATCH", list(rows[0].keys())); bad += 1; continue
    for i, r in enumerate(rows, 2):
        tot += 1; errs = []
        if r["source"] not in SRC: errs.append("source '%s' not in vocabulary" % r["source"])
        m = re.match(r"^(TA\d+)/([^:]+):p(\d+)$", r["page"].strip())
        if not m: errs.append("page ref format")
        else:
            p = os.path.join(ROOT, m.group(1), m.group(2) + ".txt")
            if not os.path.exists(p): errs.append("no such text file " + p)
            else:
                pg = pages(p); n = int(m.group(3))
                if n < 1 or n > len(pg): errs.append("page out of range")
                elif norm(r["quote"]) not in norm(pg[n-1]): errs.append("quote not verbatim on page")
        red = r["redacted"].strip().lower() == "true"
        if r["redacted"].strip().lower() not in ("true","false"): errs.append("redacted must be true/false")
        if red:
            if r["predicted_os"].strip(): errs.append("redacted row has a value")
        else:
            try:
                v = float(r["predicted_os"]);
                if not 0 <= v <= 1: errs.append("predicted_os outside 0-1")
                else:
                    ok = any(abs(x - v*100) <= 0.051 or abs(x - v) <= 0.0006 for x in nums(r["quote"]))
                    if not ok: errs.append("value %s not found in quote" % r["predicted_os"])
            except ValueError: errs.append("predicted_os not numeric")
        try: int(float(r["landmark_months"]))
        except ValueError: errs.append("landmark_months not numeric")
        if errs: bad += 1; print(f"{fn}:{i}: {r['ta']} {r['arm'][:25]} {r['landmark_months']}m ->", "; ".join(errs))
print(f"checked {tot} rows, {bad} with problems")
