#!/usr/bin/env python3
"""Concatenate data/nice/rows/TA*.csv (one file per TA bundle) into data/nice/ta_scoping.csv with validation.
Order: by bundle order below, original-stage rows first inside each file. Run: python3 -I scripts/nice/build_scoping_csv.py"""
import csv, glob, os, sys
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/data/nice"
HDR = "TA,appraisal_stage,year,drug,comparator,indication,trial,data_cut_used,os_base_case_model_intervention,os_base_case_model_comparator,committee_preferred_model,extrapolated_landmark_os,mean_os_or_life_years,time_horizon,figure_digitizable,redaction_notes,notes".split(",")
ORDER = ["TA655", "TA713", "TA531", "TA400", "TA780", "TA798", "TA683", "TA638", "TA788", "TA724", "TA661"]
out = []
for b in ORDER:
    f = os.path.join(ROOT, "rows", b + ".csv")
    if not os.path.exists(f): print("MISSING", f); continue
    rows = list(csv.DictReader(open(f, newline="")))
    for r in rows:
        extra = set(r) - set(HDR); miss = set(HDR) - set(r)
        if extra or miss: print("SCHEMA MISMATCH", f, extra, miss); sys.exit(1)
        r["source_bundle"] = b
        out.append(r)
with open(os.path.join(ROOT, "ta_scoping.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, HDR + ["source_bundle"], quoting=csv.QUOTE_MINIMAL); w.writeheader(); w.writerows(out)
print(len(out), "rows ->", os.path.join(ROOT, "ta_scoping.csv"))
