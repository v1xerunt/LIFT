#!/usr/bin/env python3
"""Per-trial country mix from ClinicalTrials.gov API v2 (site counts per country; a proxy for patient distribution).
usage: python3 -I scripts/ctgov_countries.py  -> data/real/trial_countries.csv (+ raw JSON in data/raw/ctgov_locations/)"""
import csv, json, os, time, urllib.request, collections
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[0]) + "/"
RAW = ROOT + "data/raw/ctgov_locations/"
ncts = {}
for r in csv.DictReader(open(ROOT + "data/real/curves.csv", encoding="utf-8")):
    if r["nct_id"]: ncts[r["nct_id"].strip()] = r["trial"]
out = []
for nct, trial in sorted(ncts.items()):
    f = RAW + nct + ".json"
    if not os.path.exists(f):
        url = f"https://clinicaltrials.gov/api/v2/studies/{nct}?fields=protocolSection.contactsLocationsModule,protocolSection.designModule.enrollmentInfo"
        for k in range(4):
            try:
                data = urllib.request.urlopen(url, timeout=40).read(); open(f, "wb").write(data); break
            except Exception as e:
                time.sleep(2 ** k)
        time.sleep(0.3)
    if not os.path.exists(f): out.append(dict(trial=trial, nct_id=nct, country="", n_sites=0, status="fetch_failed")); continue
    d = json.load(open(f, encoding="utf-8"))
    locs = d.get("protocolSection", {}).get("contactsLocationsModule", {}).get("locations", [])
    cnt = collections.Counter(l.get("country", "") for l in locs if l.get("country"))
    if not cnt: out.append(dict(trial=trial, nct_id=nct, country="", n_sites=0, status="no_locations")); continue
    for c, n in cnt.most_common(): out.append(dict(trial=trial, nct_id=nct, country=c, n_sites=n, status="ok"))
with open(ROOT + "data/real/trial_countries.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, ["trial", "nct_id", "country", "n_sites", "status"]); w.writeheader(); w.writerows(out)
st = collections.Counter((r["trial"], r["status"]) for r in out)
ok = sorted({r["trial"] for r in out if r["status"] == "ok"}); bad = sorted({r["trial"] for r in out if r["status"] != "ok"})
print(len(ncts), "NCT ids;", len(ok), "trials with locations;", len(bad), "without:", bad)
