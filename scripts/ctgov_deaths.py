"""Fetch all-cause deaths per arm from ClinicalTrials.gov results (API v2) for every trial with an NCT id.

Output data/real/ctgov_deaths.csv: nct_id, trial, group_title, deaths, at_risk, results_first_posted,
last_update_posted, primary_completion_date. These counts refer to the results-posting data cut and are used
as an independent external check of reconstructed death counts (matched to the closest cut in time).

python scripts/ctgov_deaths.py
"""
import json, time, urllib.request
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ",".join(["protocolSection.identificationModule.briefTitle",
                   "protocolSection.statusModule.primaryCompletionDateStruct",
                   "protocolSection.statusModule.resultsFirstPostDateStruct",
                   "protocolSection.statusModule.lastUpdatePostDateStruct",
                   "resultsSection.adverseEventsModule.eventGroups"])


def fetch(nct):
    url = f"https://clinicaltrials.gov/api/v2/studies/{nct}?fields={FIELDS}"
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except Exception as e:
            err = e; time.sleep(2 ** k)
    raise err


def main():
    # one registration per trial, from curves.csv (NCT ids verified / corrected in scripts/digitize/curate.py NCT_FIX)
    ids = pd.read_csv(ROOT / "data/real/curves.csv")[["trial", "nct_id"]].dropna().drop_duplicates()
    rows = []
    for _, r in ids.iterrows():
        for nct in str(r.nct_id).replace(";", ",").split(","):
            nct = nct.strip()
            if not nct.startswith("NCT"): continue
            try:
                d = fetch(nct)
            except Exception as e:
                rows.append(dict(nct_id=nct, trial=r.trial, error=str(e))); continue
            st = d.get("protocolSection", {}).get("statusModule", {})
            groups = d.get("resultsSection", {}).get("adverseEventsModule", {}).get("eventGroups", [])
            if not groups:
                rows.append(dict(nct_id=nct, trial=r.trial, error="no results posted")); continue
            for g in groups:
                rows.append(dict(nct_id=nct, trial=r.trial, group_title=g.get("title"), deaths=g.get("deathsNumAffected"),
                                 at_risk=g.get("deathsNumAtRisk"),
                                 results_first_posted=st.get("resultsFirstPostDateStruct", {}).get("date"),
                                 last_update_posted=st.get("lastUpdatePostDateStruct", {}).get("date"),
                                 primary_completion_date=st.get("primaryCompletionDateStruct", {}).get("date")))
            time.sleep(0.3)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data/real/ctgov_deaths.csv", index=False)
    ok = df[df.get("deaths").notna()] if "deaths" in df else df.iloc[:0]
    print(f"{df.nct_id.nunique()} NCT ids; {ok.nct_id.nunique()} with deaths per arm; {len(ok)} arm rows")


if __name__ == "__main__":
    main()
