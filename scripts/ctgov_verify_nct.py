"""Check every trial's NCT id in data/real/curves.csv against its ClinicalTrials.gov record (API v2).

For each (trial, nct_id) fetches acronym, brief title, official title and secondary ids; raw JSON is cached in
data/raw/ctgov_nct/. Writes data/real/nct_check.csv with name_match = the trial's name (or its number) appears in
the acronym / titles / secondary ids. Non-matches are reviewed by hand and fixed in scripts/digitize/curate.py NCT_FIX.
Extra ids to look up (e.g. candidates for trials with no id) can be passed as TRIAL=NCT arguments.

python3 -I scripts/ctgov_verify_nct.py ["ATTRACTION-3=NCT02569242" ...]
"""
import json, re, sys, time, urllib.request
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ctgov_nct"
FIELDS = "protocolSection.identificationModule"


def fetch(nct):
    p = RAW / f"{nct}.json"
    if p.exists(): return json.loads(p.read_text(encoding="utf-8"))
    url = f"https://clinicaltrials.gov/api/v2/studies/{nct}?fields={FIELDS}"
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                d = json.load(r)
            p.write_text(json.dumps(d), encoding="utf-8"); time.sleep(0.3); return d
        except Exception as e:
            err = e; time.sleep(2 ** k)
    return {"error": str(err)}


def norm(s): return re.sub(r"[^a-z0-9]", "", str(s).lower())


def keys(trial):
    """Name variants that should appear in the registration: full name, name without parenthesis, trial number."""
    base = re.sub(r"\s*\(.*?\)", "", trial)
    ks = {norm(trial), norm(base)}
    m = re.search(r"(\d{2,5})", base)
    if m: ks.add(m.group(1))
    return {k for k in ks if len(k) >= 3}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(ROOT / "data/real/curves.csv")[["trial", "nct_id"]].drop_duplicates()
    pairs = []
    for _, r in ids.iterrows():
        for nct in str(r.nct_id).replace(";", ",").split(","):
            pairs.append((r.trial, nct.strip() if nct.strip().startswith("NCT") else ""))
    for a in sys.argv[1:]:
        t, n = a.split("="); pairs.append((t, n))
    rows = []
    for trial, nct in sorted(set(pairs)):
        if not nct:
            rows.append(dict(trial=trial, nct_id="", name_match=False, note="no NCT id")); continue
        d = fetch(nct)
        im = d.get("protocolSection", {}).get("identificationModule", {})
        sec = ";".join(x.get("id", "") for x in im.get("secondaryIdInfos", []))
        hay = norm(" ".join([im.get("acronym", ""), im.get("briefTitle", ""), im.get("officialTitle", ""), sec]))
        rows.append(dict(trial=trial, nct_id=nct, acronym=im.get("acronym", ""), brief_title=im.get("briefTitle", ""),
                         org_study_id=im.get("orgStudyIdInfo", {}).get("id", ""), secondary_ids=sec,
                         name_match=any(k in hay for k in keys(trial)), note=d.get("error", "")))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data/real/nct_check.csv", index=False)
    print(f"{len(out)} (trial, NCT) rows; name match {out.name_match.sum()}; review:")
    print(out[~out.name_match][["trial", "nct_id", "acronym", "org_study_id", "brief_title"]].to_string(max_colwidth=90))


if __name__ == "__main__":
    main()
