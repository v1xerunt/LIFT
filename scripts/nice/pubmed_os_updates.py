#!/usr/bin/env python3
"""For each trial name, list PubMed articles that report overall survival (candidate OS data cuts).
Query: "<name>"[tiab] AND ("overall survival"[tiab] OR survival[ti]) NOT (review[pt] OR comment[pt] OR editorial[pt] OR letter[pt])
Output: data/nice/census_pubmed.csv (trial, pmid, year, journal, title, os_in_title, update_words) and a per-trial summary.
Raw JSON cached in data/raw/pubmed_census/.
usage: python3 -I scripts/nice/pubmed_os_updates.py trials.tsv   (trial<TAB>drug per line; drug optional)
Query v2: trial-name variants AND drug name AND overall survival, restricted to trial publication types."""
import csv, json, os, re, sys, time, urllib.parse, urllib.request
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/"
RAW = ROOT + "data/raw/pubmed_census/"
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
UPD = r"updated|update|final|long-term|longer|follow-up|5-year|five-year|4-year|3-year|2-year|year outcomes|extended"


def fetch(url, path):
    if os.path.exists(path): return json.load(open(path, encoding="utf-8"))
    for k in range(4):
        try:
            d = json.loads(urllib.request.urlopen(url, timeout=60).read()); json.dump(d, open(path, "w")); time.sleep(0.4); return d
        except Exception:
            time.sleep(2 ** k)
    return None


def main(fn):
    os.makedirs(RAW, exist_ok=True)
    items = [l.rstrip("\n").split("\t") for l in open(fn, encoding="utf-8") if l.strip()]
    out, summ = [], []
    for it in items:
        name, drug = it[0].strip(), (it[1].strip() if len(it) > 1 else "")
        slug = "v2_" + re.sub(r"[^A-Za-z0-9]+", "_", name + "_" + drug)
        base = re.sub(r"\s*\(.*?\)", "", name)
        variants = {base, base.replace("-", " "), base.replace(" ", "-"), base.replace("-", ""), base.replace(" ", "")}
        q = "(" + " OR ".join(f'"{v}"[tiab]' for v in variants if v) + ")"
        if drug: q += f" AND {drug}[tiab]"
        q += (' AND ("overall survival"[tiab] OR survival[ti]) AND ("Clinical Trial"[pt] OR "Randomized Controlled Trial"[pt] OR "Clinical Trial, Phase III"[pt] OR "Multicenter Study"[pt])'
              ' NOT (review[pt] OR comment[pt] OR editorial[pt] OR letter[pt])')
        s = fetch(EU + "esearch.fcgi?" + urllib.parse.urlencode(dict(db="pubmed", retmode="json", retmax=100, term=q)), RAW + f"{slug}_search.json")
        ids = s["esearchresult"]["idlist"] if s else []
        rows = []
        if ids:
            m = fetch(EU + "esummary.fcgi?" + urllib.parse.urlencode(dict(db="pubmed", retmode="json", id=",".join(ids))), RAW + f"{slug}_summary.json")
            for pid in ids:
                r = (m or {}).get("result", {}).get(pid, {})
                t = r.get("title", "")
                rows.append(dict(trial=name, pmid=pid, year=r.get("pubdate", "")[:4], journal=r.get("source", ""), title=t,
                                 os_in_title=bool(re.search(r"overall survival", t, re.I)), update_words=bool(re.search(UPD, t, re.I))))
        out += rows
        summ.append(dict(trial=name, n_hits=len(rows), n_os_title=sum(r["os_in_title"] for r in rows),
                         n_update=sum(r["os_in_title"] and r["update_words"] for r in rows),
                         years=",".join(sorted({r["year"] for r in rows}))))
        print(f"{name:30s} hits {len(rows):3d}  OS-in-title {summ[-1]['n_os_title']:2d}  OS-update {summ[-1]['n_update']:2d}", flush=True)
    with open(ROOT + "data/nice/census_pubmed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["trial", "pmid", "year", "journal", "title", "os_in_title", "update_words"], quoting=csv.QUOTE_ALL); w.writeheader(); w.writerows(out)
    with open(ROOT + "data/nice/census_pubmed_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["trial", "n_hits", "n_os_title", "n_update", "years"]); w.writeheader(); w.writerows(summ)


if __name__ == "__main__":
    main(sys.argv[1])
