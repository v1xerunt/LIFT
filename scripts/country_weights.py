#!/usr/bin/env python3
"""Per-trial country weights for background mortality -> data/real/trial_country_weights.csv (trial, iso3, weight, basis).
basis = 'ctgov_sites' (share of ClinicalTrials.gov sites per country) or 'paper_regions' (region shares reported in the
paper's Table 1; within-region country mix = pooled ClinicalTrials.gov sites of all other trials in that region) or
'global_default' (no country / region information: pooled sites of all trials).
WHO life tables have no Taiwan / Hong Kong: proxies KOR / JPN (similar life expectancy).
usage: python3 -I scripts/country_weights.py"""
import csv, collections
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[0]) + "/"
ISO = {"United States": "USA", "Japan": "JPN", "France": "FRA", "Germany": "DEU", "Spain": "ESP", "Italy": "ITA", "United Kingdom": "GBR",
       "Australia": "AUS", "China": "CHN", "Russia": "RUS", "Canada": "CAN", "Brazil": "BRA", "South Korea": "KOR", "Poland": "POL",
       "Taiwan": "KOR", "Argentina": "ARG", "Ukraine": "UKR", "Netherlands": "NLD", "Mexico": "MEX", "Belgium": "BEL", "Turkey (Türkiye)": "TUR",
       "Hungary": "HUN", "Romania": "ROU", "Israel": "ISR", "Czechia": "CZE", "Greece": "GRC", "Austria": "AUT", "Denmark": "DNK",
       "Switzerland": "CHE", "Thailand": "THA", "Sweden": "SWE", "Ireland": "IRL", "Chile": "CHL", "Portugal": "PRT", "New Zealand": "NZL",
       "South Africa": "ZAF", "Bulgaria": "BGR", "Peru": "PER", "Hong Kong": "JPN", "Colombia": "COL", "Finland": "FIN", "Slovakia": "SVK",
       "India": "IND", "Singapore": "SGP", "Norway": "NOR", "Malaysia": "MYS", "Serbia": "SRB", "Philippines": "PHL", "Lebanon": "LBN",
       "Guatemala": "GTM", "Georgia": "GEO", "Vietnam": "VNM", "Costa Rica": "CRI", "Latvia": "LVA", "Ecuador": "ECU",
       "Bosnia and Herzegovina": "BIH", "Jordan": "JOR", "North Macedonia": "MKD", "Slovenia": "SVN", "Belarus": "BLR", "Croatia": "HRV",
       "Egypt": "EGY", "Lithuania": "LTU", "Saudi Arabia": "SAU", "United Arab Emirates": "ARE", "Puerto Rico": "USA", "Estonia": "EST",
       "Luxembourg": "LUX", "Iceland": "ISL", "Pakistan": "PAK", "Indonesia": "IDN", "Tunisia": "TUN", "Morocco": "MAR", "Kazakhstan": "KAZ",
       "Moldova": "MDA", "Panama": "PAN", "Uruguay": "URY", "Dominican Republic": "DOM", "Venezuela": "VEN", "Iran": "IRN", "Cyprus": "CYP"}
EA = {"CHN", "JPN", "KOR"}; NA = {"USA", "CAN"}
WEU = {"GBR", "FRA", "DEU", "ESP", "ITA", "NLD", "BEL", "CHE", "AUT", "IRL", "PRT", "SWE", "NOR", "DNK", "FIN", "GRC", "LUX", "ISL", "CYP"}
EEU = {"POL", "RUS", "UKR", "HUN", "ROU", "CZE", "BGR", "SVK", "SRB", "GEO", "LVA", "LTU", "BIH", "MKD", "SVN", "BLR", "HRV", "EST", "MDA"}
LAT = {"BRA", "ARG", "MEX", "CHL", "PER", "COL", "GTM", "CRI", "ECU", "PAN", "URY", "DOM", "VEN"}
EU = WEU | EEU
# region shares from the papers' baseline tables (both arms pooled; main session read the PDFs 2026-11-21)
PAPER = {
    "KEYNOTE-010": [("EA", 0.19), ("notEA", 0.81)],                       # Herbst Lancet 2016 Table 1 (east Asia 18-19%)
    "KEYNOTE-024": [("EA", 0.131), ("notEA", 0.869)],                     # Reck NEJM 2016 Table 1 (13.6 / 12.6%)
    "KEYNOTE-042": [("EA", 0.30), ("EU", 0.23), ("LAT", 0.20), ("OTH_EA_EU_LAT", 0.27)],   # Mok Lancet 2019 Table 1
    "KEYNOTE-189": [("EU", 0.607), ("NA", 0.255), ("EA", 0.016), ("OTH_EU_NA_EA", 0.122)],  # Gandhi NEJM 2018 Table 1
    "KEYNOTE-407": [("EA", 0.19), ("notEA", 0.81)],                       # Paz-Ares NEJM 2018 Table 1 (19.4 / 18.5%)
    "KEYNOTE-426": [("NA", 0.24), ("WEU", 0.244), ("ROW_NA_WEU", 0.516)],  # Rini NEJM 2019 Table 1
}
GLOBAL_DEFAULT = ["KEYNOTE-006", "KEYNOTE-045", "KEYNOTE-048", "KEYNOTE-177"]   # no region table in the available text


def members(code):
    return {"EA": EA, "NA": NA, "WEU": WEU, "EU": EU, "LAT": LAT}.get(code)


rows = list(csv.DictReader(open(ROOT + "data/real/trial_countries.csv", encoding="utf-8")))
site = collections.defaultdict(collections.Counter)
for r in rows:
    if r["status"] == "ok": site[r["trial"]][ISO.get(r["country"], "UNK")] += int(r["n_sites"])
unk = {r["country"] for r in rows if r["status"] == "ok" and r["country"] not in ISO}
if unk: print("WARNING unmapped countries (dropped):", unk)
pooled = collections.Counter()
for t, c in site.items(): pooled.update({k: v for k, v in c.items() if k != "UNK"})


def mix(keep):
    sub = {k: v for k, v in pooled.items() if keep(k)}; s = sum(sub.values()); return {k: v / s for k, v in sub.items()}


out = []
trials = sorted({r["trial"] for r in csv.DictReader(open(ROOT + "data/real/curves.csv", encoding="utf-8"))})
for t in trials:
    w = collections.Counter(); basis = ""
    if t in PAPER:
        basis = "paper_regions"
        for code, share in PAPER[t]:
            if code == "notEA": m = mix(lambda k: k not in EA)
            elif code.startswith(("OTH_", "ROW_")):
                excl = set().union(*[members(x) for x in code.split("_")[1:]]); m = mix(lambda k: k not in excl)
            else: m = mix(lambda k, s=members(code): k in s)
            for k, v in m.items(): w[k] += share * v
    elif site.get(t):
        basis = "ctgov_sites"; s = sum(v for k, v in site[t].items() if k != "UNK")
        for k, v in site[t].items():
            if k != "UNK": w[k] = v / s
    else:
        basis = "global_default"; w.update(mix(lambda k: True))
    for k, v in sorted(w.items(), key=lambda x: -x[1]):
        out.append(dict(trial=t, iso3=k, weight=round(v, 6), basis=basis))
with open(ROOT + "data/real/trial_country_weights.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, ["trial", "iso3", "weight", "basis"]); wr.writeheader(); wr.writerows(out)
b = collections.Counter(); [b.update([r["basis"]]) for r in {r["trial"]: r for r in out}.values()]
print(len(trials), "trials;", dict(b))
for t in trials:
    top = [r for r in out if r["trial"] == t][:4]
    print(f"  {t:28s} {top[0]['basis']:14s} " + " ".join(f"{r['iso3']} {100 * r['weight']:.0f}%" for r in top))
