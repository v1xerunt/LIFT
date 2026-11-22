"""Build data/raw/figs/user_sources.csv: one row per user-supplied trial PDF, with trial name (inventory), slug,
publication date order, cut labels merged with the PMC-derived sources, design (control arm regex), drug class, line.

File names: <TRIAL>_<early|late>_<FirstAuthor>_<Journal>_<Year>.pdf
Cut labels per trial (all publications, PMC + user, ordered by year then file-name cut then author):
first = early, last = late, in between mid, mid2, ...; `cut_order` = rank. A user PDF that is the same paper as a PMC
source (same first author + year) gets the same cut label and `dup_of_pmcid`; downstream the user version is preferred.
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPERS = ROOT / "data/raw/user_pdfs/papers"

CONTROL = {  # control arm by trial design (regex on lower-cased arm label)
    "CheckMate 067": r"^ipi\b|^ipilimumab$|^ipilimumab alone", "CheckMate 066": r"dacarbazine|dtic",
    "CheckMate 057": r"docetaxel", "CheckMate 017": r"docetaxel", "CheckMate 214": r"sunitinib|^sun",
    "CheckMate 227": r"^chemo", "CheckMate 9LA": r"^chemo|^pdc|chemotherapy$", "CheckMate 649": r"^chemo",
    "CheckMate 141": r"investigator|standard|^ic$|single.agent", "CheckMate 025": r"everolimus",
    "CheckMate 743": r"^chemo", "CheckMate 9ER": r"sunitinib|^sun", "CheckMate 078": r"docetaxel",
    "CheckMate 816": r"^chemo", "KEYNOTE-024": r"^chemo|platinum", "KEYNOTE-042": r"^chemo|platinum",
    "KEYNOTE-189": r"placebo", "KEYNOTE-407": r"placebo", "KEYNOTE-006": r"^ipi|ipilimumab",
    "KEYNOTE-010": r"docetaxel", "KEYNOTE-045": r"^chemo|investigator|paclitaxel|docetaxel|vinflunine",
    "KEYNOTE-048": r"cetuximab|extreme", "KEYNOTE-426": r"sunitinib", "KEYNOTE-590": r"placebo",
    "KEYNOTE-177": r"^chemo", "OAK": r"docetaxel", "POPLAR": r"docetaxel", "IMpower110": r"^chemo|platinum",
    "IMpower150": r"^bcp|bevacizumab \+ carboplatin|^bev", "IMpower133": r"placebo", "IMvigor211": r"^chemo",
    "IMbrave150": r"sorafenib", "PACIFIC": r"placebo", "CASPIAN": r"^ep$|^platinum|^etoposide",
    "HIMALAYA": r"sorafenib", "POSEIDON": r"^ct$|^chemo", "JAVELIN Bladder 100": r"^bsc|best supportive care alone",
    "JAVELIN Merkel 200": r"NONE", "JAVELIN Renal 101": r"sunitinib", "EMPOWER-Lung 1": r"^chemo",
    "CA184-024": r"placebo", "ORIENT-11": r"placebo", "ESCORT-1st": r"placebo", "CLEAR": r"sunitinib|^sun",
    "CLEOPATRA": r"placebo", "ALEX": r"crizotinib", "FLAURA": r"standard|comparator|gefitinib|erlotinib",
    "AURA3": r"platinum|^chemo", "COMBI-v": r"vemurafenib", "EMILIA": r"lapatinib|capecitabine",
    "MONALEESA-7": r"placebo", "MONALEESA-3": r"placebo", "LATITUDE": r"placebo", "CHAARTED": r"^adt alone|^adt$|alone$",   # ^adt also matched "ADT+docetaxel" (2026-11-22)
    "STAMPEDE (docetaxel arm)": r"^soc$|soc alone|^control", "TITAN": r"placebo", "SPARTAN": r"placebo",
    "ENZAMET": r"standard|nsaa|nonsteroidal|conventional", "MPACT": r"^gemcitabine$|gemcitabine alone",
}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower().replace("(docetaxel arm)", "_docetaxel"))


NICE = ROOT / "data/raw/user_pdfs/nice_os_km/NICE_OS_KM"     # NICE-frame upload (2026-11-22): <folder>/<PMID>_..._(main|suppN).pdf


def surname(full):
    """PubMed author 'von Minckwitz G' / 'Geyer CE Jr' / 'Abou-Alfa GK' -> 'von Minckwitz' / 'Geyer' / 'Abou-Alfa'."""
    out = []
    for t in str(full).split():
        if re.fullmatch(r"[A-Z]{1,3}|Jr|Sr|II|III|IV", t):
            break
        out.append(t)
    return " ".join(out) or str(full)


def nice_rows(names, inv, slug_of):
    """rows for the NICE-frame PDFs: trial metadata from the inventory (existing trials) or data/raw/nice_trials_meta.csv
    (new trials); author / journal / year from PubMed (data/nice/census_pmid_meta.json); one row per PDF (main and
    supplements share the author-year key and therefore the cut label)."""
    import json
    if not NICE.exists():
        return []
    meta = json.load(open(ROOT / "data/nice/census_pmid_meta.json", encoding="utf-8"))
    nm = pd.read_csv(ROOT / "data/raw/nice_trials_meta.csv").fillna("")
    nmeta = {r.trial: r for r in nm.itertuples()}
    dl = pd.read_csv(ROOT / "data/nice/download_list.csv", dtype=str).fillna("")
    first = {}
    for t, g in dl.groupby("trial"):
        first[t] = g.sort_values("year").pmid.iloc[0]
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    tnames = {norm(t): t for t in dl.trial} | {norm("STAMPEDE"): "STAMPEDE (docetaxel arm)"}
    out = []
    for folder in sorted(p for p in NICE.iterdir() if p.is_dir()):
        trial = tnames.get(norm(folder.name))
        if trial == "CheckMate 017 / 057":
            trial = None                                  # pooled 017/057 paper: handled per panel below
        for f in sorted(folder.glob("*.pdf")):
            m = re.match(r"(\d{6,9})_.*_(\d{4})_(main|supp\d+)$", f.stem)
            if not m:
                print("skip", f.name); continue
            pmid, kind = m.group(1), m.group(3)
            md = meta.get(pmid, {})
            author, journal, year = surname(md.get("first_author", "")), md.get("journal", ""), int(md.get("year") or m.group(2))
            for tr in ([trial] if trial else ["CheckMate 017", "CheckMate 057"]):
                key = re.sub(r"[^a-z0-9]", "", tr.lower())
                if tr in nmeta:
                    r = nmeta[tr]; dclass, cancer, line, cre = r.drug_class, r.indication, r.line, r.control_regex
                else:
                    ri = inv[inv.trial == names.get(key, tr)]
                    if ri.empty:
                        print("no metadata", tr, f.name); continue
                    ri = ri.iloc[0]; ind = str(ri.indication)
                    dclass, cancer = ri.drug_class, ind
                    line = "1L" if re.search(r"\b1L\b|first", ind, re.I) else "2L" if re.search(r"\b2L\b", ind) else ind
                    cre = CONTROL.get(ri.trial, "^$"); tr = ri.trial
                out.append(dict(trial=tr, trial_slug=slug_of.get(tr, slug(tr)), cut_raw="early" if first.get(trial or "CheckMate 017 / 057") == pmid else "late",
                                author=author.split()[0] if author else "", journal=journal, year=year,
                                pub_ref=f"{author} {journal} {year}" + ("" if kind == "main" else f" ({kind})"),
                                pdf=str(f.relative_to(ROOT)), stem=f"NICE__{folder.name}__{pmid}_{kind}", drug_class=dclass,
                                cancer=cancer, line=line, control_regex=r"^control\b|" + cre, pmid=pmid, nice_kind=kind,
                                pop_regex="" if trial else {"CheckMate 017": r"(?<!non)(?<!non-)squamous|\b017\b|\bsq\b",
                                                            "CheckMate 057": r"non-?squamous|\b057\b|\bnsq\b"}[tr]))
    print(len(out), "NICE-frame PDF rows")
    return out


def main():
    inv = pd.read_csv(ROOT / "data/raw/multicut_inventory.csv")
    names = {re.sub(r"[^a-z0-9]", "", t.lower()): t for t in inv.trial}
    src = pd.read_csv(ROOT / "data/raw/figs/sources.csv")
    slug_of = dict(zip(src.trial, src.trial_slug))
    rows = []
    for f in sorted(PAPERS.glob("*.pdf")):
        m = re.match(r"(.+?)_(early|late)_(.+)_(\d{4})$", f.stem)
        if not m:
            print("skip", f.name); continue
        tkey = re.sub(r"[^a-z0-9]", "", m.group(1).lower())
        trial = names.get(tkey)
        if trial is None:
            print("unknown trial", f.name); continue
        author = m.group(3).split("_")[0]
        journal = " ".join(m.group(3).split("_")[1:])
        r = inv[inv.trial == trial].iloc[0]
        ind = str(r.indication)
        line = "1L" if re.search(r"\b1L\b|first", ind, re.I) else "2L" if re.search(r"\b2L\b", ind) else ind
        rows.append(dict(trial=trial, trial_slug=slug_of.get(trial, slug(trial)), cut_raw=m.group(2), author=author,
                         journal=journal, year=int(m.group(4)), pub_ref=f"{author} {journal} {m.group(4)}",
                         pdf=str(f.relative_to(ROOT)), stem=f.stem, drug_class=r.drug_class, cancer=ind, line=line,
                         control_regex=r"^control\b|" + CONTROL.get(trial, "^$")))  # a label 'Control' is always the control arm
    rows += nice_rows(names, inv, slug_of)
    us = pd.DataFrame(rows)
    # merge with PMC-derived publications to assign cut labels by date
    pubs = []
    for _, u in us.iterrows():
        pubs.append(dict(trial=u.trial, key=f"{u.author.lower()}{u.year}", year=u.year,
                         rank_raw=0 if u.cut_raw == "early" else 1, origin="user", ref=u.stem))
    for _, s in src.iterrows():
        mm = re.match(r"([A-Za-z'\-]+)\s.*?((?:19|20)\d\d)", str(s.pub_ref))
        if not mm:
            continue
        pubs.append(dict(trial=s.trial, key=f"{mm.group(1).lower()}{mm.group(2)}", year=int(mm.group(2)),
                         rank_raw=0 if s.cut == "early" else 1, origin="pmc", ref=s.pmcid))
    P = pd.DataFrame(pubs)
    lab = {}
    for trial, g in P.groupby("trial"):
        keys = g.sort_values(["year", "rank_raw", "key"]).key.drop_duplicates().tolist()
        n = len(keys)
        for i, k in enumerate(keys):
            if n == 1:
                c = g[g.key == k].iloc[0]
                L = "early" if c.rank_raw == 0 else "late"
            elif i == 0:
                L = "early"
            elif i == n - 1:
                L = "late"
            else:
                L = "mid" if i == 1 else f"mid{i}"
            lab[(trial, k)] = (L, i + 1, n)
    us["cut"] = [lab[(t, f"{a.lower()}{y}")][0] for t, a, y in zip(us.trial, us.author, us.year)]
    us["cut_order"] = [lab[(t, f"{a.lower()}{y}")][1] for t, a, y in zip(us.trial, us.author, us.year)]
    us["n_pubs_trial"] = [lab[(t, f"{a.lower()}{y}")][2] for t, a, y in zip(us.trial, us.author, us.year)]
    dup = {}
    for _, s in src.iterrows():
        mm = re.match(r"([A-Za-z'\-]+)\s.*?((?:19|20)\d\d)", str(s.pub_ref))
        if mm:
            dup[(s.trial, f"{mm.group(1).lower()}{mm.group(2)}")] = s.pmcid
    us["dup_of_pmcid"] = [dup.get((t, f"{a.lower()}{y}"), "") for t, a, y in zip(us.trial, us.author, us.year)]
    # cut labels for the PMC sources under the merged ordering (for curate.py)
    def pkey(ref):
        mm = re.match(r"([A-Za-z'\-]+)\s.*?((?:19|20)\d\d)", str(ref))
        return f"{mm.group(1).lower()}{mm.group(2)}" if mm else None
    src["cut_merged"] = [lab.get((s.trial, pkey(s.pub_ref)), (s.cut,))[0] for _, s in src.iterrows()]
    src["cut_order"] = [lab.get((s.trial, pkey(s.pub_ref)), (None, None))[1] for _, s in src.iterrows()]
    src.to_csv(ROOT / "data/raw/figs/sources_cutmerged.csv", index=False)
    us.to_csv(ROOT / "data/raw/figs/user_sources.csv", index=False)
    print(us[["trial", "cut_raw", "cut", "cut_order", "n_pubs_trial", "pub_ref", "dup_of_pmcid"]].to_string())


if __name__ == "__main__":
    main()
