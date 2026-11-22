"""Merge per-batch fact extractions (data/real/_work/facts/facts_*.csv; reader agents with verbatim quotes)
into data/real/paper_facts.csv. Adds `quote_check` (value digits found in the quote) and `source_kind`."""
import glob, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
fs = sorted(glob.glob(str(ROOT / "data/real/_work/facts/facts_*.csv")))
df = pd.concat([pd.read_csv(f, dtype=str).assign(batch=Path(f).stem) for f in fs], ignore_index=True).fillna("")
df = df[["trial", "cut", "pdf", "population", "field", "arm", "value", "page", "quote", "batch"]]
df["source_kind"] = ["pmc_fulltext" if p.startswith("PMC") else "user_pdf" for p in df.pdf]


def chk(v, q):
    v = str(v).strip()
    if not v:
        return False
    qn = re.sub(r"[·∙]", ".", q)
    if re.fullmatch(r"-?\d+(\.\d+)?", v):
        return v in qn or v.rstrip("0").rstrip(".") in qn
    return all(tok.lower() in qn.lower() for tok in re.findall(r"\w+", v)[:3])


df["quote_check"] = [chk(v, q) for v, q in zip(df.value, df.quote)]
df = df.drop_duplicates(subset=["pdf", "population", "field", "arm", "value"])
# cut labels change when a publication is inserted into a trial's sequence: take the CURRENT label of each paper from the
# source manifests (user PDFs by path, PMC papers by pmcid), not the label recorded at extraction time (2026-11-22)
cutmap = {}
us = ROOT / "data/raw/figs/user_sources.csv"
if us.exists():
    u = pd.read_csv(us, dtype=str).fillna("")
    cutmap.update(dict(zip(u.pdf, u.cut)))
sc = ROOT / "data/raw/figs/sources_cutmerged.csv"
if sc.exists():
    s2 = pd.read_csv(sc, dtype=str).fillna("")
    cutmap.update({k: v for k, v in zip(s2.pmcid, s2.cut_merged) if k and v})
old_cut = df.cut.copy()
df["cut"] = [cutmap.get(p, c) for p, c in zip(df.pdf, df.cut)]
print("cut labels refreshed from manifests:", int((old_cut != df.cut).sum()), "rows changed")
df.to_csv(ROOT / "data/real/paper_facts.csv", index=False)
print(len(df), "facts from", df.pdf.nunique(), "publications;", int((~df.quote_check).sum()), "rows where the value is not literally in the quote")
print(df.field.value_counts().head(15).to_string())
