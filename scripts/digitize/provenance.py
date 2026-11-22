"""Provenance helpers for the multi-cut dataset (docs/DATASET_STANDARD.md section 1).

- source identifiers (NCT, DOI, PMID, PMCID) per publication (PMC article or user PDF)
- source image path + SHA256 + render dpi
- reader metadata: data/raw/figs/reader_log.csv (out_json, reader, reader_version, prompt_version, escalated, batch,
  date, note) and/or a '_reader' dict inside the read JSON (takes precedence)
- manual overrides recorded in the read JSON ('override', 'mask_boxes')
- paper facts (data/real/paper_facts.csv) lookups: N / deaths per arm, data cutoff, follow-up
"""
import hashlib, json, re
from collections import Counter
from functools import lru_cache
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "data/raw/figs"
REAL = ROOT / "data/real"


@lru_cache(maxsize=None)
def sha256(path):
    h = hashlib.sha256()
    with open(ROOT / path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _nct(text):
    c = Counter(re.findall(r"NCT\s?0\d{7}", text))
    return re.sub(r"\s", "", c.most_common(1)[0][0]) if c else ""


def _doi(text):
    m = re.search(r"(?:doi(?:\.org)?[:/]\s*|DOI:\s*)(10\.\d{4,9}/[^\s\"<>,;]+)", text, re.I)
    return m.group(1).rstrip(".)") if m else ""


@lru_cache(maxsize=None)
def pub_ids_pmc(pmcid):
    d = FIG / pmcid
    out = dict(pmcid=pmcid, doi="", nct_id="", pmid="")
    mj = d / "meta.json"
    if mj.exists():
        m = json.load(open(mj))
        out["doi"] = m.get("doi") or ""
        out["pmid"] = str(m.get("pmid") or "")
    for name in ("article.txt", "text.txt"):
        if (d / name).exists():
            t = (d / name).read_text(errors="ignore")
            out["nct_id"] = _nct(t)
            out["doi"] = out["doi"] or _doi(t)
            break
    return out


@lru_cache(maxsize=None)
def pub_ids_pdf(stem):
    t = (ROOT / "data/raw/user_pdfs/txt" / f"{stem}.txt").read_text(errors="ignore")
    first = "\f".join(t.split("\f")[:3])
    ids = dict(nct_id=_nct(t), doi=_doi(first) or _doi(t), pmid="", pmcid="")
    f = FIG / "user_pub_ids.csv"  # optional PMID lookup table (doi -> pmid), filled by user_sources step
    if f.exists():
        u = pd.read_csv(f, dtype=str).fillna("")
        r = u[u.stem == stem]
        if len(r):
            ids["pmid"] = r.iloc[0].pmid
            ids["doi"] = ids["doi"] or r.iloc[0].doi
    return ids


@lru_cache(maxsize=1)
def _reader_log():
    f = FIG / "reader_log.csv"
    return pd.read_csv(f, dtype=str).fillna("") if f.exists() else pd.DataFrame(columns=["out_json"])


def reader_info(out_json, rd):
    meta = rd.get("_reader") if isinstance(rd.get("_reader"), dict) else None
    if meta:
        return dict(reader=meta.get("model", ""), reader_version=meta.get("version", ""),
                    prompt_version=meta.get("prompt_version", ""), reader_escalated=bool(meta.get("escalated", False)))
    log = _reader_log()
    r = log[log.out_json == str(out_json)]
    if len(r):
        r = r.iloc[-1]
        return dict(reader=r.get("reader", ""), reader_version=r.get("reader_version", ""),
                    prompt_version=r.get("prompt_version", ""), reader_escalated=str(r.get("escalated", "")).lower() == "true")
    return dict(reader="unknown", reader_version="", prompt_version="", reader_escalated=False)


def overrides_text(rd):
    parts = []
    if rd.get("override"):
        parts.append("override: " + json.dumps(rd["override"], sort_keys=True)[:400])
    if rd.get("mask_boxes"):
        parts.append("mask_boxes: " + json.dumps(rd["mask_boxes"])[:200])
    return "; ".join(parts)


def figure_label(caption, rd):
    m = re.search(r"(Fig(?:ure)?\.?\s*\d+[A-Za-z]?)", str(caption or ""))
    fig = m.group(1) if m else ""
    pl = str(rd.get("panel_label") or "").strip()
    return (fig + (f" panel {pl}" if pl else "")).strip()


@lru_cache(maxsize=1)
def facts():
    f = REAL / "paper_facts.csv"
    return pd.read_csv(f, dtype=str).fillna("") if f.exists() else pd.DataFrame(
        columns=["trial", "cut", "pdf", "population", "field", "arm", "value", "page", "quote"])


def _num(v):
    try:
        return float(re.sub(r"[^\d.\-]", "", str(v)))
    except Exception:
        return None


def facts_for(pdf):
    F = facts()
    return F[F.pdf == pdf] if len(F) else F


def match_arm_facts(pdf, arm_label, n0):
    """facts rows of the arm in `pdf` whose randomised N matches n0 (+-2), else best name match."""
    import difflib
    F = facts_for(pdf)
    if F.empty:
        return F
    nr = F[F.field == "n_randomised"]
    hits = [(a, p) for a, v, p in zip(nr.arm, nr.value, nr.population)
            if _num(v) is not None and n0 is not None and abs(_num(v) - n0) <= 2]
    cands = [a for a, p in hits]
    if len(set(cands)) == 1:
        # restrict to the population whose randomised N matched (papers often report several populations)
        pops = {p for a, p in hits}
        return F[(F.arm == cands[0]) & F.population.isin(pops)]
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    arms = [a for a in F.arm.unique() if a.lower() != "all"]
    pool = [a for a in arms if a in cands] or arms
    if not pool:
        return F.iloc[0:0]
    best = max(pool, key=lambda a: difflib.SequenceMatcher(None, norm(a), norm(arm_label)).ratio())
    if difflib.SequenceMatcher(None, norm(best), norm(arm_label)).ratio() < 0.35 and not cands:
        return F.iloc[0:0]
    return F[F.arm == best]


def fact_value(rows, field):
    r = rows[rows.field == field]
    if r.empty:
        return None, ""
    r = r.iloc[0]
    return _num(r.value), f"{r.pdf} p{r.page}: \"{r.quote[:160]}\""


def paper_level(pdf, field):
    F = facts_for(pdf)
    r = F[F.field == field] if len(F) else F
    if r.empty:
        return ""
    r = r.iloc[0]
    return r.value if field == "data_cutoff" else f"{r.value} ({r.arm})" if r.arm not in ("", "all") else r.value
