#!/usr/bin/env python3
"""NICE sampling frame for the trial census: every published technology appraisal TA300-TA1150.
Stage 1: overview page -> title, published date, replaced/terminated notes, chapter links (all TAs).
Stage 2: for solid-tumour drug TAs published 2015-2025: guidance chapters (except recommendations / committee
members) -> plain text + the 'clinical evidence' snippet used to identify the pivotal trial(s).
Raw HTML: data/raw/nice_census/{overview,chapters}/ ; outputs: data/nice/census_tas.csv, data/nice/census_snippets.jsonl
usage: python3 -I scripts/nice/census.py [first last]   (resumable: cached pages are not re-fetched)"""
import csv, html, json, os, re, sys, time, urllib.request, urllib.error
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/"
RAW = ROOT + "data/raw/nice_census/"
UA = {"User-Agent": "Mozilla/5.0 (academic research; trial census)"}
HAEM = r"lymphoma|leukaemia|leukemia|myeloma|myelodysplastic|myelofibrosis|waldenstr|macroglobulin|mastocytosis|polycythaemia|thrombocyth|graft.versus|haemophag|amyloidosis|castleman"
ONCO = r"cancer|carcinoma|melanoma|sarcoma|mesothelioma|gliom|glioblastoma|tumour|tumor|neoplasm|neuroendocrine|cholangiocarcinoma|merkel|basal cell|neuroblastoma|metastatic|malignan|adenocarcinoma|hepatocellular|urothelial|myeloma|lymphoma|leukaemia|leukemia|myelodysplastic|myelofibrosis|waldenstr|mastocytosis"
SKIP_CH = r"recommendation|committee-members|project-team|appraisal-committee|review-of-guidance|implementation|related-nice|sources-of-evidence|update-information"


def get(url, path):
    if os.path.exists(path): return open(path, encoding="utf-8", errors="replace").read()
    for k in range(4):
        try:
            t = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode("utf-8", "replace")
            open(path, "w", encoding="utf-8").write(t); time.sleep(0.6); return t
        except urllib.error.HTTPError as e:
            if e.code == 404: open(path, "w").write("__404__"); return "__404__"
            time.sleep(2 ** k)
        except Exception:
            time.sleep(2 ** k)
    return None


def text(h):
    h = re.sub(r"<script.*?</script>|<style.*?</style>", "", h, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h))).strip()


def main(first=300, last=1150):
    for d in ("overview", "chapters"): os.makedirs(RAW + d, exist_ok=True)
    rows = []
    for n in range(first, last + 1):
        ta = f"ta{n}"; h = get(f"https://www.nice.org.uk/guidance/{ta}", RAW + f"overview/{ta}.html")
        if h is None: rows.append(dict(ta=ta.upper(), status="fetch_failed")); continue
        if h == "__404__": continue
        title = re.search(r"<title>(.*?)</title>", h, re.S)
        # "Overview | <title> | Guidance | NICE" for current pages, "<title> | Guidance | NICE" for replaced / withdrawn /
        # terminated ones: take the first segment that is not a page-type label
        parts = [x.strip() for x in html.unescape(title.group(1)).split("|")] if title else []
        parts = [x for x in parts if x and x.lower() not in ("overview", "guidance", "nice", "nice guidance")]
        title = parts[0] if parts else ""
        tx = text(h)
        m = re.search(r"Published:\s*(\d{1,2} \w+ (\d{4}))", tx)
        rep = re.search(r"(has been (?:updated and )?replaced by[^.]{0,80}|terminated appraisal|has been withdrawn[^.]{0,60})", tx, re.I)
        chs = sorted(set(re.findall(rf'href="(/guidance/{ta}/chapter/[^"#]+)"', h)))
        low = title.lower()
        onc = bool(re.search(ONCO, low)); haem = bool(re.search(HAEM, low))
        rows.append(dict(ta=ta.upper(), title=title, published=m.group(1) if m else "", year=int(m.group(2)) if m else "",
                         oncology=onc, haematological=haem, terminated="terminated" in low or bool(rep and "terminated" in rep.group(1).lower()),
                         note=rep.group(1)[:100] if rep else "", n_chapters=len(chs), chapters=";".join(chs), status="ok"))
        if n % 50 == 0: print(f"stage1 {ta}: {len(rows)} TAs so far", flush=True)
    with open(ROOT + "data/nice/census_tas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["ta", "title", "published", "year", "oncology", "haematological", "terminated", "note", "n_chapters", "chapters", "status"])
        w.writeheader(); w.writerows(rows)
    frame = [r for r in rows if r.get("status") == "ok" and r["oncology"] and not r["haematological"] and r["year"] and 2015 <= r["year"] <= 2025]
    print(f"stage1 done: {len(rows)} TAs; solid-tumour 2015-2025: {len(frame)}", flush=True)
    with open(ROOT + "data/nice/census_snippets.jsonl", "w", encoding="utf-8") as out:
        for i, r in enumerate(frame):
            full = []
            for ch in r["chapters"].split(";"):
                if not ch or re.search(SKIP_CH, ch, re.I): continue
                h = get("https://www.nice.org.uk" + ch, RAW + "chapters/" + ch.strip("/").replace("/", "__") + ".html")
                if h and h != "__404__": full.append(text(h))
            t = " ".join(full)
            open(RAW + f"chapters/{r['ta']}.txt", "w", encoding="utf-8").write(t)
            k = [m.start() for m in re.finditer(r"clinical (trial )?evidence|clinical[- ]effectiveness evidence|key clinical|evidence (came|comes) from", t, re.I)]
            snip = t[k[0]:k[0] + 2500] if k else t[:2500]
            trials = sorted(set(re.findall(r"\b[A-Z][A-Za-z]*(?:[-‑ ][A-Za-z]+)?[-‑ ]?\d{1,4}[A-Za-z]?\b(?= (?:trial|study))|\b[A-Z][A-Z0-9-]{3,}\b(?= (?:trial|study))", t)))
            out.write(json.dumps(dict(ta=r["ta"], title=r["title"], year=r["year"], terminated=r["terminated"], note=r["note"],
                                      regex_trials=trials[:15], snippet=snip), ensure_ascii=False) + "\n")
            if (i + 1) % 25 == 0: print(f"stage2 {i + 1}/{len(frame)} {r['ta']}", flush=True)
    print(f"CENSUS DONE: {len(frame)} frame TAs with snippets", flush=True)


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:3]]
    main(*a) if a else main()
