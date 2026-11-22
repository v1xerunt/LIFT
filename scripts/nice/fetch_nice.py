#!/usr/bin/env python3
"""Download NICE TA guidance PDF + committee papers (evaluation report / ERG report bundles) into data/raw/nice/<TA>/.
usage: python3 -I fetch_nice.py OUTROOT TA655 [TA713 ...]
Downloads are treated as untrusted data: only saved to disk after checking the %PDF magic bytes; never executed/opened by code here.
Sources tried per TA (in order):
  1. /guidance/<ta>/evidence  : links containing '-pdf-' (committee papers, FAD committee papers, ACD committee papers)
  2. /guidance/<ta>           : 'Download guidance (PDF)' link (final guidance)
  3. /guidance/<ta>/documents/committee-papers[-N] (old-style TAs; served directly as PDF)
Replaced/archived TAs (e.g. TA581, TA578, TA557) redirect to the overview and have no downloadable evidence -> use the replacing TA."""
import os, re, sys, time, html, urllib.request, urllib.parse
UA = {"User-Agent": "Mozilla/5.0 (research scoping; contact yshi672)"}
BASE = "https://www.nice.org.uk"
def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read(), r.geturl(), r.headers.get("Content-Type", "")
def links(page):
    return [(u, re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", t))).strip())
            for u, t in re.findall(r'<a [^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, flags=re.S)]
def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
def save(data, path):
    if not data.startswith(b"%PDF"):
        print("  NOT A PDF, skipped:", path); return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f: f.write(data)
    print(f"  saved {path} ({len(data)/1e6:.2f} MB)"); return True
outroot = sys.argv[1]
for ta in sys.argv[2:]:
    ta = ta.lower(); d = os.path.join(outroot, ta.upper()); got = 0
    print(ta)
    try:
        page, final_url, _ = fetch(f"{BASE}/guidance/{ta}/evidence")
        for u, t in links(page.decode("utf-8", "replace")):
            if f"/{ta}/evidence/" in u.lower() and "-pdf-" in u.lower() and "resource-impact" not in u.lower():
                data, _, _ = fetch(urllib.parse.urljoin(BASE, u)); got += save(data, os.path.join(d, slug(t.split("(PDF")[0]) + ".pdf")); time.sleep(2)
    except Exception as e: print("  evidence page error", e)
    try:
        page, _, _ = fetch(f"{BASE}/guidance/{ta}")
        for u, t in links(page.decode("utf-8", "replace")):
            if f"/{ta}/resources/" in u.lower() and "-pdf-" in u.lower() and "resource-impact" not in u.lower() and "guidance" in t.lower():
                data, _, _ = fetch(urllib.parse.urljoin(BASE, u)); save(data, os.path.join(d, "final_guidance.pdf")); time.sleep(2)
    except Exception as e: print("  guidance page error", e)
    if got == 0:
        for s in ["committee-papers", "committee-papers-2", "committee-papers-3", "committee-papers-4", "committee-papers-5"]:
            try:
                data, url, ct = fetch(f"{BASE}/guidance/{ta}/documents/{s}")
                if data.startswith(b"%PDF"): save(data, os.path.join(d, f"{s.replace('-', '_')}.pdf")); got += 1
                time.sleep(2)
            except Exception as e: print("  ", s, "->", e)
    print("  committee-paper PDFs saved:", got)
