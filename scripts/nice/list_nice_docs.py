#!/usr/bin/env python3
"""List downloadable PDF links on a NICE TA's /evidence and /resources pages.
usage: python3 -I list_nice_docs.py TA655 [TA713 ...]
Output: TSV lines TA<TAB>page<TAB>href<TAB>link text
Only fetches HTML listing pages; does not download or execute anything."""
import re, sys, html, urllib.request
UA = {"User-Agent": "Mozilla/5.0 (research scoping; contact yshi672)"}
def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")
for ta in sys.argv[1:]:
    ta = ta.lower()
    for page in ("evidence", "resources"):
        try:
            t = get(f"https://www.nice.org.uk/guidance/{ta}/{page}")
        except Exception as e:
            print(f"{ta}\t{page}\tERROR\t{e}")
            continue
        for m in re.finditer(r'<a [^>]*href="([^"]+)"[^>]*>(.*?)</a>', t, flags=re.S):
            u, txt = m.groups()
            txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", txt))).strip()
            if f"/{ta}/" in u.lower() and ("pdf" in u.lower() or "pdf" in txt.lower()):
                print(f"{ta}\t{page}\t{u}\t{txt}")
