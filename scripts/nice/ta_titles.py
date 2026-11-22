#!/usr/bin/env python3
"""Print title / published date / replaced-by note for NICE TAs (verifies TA numbers). usage: python3 -I ta_titles.py TA400 ..."""
import re, sys, html, urllib.request
for ta in sys.argv[1:]:
    req = urllib.request.Request(f"https://www.nice.org.uk/guidance/{ta.lower()}", headers={"User-Agent": "Mozilla/5.0 (research scoping)"})
    t = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
    title = re.search(r"<title>(.*?)</title>", html.unescape(t), re.S)
    m = re.search(r"Reference number: (TA\d+) Published: ([0-9]+ \w+ [0-9]{4})(.{0,140})", txt)
    print(ta, "|", re.sub(r"\s+", " ", title.group(1)).split("|")[0].strip() if title else "", "|", m.group(2) if m else "", "|", (m.group(3).strip()[:110] if m else ""))
