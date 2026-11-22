"""Download PMC article HTML + all figure images (largest available) for a PMCID.

Usage: python -I fetch_pmc.py PMC5705936 [PMC...]
Output: data/raw/figs/<PMCID>/{article.html, figures.json, <img files>}
Downloaded files are treated as data only.
"""
import json, re, subprocess, sys, time, html as htmlmod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/figs"
UA = "Mozilla/5.0 (X11; Linux x86_64) survbench-research"


def curl(url, dest, timeout=60):
    r = subprocess.run(["curl", "-sL", "-m", str(timeout), "-A", UA, "-o", str(dest), "-w", "%{http_code}", url],
                       capture_output=True, text=True)
    return r.stdout.strip()


def strip(s):
    return re.sub(r"\s+", " ", htmlmod.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def fetch(pmcid):
    d = OUT / pmcid
    d.mkdir(parents=True, exist_ok=True)
    art = d / "article.html"
    if not art.exists() or art.stat().st_size < 5000:
        code = curl(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/", art)
        if code != "200":
            print(pmcid, "article http", code)
            return None
    h = art.read_text(errors="ignore")
    figs = []
    for m in re.finditer(r"<figure[^>]*>(.*?)</figure>", h, re.S):
        s = m.group(1)
        srcs = re.findall(r'src="(https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^"]+)"', s)
        cap = strip(s)
        lab = re.match(r"((?:Fig(?:ure)?\.?|FIG\.?|Figure)\s*\w+)", cap)
        for i, u in enumerate(srcs):
            fn = u.split("/")[-1]
            dest = d / fn
            if not dest.exists():
                code = curl(u, dest)
                time.sleep(0.3)
                if code != "200":
                    print("  fail", u, code)
                    dest.unlink(missing_ok=True)
                    continue
            figs.append({"file": fn, "url": u, "label": lab.group(1) if lab else "", "caption": cap[:3000]})
    # abstract + body text for QC
    body = strip(re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", h, flags=re.S))
    (d / "text.txt").write_text(body)
    json.dump(figs, open(d / "figures.json", "w"), indent=1)
    print(pmcid, len(figs), "figures")
    return figs


if __name__ == "__main__":
    for p in sys.argv[1:]:
        fetch(p)
