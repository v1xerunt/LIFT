"""Download PMC article package from the public PMC Open Data S3 bucket (pmc-oa-opendata).

Usage: python -I fetch_s3.py PMC8078445 [...]
Output: data/raw/figs/<PMCID>/ : meta.json, article.xml, article.txt, article.pdf (if any), figure images,
        figures.json (label, caption, file).
Author-manuscript records contain only text/xml (no images) -> reported as 'noimg'.
"""
import json, re, subprocess, sys, html as htmlmod
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/figs"
B = "https://pmc-oa-opendata.s3.amazonaws.com"


def get(url, dest=None, timeout=120):
    cmd = ["curl", "-s", "-m", str(timeout), url]
    if dest:
        cmd += ["-o", str(dest)]
        subprocess.run(cmd, check=False)
        return None
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def keys(pmcid):
    x = get(f"{B}/?list-type=2&prefix={pmcid}.&max-keys=1000")
    ks = re.findall(r"<Key>([^<]+)</Key>", x)
    # keep latest version only
    vers = sorted({k.split("/")[0] for k in ks}, key=lambda v: int(v.split(".")[-1]))
    if not vers:
        return []
    return [k for k in ks if k.startswith(vers[-1] + "/")]


def txt(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def fetch(pmcid):
    d = OUT / pmcid
    d.mkdir(parents=True, exist_ok=True)
    ks = keys(pmcid)
    if not ks:
        print(pmcid, "not in bucket")
        return "missing"
    for k in ks:
        fn = k.split("/")[-1]
        ext = fn.rsplit(".", 1)[-1].lower()
        name = {"json": "meta.json", "xml": "article.xml", "txt": "article.txt", "pdf": "article.pdf"}.get(ext, fn) \
            if fn.startswith(pmcid) else fn
        dest = d / name
        if ext in ("mp4", "avi", "mov", "zip", "docx", "doc", "xlsx", "xls", "pptx"):
            continue
        if not dest.exists() or dest.stat().st_size == 0:
            get(f"{B}/{k}", dest)
    figs = []
    try:
        root = ET.parse(d / "article.xml").getroot()
        for f in root.iter("fig"):
            lab = txt(f.find("label"))
            cap = txt(f.find("caption"))
            g = f.find(".//graphic")
            href = g.get("{http://www.w3.org/1999/xlink}href") if g is not None else None
            fn = None
            if href:
                for c in d.iterdir():
                    if c.stem == Path(href).stem or c.name == href:
                        fn = c.name
            figs.append({"label": lab, "caption": cap[:4000], "href": href, "file": fn})
    except Exception as e:
        print(pmcid, "xml parse error", e)
    json.dump(figs, open(d / "figures.json", "w"), indent=1)
    nimg = sum(1 for f in figs if f["file"])
    print(pmcid, f"{len(figs)} figs, {nimg} images", "pdf" if (d / "article.pdf").exists() else "nopdf")
    return "ok" if nimg else "noimg"


if __name__ == "__main__":
    for p in sys.argv[1:]:
        fetch(p.strip())
