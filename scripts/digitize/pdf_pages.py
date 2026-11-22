"""Render candidate KM figure pages of an article PDF at high resolution.

pages_with_km(pdf) -> list of page numbers whose text mentions numbers at risk.
render(pdf, page, out_png, dpi=300)
"""
import subprocess, re
from pathlib import Path


def n_pages(pdf):
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", out)
    return int(m.group(1)) if m else 0


def page_text(pdf, p):
    return subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-layout", str(pdf), "-"],
                          capture_output=True, text=True).stdout


def pages_with_km(pdf):
    res = []
    for p in range(1, n_pages(pdf) + 1):
        t = page_text(pdf, p).lower()
        if re.search(r"(at risk|no\. at risk|number at risk|patients at risk|at-risk)", t):
            res.append(p)
    return res


def render(pdf, p, out_png, dpi=300):
    out_png = Path(out_png)
    if out_png.exists():
        return out_png
    stem = str(out_png.with_suffix(""))
    subprocess.run(["pdftoppm", "-f", str(p), "-l", str(p), "-r", str(dpi), "-png", "-singlefile", str(pdf), stem],
                   check=True)
    return out_png
