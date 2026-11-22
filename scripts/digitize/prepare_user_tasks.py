"""Reading tasks for the user-supplied trial PDFs (data/raw/user_pdfs/papers).

Phase A: every page rendered at 150 dpi (temp), plot boxes detected (km_extract.find_panels) + page-text features.
Phase B: candidate pages = >=1 KM-like plot box (>=3 x and y ticks) and text mentions survival / at risk, or no
         text layer on the page. Figure captions from pdftotext classify the page (OS / PFS-only / other).
Phase C: candidate pages rendered at 600 dpi to data/raw/figs/user/<slug>/<stem>_p<page>.png; boxes rescaled from
         150 dpi and refined by re-detection inside a margin; geometry -> <stem>_p<page>_panels.json (600 dpi coords);
         crops (panel / axes / at-risk, downsampled to <= 2400 px for readers) -> manifest data/raw/figs/user_tasks.csv
PDFs are untrusted data: only pdftotext / pdftoppm read them.
Usage: python prepare_user_tasks.py [--workers 24]
"""
import json, re, subprocess, sys, tempfile, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).parent))
import km_extract as K
import digitize as D
import prepare_tasks as PT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/figs/user"
TXT = ROOT / "data/raw/user_pdfs/txt"
LOW, HIGH = 150, 600
SC = HIGH / LOW
REGEN = "--regen" in sys.argv


def page_texts(stem):
    return open(TXT / f"{stem}.txt", errors="ignore").read().split("\f")


def captions(txt):
    caps = []
    for m in re.finditer(r"(?:^|\n)\s*(Fig(?:ure)?\.?\s*\d+[A-Za-z]?[.:|]?\s*[^\n]{0,220}(?:\n[^\n]{0,220}){0,2})", txt):
        caps.append(re.sub(r"\s+", " ", m.group(1)).strip())
    return caps


def classify(txt, caps):
    c = " ".join(caps).lower()
    t = txt.lower()
    os_ = bool(re.search(r"overall survival|\bos\b", c))
    pfs = bool(re.search(r"progression.free|\bpfs\b|event.free|disease.free|metastasis.free|time to|response|duration", c))
    if caps:
        if os_:
            return "OS"
        if pfs:
            return "PFS/other only"
        return "unknown caption"
    if len(t.strip()) < 200:
        return "no text layer"
    return "OS (page text)" if re.search(r"overall survival", t) else "unknown"


def scan_pdf(args):
    stem, pdf = args
    pages = page_texts(stem)
    res = []
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-r", str(LOW), "-png", str(ROOT / pdf), os.path.join(d, "p")], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for f in sorted(Path(d).glob("p*.png")):
            pno = int(re.search(r"(\d+)$", f.stem).group(1))
            im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            H, W = im.shape[:2]
            boxes = []
            for b in K.find_panels(im, min_frac=0.12):
                if (b["x1"] - b["x0"]) > 0.97 * W or (b["y1"] - b["y0"]) < 0.04 * H:
                    continue
                nx, ny = len(K._tick_positions(im, b, "x")), len(K._tick_positions(im, b, "y"))
                boxes.append(dict({k: float(v) for k, v in b.items()}, nx=nx, ny=ny))
            txt = pages[pno - 1] if pno - 1 < len(pages) else ""
            caps = captions(txt)
            res.append(dict(stem=stem, pdf=pdf, page=pno, boxes=boxes, caps=caps, cls=classify(txt, caps),
                            text_len=len(txt.strip()),
                            mentions=bool(re.search(r"surviv|at risk|no\. at risk|patients at risk", txt, re.I))))
    return res


def refine(im_hi, b):
    """rescale a 150-dpi box to 600 dpi and re-detect it inside a margin for exact axis positions."""
    H, W = im_hi.shape[:2]
    x0, y0, x1, y1 = b["x0"] * SC, b["y0"] * SC, b["x1"] * SC, b["y1"] * SC
    mx, my = 0.08 * (x1 - x0) + 40, 0.08 * (y1 - y0) + 40
    cx0, cy0 = int(max(x0 - mx, 0)), int(max(y0 - my, 0))
    cx1, cy1 = int(min(x1 + mx, W)), int(min(y1 + my, H))
    sub = im_hi[cy0:cy1, cx0:cx1]
    best = None
    for p in K.find_panels(sub, min_frac=0.5):
        q = dict(p); q["x0"] += cx0; q["x1"] += cx0; q["y0"] += cy0; q["y1"] += cy0; q["xa"] += cx0
        err = abs(q["x0"] - x0) + abs(q["y1"] - y1) + 0.3 * abs(q["x1"] - x1)
        if err < 0.06 * (x1 - x0) + 30 and (best is None or err < best[0]):
            best = (err, q)
    if best:
        return {k: float(v) if isinstance(v, (float, np.floating)) else int(v) for k, v in best[1].items()}, True
    q = dict(x0=x0, y0=int(y0), x1=int(x1), y1=y1, xth=max(int(round(b["xth"] * SC)), 2),
             yth=max(int(round(b["yth"] * SC)), 2), xa=int(b["xa"] * SC), dthr=int(b.get("dthr", 150)))
    return q, False


def save_small(path, arr, maxdim=2400):
    h, w = arr.shape[:2]
    f = min(1.0, maxdim / max(h, w))
    if f < 1:
        arr = cv2.resize(arr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def build_page(args):
    rec, srow = args
    d = OUT / srow["trial_slug"]
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{srow['stem']}_p{rec['page']}"
    png = d / f"{stem}.png"
    if not png.exists():
        subprocess.run(["pdftoppm", "-f", str(rec["page"]), "-l", str(rec["page"]), "-r", str(HIGH), "-png",
                        "-singlefile", str(ROOT / srow["pdf"]), str(png.with_suffix(""))], check=True)
    im = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
    H, W = im.shape[:2]
    gf = d / f"{stem}_panels.json"
    if gf.exists() and not REGEN:  # stored geometry is authoritative (reads refer to its panel indices)
        panels = json.load(open(gf))["panels"]
        refined = [True] * len(panels)
    else:
        panels, refined = [], []
        for b in rec["boxes"]:
            q, ok = refine(im, b)
            panels.append(q); refined.append(ok)
        # thin axes are often invisible at 150 dpi (only the figure frame is found): detect on the 600-dpi render too
        for q in K.find_panels(im, min_frac=0.12):
            if (q["x1"] - q["x0"]) < 0.97 * W and (q["y1"] - q["y0"]) > 0.04 * H and \
                    all(abs(q["x0"] - p["x0"]) > 40 or abs(q["y1"] - p["y1"]) > 40 for p in panels):
                panels.append({k: float(v) if isinstance(v, (float, np.floating)) else int(v) for k, v in q.items()})
                refined.append(True)
        # drop figure frames: a box that strictly contains another detected box
        keep = []
        for a in range(len(panels)):
            A = panels[a]
            inner = any(b != a and panels[b]["x0"] > A["x0"] + 20 and panels[b]["y1"] < A["y1"] - 20 and
                        panels[b]["x1"] <= A["x1"] + 20 and panels[b]["y0"] >= A["y0"] - 20 for b in range(len(panels)))
            if not inner:
                keep.append(a)
        pr = sorted([(panels[a], refined[a]) for a in keep], key=lambda x: (round(x[0]["y1"] / (0.25 * H)), x[0]["x0"]))
        panels = [p for p, _ in pr]; refined = [r for _, r in pr]
        json.dump({"source": str(png.relative_to(ROOT)), "scale": 1.0, "shape": [H, W], "dpi": HIGH,
                   "panels": panels}, open(gf, "w"), indent=1)
    rows = []
    for k, b in enumerate(panels):
        l, t, r, bt = D.panel_crop(im, panels, k)
        pimg = d / f"{stem}_k{k}_panel.png"
        save_small(pimg, im[t:bt, l:r])
        h = b["y1"] - b["y0"]
        aimg = d / f"{stem}_k{k}_axes.png"
        save_small(aimg, im[max(int(b["y0"] - 0.12 * h), t): min(int(b["y1"] + 0.16 * h), bt), l:r])
        rk = im[min(int(b["y1"] + 0.06 * h), bt - 2): bt, l:r]
        rimg = d / f"{stem}_k{k}_risk.png"
        if rk.shape[0] > 10:
            save_small(rimg, rk)
        nx, ny = len(K._tick_positions(im, b, "x")), len(K._tick_positions(im, b, "y"))
        km_likely = bool(nx >= 3 and ny >= 3)
        cls = rec["cls"]
        rows.append(dict(
            task_id=f"user__{stem}_k{k}", group="user", trial_slug=srow["trial_slug"], cut=srow["cut"],
            pmcid="", fig_file=str(png.relative_to(ROOT)),
            need="OS (primary/ITT population preferred)" + (" -- page captions suggest PFS/other only" if cls.startswith("PFS") else ""),
            kmdata="", caption=" | ".join(rec["caps"])[:900], panel=k, km_likely=km_likely,
            full_image=str((d / f"{stem}_page_small.png").relative_to(ROOT)), panel_image=str(pimg.relative_to(ROOT)),
            axes_image=str(aimg.relative_to(ROOT)), risk_image=str(rimg.relative_to(ROOT)) if rk.shape[0] > 10 else "",
            out_json=str((d / f"{stem}_k{k}_read.json").relative_to(ROOT)), what_to_read=PT.WHAT,
            schema=json.dumps(PT.SCHEMA), trial=srow["trial"], cut_raw=srow["cut_raw"], cut_order=srow["cut_order"],
            year_pub=srow["year"], pub_ref=srow["pub_ref"], pdf=srow["pdf"], page=rec["page"], page_class=cls,
            pfs_flag=cls.startswith("PFS"), geometry_refined=refined[k], dup_of_pmcid=srow["dup_of_pmcid"]))
    save_small(d / f"{stem}_page_small.png", im, 2400)
    return rows


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 24
    us = pd.read_csv(ROOT / "data/raw/figs/user_sources.csv").fillna("")
    scan_f = ROOT / "data/raw/figs/user/_scan.json"
    OUT.mkdir(parents=True, exist_ok=True)
    scan = json.load(open(scan_f)) if scan_f.exists() else []
    done = {r["stem"] for r in scan}
    todo = [(st, pf) for st, pf in zip(us.stem, us.pdf) if st not in done]     # incremental: only PDFs not yet scanned
    if todo:
        with Pool(workers) as pool:
            scan += [r for rs in pool.map(scan_pdf, todo) for r in rs]
        json.dump(scan, open(scan_f, "w"))
        print("newly scanned PDFs:", len(todo))
    print("pages scanned:", len(scan))
    cand = []
    for r in scan:
        if r["cls"] == "OS":  # a figure caption on the page mentions overall survival
            cand.append(r)
            continue
        if not r["boxes"]:
            continue
        if r["cls"] in ("PFS/other only",) and not r["mentions"]:
            continue
        if r["mentions"] or r["cls"] in ("no text layer", "OS (page text)") or r["text_len"] < 200:
            cand.append(r)
    print("candidate pages:", len(cand), pd.Series([c["cls"] for c in cand]).value_counts().to_dict())
    srows = {s.stem: s.to_dict() for _, s in us.iterrows()}
    with Pool(min(workers, 16)) as pool:
        rows = [x for xs in pool.map(build_page, [(c, srows[c["stem"]]) for c in cand]) for x in xs]
    df = pd.DataFrame(rows)
    cap = df.caption.fillna("").str.lower()
    sub = cap.str.contains(r"subgroup|according to|by pd-l1|pd-l1 (?:expression|cps|tps|<|>|≥)|forest|landmark|response")
    df["priority"] = np.where(df.page_class.isin(["OS", "OS (page text)", "no text layer"]) & ~sub, 1,
                              np.where(df.pfs_flag, 3, 2))
    df[~df.km_likely].to_csv(ROOT / "data/raw/figs/user_tasks_nonkm.csv", index=False)
    df = df[df.km_likely].sort_values(["priority", "trial_slug", "pdf", "page", "panel"])
    df.to_csv(ROOT / "data/raw/figs/user_tasks.csv", index=False)
    print(len(df), "KM-like panels (", int((~df.pfs_flag).sum()), "not on PFS-only pages ) from", df.pdf.nunique(), "PDFs")
    print(df.groupby(["priority", "page_class"]).size())


if __name__ == "__main__":
    main()
