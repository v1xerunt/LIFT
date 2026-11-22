"""Prepare image-reading tasks for (external) reader agents.

For every candidate KM figure: detect plot panels (CV), save crops and panel geometry, and write a manifest
data/raw/figs/reading_tasks.csv with one row per panel. Readers write <out_json> (schema below).

Usage: python prepare_tasks.py            (benchmark: sources.csv + KMDATA validation set)
"""
import json, re, sys, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).parent))
import km_extract as K
import digitize as D

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "data/raw/figs"

SCHEMA = {
    "is_km_plot": "true/false - is this panel a Kaplan-Meier survival curve plot",
    "panel_label": "e.g. 'A', 'B' or ''",
    "endpoint": "OS | PFS | DFS | EFS | RFS | other (exact y-axis/title wording in endpoint_text)",
    "endpoint_text": "y-axis label / panel title as printed",
    "population": "ITT / all randomized, or the subgroup printed in the panel title (e.g. 'PD-L1 >=1%')",
    "x_ticks": "[numbers] all x-axis tick labels left to right",
    "x_unit": "months | years | weeks | days",
    "y_ticks": "[numbers] all y-axis tick labels bottom to top as printed (e.g. [0,20,40,60,80,100] or [0,0.2,...,1.0])",
    "arms": "[{name, color (plain word: blue/red/green/orange/purple/gray/black/light blue/...), style: solid|dashed|dotted}] one per curve, legend order",
    "risk_times": "[numbers] time points of the numbers-at-risk columns",
    "risk_rows": "[{arm: row label exactly as printed, n: [integers left to right; use null for blank]}]",
    "reported": "optional {arm name: {median: number or null, other e.g. '5y OS 23.2%'}} if printed inside the panel",
    "confidence": "high | medium | low",
    "notes": "anything unusual (overlapping curves, B/W styles, truncated table, ...)",
}
WHAT = ("Read this Kaplan-Meier panel: whether it is a KM plot, endpoint and population, x/y tick labels, x unit, "
        "each arm's legend name + line colour/style, and the full numbers-at-risk table. Use panel_image as the "
        "main source; risk_image/axes_image are zoomed crops of the same panel; full_image gives context. "
        "Never guess numbers: use null for unreadable cells and say so in notes.")

VAL_JOBS = [  # (kmdata name, pmcid, image, endpoint we need)
    ("Checkmate057_1A", "PMC5705936", "nihms922145f1a.jpg", "OS"),
    ("Checkmate057_1C", "PMC5705936", "nihms922145f1c.jpg", "PFS"),
    ("LUXLung5_1A+1B", "PMC4769992", "mdv59701.jpg", "PFS+OS"),
    ("NCT00337103_2A+2B", "PMC4463422", "zlj9991050110002.jpg", "OS+PFS"),
    ("TCOG0701_1A+1B", "PMC4478975", "mdv19001.jpg", "OS+PFS"),
    ("JFMC33-0502_2A+2B", "PMC4621030", "mdv35802.jpg", "DFS+OS"),
    ("CHHiP_2A+2B", "PMC4961874", "gr2.jpg", "RFS+OS"),
    ("QUARTZ_2A", "PMC5082599", "gr2.jpg", "OS"),
    ("SMART_3", "PMC4961873", "gr3.jpg", "OS"),
    ("ACTSCC_2A", "PMC4143094", "mdu23202.jpg", "DFS"),
    ("EAGLE_1", "PMC4478977", "mdv19701.jpg", "PFS"),
    ("MARIANNE_2A", "PMC5455677", "JCO.2016.67.4887f2.jpg", "PFS"),
]


def save(path, arr):
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def prep_figure(img_path, out_dir, stem, meta):
    """Detect panels, save crops + geometry; return manifest rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    im, scale = K.load(img_path)
    H, W = im.shape[:2]
    full = out_dir / f"{stem}_full{Path(img_path).suffix}"
    if not full.exists():
        shutil.copy(img_path, full)
    panels = [p for p in K.find_panels(im) if (p["x1"] - p["x0"]) < 0.97 * W or (p["y1"] - p["y0"]) < 0.95 * H]
    gf = out_dir / f"{stem}_panels.json"
    if gf.exists():
        # stored geometry is authoritative (reads refer to its panel indices); append newly detected panels only
        old = json.load(open(gf))["panels"]
        extra = [p for p in panels if all(abs(p["x0"] - o["x0"]) > 15 or abs(p["y1"] - o["y1"]) > 15 for o in old)]
        panels = old + extra
    man = FIG / "manual_panels.json"  # hand-specified plot boxes {stem: [box,...]} for figures CV cannot parse
    if man.exists():
        for b in json.load(open(man)).get(stem, []):
            if all(abs(b["x0"] - o["x0"]) > 15 or abs(b["y1"] - o["y1"]) > 15 for o in panels):
                panels.append(dict(b, manual=1))
    geo = {"source": str(Path(img_path).relative_to(ROOT)), "scale": scale, "shape": [H, W],
           "panels": [{k: float(v) if isinstance(v, (np.floating, float)) else int(v) for k, v in p.items()} for p in panels]}
    json.dump(geo, open(out_dir / f"{stem}_panels.json", "w"), indent=1)
    rows = []
    for k, b in enumerate(panels):
        l, t, r, bt = D.panel_crop(im, panels, k)
        pimg = out_dir / f"{stem}_p{k}_panel.png"
        save(pimg, im[t:bt, l:r])
        # axes crop: plot box plus tick-label margins (no at-risk table)
        h = b["y1"] - b["y0"]
        ax = im[max(int(b["y0"] - 0.12 * h), t): min(int(b["y1"] + 0.16 * h), bt), l:r]
        aimg = out_dir / f"{stem}_p{k}_axes.png"
        save(aimg, ax)
        # at-risk crop: below the x axis to the bottom of the panel crop
        rk = im[min(int(b["y1"] + 0.06 * h), bt - 2): bt, l:r]
        rimg = out_dir / f"{stem}_p{k}_risk.png"
        if rk.shape[0] > 10:
            save(rimg, rk)
        nyt = len(K._tick_positions(im, b, "y")); nxt = len(K._tick_positions(im, b, "x"))
        rows.append(dict(meta, task_id=f"{meta['group']}__{stem}_p{k}", panel=k, km_likely=bool(nyt >= 3 and nxt >= 3),
                         full_image=str(full.relative_to(ROOT)), panel_image=str(pimg.relative_to(ROOT)),
                         axes_image=str(aimg.relative_to(ROOT)),
                         risk_image=str(rimg.relative_to(ROOT)) if rk.shape[0] > 10 else "",
                         out_json=str((out_dir / f"{stem}_p{k}_read.json").relative_to(ROOT)),
                         what_to_read=WHAT, schema=json.dumps(SCHEMA)))
    if not panels:
        rows.append(dict(meta, task_id=f"{meta['group']}__{stem}_nopanel", panel=-1, full_image=str(full.relative_to(ROOT)),
                         panel_image="", axes_image="", risk_image="", out_json="",
                         what_to_read="NO AXES DETECTED - needs manual check", schema=""))
    return rows


def os_figures(pmcid):
    figs = json.load(open(FIG / pmcid / "figures.json"))
    out = []
    for f in figs:
        cap = f.get("caption", "")
        if not f.get("file"):
            continue
        if re.search(r"overall survival|\bOS\b", cap, re.I) and not re.search(
                r"^(forest|subgroup analys)", cap.strip(), re.I) and not re.search(r"CONSORT|trial profile", cap[:60], re.I):
            out.append(f)
    return out


def refresh(stems):
    """Re-prepare only the figures whose panels.json stem is in stems; update their manifest rows."""
    df = pd.read_csv(FIG / "reading_tasks.csv")
    for gf in sorted(FIG.rglob("*_panels.json")):
        stem = gf.name[:-len("_panels.json")]
        if stem not in stems:
            continue
        rows_old = df[df.task_id.str.endswith(tuple(f"__{stem}_p{k}" for k in range(30))) | df.task_id.str.endswith(f"__{stem}_nopanel")]
        r0 = rows_old.iloc[0]
        meta = {c: r0[c] for c in ("group", "trial_slug", "cut", "pmcid", "fig_file", "need", "kmdata", "caption")}
        g = json.load(open(gf))
        new = prep_figure(ROOT / g["source"], gf.parent, stem, meta)
        df = pd.concat([df.drop(rows_old.index), pd.DataFrame(new)], ignore_index=True)
        print(stem, len(rows_old), "->", len(new))
    df.to_csv(FIG / "reading_tasks.csv", index=False)


def main():
    rows = []
    # validation
    for name, pmc, img, want in VAL_JOBS:
        meta = dict(group="kmdata_val", trial_slug="kmdata_val", cut="", pmcid=pmc, fig_file=img, need=want,
                    kmdata=name, caption="")
        figs = json.load(open(FIG / pmc / "figures.json"))
        meta["caption"] = next((f["caption"][:600] for f in figs if f.get("file") == img), "")
        rows += prep_figure(FIG / pmc / img, FIG / "kmdata_val" / name, f"{pmc}_{Path(img).stem}", meta)
    # benchmark
    src = pd.read_csv(FIG / "sources.csv")
    for _, s in src.iterrows():
        for f in os_figures(s.pmcid):
            meta = dict(group="bench", trial_slug=s.trial_slug, cut=s.cut, pmcid=s.pmcid, fig_file=f["file"],
                        need="OS (ITT/all randomised preferred; other populations OK if clearly labelled)",
                        kmdata="", caption=f["caption"][:600])
            rows += prep_figure(FIG / s.pmcid / f["file"], FIG / s.trial_slug,
                                f"{s.cut}_{s.pmcid}_{Path(f['file']).stem}", meta)
    df = pd.DataFrame(rows)
    df.to_csv(FIG / "reading_tasks.csv", index=False)
    print(df.groupby("group").size(), len(df))
    print(df[df.panel < 0][["trial_slug", "pmcid", "fig_file"]])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "refresh":
        refresh(set(sys.argv[2:]))
    else:
        main()
