"""Validate the digitiser against KMDATA human-digitised IPD.

Runs the full pipeline (VLM + CV + Guyot) on figures downloaded from the PMC OA bucket and compares
per-arm RMST (at the last common time), median and S at 1y/2y with the KMDATA reconstruction.
Output: data/real/_work/val/validation.csv, overlays in data/real/_work/val/.
"""
import sys, json, re
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_fig as RF
import guyot as G
import pdf_pages as PP

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "data/raw/figs"
WORK = ROOT / "data/real/_work/val"
WORK.mkdir(parents=True, exist_ok=True)
U2M = {"months": 1, "years": 12, "weeks": 12 / 52.1775, "days": 12 / 365.25}

# (kmdata name, pmcid, image file, want endpoint, caption fig label, pdf page or None)
JOBS = [
    ("Checkmate057_1A", "PMC5705936", "nihms922145f1a.jpg", "OS"),
    ("Checkmate057_1C", "PMC5705936", "nihms922145f1c.jpg", "PFS"),
    ("LUXLung5_1A", "PMC4769992", "mdv59701.jpg", "PFS"),
    ("LUXLung5_1B", "PMC4769992", "mdv59701.jpg", "OS"),
    ("NCT00337103_2A", "PMC4463422", "zlj9991050110002.jpg", "OS"),
    ("NCT00337103_2B", "PMC4463422", "zlj9991050110002.jpg", "PFS"),
    ("TCOG0701_1A", "PMC4478975", "mdv19001.jpg", "OS"),
    ("TCOG0701_1B", "PMC4478975", "mdv19001.jpg", "PFS"),
    ("JFMC33-0502_2A", "PMC4621030", "mdv35802.jpg", "DFS"),
    ("JFMC33-0502_2B", "PMC4621030", "mdv35802.jpg", "OS"),
    ("CHHiP(a)_2B", "PMC4961874", "gr2.jpg", "OS"),
    ("CHHiP(a)_2A", "PMC4961874", "gr2.jpg", "FAIL"),
    ("QUARTZ_2A", "PMC5082599", "gr2.jpg", "OS"),
    ("SMART_3", "PMC4961873", "gr3.jpg", "OS"),
    ("ACTSCC_2A", "PMC4143094", "mdu23202.jpg", "DFS"),
    ("EAGLE_1", "PMC4478977", "mdv19701.jpg", "PFS"),
    ("MARIANNE(a)_2A", "PMC5455677", "JCO.2016.67.4887f2.jpg", "PFS"),
]


def want_match(ep, want):
    e = (ep or "").lower()
    if want == "OS":
        return RF.is_want(ep, "OS")
    if want == "PFS":
        return "progression" in e or "pfs" in e
    if want == "DFS":
        return "disease" in e or "dfs" in e
    if want == "FAIL":
        return "fail" in e or "relapse" in e or "recurrence" in e
    return want.lower() in e


def metrics(tk, Sk, tau, unit_m):
    out = dict(rmst=G.rmst(tk, Sk, tau), median=G.median(tk, Sk))
    for y in (1, 2):
        out[f"S{y}y"] = float(G.surv_at(tk, Sk, 12 * y / unit_m)[0])
    return out


def main(only=None, use_pdf=False):
    key = pd.read_csv(ROOT / "data/raw/kmdata_key.csv")
    rows = []
    for name, pmc, img, want in JOBS:
        if only and name not in only:
            continue
        k = key[key.name == name].iloc[0]
        unit = str(k["Units"]).lower()
        um = U2M.get(unit, 1)
        f = ROOT / "data/raw/kmdata" / (re.sub(r"[()\-]", "_", name) + ".csv")
        if not f.exists():
            print("no kmdata csv", name); continue
        kd = pd.read_csv(f)
        arm_names = [a.strip() for a in str(k["arm_names"]).split("|")]
        figs = json.load(open(FIG / pmc / "figures.json"))
        cap = next((f["caption"] for f in figs if f.get("file") == img), "")
        src = FIG / pmc / img
        fid = f"{pmc}_{Path(img).stem}"
        # select panel with wanted endpoint
        res = None
        im_panels = None
        import km_extract as K
        im, _ = K.load(src)
        H, W = im.shape[:2]
        panels = [p for p in K.find_panels(im) if (p["x1"] - p["x0"]) < 0.97 * W or (p["y1"] - p["y0"]) < 0.95 * H]
        pick = None
        eps = []
        for pi in range(len(panels)):
            sp = RF.load_spec(im, panels, pi, WORK, fid, cap)
            eps.append(sp["ax"].get("endpoint"))
            if pick is None and want_match(sp["ax"].get("endpoint", ""), want):
                pick = pi
        if pick is None:
            # single-panel figure: accept it
            if len(panels) == 1:
                pick = 0
            else:
                rows.append(dict(name=name, status="fail", reason=f"panel not found {eps}"))
                print(name, "panel not found", eps)
                continue
        res = RF.process(src, WORK, fid, want=want, caption=cap, panel=pick)
        if res["status"] != "ok":
            rows.append(dict(name=name, status="fail", reason=res.get("reason"), notes="; ".join(res["notes"])))
            print(name, "FAIL", res.get("reason"), res["notes"])
            continue
        RF.save_overlay(res, WORK / f"{name}.png", name)
        # map reconstructed arms to kmdata arms by N then name
        ka = {a: g for a, g in kd.groupby("arm")}
        used = set()
        for arm in res["arms"]:
            best = None
            for a, g in ka.items():
                if a in used:
                    continue
                nm = arm_names[int(a)] if int(a) < len(arm_names) else ""
                score = abs(len(g) - arm["n0"]) / len(g) - 0.3 * (RF.D.difflib.SequenceMatcher(
                    None, nm.lower(), arm["name"].lower()).ratio())
                if best is None or score < best[0]:
                    best = (score, a)
            if best is None:
                continue
            a = best[1]
            g = ka[a]
            used.add(a)
            t_rec = arm["time"] / um
            tk1, Sk1 = G.km(t_rec, arm["event"])
            tk0, Sk0 = G.km(g.time.values, g.event.values)
            tau = min(t_rec.max(), g.time.max())
            m1 = metrics(tk1, Sk1, tau, um)
            m0 = metrics(tk0, Sk0, tau, um)
            row = dict(name=name, status="ok", arm=arm["name"], kmdata_arm=arm_names[int(a)] if int(a) < len(arm_names) else a,
                       n_rec=len(t_rec), n_km=len(g), ev_rec=int(arm["event"].sum()), ev_km=int(g.event.sum()),
                       tau=tau, unit=unit,
                       rmst_rec=m1["rmst"], rmst_km=m0["rmst"], rmst_reldiff=(m1["rmst"] - m0["rmst"]) / m0["rmst"],
                       med_rec=m1["median"], med_km=m0["median"], S1y_rec=m1["S1y"], S1y_km=m0["S1y"],
                       S2y_rec=m1["S2y"], S2y_km=m0["S2y"], risk_cons=arm["risk_consistency"],
                       notes="; ".join(res["notes"]))
            rows.append(row)
            print(f"{name:18s} {arm['name'][:20]:20s} N {len(t_rec)}/{len(g)} RMSTdiff {row['rmst_reldiff']*100:+.2f}% "
                  f"med {m1['median']:.2f}/{m0['median']:.2f} S1y {m1['S1y']:.3f}/{m0['S1y']:.3f}")
    df = pd.DataFrame(rows)
    out = WORK / ("validation_pdf.csv" if use_pdf else "validation.csv")
    if only and out.exists():
        old = pd.read_csv(out)
        old = old[~old.name.isin(only)]
        df = pd.concat([old, df])
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    main(sys.argv[1:] or None)
