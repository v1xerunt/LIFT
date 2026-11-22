"""Process one figure image end-to-end.

process(img_path, work_dir, fig_id, want="OS", caption="", panel=None, overrides=None)
 -> dict(status, panel, arms=[dict(name, color, n0, time(months), event, qc...)], notes)
VLM reads are cached in work_dir/<fig_id>_p<k>.vlm.json; manual corrections go into overrides
(same keys as the cached spec) and are logged in notes.
"""
import json, sys, traceback
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import km_extract as K
import guyot as G
import digitize as D

ENDPOINT_ALIASES = {"OS": ["os", "overall survival", "overall", "survival (%)", "probability of survival",
                           "survival probability", "proportion alive", "alive"]}


def load_spec(im, panels, k, work, fig_id, caption, force=False):
    f = Path(work) / f"{fig_id}_p{k}.vlm.json"
    if f.exists() and not force:
        return json.load(open(f))
    l, t, r, b = D.panel_crop(im, panels, k)
    crop = im[t:b, l:r]
    a, rk = D.read_panel(crop, caption)
    spec = {"crop": [l, t, r, b], "ax": a, "risk": rk}
    json.dump(spec, open(f, "w"), indent=1)
    return spec


def build(spec, ov):
    a, rk = spec["ax"], spec["risk"]
    s = {
        "endpoint": a.get("endpoint", ""), "panel_label": a.get("panel_label", ""),
        "x_ticks": D.clean_ticks(a.get("x_ticks")), "y_ticks": D.clean_ticks(a.get("y_ticks")),
        "x_unit": a.get("x_unit", "months"),
        "arms": [x for x in a.get("arms", []) if isinstance(x, dict) and x.get("name")],
        "risk_times": D.clean_ticks(rk.get("times")),
        "risk_rows": [{"arm": str(x.get("arm", "")), "n": [int(v) for v in D.clean_ticks(x.get("n"))]}
                      for x in rk.get("rows", []) if isinstance(x, dict)],
    }
    s.update(ov or {})
    return s


def check_risk(s, notes):
    ok = True
    for r in s["risk_rows"]:
        n = r["n"]
        if any(n[i + 1] > n[i] for i in range(len(n) - 1)):
            notes.append(f"at-risk not monotone for {r['arm']}: {n}")
            ok = False
        if len(n) != len(s["risk_times"]):
            notes.append(f"at-risk length {len(n)} != times {len(s['risk_times'])} for {r['arm']}")
            L = min(len(n), len(s["risk_times"]))
            r["n"] = n[:L]
    return ok


def is_want(endpoint, want):
    e = (endpoint or "").lower()
    if want == "OS":
        return ("os" == e.strip() or "overall" in e or e.strip() in ("survival",)) and "progression" not in e \
            and "disease" not in e and "event" not in e and "relapse" not in e and "recurrence" not in e
    return want.lower() in e


def process(img_path, work, fig_id, want="OS", caption="", panel=None, overrides=None, force_vlm=False,
            sel_arms=None):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    notes = []
    im, scale = K.load(img_path)
    H, W = im.shape[:2]
    panels = [p for p in K.find_panels(im) if (p["x1"] - p["x0"]) < 0.97 * W or (p["y1"] - p["y0"]) < 0.95 * H]
    if not panels:
        return dict(status="fail", reason="no plot axes detected", notes=notes)
    specs = {}
    if panel is None:
        cand = []
        for k in range(len(panels)):
            sp = load_spec(im, panels, k, work, fig_id, caption, force_vlm)
            specs[k] = sp
            if is_want(sp["ax"].get("endpoint", ""), want):
                cand.append(k)
        if not cand:
            return dict(status="fail", reason=f"no {want} panel among {len(panels)} (endpoints: " +
                        ", ".join(str(specs[k]['ax'].get('endpoint')) for k in specs) + ")", notes=notes)
        panel = cand[0]
        if len(cand) > 1:
            notes.append(f"multiple {want} panels {cand}, used first")
    sp = specs.get(panel) or load_spec(im, panels, panel, work, fig_id, caption, force_vlm)
    ov = (overrides or {}).get(str(panel)) or (overrides or {}).get(panel) or {}
    if ov:
        notes.append("manual overrides: " + ",".join(sorted(ov)))
    s = build(sp, ov)
    check_risk(s, notes)
    if len(s["x_ticks"]) < 2 or len(s["y_ticks"]) < 2:
        return dict(status="fail", reason="ticks unreadable", notes=notes, spec=s)
    cal, ymax, curves = D.run_panel(im, panels, panel, s, None, notes)
    if not curves:
        return dict(status="fail", reason="no curves traced", notes=notes, spec=s)
    if not s["risk_rows"] or not s["risk_times"]:
        return dict(status="fail", reason="no at-risk table read", notes=notes, spec=s)
    amap, namesok = D.assign_risk(s, curves)
    if not namesok:
        notes.append("arm<->at-risk assignment differs from name match (chosen by consistency)")
    uf = D.to_months(s["x_unit"])
    out = []
    recon = {}
    for i, (t, S, cols, rows) in curves.items():
        j = amap.get(i)
        if j is None:
            notes.append(f"no at-risk row for {s['arms'][i]['name']}")
            continue
        n = s["risk_rows"][j]["n"]
        L = min(len(n), len(s["risk_times"]))
        tc, Sc = D.compress(t, S)
        tt, ee = G.reconstruct(tc, Sc, s["risk_times"][:L], n[:L])
        cons = D.consistency(tc, Sc, s["risk_times"][:L], n[:L])
        # digitised-curve vs reconstructed-KM agreement (internal QC)
        tk, Sk = G.km(tt, ee)
        tau = tc[-1]
        r_dig = G.rmst(tc, Sc, tau)
        r_rec = G.rmst(tk, Sk, tau)
        out.append(dict(name=s["arms"][i]["name"], color=s["arms"][i].get("color"), risk_row=s["risk_rows"][j]["arm"],
                        n0=int(n[0]), time=tt * uf, event=ee, digit_t=tc * uf, digit_S=Sc,
                        risk_times=[x * uf for x in s["risk_times"][:L]], risk_n=n[:L],
                        risk_consistency=cons, rmst_dig_vs_rec=(r_rec - r_dig) / r_dig if r_dig > 0 else np.nan,
                        max_t=float(tc[-1] * uf), cover=float(len(np.unique(cols)) / max(panels[panel]['x1'] - panels[panel]['x0'], 1))))
        tk2, Sk2 = G.km(tt * uf, ee)
        recon[s["arms"][i]["name"]] = (tk2, Sk2, uf)
    return dict(status="ok", panel=panel, spec=s, arms=out, notes=notes, cal=cal, ymax=ymax, box=panels[panel],
                im=im, recon=recon)


def save_overlay(res, path, title=""):
    D.overlay(res["im"], res["box"], res["cal"], res["ymax"], res["recon"], path, title)
