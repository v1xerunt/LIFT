"""Consume reader outputs (*_read.json) -> curve extraction (CV) -> Guyot IPD -> QC -> benchmark files.

Usage:
  python reconstruct.py val      # KMDATA validation: data/real/_work/val/validation.csv + overlays
  python reconstruct.py bench    # benchmark: data/real/<slug>/<cut>_<arm>.csv, data/real/index.csv
Rows of data/raw/figs/reading_tasks.csv whose out_json does not exist yet are skipped (rerun anytime).
read.json may contain an optional "override" dict (same keys) for manual corrections; recorded in qc_notes.
"""
import json, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import km_extract as K
import digitize as D
import guyot as G

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "data/raw/figs"
REAL = ROOT / "data/real"
U2M = {"months": 1, "years": 12, "weeks": 12 / 52.1775, "days": 12 / 365.25}


def num(x):
    try:
        if x is None:
            return None
        return float(str(x).replace("%", "").replace(",", "").strip())
    except Exception:
        return None


def spec_from_read(r):
    r = dict(r)
    r.update(r.get("override") or {})
    s = dict(endpoint=r.get("endpoint", ""), population=r.get("population", ""),
             x_ticks=[v for v in map(num, r.get("x_ticks") or []) if v is not None],
             y_ticks=[v for v in map(num, r.get("y_ticks") or []) if v is not None],
             x_unit=r.get("x_unit") or "months",
             arms=[a for a in (r.get("arms") or []) if isinstance(a, dict) and a.get("name")],
             risk_times=[v for v in map(num, r.get("risk_times") or []) if v is not None])
    rows = []
    for x in r.get("risk_rows") or []:
        n = [num(v) for v in (x.get("n") or [])]
        # truncate at first unreadable cell (Guyot needs a contiguous prefix)
        if None in n:
            n = n[: n.index(None)]
        rows.append(dict(arm=str(x.get("arm", "")), n=[int(v) for v in n]))
    s["risk_rows"] = rows
    return s


def process_task(t, rd, pdf=None):
    """pdf: user-PDF path; enables the no-at-risk mode (N and deaths per arm from data/real/paper_facts.csv)."""
    notes = []
    s = spec_from_read(rd)
    if rd.get("override"):
        notes.append("manual override: " + ",".join(sorted(rd["override"])))
    if not rd.get("is_km_plot", True):
        return dict(status="skip", reason="not a KM plot", notes=notes)
    geo = json.load(open(ROOT / re.sub(r"_[pk]\d+_read\.json$", "_panels.json", t.out_json)))
    im, scale = K.load(ROOT / geo["source"])
    panels = geo["panels"]  # stored geometry = what the reader saw
    pi = int(t.panel)
    if pi >= len(panels):
        return dict(status="fail", reason="panel geometry changed", notes=notes)
    for r in s["risk_rows"]:
        if any(r["n"][i + 1] > r["n"][i] for i in range(len(r["n"]) - 1)):
            notes.append(f"at-risk not monotone ({r['arm']})")
    if len(s["x_ticks"]) < 2 or len(s["y_ticks"]) < 2:
        return dict(status="fail", reason="ticks missing", notes=notes)
    noatrisk = not s["risk_rows"] or not s["risk_times"]
    if noatrisk and not pdf:
        return dict(status="fail", reason="no at-risk table", notes=notes, spec=s)
    try:
        cal, ymax, curves = D.run_panel(im, panels, pi, s, None, notes)
    except Exception as e:
        return dict(status="fail", reason=f"calibration/extraction error: {e}", notes=notes)
    if rd.get("manual_curves"):
        # step points traced outside the colour extractor, e.g. same-colour arms whose line styles are hidden under
        # censor marks ({arm name: [[t in axis units, S on the y-axis scale], ...]}; provenance in manual_curves_note).
        # Densified to one point per page column so the downstream steps see the same structure as a CV trace.
        # Arms without manual points keep their CV trace.
        curves = dict(curves)
        for i, a in enumerate(s["arms"]):
            pts = rd["manual_curves"].get(a["name"])
            if not pts:
                continue
            mt = np.array([p[0] for p in pts], float); mS = np.array([p[1] for p in pts], float)
            if ymax <= 1.5 and mS.max() > 1.5:   # percent points given for a 0-1 axis
                mS = mS / 100.0
            mS = mS / ymax
            c = np.arange(np.ceil(K.val2px(cal["x"], mt[0])), np.floor(K.val2px(cal["x"], mt[-1])) + 1)
            tt = K.px2val(cal["x"], c)
            SS = np.minimum.accumulate(np.clip(mS[np.clip(np.searchsorted(mt, tt, side="right") - 1, 0, None)], 0, 1))
            curves[i] = (tt, SS, c, K.val2px(cal["y"], SS * ymax))
        notes.append("manual curve trace: " + str(rd.get("manual_curves_note", "")))
    cx, cy = cal["x"], cal["y"]
    if cx["nmatch"] < max(3, 0.5 * cx["n"]) or cy["nmatch"] < max(3, 0.5 * cy["n"]):
        notes.append("weak axis calibration")
    if not curves:
        return dict(status="fail", reason="no curve pixels for given colours", notes=notes)
    if noatrisk:
        return _process_noatrisk(t, rd, s, curves, cal, ymax, im, panels, pi, notes, pdf)
    amap, namesok = D.assign_risk(s, curves)
    relabel = False
    if not namesok:
        nc, bc = s.get("_name_cost"), s.get("_best_cost")
        if nc is not None and bc is not None and bc < 0.5 * nc and nc > 0.15:
            # curves fit the at-risk rows much better under another assignment: the reader's colour/legend
            # mapping is most likely swapped -> curve identity follows the (labelled) at-risk row
            relabel = True
            notes.append(f"arm colours relabelled from at-risk rows (name-mapping inconsistency {nc:.2f} vs {bc:.2f})")
        else:
            notes.append("arm/at-risk mapping chosen by consistency, differs from names")
    uf = U2M.get(str(s["x_unit"]).lower().rstrip("s") + "s", 1.0)
    arms, recon = [], {}
    for i, (tt, SS, cols, rows) in curves.items():
        j = amap.get(i)
        if j is None:
            notes.append(f"no at-risk row for {s['arms'][i]['name']}")
            continue
        n = s["risk_rows"][j]["n"]
        L = min(len(n), len(s["risk_times"]))
        if L < 2:
            notes.append(f"at-risk row too short for {s['arms'][i]['name']}")
            continue
        tc, Sc = D.compress(tt, SS)
        # curve trace often stops a pixel or two before the last at-risk time that still has patients:
        # extend flat so that at-risk point is used (tolerance 3% of the x range)
        xr = s["x_ticks"][-1] - s["x_ticks"][0]
        pos_t = [x for x, nn in zip(s["risk_times"][:L], n[:L]) if nn > 0]
        if pos_t and tc[-1] < pos_t[-1] <= tc[-1] + 0.03 * xr:
            tc = np.r_[tc, pos_t[-1]]; Sc = np.r_[Sc, Sc[-1]]
        te, ee = G.reconstruct(tc, Sc, s["risk_times"][:L], n[:L])
        tk, Sk = G.km(te, ee)
        tau = tc[-1]
        rd_ = G.rmst(tc, Sc, tau)
        aname = s["risk_rows"][j]["arm"] if relabel else s["arms"][i]["name"]
        if relabel:
            mm = D.match_names([s["risk_rows"][j]["arm"]], [a["name"] for a in s["arms"]])
            if 0 in mm:
                aname = s["arms"][mm[0]]["name"]
        arms.append(dict(name=aname, n0=int(n[0]), time=te * uf, event=ee, reconstruction="guyot_atrisk",
                         deaths_source="",
                         cons=D.consistency(tc, Sc, s["risk_times"][:L], n[:L]),
                         dig_vs_rec=(G.rmst(tk, Sk, tau) - rd_) / rd_ if rd_ > 0 else np.nan,
                         cover=min(1.0, len(np.unique(cols)) / max(K.val2px(cal["x"], max([x for x, nn in zip(s["risk_times"][:L], n[:L]) if nn > 0] + [tc[-1]])) - panels[pi]["x0"], 1)),
                         digit_t=tc * uf, digit_S=Sc, dig_S_end=float(Sc[-1])))
        recon[aname] = (*G.km(te * uf, ee), uf)
    flags = qc_flags(t, rd, s, arms, cal, uf, panels[pi], notes) if arms else ["no arms reconstructed"]
    return dict(status="ok" if arms else "fail", reason="" if arms else "no arms reconstructed", arms=arms,
                notes=notes, spec=s, im=im, box=panels[pi], cal=cal, ymax=ymax, recon=recon, flags=flags)


def _process_noatrisk(t, rd, s, curves, cal, ymax, im, panels, pi, notes, pdf):
    """KM figure without a numbers-at-risk table: Guyot with N and total deaths per arm from paper_facts.csv."""
    import provenance as PV
    uf = U2M.get(str(s["x_unit"]).lower().rstrip("s") + "s", 1.0)
    arms, recon = [], {}
    for i, (tt, SS, cols, rows) in curves.items():
        name = s["arms"][i]["name"]
        fr = PV.match_arm_facts(pdf, name, None)
        N, nsrc = PV.fact_value(fr, "n_randomised")
        E, esrc = PV.fact_value(fr, "deaths")
        if N is None:
            notes.append(f"no at-risk table and no randomised N in paper_facts for {name}")
            continue
        tc, Sc = D.compress(tt, SS)
        te, ee = G.reconstruct_noatrisk(tc, Sc, int(N), int(E) if E is not None else None)
        tk, Sk = G.km(te, ee)
        rd_ = G.rmst(tc, Sc, tc[-1])
        arms.append(dict(name=name, n0=int(N), time=te * uf, event=ee, cons=0.0,
                         reconstruction="guyot_noatrisk" + ("" if E is not None else "_noevents"),
                         deaths_source=esrc or "not reported (no censoring before end of curve assumed)",
                         n_source=nsrc,
                         dig_vs_rec=(G.rmst(tk, Sk, tc[-1]) - rd_) / rd_ if rd_ > 0 else np.nan,
                         cover=min(1.0, len(np.unique(cols)) / max(panels[pi]["x1"] - panels[pi]["x0"], 1)),
                         digit_t=tc * uf, digit_S=Sc, dig_S_end=float(Sc[-1])))
        recon[name] = (*G.km(te * uf, ee), uf)
    notes.append("no at-risk table: Guyot no-at-risk mode (N, deaths from paper_facts)")
    flags = qc_flags(t, rd, s, arms, cal, uf, panels[pi], notes) if arms else ["no arms reconstructed"]
    if any(a["reconstruction"].endswith("_noevents") for a in arms):
        flags.append("deaths not reported: events overstated (no-at-risk mode without death count)")
    return dict(status="ok" if arms else "fail", reason="" if arms else "no arms reconstructed (no at-risk table, no N)",
                arms=arms, notes=notes, spec=s, im=im, box=panels[pi], cal=cal, ymax=ymax, recon=recon, flags=flags)


UNIT_RE = re.compile(r"median[^.;]{0,160}?(\d+(?:\.\d+)?)\s*(months?|mo\b|weeks?|wk|years?|yr|days?)", re.I)


def reported_medians(t):
    """(value, unit-in-months factor, unit word) tuples for medians stated in caption + article text."""
    txt = str(t.caption)
    updf = str(getattr(t, "pdf", "") or "")
    if updf.endswith(".pdf"):
        f = ROOT / "data/raw/user_pdfs/txt" / (Path(updf).stem + ".txt")
        if f.exists():
            txt += " " + f.read_text(errors="ignore")
    for name in ("article.txt", "text.txt"):
        f = FIG / str(t.pmcid) / name
        if f.exists():
            txt += " " + f.read_text(errors="ignore")
            break
    out = []
    for m in UNIT_RE.finditer(txt):
        # all numbers inside the matched phrase followed by the unit word
        seg = m.group(0)
        u = m.group(2).lower()
        f = 1.0 if u.startswith("mo") else 12 / 52.1775 if u.startswith("w") else 12.0 if u.startswith("y") else 12 / 365.25
        for v in re.findall(r"(\d+(?:\.\d+)?)", seg):
            v = float(v)
            if 0 < v < 1000:
                out.append((v, f, u))
    return out


def qc_flags(t, rd, s, arms, cal, uf, box, notes):
    """Automatic per-panel QC flags -> route flagged panels to a stronger reader / manual check."""
    fl = []
    for ax in ("x", "y"):
        c = cal[ax]
        if c["nmatch"] < max(3, 0.6 * c["n"]):
            fl.append(f"weak {ax}-axis calibration ({c['nmatch']}/{c['n']} ticks matched)")
    for a in arms:
        if a["cons"] > 0.10:
            fl.append(f"{a['name']}: curve vs at-risk inconsistency {a['cons']:.2f}")
        if a["cover"] < 0.5:
            fl.append(f"{a['name']}: curve traced over only {a['cover']:.0%} of its span")
        if abs(a["dig_vs_rec"]) > 0.02:
            fl.append(f"{a['name']}: reconstructed KM deviates {a['dig_vs_rec']:+.1%} RMST from digitised curve")
        ev = int(a["event"].sum())
        if ev < 0.25 * a["n0"] and a["dig_S_end"] < 0.6:
            fl.append(f"{a['name']}: few events ({ev}/{a['n0']}) for a curve ending at S={a['dig_S_end']:.2f}")
    if any("not monotone" in n for n in notes):
        fl.append("at-risk row not monotone (reading error?)")
    if any("differs from names" in n for n in notes):
        fl.append("arm/at-risk mapping disagrees with names")
    if any("relabelled" in n for n in notes):
        fl.append("arm colours relabelled from at-risk rows (reader colour mapping looked swapped) - verify")
    if len(arms) < len(s["arms"]):
        fl.append(f"only {len(arms)}/{len(s['arms'])} arms reconstructed")
    # reported medians inside the panel (reader field 'reported')
    rep = rd.get("reported") or {}
    for a in arms:
        r = rep.get(a["name"]) if isinstance(rep, dict) else None
        med = num(r.get("median")) if isinstance(r, dict) else None
        tk, Sk = G.km(a["time"], a["event"])
        m = G.median(tk, Sk)
        if med is not None and np.isfinite(m):
            if abs(m - med * uf) > max(0.5 * uf, 0.06 * med * uf):
                fl.append(f"{a['name']}: median {m / uf:.2f} vs printed {med}")
    # x-unit sanity: medians stated in caption/text
    unit_note = str(rd.get("notes", "")).lower()
    if rd.get("x_unit_printed") is False or re.search(r"unit[^.]{0,40}(assum|not printed|inferred|guess)|(assum|inferred)[^.]{0,40}unit", unit_note):
        fl.append("x-axis unit not printed (assumed by reader)")
    rm = reported_medians(t)
    meds = [G.median(*G.km(a["time"], a["event"])) for a in arms]
    meds = [m for m in meds if np.isfinite(m)]
    if rm and meds:
        consistent = any(abs(v * f - m) <= 0.05 * m + 0.15 for m in meds for v, f, u in rm)
        if not consistent:
            alt = [(u, v) for m in meds for v, f, u in rm if abs(v - m / uf) <= 0.05 * (m / uf) + 0.15]
            if alt:
                fl.append(f"POSSIBLE X-UNIT ERROR: medians {', '.join(f'{m / uf:.1f}' for m in meds)} in axis units "
                          f"match text values in '{alt[0][0]}' but x_unit='{s['x_unit']}'")
            else:
                notes.append("no reconstructed median matches medians quoted in caption/text (info)")
    return fl


def metrics(tk, Sk, tau, um):
    out = dict(rmst=G.rmst(tk, Sk, tau), median=G.median(tk, Sk))
    for y in (1, 2):
        out[f"S{y}y"] = float(G.surv_at(tk, Sk, 12 * y / um)[0])
    return out


ENDPT = {"OS": lambda e: bool(re.search(r"\bos\b|overall", e)) and not re.search(r"progress|disease|event|relapse|fail", e),
         "PFS": lambda e: bool(re.search(r"pfs|progression", e)),
         "DFS": lambda e: bool(re.search(r"dfs|disease", e)),
         "RFS": lambda e: bool(re.search(r"rfs|fail|relapse|recurr|biochem", e))}


def is_os_read(rd):
    """OS panel? The reader's structured endpoint field decides when it is set (2026-11-22: free-text matching let
    'rPFS ... estimates of rPFS and OS' and duration-of-response panels through); free text only as fallback."""
    e0 = str(rd.get("endpoint", "")).strip().lower()
    if e0:
        if re.fullmatch(r"os|overall survival|overall survival \(os\)", e0):
            return True
        if re.search(r"pfs|dfs|efs|rfs|mfs|ttp|progress|disease|event|relapse|recurr|fail|response|other", e0):
            return False
    return ENDPT["OS"]((e0 + " " + str(rd.get("endpoint_text", ""))).lower())


def run_val():
    tasks = pd.read_csv(FIG / "reading_tasks.csv")
    tasks = tasks[tasks.group == "kmdata_val"]
    key = pd.read_csv(ROOT / "data/raw/kmdata_key.csv")
    out = REAL / "_work/val"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, t in tasks.iterrows():
        f = ROOT / str(t.out_json)
        if not t.out_json or not f.exists():
            continue
        rd = json.load(open(f))
        ep = (rd.get("endpoint", "") + " " + rd.get("endpoint_text", "")).lower()
        # which kmdata dataset does this panel correspond to?
        base = t.kmdata.split("_")[0]
        cands = key[key.name.str.replace(r"[()\-]", "_", regex=True).str.startswith(re.sub(r"[()\-]", "_", base))]
        cands = cands[cands.PubMedID.astype(str) != ""]
        res = None
        for _, k in cands.iterrows():
            if not ENDPT.get(k.Outcome, lambda e: False)(ep):
                continue
            if k.Figure.rstrip("ABCDEFG") != k.Figure and rd.get("panel_label") and \
                    not k.Figure.endswith(str(rd.get("panel_label")).strip()):
                continue
            if res is None:
                try:
                    res = process_task(t, rd)
                except Exception as ex:
                    res = dict(status="failed", reason=f"exception: {ex}", notes=[])
                if res["status"] == "ok":
                    D.overlay(res["im"], res["box"], res["cal"], res["ymax"], res["recon"],
                              out / f"{t.task_id.split('__')[1]}.png", t.task_id)
            if res["status"] != "ok":
                rows.append(dict(kmdata=k["name"], task=t.task_id, status=res["status"], reason=res["reason"],
                                 notes="; ".join(res["notes"])))
                continue
            kf = ROOT / "data/raw/kmdata" / (re.sub(r"[()\-]", "_", k["name"]) + ".csv")
            kd = pd.read_csv(kf)
            um = U2M.get(str(k.Units).lower(), 1)
            # KMDATA 'Units' metadata is sometimes wrong (e.g. SMART says days, data are months): pick the
            # unit that makes the follow-up ranges agree
            tmax_rec = max(a["time"].max() for a in res["arms"])
            um_cands = sorted(set(U2M.values()), key=lambda u: abs(np.log((tmax_rec / u) / kd.time.max())))
            unit_note = ""
            if um_cands[0] != um:
                unit_note = f"kmdata unit '{k.Units}' inconsistent with data range; used factor {um_cands[0]:.4f}"
                um = um_cands[0]
            arm_names = [a.strip() for a in str(k.arm_names).split("|")]
            def _norm(x):
                return re.sub(r"[^a-z0-9]", "", str(x).lower())
            pairs = []
            for ai, arm in enumerate(res["arms"]):
                for a, g in kd.groupby("arm"):
                    nd = abs(len(g) - arm["n0"]) / len(g)
                    nm = arm_names[int(a)] if int(a) < len(arm_names) else ""
                    sim = D.difflib.SequenceMatcher(None, _norm(nm), _norm(arm["name"])).ratio()
                    if nd <= 0.1:
                        pairs.append((5 * nd - sim, ai, a))
            pairs.sort()
            match, ua, uk = {}, set(), set()
            for c, ai, a in pairs:
                if ai not in ua and a not in uk:
                    match[ai] = a; ua.add(ai); uk.add(a)
            for ai, arm in enumerate(res["arms"]):
                if ai not in match:
                    continue  # arm not in this kmdata dataset (e.g. 3-arm trial split in pairs)
                a = match[ai]; g = kd[kd.arm == a]
                tr = arm["time"] / um
                tk1, Sk1 = G.km(tr, arm["event"]); tk0, Sk0 = G.km(g.time.values, g.event.values)
                tau = min(tr.max(), g.time.max())
                m1, m0 = metrics(tk1, Sk1, tau, um), metrics(tk0, Sk0, tau, um)
                rows.append(dict(kmdata=k["name"], task=t.task_id, status="ok", outcome=k.Outcome, arm=arm["name"],
                                 kmdata_arm=arm_names[int(a)] if int(a) < len(arm_names) else a,
                                 n_rec=len(tr), n_km=len(g), ev_rec=int(arm["event"].sum()), ev_km=int(g.event.sum()),
                                 tau=tau, unit=k.Units, rmst_rec=m1["rmst"], rmst_km=m0["rmst"],
                                 rmst_reldiff=(m1["rmst"] - m0["rmst"]) / m0["rmst"],
                                 med_rec=m1["median"], med_km=m0["median"], S1y_rec=m1["S1y"], S1y_km=m0["S1y"],
                                 S2y_rec=m1["S2y"], S2y_km=m0["S2y"], risk_cons=arm["cons"],
                                 qc_flag=bool(res.get("flags")), flags=" | ".join(res.get("flags", [])),
                                 notes="; ".join(res["notes"] + ([unit_note] if unit_note else []))))
    df = pd.DataFrame(rows)
    df.to_csv(out / "validation.csv", index=False)
    if len(df) and "rmst_reldiff" in df:
        ok = df[df.status == "ok"]
        print(ok[["kmdata", "arm", "n_rec", "n_km", "rmst_reldiff", "med_rec", "med_km", "S1y_rec", "S1y_km"]].round(3).to_string())
        for lab, sub in (("all", ok), ("OS", ok[ok.outcome == "OS"]), ("non-OS", ok[ok.outcome != "OS"])):
            if len(sub):
                print("%-6s median |RMST rel diff| %.2f%%, max %.2f%%, n=%d arms, %d flagged" % (
                    lab, 100 * sub.rmst_reldiff.abs().median(), 100 * sub.rmst_reldiff.abs().max(), len(sub),
                    sub.qc_flag.sum()))
        print(ok[ok.qc_flag][["kmdata", "arm", "rmst_reldiff", "flags"]].to_string())
    print(df[df.status != "ok"].to_string() if len(df) and (df.status != "ok").any() else "")
    return df


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


def _work(job):
    """worker: CV + Guyot for one panel, QC overlay written here; the (large) page image is dropped from the result."""
    t, origin, pdf = job
    try:
        rd = json.load(open(ROOT / t.out_json))
        res = process_task(t, rd, pdf=pdf) if pdf else process_task(t, rd)
        if res.get("status") == "ok" and (res.get("flags") or os.environ.get("QC_OVERLAY") == "all"):
            d = REAL / t.trial_slug
            d.mkdir(parents=True, exist_ok=True)
            tag = t.task_id.split("__")[1]
            D.overlay(res["im"], res["box"], res["cal"], res["ymax"], res["recon"], d / f"qc_{tag}.png",
                      f"{t.task_id} {rd.get('population', '')}")
        res.pop("im", None)
        return res
    except Exception as e:
        return dict(status="fail", reason=f"exception: {e}", notes=[])


def _task_iter():
    """(task row, origin, source row) for PMC-derived ('bench') and user-PDF ('user') reading tasks."""
    tb = pd.read_csv(FIG / "reading_tasks.csv")
    tb = tb[tb.group == "bench"]
    src = pd.read_csv(FIG / "sources.csv")
    cm = FIG / "sources_cutmerged.csv"
    if cm.exists():
        m = pd.read_csv(cm)[["trial", "pmcid", "cut_merged", "cut_order"]]
        src = src.merge(m, on=["trial", "pmcid"], how="left")
    else:
        src["cut_merged"], src["cut_order"] = src.cut, None
    for _, t in tb.iterrows():
        s = src[(src.trial_slug == t.trial_slug) & (src.pmcid == t.pmcid)]
        if len(s):
            yield t, "pmc", s.iloc[0]
    uf = FIG / "user_tasks.csv"
    if uf.exists():
        tu = pd.read_csv(uf)
        us = pd.read_csv(FIG / "user_sources.csv").fillna("")
        for _, t in tu.iterrows():
            s = us[us.pdf == t.pdf]
            if "trial" in t and isinstance(t.trial, str) and len(s[s.trial == t.trial]):
                s = s[s.trial == t.trial]        # a pooled multi-trial paper has one source row per trial (2026-11-22)
            if len(s):
                yield t, "user_pdf", s.iloc[0]


def run_bench():
    import provenance as PV
    idx_rows = []
    written = set()
    # remove outputs of the previous run (all generated by this script) so stale files do not linger
    if (REAL / "index.csv").exists():
        for f in pd.read_csv(REAL / "index.csv").file.dropna():
            (REAL / f).unlink(missing_ok=True)
    for q in REAL.glob("*/qc_*.png"):
        q.unlink()
    us_all = pd.read_csv(FIG / "user_sources.csv").fillna("") if (FIG / "user_sources.csv").exists() else None
    # ---- parallel CV/Guyot pass (process_task + QC overlay per panel); results consumed in order below ----
    jobs = []
    for t, origin, s in _task_iter():
        f = ROOT / str(t.out_json)
        if not isinstance(t.out_json, str) or not f.exists():
            continue
        rd = json.load(open(f))
        if not rd.get("is_km_plot", True) or not is_os_read(rd):
            continue
        jobs.append((t, origin, s.get("pdf") if origin != "pmc" else None))
    from multiprocessing import Pool
    nw = int(os.environ.get("RECON_WORKERS", "16"))
    with Pool(nw) as pool:
        RES = dict(zip([(j[0].task_id, j[1]) for j in jobs], pool.imap(_work, jobs, chunksize=1)))
    for t, origin, s in _task_iter():
        f = ROOT / str(t.out_json)
        if not isinstance(t.out_json, str) or not f.exists():
            continue
        rd = json.load(open(f))
        if not rd.get("is_km_plot", True) or not is_os_read(rd):
            continue
        pop = str(rd.get("population") or "ITT")
        popl = pop.lower()
        wl = s.get("panels")
        if isinstance(wl, str) and wl and t.task_id.split("__")[1] not in wl.split(";"):
            continue  # multi-trial paper: only whitelisted panels belong to this trial
        pr = s.get("pop_regex")
        if isinstance(pr, str) and pr and not re.search(pr, popl):
            continue  # panel belongs to another trial / pooled population in a multi-trial paper
        prim_re = s.get("primary_regex")
        prim_re = prim_re if isinstance(prim_re, str) and prim_re else r"\bitt\b|intention|all (randomi|treated|patients)|^all$|not printed|^overall$|^overall population$|^total population$|^full analysis set$"
        is_primary = bool(re.search(prim_re, popl)) and not re.search(r"pd-l1|subgroup|braf|stage|liver|response|landmark|by ", popl) \
            if not (isinstance(s.get("primary_regex"), str) and s.get("primary_regex")) else bool(re.search(prim_re, popl))
        if origin == "pmc":
            ids = PV.pub_ids_pmc(s.pmcid)
            cut = {"mid2": "mid", "late2": "late"}.get(s.cut, s.cut) if not isinstance(s.get("cut_merged"), str) else s.cut_merged
            dup = us_all[us_all.dup_of_pmcid == s.pmcid] if us_all is not None else None
            facts_key = dup.iloc[0].pdf if dup is not None and len(dup) else s.pmcid
            pdf, page, year = "", "", int(re.search(r"(19|20)\d\d", s.pub_ref).group(0))
            res = RES.get((t.task_id, origin)) or process_task(t, rd)
        else:
            ids = PV.pub_ids_pdf(s.stem)
            cut, facts_key, pdf, page, year = s.cut, s.pdf, s.pdf, int(t.page), int(s.year)
            res = RES.get((t.task_id, origin)) or process_task(t, rd, pdf=s.pdf)
        geo = json.load(open(ROOT / re.sub(r"_[pk]\d+_read\.json$", "_panels.json", t.out_json)))
        src_img = geo["source"]
        rinfo = PV.reader_info(t.out_json, rd)
        tag = f"{t.task_id.split('__')[1]}"
        base = dict(trial=s.trial, cut=cut, cut_order=s.get("cut_order"), pub_ref=s.pub_ref, pmid=ids.get("pmid") or s.get("pmid", ""),
                    drug_class=s.drug_class, cancer=s.cancer, line=s.line, median_age=PV.paper_level(facts_key, "median_age_years"),
                    population=pop, is_primary=int(is_primary),
                    source_fig=f"{t.pmcid}/{t.fig_file} panel {t.panel} ({rd.get('panel_label', '')})" if origin == "pmc"
                    else f"{pdf} p{page} panel {t.panel} ({rd.get('panel_label', '')})",
                    origin=origin, pmcid=s.get("pmcid", "") if origin == "pmc" else s.get("dup_of_pmcid", ""),
                    doi=ids.get("doi", ""), nct_id=ids.get("nct_id", ""), year_pub=year, pdf=pdf, page=page,
                    figure=PV.figure_label(t.caption, rd), panel=int(t.panel), endpoint_text=rd.get("endpoint_text", ""),
                    source_image=src_img, source_sha256=PV.sha256(src_img),
                    render_dpi=geo.get("dpi") or f"PMC raster (native px, x{geo.get('scale', 1):.2f} upscaled for CV)",
                    reader=rinfo["reader"], reader_version=rinfo["reader_version"], reader_escalated=rinfo["reader_escalated"],
                    manual_overrides=PV.overrides_text(rd),
                    data_cutoff_date=PV.paper_level(facts_key, "data_cutoff"),
                    median_followup=PV.paper_level(facts_key, "median_followup_months"), facts_key=facts_key)
        if res["status"] != "ok":
            idx_rows.append(dict(base, task_id=t.task_id, qc_flag=True, arm_label="", is_control="", n="", qc_rmst_reldiff="",
                                 qc_notes=f"FAILED: {res['reason']}; " + "; ".join(res["notes"]), file="",
                                 reconstruction="", deaths_source=""))
            continue
        d = REAL / t.trial_slug
        d.mkdir(parents=True, exist_ok=True)
        # QC overlays only for flagged panels unless QC_OVERLAY=all (user: no plots beyond what QC needs)
        if (res.get("flags") or os.environ.get("QC_OVERLAY") == "all") and "im" in res:
            D.overlay(res["im"], res["box"], res["cal"], res["ymax"], res["recon"], d / f"qc_{tag}.png",
                      f"{s.trial} {cut} {pop}")
        popslug = "" if is_primary else "_" + slug(pop)[:30]
        osuf = "" if origin == "pmc" else "__pdf"
        for a in res["arms"]:
            fn = f"{cut}{popslug}_{slug(a['name'])}{osuf}.csv"
            if (t.trial_slug, fn) in written:
                fn = f"{cut}{popslug}_{slug(a['name'])}{osuf}__{tag[-22:]}.csv"
            written.add((t.trial_slug, fn))
            pd.DataFrame({"time": np.round(a["time"], 4), "event": a["event"]}).to_csv(d / fn, index=False)
            q = []
            if a["cons"] > 0.05:
                q.append(f"at-risk inconsistency {a['cons']:.2f}")
            if a["cover"] < 0.3:
                q.append(f"low curve coverage {a['cover']:.2f}")
            cr = str(s.get("control_regex", ""))
            isc = "" if cr in ("", "nan") else int(bool(re.search(cr, a["name"].strip().lower())))
            idx_rows.append(dict(base, task_id=t.task_id, qc_flag=bool(res.get("flags")), arm_label=a["name"], is_control=isc, n=a["n0"],
                                 qc_rmst_reldiff=round(a["dig_vs_rec"], 4),
                                 qc_notes=" | ".join(res.get("flags", [])) + (" || " if res.get("flags") else "") + "; ".join(q + res["notes"]),
                                 file=f"{t.trial_slug}/{fn}", reconstruction=a.get("reconstruction", "guyot_atrisk"),
                                 deaths_source=a.get("deaths_source", "")))
    df = pd.DataFrame(idx_rows)
    cols = ["trial", "cut", "pub_ref", "pmid", "arm_label", "is_control", "drug_class", "cancer", "line", "median_age",
            "n", "qc_rmst_reldiff", "qc_notes", "source_fig", "population", "is_primary", "file", "qc_flag", "task_id",
            # provenance (docs/DATASET_STANDARD.md)
            "cut_order", "origin", "year_pub", "nct_id", "doi", "pmcid", "pdf", "page", "figure", "panel", "endpoint_text",
            "source_image", "source_sha256", "render_dpi", "reader", "reader_version", "reader_escalated",
            "manual_overrides", "reconstruction", "deaths_source", "data_cutoff_date", "median_followup", "facts_key"]
    if len(df):
        df = df.reindex(columns=cols)
        df.to_csv(REAL / "index.csv", index=False)
        fl = df[df.qc_flag.astype(bool)].groupby("task_id").agg(trial=("trial", "first"), cut=("cut", "first"),
                                                              qc_notes=("qc_notes", "first")).reset_index()
        fl.to_csv(REAL / "qc_flags.csv", index=False)
        print(f"{len(fl)} flagged panels -> data/real/qc_flags.csv")
    print(df.groupby(["origin", "trial", "cut"]).size() if len(df) else "nothing yet")
    return df


if __name__ == "__main__":
    {"val": run_val, "bench": run_bench}[sys.argv[1]]()
