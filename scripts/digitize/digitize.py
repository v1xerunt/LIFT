"""Semi-automatic KM digitisation + Guyot IPD reconstruction for one figure image.

Usage (python API):
    res = run(image_path, out_dir, want="OS", caption="", overrides=None)
Steps: panel detection (CV) -> VLM reads ticks/legend/at-risk per panel -> tick calibration (CV)
-> colour masks per arm -> monotone path tracing -> Guyot -> QC overlay.
`overrides` (dict) may fix any VLM-read field per panel index: {panel_idx: {"x_ticks":..., "y_ticks":..., "arms":[...],
"at_risk_times":..., "at_risk": {arm_name: [...]}}} -- used for the manual-help step; recorded in qc notes.
"""
import json, os, re, sys, difflib, traceback
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import km_extract as K
import guyot as G
import vlm

UNIT2MONTH = {"months": 1.0, "month": 1.0, "years": 12.0, "year": 12.0, "weeks": 12 / 52.1775,
              "week": 12 / 52.1775, "days": 12 / 365.25, "day": 12 / 365.25}


def panel_crop(im, panels, i):
    H, W = im.shape[:2]
    b = panels[i]
    h = b["y1"] - b["y0"]
    # horizontal neighbours
    left, right = 0, W
    for j, o in enumerate(panels):
        if j == i or not (o["y0"] < b["y1"] and o["y1"] > b["y0"]):
            continue
        if o["x0"] > b["x1"] - 5:
            right = min(right, int((b["x1"] + o["x0"]) / 2) + 10)
        if o["x1"] < b["x0"] + 5:
            left = max(left, int((o["x1"] + b["x0"]) / 2) - 10)
    top = max(0, int(b["y0"] - 0.40 * h))
    bottom = H
    for j, o in enumerate(panels):
        if j == i:
            continue
        overlap_x = min(o["x1"], right) - max(o["x0"], left) > 0
        if overlap_x and o["y0"] > b["y1"]:
            bottom = min(bottom, int(o["y0"] - 0.30 * (o["y1"] - o["y0"])))
        if overlap_x and o["y1"] < b["y0"]:
            top = max(top, int(o["y1"] + 0.05 * h))
    bottom = max(bottom, int(b["y1"] + 0.15 * h))
    bottom = min(bottom, int(b["y1"] + 0.9 * h), H)
    return left, top, right, bottom


PROMPT_AX = """This image is one panel of a figure from a clinical trial paper{capinfo}. It shows a Kaplan-Meier plot.
Read the figure carefully and answer ONLY with JSON of this form:
{{"panel_label": "A or B ... or empty", "endpoint": "OS | PFS | DFS | EFS | other (what the y-axis / title says)",
 "x_ticks": [all numeric tick labels on the x axis, left to right], "x_unit": "months | years | weeks | days",
 "y_ticks": [all numeric tick labels on the y axis, bottom to top],
 "arms": [{{"name": "treatment arm name as in the legend", "color": "line colour, e.g. blue, red, black, gray, green, orange, purple", "style": "solid | dashed | dotted"}}]}}
List every survival curve (treatment arm) shown in the plot."""

PROMPT_RISK = """This image is a crop from a Kaplan-Meier figure of a clinical trial. Below the plot there is a table of the number of patients at risk.
Transcribe this numbers-at-risk table exactly. Answer ONLY with JSON:
{"times": [the x-axis time points that the columns of the table correspond to],
 "rows": [{"arm": "row label (treatment arm)", "n": [integers, one per column, left to right]}]}
If there is no numbers-at-risk table, answer {"times": [], "rows": []}."""


def read_panel(crop, caption=""):
    cap = f' (figure caption: "{caption[:400]}")' if caption else ""
    a = vlm.parse_json(vlm.ask([crop], PROMPT_AX.format(capinfo=cap), max_tokens=1024))
    r = vlm.parse_json(vlm.ask([crop], PROMPT_RISK, max_tokens=1500))
    return a, r


def _num(x):
    try:
        return float(str(x).replace("%", "").replace(",", ".").strip())
    except Exception:
        return None


def clean_ticks(v):
    out = [_num(x) for x in (v or [])]
    return [x for x in out if x is not None]


def match_names(a, b):
    """map each name in a to index in b (best string similarity, injective greedy)."""
    sims = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            x1, y1 = re.sub(r"[^a-z0-9+]", "", x.lower()), re.sub(r"[^a-z0-9+]", "", y.lower())
            s = difflib.SequenceMatcher(None, x1, y1).ratio()
            if x1 and y1 and (x1 in y1 or y1 in x1):
                s += 0.5
            sims.append((s, i, j))
    sims.sort(reverse=True)
    m, ui, uj = {}, set(), set()
    for s, i, j in sims:
        if i not in ui and j not in uj:
            m[i] = j; ui.add(i); uj.add(j)
    return m


def consistency(t, S, trisk, nrisk):
    """How well a curve agrees with an at-risk row: Guyot n.hat vs reported (sum abs diff / N)."""
    try:
        tt, ee = G.reconstruct(t, S, trisk, nrisk)
        rk = np.array([(tt >= x).sum() for x in trisk])
        nr = np.asarray(nrisk, float)
        return float(np.abs(rk - nr)[: len(nr)].sum() / max(nr[0], 1))
    except Exception:
        return 9.0


def km_steps_from_mask(im, box, mask, cal, ymax):
    m = K.clean_mask(mask, box)
    cols, rows = K.trace(m, box)
    if len(cols) < 10:
        return None
    t, s = K.steps_from_trace(cols, rows, cal["x"], cal["y"], ymax)
    return t, s, cols, rows


def compress(t, s):
    """Step corners: keep points where S changes, plus the last point."""
    keep = np.r_[True, np.abs(np.diff(s)) > 1e-9]
    keep[-1] = True
    return t[keep], s[keep]


def run_panel(im, panels, pi, spec, out_prefix, notes):
    box = panels[pi]
    xt, yt = spec["x_ticks"], spec["y_ticks"]
    cal = K.calibrate(im, box, xt, yt)
    if cal["x"] is None or cal["y"] is None:
        raise RuntimeError("calibration failed")
    notes.append(f"cal x:{cal['x']['src']} {cal['x']['nmatch']}/{cal['x']['n']} y:{cal['y']['src']} {cal['y']['nmatch']}/{cal['y']['n']}")
    ymax = 100.0 if max(yt) > 1.5 else 1.0
    arms = spec["arms"]
    masks = K.colour_masks(im, box, [a.get("color", "") for a in arms])
    # same colour, different line style (e.g. black solid vs black dashed): split the shared mask by style
    groups = {}
    for i, a in enumerate(arms):
        groups.setdefault(re.sub(r"\s+", " ", str(a.get("color", "")).lower().strip()), []).append(i)
    for col, mem in groups.items():
        if len(mem) == 2 and all(i in masks for i in mem):
            st = [str(arms[i].get("style", "solid")).lower() for i in mem]
            if st[0].startswith("solid") != st[1].startswith("solid"):
                solid, broken = K.split_by_style(K.remove_reference_lines(masks[mem[0]], box), box)
                for i, sti in zip(mem, st):
                    masks[i] = solid if sti.startswith("solid") else broken
                notes.append(f"same-colour arms separated by line style ({col})")
    traces = {}
    for i, a in enumerate(arms):
        if i not in masks:
            notes.append(f"no mask for arm {a['name']} ({a.get('color')})")
            continue
        colour_word = str(a.get("color", "")).lower()
        achromatic = any(w in colour_word for w in ("black", "gray", "grey", "slate")) and "blue" not in colour_word
        # dashed arms and coloured arms keep short pieces (dash pieces / fragments between overlaid markers); text
        # words are removed instead. Grey arms too (thin grey lines break up into short antialiased pieces); black arms
        # keep the strict size filter (black text and table glyphs).
        grey = achromatic and "black" not in colour_word
        brk = str(a.get("style", "solid")).lower().startswith(("dash", "dot")) or \
            (not achromatic and os.environ.get("KM_KEEP_FRAGMENTS", "1") == "1") or \
            (grey and os.environ.get("KM_KEEP_GREY_FRAGMENTS", "1") == "1")
        m = K.clean_mask(masks[i], box, broken=brk)
        c, r = K.trace(m, box)
        if len(c) < 10:
            notes.append(f"trace failed arm {a['name']}")
            continue
        traces[i] = (np.asarray(c, float), np.asarray(r, float))
    # overlap fill: gaps in an arm's trace where it is hidden under another arm's line. A gap is filled from another
    # arm only if that arm's line meets this arm's trace at BOTH ends of the gap (true overlap); otherwise the gap is
    # left (the curve stays flat and drops at the next visible column).
    x_start = K.val2px(cal["x"], 0.0)
    y_top = K.val2px(cal["y"], ymax)
    ph = box["y1"] - box["y0"]
    filled = {}
    for i, (c, r) in traces.items():
        ci = np.round(c).astype(int)
        own = dict(zip(ci, r))
        lastc = int(c.max())
        tolpx = max(6.0, 0.015 * ph)
        add = {}
        # gaps: before the first own column (from the y axis) and between own columns
        cols_sorted = np.r_[int(round(x_start)), ci]
        rows_sorted = np.r_[y_top, r]
        for k in range(len(cols_sorted) - 1):
            ca, cb = cols_sorted[k], cols_sorted[k + 1]
            if cb - ca <= 3:
                continue
            ra, rb = rows_sorted[k], rows_sorted[k + 1]
            best = None
            for j, (c2, r2) in traces.items():
                if j == i:
                    continue
                oc = dict(zip(np.round(c2).astype(int), r2))
                seg = [(cc, oc[cc]) for cc in range(ca + 1, cb) if cc in oc]
                if len(seg) < 0.5 * (cb - ca - 1):
                    continue
                dev = abs(seg[0][1] - ra) + abs(seg[-1][1] - rb)
                if best is None or dev < best[0]:
                    best = (dev, seg)
            if best is not None and best[0] <= 2 * tolpx:
                for cc, rr in best[1]:      # true overlap: follow the covering arm
                    if ra - 2 <= rr <= rb + 2:
                        add[cc] = rr
            elif best is not None:
                # partial overlap: follow the covering arm, clipped to stay between this arm's levels at the two ends
                for cc, rr in best[1]:
                    add[cc] = min(max(rr, ra), rb)
            elif cb - ca > 0.03 * (box["x1"] - box["x0"]):
                # long hidden stretch with no covering arm found: linear ramp instead of flat-then-drop
                for cc in range(ca + 1, cb):
                    add[cc] = ra + (rb - ra) * (cc - ca) / (cb - ca)
        cs, rs = list(c), list(r)
        if add:
            cs += list(add); rs += list(add.values())
            o = np.argsort(cs)
            cs = np.asarray(cs, float)[o]; rs = np.maximum.accumulate(np.asarray(rs, float)[o])
            notes.append(f"overlap-filled {len(add)} cols for {arms[i]['name']}")
        filled[i] = (np.asarray(cs, float), np.asarray(rs, float))
    curves = {}
    for i, (c, r) in filled.items():
        t, s = K.steps_from_trace(c, r, cal["x"], cal["y"], ymax)
        if len(t) < 5:
            notes.append(f"empty curve after calibration for {arms[i]['name']}")
            continue
        curves[i] = (t, s, c, r)
    return cal, ymax, curves


def to_months(unit):
    u = (unit or "months").lower().strip()
    for k, v in UNIT2MONTH.items():
        if u.startswith(k[:3]):
            return v
    return 1.0


def assign_risk(spec, curves):
    """Map arms -> at-risk rows. Uses names, then checks swap by Guyot consistency (2-3 arms)."""
    rows = spec["risk_rows"]
    times = spec["risk_times"]
    arms = spec["arms"]
    m = match_names([a["name"] for a in arms], [r["arm"] for r in rows])
    import itertools
    idx = [i for i in range(len(arms)) if i in curves]
    best = None
    if len(rows) >= len(idx) and len(idx) <= 4 and times:
        for perm in itertools.permutations(range(len(rows)), len(idx)):
            c = 0
            for i, j in zip(idx, perm):
                t, s = curves[i][0], curves[i][1]
                n = rows[j]["n"]
                L = min(len(n), len(times))
                c += consistency(t, s, times[:L], n[:L])
            namebonus = sum(1 for i, j in zip(idx, perm) if m.get(i) == j)
            if namebonus == len(idx):
                name_cost = c
            if best is None or c - 0.02 * namebonus < best[0]:
                best = (c - 0.02 * namebonus, dict(zip(idx, perm)), namebonus, c)
        nc = locals().get("name_cost")
        spec["_name_cost"] = nc
        spec["_best_cost"] = best[3]
        if nc is not None and best[2] != len(idx) and (nc - best[3]) < max(0.05, 0.4 * nc):
            # the name-based mapping is (almost) as consistent as the best permutation: trust the names
            # (e.g. two arms with N 314 vs 316 whose curves overlap early)
            spec["_best_cost"] = nc
            return {i: m.get(i) for i in idx}, True
        return best[1], best[2] == len(idx)
    return {i: m.get(i) for i in idx}, True


def overlay(im, box, cal, ymax, recon, path, title=""):
    x0, y0, x1, y1 = int(box["x0"]), int(box["y0"]), int(box["x1"]), int(box["y1"])
    pad = 30
    sub = im[max(y0 - pad, 0): y1 + pad, max(x0 - pad, 0): x1 + pad]
    oy, ox = max(y0 - pad, 0), max(x0 - pad, 0)
    fig, ax = plt.subplots(figsize=(10, 10 * sub.shape[0] / sub.shape[1] + 0.5))
    ax.imshow(sub)
    cols = ["k", "m", "c", "y", "r"]
    for k, (name, (tk, Sk, unitf)) in enumerate(recon.items()):
        tt = np.r_[0, np.repeat(tk / unitf, 2)[:], ][:]
        ss = np.r_[1, 1, np.repeat(Sk, 2)][: len(tt)]
        tt = np.r_[0, np.repeat(tk / unitf, 2)]
        ss = np.r_[1, np.r_[1, np.repeat(Sk, 2)][:-1]]
        px = K.val2px(cal["x"], tt) - ox
        py = K.val2px(cal["y"], ss * ymax) - oy
        ax.plot(px, py, color=cols[k % len(cols)], lw=0.8, ls="--", label=name)
    ax.legend(fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
