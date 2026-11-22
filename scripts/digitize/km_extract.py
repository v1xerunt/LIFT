"""Computer-vision part of the KM digitiser.

find_panels(img)            -> list of plot boxes (x0, y0, x1, y1) = (y-axis col, top, right end of x-axis, x-axis row)
calibrate(img, box, xt, yt) -> pixel<->data maps from tick marks (values from the VLM)
extract_curves(img, box, arms, ...) -> per-arm list of (col, row) traced pixels
"""
import numpy as np
import cv2
from scipy import ndimage


# ----------------------------------------------------------------------------------- helpers
def load(path, min_width=1400):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    scale = 1.0
    if im.shape[1] < min_width:
        scale = min_width / im.shape[1]
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return im, scale


def _runs(v):
    """start/end (inclusive) of True runs in 1-D bool array."""
    v = np.r_[False, v, False].astype(np.int8)
    dv = np.diff(v)
    s = np.where(dv == 1)[0]
    e = np.where(dv == -1)[0] - 1
    return s, e


_DM_CACHE = {}


def dark_mask(im, thr=120):
    """memoised per image object (the calibration calls it many times on the same 600-dpi page)"""
    # cache is tied to the image object itself (a strong reference is kept, so id() cannot be recycled)
    if _DM_CACHE.get("_im") is not im:
        _DM_CACHE.clear()
        _DM_CACHE["_im"] = im
    key = (id(im), im.shape, thr)
    if key in _DM_CACHE:
        return _DM_CACHE[key]
    out = _dark_mask(im, thr)
    _DM_CACHE[key] = out
    return out


def _dark_mask(im, thr=120):
    key = (id(im), im.shape, "mxmn")
    if key not in _DM_CACHE:
        if im.dtype == np.uint8:
            mx = cv2.max(cv2.max(im[..., 0], im[..., 1]), im[..., 2])
            mn = cv2.min(cv2.min(im[..., 0], im[..., 1]), im[..., 2])
            _DM_CACHE[key] = (mx, cv2.subtract(mx, mn))
        else:
            g = im.astype(np.int32)
            _DM_CACHE[key] = (g.max(2), g.max(2) - g.min(2))
    mx, rng = _DM_CACHE[key]
    return (mx < thr) & (rng < 60)


# ----------------------------------------------------------------------------------- axes / panels
def _segments(mask, axis, minlen):
    """Long straight runs. axis=0: horizontal (per row) -> (row, x0, x1); axis=1: vertical (per col) -> (col, y0, y1)."""
    segs = []
    M = mask if axis == 0 else mask.T
    for r in range(M.shape[0]):
        s, e = _runs(M[r])
        for a, b in zip(s, e):
            if b - a + 1 >= minlen:
                segs.append([r, a, b])
    # merge adjacent rows with overlapping extents (thick lines)
    segs.sort()
    merged = []
    for r, a, b in segs:
        for m in merged:
            if r - m[4] <= 1 and min(b, m[2]) - max(a, m[1]) > 0.8 * min(b - a, m[2] - m[1]):
                m[1] = min(m[1], a); m[2] = max(m[2], b); m[4] = r; m[5] += 1
                break
        else:
            merged.append([r, a, b, r, r, 1])  # row0, a, b, row_first, row_last, thickness
    out = []
    for r0, a, b, rf, rl, th in merged:
        out.append(dict(pos=(r0 + rl) / 2.0, first=r0, last=rl, a=a, b=b, th=rl - r0 + 1))
    return out


def _boxes(im, thr, min_frac):
    H, W = im.shape[:2]
    dk = dark_mask(im, thr)
    hs = _segments(ndimage.binary_closing(dk, structure=np.ones((1, 5))), 0, int(min_frac * W))
    vs = _segments(ndimage.binary_closing(dk, structure=np.ones((5, 1))), 1, int(0.10 * H))
    # extend horizontal axis lines to the right through stretches overdrawn by coloured curves/dashes
    nonwhite = im.min(2) < 200
    for h in hs:
        band = nonwhite[int(h["first"]): int(h["last"]) + 1].any(0)
        x, gap, last = int(h["b"]) + 1, 0, int(h["b"])
        while x < W and gap <= 8:
            if band[x]:
                last, gap = x, 0
            else:
                gap += 1
            x += 1
        h["b"] = last
    boxes = []
    for h in hs:
        for v in vs:
            # vertical axis column near left end of horizontal axis; vertical bottom near horizontal row
            if not (h["a"] - 25 <= v["pos"] <= h["a"] + 25):
                continue
            if not (h["first"] - 25 <= v["b"] <= h["last"] + 25):
                continue
            if v["b"] - v["a"] < 0.08 * H:
                continue
            boxes.append(dict(x0=v["pos"], y0=v["a"], x1=h["b"], y1=h["pos"], xth=h["th"], yth=v["th"],
                              xa=h["a"], dthr=thr))
    return boxes


def find_panels(im, min_frac=0.18):
    H, W = im.shape[:2]
    # dark axes first; light-gray axes (thr 200) only add boxes not already found
    b1 = _boxes(im, 150, min_frac)
    b2 = [b for b in _boxes(im, 205, min_frac)
          if all(abs(b["x0"] - k["x0"]) > 15 or abs(b["y1"] - k["y1"]) > 15 for k in b1)]
    boxes = b1 + b2
    # deduplicate (keep largest)
    boxes.sort(key=lambda b: -(b["x1"] - b["x0"]) * (b["y1"] - b["y0"]))
    keep = []
    for b in boxes:
        if all(abs(b["x0"] - k["x0"]) > 15 or abs(b["y1"] - k["y1"]) > 15 for k in keep):
            keep.append(b)
    # reading order: top-to-bottom then left-to-right
    keep.sort(key=lambda b: (round(b["y1"] / (0.25 * H)), b["x0"]))
    return keep


# ----------------------------------------------------------------------------------- ticks
def _tick_positions(im, box, which):
    a = _tick_positions_thr(im, box, which, 170)
    b = _tick_positions_thr(im, box, which, 225)
    return b if len(a) < 3 and len(b) > len(a) else a


def _tick_positions_thr(im, box, which, thr):
    dk = dark_mask(im, thr)
    pos = []
    if which == "x":
        r = int(round(box["y1"])); th = box["xth"]
        cols = np.arange(int(box["x0"]) - 6, int(box["x1"]) + 6)
        cols = cols[(cols >= 0) & (cols < im.shape[1])]
        best = None
        for side in (+1, -1):
            if side > 0:
                band = dk[r + th // 2 + 1: r + th // 2 + 6, :]
            else:
                band = dk[max(r - th // 2 - 6, 0): r - th // 2 - 1, :]
            if band.shape[0] == 0:
                continue
            cnt = band[:, cols].sum(0)
            hit = cnt >= max(3, band.shape[0] - 1)
            s, e = _runs(hit)
            p = [cols[(a + b) // 2] + ((a + b) % 2) * 0.5 for a, b in zip(s, e) if b - a < 12]
            if best is None or len(p) > len(best):
                best = p
        pos = best or []
    else:
        c = int(round(box["x0"])); th = box["yth"]
        rows = np.arange(int(box["y0"]) - 6, int(box["y1"]) + 6)
        rows = rows[(rows >= 0) & (rows < im.shape[0])]
        best = None
        for side in (-1, +1):
            if side < 0:
                band = dk[:, max(c - th // 2 - 6, 0): c - th // 2 - 1]
            else:
                band = dk[:, c + th // 2 + 1: c + th // 2 + 6]
            if band.shape[1] == 0:
                continue
            cnt = band[rows, :].sum(1)
            hit = cnt >= max(3, band.shape[1] - 1)
            s, e = _runs(hit)
            p = [rows[(a + b) // 2] + ((a + b) % 2) * 0.5 for a, b in zip(s, e) if b - a < 12]
            if best is None or len(p) > len(best):
                best = p
        pos = best or []
    return np.array(sorted(pos), float)


def _label_positions(im, box, which):
    """Fallback: centres of tick-label text blobs next to the axis."""
    dk = dark_mask(im, 140 if box.get("dthr", 150) <= 150 else 200)
    H, W = dk.shape
    if which == "x":
        r = int(box["y1"]) + box["xth"] + 2
        band = dk[r: min(r + int(0.06 * H) + 30, H), max(int(box["x0"]) - 40, 0): min(int(box["x1"]) + 40, W)]
        off = max(int(box["x0"]) - 40, 0)
        # first text line below axis
        rowsum = band.sum(1)
        s, e = _runs(rowsum > 0)
        if len(s) == 0:
            return np.array([])
        k = next((q for q in range(len(s)) if e[q] - s[q] + 1 >= 8), None)
        if k is None:
            return np.array([])
        line = band[s[k]: e[k] + 1]
        colhit = line.sum(0) > 0
        # merge glyphs of a label (gap < 0.8*glyph height)
        gh = e[k] - s[k] + 1
        colhit = ndimage.binary_closing(colhit, structure=np.ones(max(int(0.7 * gh), 2)))
        a, b = _runs(colhit)
        return np.array([(x + y) / 2 + off for x, y in zip(a, b)])
    else:
        c = int(box["x0"]) - box["yth"] - 2
        band = dk[max(int(box["y0"]) - 30, 0): min(int(box["y1"]) + 30, H), max(c - int(0.08 * W) - 40, 0): c]
        off = max(int(box["y0"]) - 30, 0)
        colsum = band.sum(0)
        s, e = _runs(colsum > 0)
        if len(s) == 0:
            return np.array([])
        # rightmost text column block = tick labels (skip thin tick-mark columns)
        k = next((q for q in range(len(s) - 1, -1, -1) if e[q] - s[q] + 1 >= 6), None)
        if k is None:
            return np.array([])
        blk = band[:, s[k]: e[k] + 1]
        rowhit = blk.sum(1) > 0
        a, b = _runs(rowhit)
        return np.array([(x + y) / 2 + off for x, y in zip(a, b)])


def _fit_regular(pos, values, lo, hi, tol=3.0, aux=None, anchor=None):
    """Find pixel = p0 + k*d matching n labelled values (arithmetic or not, uses values directly)."""
    values = np.asarray(values, float)
    n = len(values)
    if len(pos) < 2 or n < 2:
        return None
    best = None
    fr = (values - values[0]) / (values[-1] - values[0])  # fraction along axis
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            # assume pos[i] <-> label a, pos[j] <-> label b ; try a=0,b=n-1 and neighbours
            for a in range(0, min(n, 3)):
                for b in range(max(a + 1, n - 3), n):
                    span = (pos[j] - pos[i]) / (fr[b] - fr[a])
                    p0 = pos[i] - fr[a] * span
                    pred = p0 + fr * span
                    dist = np.min(np.abs(pred[:, None] - pos[None, :]), 1)
                    score = np.sum(dist < tol) - 0.01 * np.sum(np.minimum(dist, tol))
                    if aux is not None and len(aux):
                        da = np.min(np.abs(pred[:, None] - aux[None, :]), 1)
                        score += 0.5 * np.sum(da < 2.5 * tol)
                    if anchor is not None:
                        k0 = np.where(np.isclose(values, 0))[0]
                        if len(k0) and abs(pred[k0[0]] - anchor) < 2 * tol:
                            score += 0.75
                    if pred.min() < lo - 30 or pred.max() > hi + 30:
                        continue
                    cov = (pred.max() - pred.min()) / max(hi - lo, 1)
                    if cov < 0.6:
                        score -= 3 + 5 * (0.6 - cov)
                    if best is None or score > best[0]:
                        best = (score, p0, span)
    if best is None:
        return None
    score, p0, span = best
    pred = p0 + fr * span
    dist = np.abs(pred[:, None] - pos[None, :])
    m = dist.min(1) < tol
    if m.sum() >= 2:
        A = np.c_[np.ones(m.sum()), fr[m]]
        y = pos[dist.argmin(1)][m]
        p0, span = np.linalg.lstsq(A, y, rcond=None)[0]
    return dict(p0=p0, span=span, v0=values[0], v1=values[-1], nmatch=int(m.sum()), n=n)


def calibrate(im, box, xvals, yvals):
    out = {}
    for which, vals, lo, hi in (("x", xvals, box["x0"], box["x1"]), ("y", yvals, box["y0"], box["y1"])):
        res = None
        for src in ("tick", "label"):
            pos = _tick_positions(im, box, which) if src == "tick" else _label_positions(im, box, which)
            if which == "y":
                v = np.asarray(vals, float)[::-1]  # increasing pixel = decreasing value
            else:
                v = np.asarray(vals, float)
            aux = _label_positions(im, box, which) if src == "tick" else None
            anchor = box["x0"] if which == "x" else box["y1"]
            try:
                r = _fit_regular(pos, v, lo, hi, aux=aux, anchor=anchor)
            except Exception:
                r = None
            if r is not None:
                r["src"] = src
                r["npos"] = len(pos)
            if r is not None and r["nmatch"] >= max(3, int(0.6 * len(v))):
                res = r
                break
            if res is None or (r is not None and r["nmatch"] > res["nmatch"]):
                res = r
        out[which] = res
    return out


def px2val(cal, p):
    return cal["v0"] + (np.asarray(p, float) - cal["p0"]) / cal["span"] * (cal["v1"] - cal["v0"])


def val2px(cal, v):
    return cal["p0"] + (np.asarray(v, float) - cal["v0"]) / (cal["v1"] - cal["v0"]) * cal["span"]


# ----------------------------------------------------------------------------------- colours
NAMED = {
    "blue": (31, 119, 180), "dark blue": (20, 50, 140), "navy": (0, 0, 128), "light blue": (110, 170, 230),
    "red": (214, 39, 40), "dark red": (150, 20, 30), "orange": (255, 127, 14), "green": (44, 160, 44),
    "dark green": (30, 100, 40), "light green": (140, 200, 80), "purple": (148, 103, 189), "magenta": (200, 0, 160),
    "pink": (230, 120, 170), "brown": (140, 86, 75), "yellow": (230, 200, 30), "gold": (210, 170, 30),
    "teal": (0, 140, 140), "cyan": (0, 180, 220), "turquoise": (60, 200, 200), "gray": (128, 128, 128),
    "grey": (128, 128, 128), "light gray": (180, 180, 180), "dark gray": (80, 80, 80), "black": (20, 20, 20),
    "violet": (140, 80, 200), "maroon": (128, 0, 0), "olive": (128, 128, 0), "lime": (120, 210, 40),
}


def name2rgb(name):
    n = (name or "").lower().strip()
    if n in NAMED:
        return NAMED[n]
    for k in sorted(NAMED, key=len, reverse=True):
        if k in n:
            return NAMED[k]
    return None


def to_lab(rgb):
    a = np.asarray(rgb, np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)


def drop_free_rules(m, pw):
    """remove long straight horizontal strokes with no vertical stroke attached at either end (table rules, legend
    boxes, reference lines); KM plateaus always end in a vertical drop or rise into the curve."""
    out = m.copy()
    H = m.shape[0]
    for r in range(H):
        a, b = _runs(m[r])
        for s0, e0 in zip(a, b):
            if e0 - s0 < 0.25 * pw:
                continue
            attached = False
            for c in (s0, e0):
                lo, hi = max(c - 3, 0), c + 4
                up, y = 0, r - 1
                while y >= 0 and m[y, lo:hi].any() and up < 400:
                    up += 1; y -= 1
                dn, y = 0, r + 1
                while y < H and m[y, lo:hi].any() and dn < 400:
                    dn += 1; y += 1
                # thickness of the rule itself at its middle
                mid = (s0 + e0) // 2
                th, y = 0, r
                while y < H and m[y, mid]:
                    th += 1; y += 1
                y = r - 1
                while y >= 0 and m[y, mid]:
                    th += 1; y -= 1
                if up + dn + 1 >= th + max(8, int(0.015 * H)):
                    attached = True
            if not attached:
                out[max(r - 1, 0): r + 2, s0:e0 + 1] = False
    return out


def _thickness(comp):
    runs = []
    for c in range(comp.shape[1]):
        a, b = _runs(comp[:, c])
        runs += list(b - a + 1)
    return float(np.median(runs)) if runs else 0.0


def split_by_style(mask, box, lw=3):
    """(solid, broken) masks for two same-colour curves, one solid and one dashed/dotted: long components are solid;
    short ones go by stroke thickness when the widths differ, else by size (dash/dot vs long piece)."""
    pw = int(box["x1"] - box["x0"])
    lbl, n = ndimage.label(mask, structure=np.ones((3, 3)))
    comps = []
    for k, sl in enumerate(ndimage.find_objects(lbl), 1):
        comp = lbl[sl] == k
        comps.append((k, sl, comp, sl[0].stop - sl[0].start, sl[1].stop - sl[1].start, _thickness(comp)))
    solid = np.zeros_like(mask); broken = np.zeros_like(mask)
    longc = [c for c in comps if max(c[3], c[4]) >= 0.15 * pw]
    t_solid = np.median([c[5] for c in longc]) if longc else None
    short = [c for c in comps if max(c[3], c[4]) < 0.15 * pw and max(c[3], c[4]) >= 2]
    elong = [c for c in short if c[4] >= 1.5 * c[3]]  # horizontal dash pieces (glyphs are not elongated)
    t_short = np.median([c[5] for c in (elong or short)]) if short else None
    use_thick = t_solid is not None and t_short is not None and (t_short >= 1.6 * t_solid or t_solid >= 1.6 * t_short)
    for k, sl, comp, h, w, th in comps:
        if max(h, w) >= 0.15 * pw:
            solid[sl] |= comp
        elif use_thick:
            (broken if abs(th - t_short) < abs(th - t_solid) else solid)[sl] |= comp
        elif max(w, h) < 0.035 * pw:
            broken[sl] |= comp
        else:
            solid[sl] |= comp
    return solid, broken


def colour_masks(im, box, arm_colours, pad=3):
    """Return dict arm_idx -> bool mask (full image size, restricted to plot box)."""
    H, W = im.shape[:2]
    x0, y0, x1, y1 = int(box["x0"]), int(box["y0"]), int(box["x1"]), int(box["y1"])
    sub = im[max(y0 - 10, 0): y1 + 2, x0 + 1: x1 + 3]
    oy, ox = max(y0 - 10, 0), x0 + 1
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV).astype(float)
    lab = cv2.cvtColor(sub, cv2.COLOR_RGB2LAB).astype(float)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    coloured = ((chroma > 15) | ((chroma > 11) & (val > 0.6))) & (val > 0.12)
    darkpx = (val < 0.45) & (chroma < 15)
    graypx = (val >= 0.45) & (val < 0.80) & (chroma < 12)
    masks = {}
    refs = []
    for i, c in enumerate(arm_colours):
        refs.append(name2rgb(c))
    # cluster coloured pixels
    pts = lab[coloured]
    centers = None
    if len(pts) > 50:
        k = min(8, max(2, len([r for r in refs if r is not None]) + 3))
        samp = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 20000), replace=False)].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        cv2.setRNGSeed(0)  # deterministic clustering
        _, lbl, centers = cv2.kmeans(samp, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        # merge close centres
        centers = list(centers)
        merged = True
        while merged and len(centers) > 1:
            merged = False
            for a in range(len(centers)):
                for b in range(a + 1, len(centers)):
                    da = np.hypot(centers[a][1] - centers[b][1], centers[a][2] - centers[b][2])
                    if da < 12 and abs(centers[a][0] - centers[b][0]) < 40:
                        centers[a] = (centers[a] + centers[b]) / 2
                        centers.pop(b)
                        merged = True
                        break
                if merged:
                    break
        centers = np.array(centers)
        # assign every coloured pixel to nearest centre (chroma-weighted)
        dist = np.stack([np.hypot(lab[..., 1] - c[1], lab[..., 2] - c[2]) + 0.3 * np.abs(lab[..., 0] - c[0])
                         for c in centers], -1)
        near = dist.argmin(-1)
        ndist = dist.min(-1)
        # score clusters by horizontal extent
        ext = []
        for ci in range(len(centers)):
            m = coloured & (near == ci) & (ndist < 40)
            cols = np.where(m.any(0))[0]
            ext.append(len(cols) / max(sub.shape[1], 1))
        ext = np.array(ext)
    # assign arms to clusters
    used = set()
    clab = to_lab(np.array([r if r is not None else (0, 0, 0) for r in refs]))
    order = sorted(range(len(refs)), key=lambda i: 0 if refs[i] is not None and name2rgb(arm_colours[i]) not in
                   (NAMED["black"], NAMED["gray"], NAMED["dark gray"], NAMED["light gray"]) else 1)
    colour_arms = []
    achrom = []
    for i in order:
        r = refs[i]
        nm = (arm_colours[i] or "").lower()
        if r is None or (any(w in nm for w in ("black", "gray", "grey")) and "blue" not in nm) or \
                any(w in nm for w in ("slate", "blue-gray", "blue-grey", "bluish gray", "bluish grey", "gray-blue", "grey-blue")):
            achrom.append(i)
            continue
        colour_arms.append(i)
    if centers is not None and colour_arms:
        def hue(c):
            return np.arctan2(c[2] - 128, c[1] - 128)
        D = np.zeros((len(centers), len(colour_arms)))
        for ci in range(len(centers)):
            for ai, i in enumerate(colour_arms):
                ref = clab[i]
                dh = abs((hue(centers[ci]) - hue(ref) + np.pi) % (2 * np.pi) - np.pi)
                D[ci, ai] = dh + 0.004 * abs(centers[ci][0] - ref[0])
        # 1) each arm gets its best cluster with substantial extent (Hungarian on big clusters)
        from scipy.optimize import linear_sum_assignment
        big = [ci for ci in range(len(centers)) if ext[ci] >= 0.08]
        prim = {}
        if big:
            rr, cc = linear_sum_assignment(D[big])
            for a, b in zip(rr, cc):
                prim[colour_arms[b]] = big[a]
        # 2) other clusters join the arm whose primary cluster is closest in hue (if close)
        for i in colour_arms:
            if i in prim:
                masks[i] = coloured & (near == prim[i]) & (ndist < 40)
        for ci in range(len(centers)):
            if ci in prim.values():
                continue
            best = None
            for i, pc in prim.items():
                dh = abs((hue(centers[ci]) - hue(centers[pc]) + np.pi) % (2 * np.pi) - np.pi)
                ld = abs(centers[ci][0] - centers[pc][0])
                sc = dh + 0.004 * ld
                if dh < 0.5 and (best is None or sc < best[0]):
                    best = (sc, i)
            if best is not None:
                masks[best[1]] = masks[best[1]] | (coloured & (near == ci) & (ndist < 40))
    # achromatic arms (black / gray / dark gray / light gray), built after the colour arms so that unassigned
    # low-chroma pixels (e.g. slate grey) can be added and black vs grey arms in the same plot are split by darkness
    if achrom:
        used = np.zeros(sub.shape[:2], bool)
        for i in colour_arms:
            if i in masks:
                used |= masks[i]
        slate = (chroma >= 12) & (chroma < 35) & (val < 0.65) & ~used
        names = {i: (arm_colours[i] or "").lower() for i in achrom}
        has_black = any("black" in n for n in names.values())
        has_gray = any(("gray" in n or "grey" in n) for n in names.values())
        for i, nm in names.items():
            if "light" in nm:
                m = graypx.copy()
            elif has_black and has_gray and "black" in nm:
                m = (val < 0.35) & (chroma < 15)
            elif has_black and has_gray:
                m = ((val >= 0.35) & (val < 0.80) & (chroma < 12)) | (slate & (val >= 0.30))
            else:
                # single achromatic arm: whole achromatic range (anti-aliased cores are often < 0.45) + slate
                m = darkpx | graypx | slate
            m = m.copy()
            # achromatic masks: drop the axis lines themselves (they would form the longest monotone path)
            ra = int(round(box["y1"])) - oy
            m[max(ra - box["xth"] - 2, 0): ra + box["xth"] + 3, :] = False
            ca = int(round(box["x0"])) - ox
            m[:, max(ca - box["yth"] - 2, 0): max(ca + box["yth"] + 3, 0)] = False
            masks[i] = drop_free_rules(m, x1 - x0)
    full = {}
    for i, m in masks.items():
        F = np.zeros((H, W), bool)
        F[oy: oy + m.shape[0], ox: ox + m.shape[1]] = m
        full[i] = F
    return full


# ----------------------------------------------------------------------------------- tracing
def _crop(m, box, pad=60):
    """crop a full-image mask to the plot box (+pad); returns sub-mask, shifted box, (oy, ox)"""
    H, W = m.shape[:2]
    oy, ox = max(int(box["y0"]) - pad, 0), max(int(box["x0"]) - pad, 0)
    ey, ex = min(int(box["y1"]) + pad, H), min(int(box["x1"]) + pad, W)
    b = dict(box); b["x0"] -= ox; b["x1"] -= ox; b["y0"] -= oy; b["y1"] -= oy
    return m[oy:ey, ox:ex], b, (oy, ox, ey, ex)


def remove_reference_lines(m, box):
    full = m
    sub, b, (oy, ox, ey, ex) = _crop(m, box)
    r = _remove_reference_lines(sub, b)
    out = np.zeros_like(full)
    out[oy:ey, ox:ex] = r
    return out


def _remove_reference_lines(m, box):
    """remove reference lines: horizontal (dashed) lines starting at the y axis below S~1 (e.g. median lines), and
    vertical (dashed) lines rising from the x axis -- a KM curve can be neither"""
    m = m.copy()
    x0, y0, x1, y1 = int(box["x0"]), int(box["y0"]), int(box["x1"]), int(box["y1"])
    pw, ph = x1 - x0, y1 - y0
    mh = ndimage.binary_closing(m, structure=np.ones((1, max(7, int(0.012 * pw)))))
    for r in range(max(y0 + int(0.04 * ph), 0), min(y1 + 1, m.shape[0])):
        a, b = _runs(mh[r])
        for s0, e0 in zip(a, b):
            if s0 <= x0 + 0.02 * pw + box["yth"] + 2 and e0 - s0 > 0.08 * pw:
                m[r, s0:e0 + 1] = False
    mv = ndimage.binary_closing(m, structure=np.ones((max(7, int(0.012 * ph)), 1)))
    for c in range(max(x0, 0), min(x1 + 3, m.shape[1])):
        a, b = _runs(mv[:, c])
        for s0, e0 in zip(a, b):
            if e0 >= y1 - box["xth"] - 3 and e0 - s0 > 0.12 * ph and m[s0:e0 + 1, c].mean() < 0.85:
                m[s0:e0 + 1, c] = False
    return m


def clean_mask(mask, box, min_dim_frac=0.035, axis_excl=True, broken=False):
    """(wrapper: works on the plot-box crop of a full-image mask)"""
    sub, b, (oy, ox, ey, ex) = _crop(mask, box)
    r = _clean_mask(sub, b, min_dim_frac, axis_excl, broken)
    out = np.zeros_like(mask)
    out[oy:ey, ox:ex] = r
    return out


def _clean_mask(mask, box, min_dim_frac=0.035, axis_excl=True, broken=False):
    """Remove small connected components (text glyphs, legend symbols) and axis lines.
    broken=True (dashed/dotted curve): keep short components that are thin (dashes) or dot-sized; remove only blobs
    that are thick in both directions (text glyphs, markers)."""
    m = mask.copy()
    x0, y0, x1, y1 = int(box["x0"]), int(box["y0"]), int(box["x1"]), int(box["y1"])
    lim = np.zeros_like(m)
    lim[max(y0 - 8, 0): y1 + 1 + box["xth"], x0 + (box["yth"] + 1) // 2 + 1 if axis_excl else x0: x1 + 4] = True
    m &= lim
    if axis_excl:
        # remove the x-axis line itself (but keep curve pixels on it if coloured)
        pass
    m = _remove_reference_lines(m, box)
    pw, ph = x1 - x0, y1 - y0
    # bridge 1-2 px breaks of thin/JPEG-fragmented lines before measuring component size
    mb = ndimage.binary_closing(m, structure=np.ones((3, 3))) | m
    lbl, n = ndimage.label(mb, structure=np.ones((3, 3)))
    if n == 0:
        return m
    sl = ndimage.find_objects(lbl)
    pw = x1 - x0
    keep = np.zeros(n + 1, bool)
    lw = None
    if broken:
        rl = []
        for c in range(x0, min(x1, m.shape[1]), 3):
            a, b = _runs(m[:, c])
            rl += list(b - a + 1)
        lw = max(2, int(np.median(rl))) if rl else 3
    small = []
    for k, s in enumerate(sl, 1):
        h = s[0].stop - s[0].start
        w = s[1].stop - s[1].start
        if max(w, h) >= min_dim_frac * pw:
            keep[k] = True
        elif broken:
            keep[k] = True  # dashes of a step curve can be as large as glyphs; words are removed below
            small.append((k, s[1].start, s[1].stop, s[0].start, s[0].stop))
    if broken and small:
        # text words: >= 4 similar-height blobs on one line with small gaps
        small.sort(key=lambda z: z[1])
        used = set()
        for a in range(len(small)):
            if small[a][0] in used:
                continue
            ka, xa, xb, ya, yb = small[a]
            ha = yb - ya
            word = [small[a]]
            last = xb
            for b in range(a + 1, len(small)):
                kb, xc, xd, yc, yd = small[b]
                hb = yd - yc
                if xc - last > 0.8 * ha:
                    if xc - last > 3 * ha:
                        break
                    continue
                if abs(hb - ha) <= 0.35 * ha and abs((yc + yd) / 2 - (ya + yb) / 2) <= 0.35 * ha:
                    word.append(small[b]); last = max(last, xd)
            if len(word) >= 4:
                for z in word:
                    keep[z[0]] = False; used.add(z[0])
    return keep[lbl] & m


def trace(mask, box, line_w=None, tol=1.5, lam=0.12, lookback=None):
    """Monotone path (row non-decreasing with x) through per-column run candidates maximising
    #columns covered minus lam * (jump in px beyond 2*line width). Viterbi with a look-back window.
    Returns arrays cols, rows (row = estimated line centre)."""
    x0, x1 = int(box["x0"]), min(int(box["x1"]) + 3, mask.shape[1])
    runs = {}
    rl = []
    for c in range(x0, x1):
        s, e = _runs(mask[:, c])
        if len(s):
            runs[c] = (s, e)
            rl += list(e - s + 1)
    if not rl:
        return np.array([]), np.array([])
    rl = np.array(rl)
    if line_w is None:
        line_w = int(np.median(rl[rl <= np.percentile(rl, 70)]))
    line_w = max(line_w, 1)
    if lookback is None:
        lookback = max(60, int(0.12 * (x1 - x0)))
    C, R = [], []
    for c in sorted(runs):
        s, e = runs[c]
        for a, b in zip(s, e):
            L = b - a + 1
            if L <= line_w + 2:
                C.append(c); R.append((a + b) / 2.0)
            else:
                for r in {a + (line_w - 1) / 2.0, b - (line_w - 1) / 2.0, (a + b) / 2.0}:
                    C.append(c); R.append(r)
    C = np.array(C); R = np.array(R)
    n = len(C)
    score = np.zeros(n); prev = -np.ones(n, int)
    free = 2.0 * line_w
    Hn = int(np.ceil(R.max())) + 3
    fv = np.full(Hn + 2, -1e9); fi = -np.ones(Hn + 2, int)

    def f_upd(row, v, idx):
        p = int(np.ceil(row)) + 1
        while p <= Hn + 1:
            if v > fv[p]:
                fv[p] = v; fi[p] = idx
            p += p & -p

    def f_q(row):
        p = min(int(np.floor(row)) + 1, Hn + 1)
        bv, bi = -1e9, -1
        while p > 0:
            if fv[p] > bv:
                bv, bi = fv[p], fi[p]
            p -= p & -p
        return bv, bi

    start = 0
    i = 0
    while i < n:
        j = i
        while j < n and C[j] == C[i]:
            j += 1
        c = C[i]
        while start < i and C[start] < c - lookback:
            f_upd(R[start], score[start], start)
            start += 1
        pr = R[start:i]; ps = score[start:i]
        for k in range(i, j):
            r = R[k]
            best, bp = 1.0, -1
            if i > start:
                ok = pr <= r + tol
                jump = np.maximum(r - pr - free, 0)
                val = np.where(ok, ps + 1 - lam * jump, -1e9)
                b = int(np.argmax(val))
                if val[b] > best:
                    best, bp = val[b], start + b
            gv, gi = f_q(r + tol)
            if gi >= 0:
                gv = gv + 1 - lam * max(r - R[gi] - free, 0) - 3.0
                if gv > best:
                    best, bp = gv, gi
            score[k] = best; prev[k] = bp
        i = j
    # global fallback is implicit: restart allowed with score 1 (new segment); choose best end
    k = int(np.argmax(score))
    path = []
    while k >= 0:
        path.append(k)
        k = prev[k]
    path = path[::-1]
    pc = C[path].astype(float)
    pr = R[path]
    return pc, np.maximum.accumulate(pr)


def steps_from_trace(cols, rows, calx, caly, ymax_val):
    """Convert traced pixels to (t, S) step points (S as fraction)."""
    t = px2val(calx, cols)
    s = px2val(caly, rows) / ymax_val
    s = np.clip(s, 0, 1)
    s = np.minimum.accumulate(s)
    keep = t >= -1e-6
    t, s = np.clip(t[keep], 0, None), s[keep]
    return t, s
