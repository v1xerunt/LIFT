"""Guyot et al. (2012, BMC Med Res Methodol 12:9) IPD reconstruction, ported from the published R code.

reconstruct(t, S, trisk, nrisk, tot_events=None) -> (time, event) numpy arrays.
t, S: digitised KM coordinates (t increasing, S non-increasing, S in [0,1]); should start with (0, 1).
trisk, nrisk: numbers-at-risk table (trisk[0] must be 0).
"""
import numpy as np


def _prep(t, S, trisk, nrisk):
    t = np.asarray(t, float)
    S = np.asarray(S, float)
    o = np.argsort(t, kind="stable")
    t, S = t[o], S[o]
    S = np.minimum.accumulate(np.clip(S, 0, 1))
    # unique times: keep the lowest S at each time
    ut, idx = np.unique(t, return_index=True)
    Su = np.array([S[t == x].min() for x in ut])
    t, S = ut, Su
    if t[0] > 0:
        t = np.r_[0.0, t]
        S = np.r_[1.0, S]
    S[0] = 1.0
    trisk = np.asarray(trisk, float)
    nrisk = np.asarray(nrisk, float)
    # keep at-risk times inside digitised range, with n>0 (except allow trailing)
    keep = trisk <= t[-1] + 1e-9
    trisk, nrisk = trisk[keep], nrisk[keep]
    # drop trailing zeros (no information) but keep at least one
    while len(nrisk) > 1 and nrisk[-1] == 0:
        trisk, nrisk = trisk[:-1], nrisk[:-1]
    # ensure a digitised point exists at each at-risk time (step interpolation)
    add_t = [x for x in trisk if not np.any(np.isclose(t, x))]
    if add_t:
        add_S = [S[np.searchsorted(t, x, side="right") - 1] for x in add_t]
        t = np.r_[t, add_t]
        S = np.r_[S, add_S]
        o = np.argsort(t)
        t, S = t[o], S[o]
    return t, S, trisk, nrisk


def reconstruct(t, S, trisk, nrisk, tot_events=None):
    tS, S, trisk, nrisk = _prep(t, S, trisk, nrisk)
    nrisk = nrisk.copy()
    K = len(tS)
    nint = len(trisk)
    lower = np.array([np.argmax(tS >= tr - 1e-9) for tr in trisk])
    upper = np.r_[lower[1:] - 1, K - 1]
    ncen = np.zeros(nint, int)
    nhat = np.zeros(K + 1)
    nhat[0] = nrisk[0]
    cen = np.zeros(K)
    d = np.zeros(K)
    KMhat = np.ones(K)
    last_i = np.zeros(nint, int)
    sumdL = 0

    def run_interval(i, lo, up, n_start, last):
        for k in range(lo, up + 1):
            if i == 0 and k == lo:
                d[k] = 0
                KMhat[k] = 1
            else:
                if KMhat[last] != 0 and nhat[k] > 0:
                    d[k] = round(nhat[k] * (1 - S[k] / KMhat[last]))
                    d[k] = max(d[k], 0)
                    KMhat[k] = KMhat[last] * (1 - d[k] / nhat[k])
                else:
                    d[k] = 0
                    KMhat[k] = KMhat[last]
            nhat[k + 1] = nhat[k] - d[k] - cen[k]
            if nhat[k + 1] < 0:
                nhat[k + 1] = 0
                cen[k] = max(nhat[k] - d[k], 0)
            if d[k] != 0:
                last = k
        return last

    def place_censor(lo, hi_t_idx, nc, upto):
        # censor times evenly spaced in [tS[lo], tS[hi]]
        cen[lo:upto + 1] = 0
        if nc <= 0:
            return
        ct = tS[lo] + np.arange(1, nc + 1) * (tS[hi_t_idx] - tS[lo]) / (nc + 1)
        edges = tS[lo:hi_t_idx + 1]
        if len(edges) < 2:
            cen[lo] = nc
            return
        cnt, _ = np.histogram(ct, bins=edges)
        cen[lo:lo + len(cnt)] = cnt

    for i in range(nint - 1):
        lo, up, lo2 = lower[i], upper[i], lower[i + 1]
        if S[lo] > 0:
            ncen[i] = round(nrisk[i] * S[lo2] / S[lo] - nrisk[i + 1])
        else:
            ncen[i] = 0
        it = 0
        while True:
            it += 1
            if ncen[i] <= 0:
                cen[lo:up + 1] = 0
                ncen[i] = 0
            else:
                place_censor(lo, lo2, ncen[i], up)
            nhat[lo] = nrisk[i]
            last = run_interval(i, lo, up, nrisk[i], last_i[i])
            diff = nhat[lo2] - nrisk[i + 1]
            if not ((nhat[lo2] > nrisk[i + 1]) or (nhat[lo2] < nrisk[i + 1] and ncen[i] > 0)) or it > 200:
                break
            ncen[i] = ncen[i] + diff
        if nhat[lo2] < nrisk[i + 1]:
            nrisk[i + 1] = nhat[lo2]
        last_i[i + 1] = last

    # last interval
    i = nint - 1
    lo, up = lower[i], upper[i]
    if nint > 1:
        denom = tS[upper[nint - 2]] - tS[lower[0]]
        ncen[i] = min(round(ncen[:i].sum() * (tS[up] - tS[lo]) / denom) if denom > 0 else 0, nrisk[i])
    else:
        ncen[i] = 0
    if ncen[i] <= 0:
        cen[lo:up] = 0
        ncen[i] = 0
    else:
        ct = tS[lo] + np.arange(1, ncen[i] + 1) * (tS[up] - tS[lo]) / (ncen[i] + 1)
        edges = tS[lo:up + 1]
        cen[lo:up + 1] = 0
        if len(edges) >= 2:
            cnt, _ = np.histogram(ct, bins=edges)
            cen[lo:lo + len(cnt)] = cnt
    nhat[lo] = nrisk[i]
    last = run_interval(i if nint > 1 else 0, lo, up, nrisk[i], last_i[i])

    # optional total-events adjustment (Guyot): shift censoring in last interval
    if tot_events is not None and nint > 1:
        sumdL = d[:upper[nint - 1] + 1].sum()
        if sumdL > tot_events:
            sumd = d[:upper[nint - 2] + 1].sum() if nint > 1 else 0
            # if total events over the last interval exceed, add censoring
            dl = tot_events - sumd
            it = 0
            while sumdL > tot_events and it < 200:
                it += 1
                ncen[i] += sumdL - tot_events
                ncen[i] = min(ncen[i], nrisk[i])
                ct = tS[lo] + np.arange(1, ncen[i] + 1) * (tS[up] - tS[lo]) / (ncen[i] + 1)
                cen[lo:up + 1] = 0
                edges = tS[lo:up + 1]
                if len(edges) >= 2:
                    cnt, _ = np.histogram(ct, bins=edges)
                    cen[lo:lo + len(cnt)] = cnt
                nhat[lo] = nrisk[i]
                run_interval(i, lo, up, nrisk[i], last_i[i])
                sumdL = d[:up + 1].sum()
                if ncen[i] >= nrisk[i]:
                    break

    # build IPD
    times, ev = [], []
    for k in range(K):
        if d[k] > 0:
            times += [tS[k]] * int(d[k])
            ev += [1] * int(d[k])
    for k in range(K - 1):
        if cen[k] > 0:
            times += [(tS[k] + tS[k + 1]) / 2] * int(cen[k])
            ev += [0] * int(cen[k])
    n_left = int(nrisk[0] - len(times))
    if n_left > 0:
        times += [tS[-1]] * n_left
        ev += [0] * n_left
    times = np.array(times)
    ev = np.array(ev, int)
    o = np.argsort(times, kind="stable")
    return times[o], ev[o]


def km(time, event):
    """Kaplan-Meier: returns (t_unique_event_times, S)."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    o = np.lexsort((-event, time))
    time, event = time[o], event[o]
    ut = np.unique(time[event == 1])
    S = []
    s = 1.0
    for u in ut:
        n = np.sum(time >= u)
        dd = np.sum((time == u) & (event == 1))
        s *= 1 - dd / n
        S.append(s)
    return ut, np.array(S)


def surv_at(tk, Sk, t):
    t = np.atleast_1d(t)
    if len(tk) == 0:
        return np.ones(len(t))
    i = np.searchsorted(tk, t, side="right") - 1
    return np.where(i >= 0, Sk[np.clip(i, 0, None)], 1.0)


def rmst(tk, Sk, tau):
    tk = np.asarray(tk, float); Sk = np.asarray(Sk, float)
    if len(tk) == 0:
        return float(tau)
    grid = np.r_[0, tk[tk < tau], tau]
    vals = surv_at(tk, Sk, grid[:-1])
    return float(np.sum(np.diff(grid) * vals))


def median(tk, Sk):
    if len(tk) == 0:
        return float("nan")
    j = np.where(Sk <= 0.5)[0]
    return float(tk[j[0]]) if len(j) else float("nan")


def reconstruct_noatrisk(t, S, N, E=None, censor="uniform"):
    """Guyot reconstruction without a numbers-at-risk table (only total N and, optionally, total events E).
    Censoring count c is chosen so that the reconstructed number of events matches E (binary search);
    censoring times are spread uniformly over (0, t_max) ('uniform', Guyot's default) or over the last half of
    follow-up ('late', mimics administrative censoring after staggered accrual). Without E, c = 0 (no censoring
    before the end of the curve; everyone still at risk is censored at t_max)."""
    tS, S, _, _ = _prep(t, S, [0], [N])
    K = len(tS)
    tmax = tS[-1]

    def run(c):
        cen = np.zeros(K)
        if c > 0:
            lo = 0.0 if censor == "uniform" else 0.5 * tmax
            ct = lo + np.arange(1, c + 1) * (tmax - lo) / (c + 1)
            idx = np.clip(np.searchsorted(tS, ct, side="right") - 1, 0, K - 1)
            np.add.at(cen, idx, 1)
        nhat = float(N)
        d = np.zeros(K)
        last_S = 1.0
        starved = False
        for k in range(K):
            if k > 0 and nhat <= 0 and S[k] < S[k - 1] - 1e-9:
                starved = True  # curve still drops but nobody left at risk: censoring count infeasible
            if k > 0 and nhat > 0 and last_S > 0:
                d[k] = max(round(nhat * (1 - S[k] / last_S)), 0)
                d[k] = min(d[k], nhat)
                if d[k] > 0:
                    last_S = last_S * (1 - d[k] / nhat)
            nhat = nhat - d[k] - cen[k]
            if nhat < 0:
                cen[k] += nhat
                nhat = 0
        run.starved = starved
        return d, cen

    c = 0
    if E is not None:
        lo, hi = 0, int(N)
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            d, _ = run(mid)
            diff = d.sum() - E
            if run.starved:
                hi = mid - 1  # too much censoring: risk set empties before the curve ends
                continue
            if best is None or abs(diff) < abs(best[1]):
                best = (mid, diff)
            if diff > 0:
                lo = mid + 1
            else:
                hi = mid - 1
        c = best[0] if best is not None else 0
    d, cen = run(c)
    times, ev = [], []
    for k in range(K):
        times += [tS[k]] * int(d[k]); ev += [1] * int(d[k])
        if cen[k] > 0:
            tc = (tS[k] + tS[min(k + 1, K - 1)]) / 2
            times += [tc] * int(cen[k]); ev += [0] * int(cen[k])
    left = int(N) - len(times)
    if left > 0:
        times += [tmax] * left; ev += [0] * left
    times = np.array(times, float); ev = np.array(ev, int)
    o = np.argsort(times, kind="stable")
    return times[o], ev[o]
