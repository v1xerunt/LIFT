"""Real-trial IPD -> model inputs and R-baseline inputs."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sim import life_table_np, H_IN
H_OUT = 240


def bg_hazard(age=63.0, mult=1.0, a=-10.5, b=0.095):
    t = np.arange(H_OUT + 1, dtype=float)
    return np.exp(a + b * (age + t / 12)) / 12 * mult


def trial_inputs(df, age=63.0, io=0.0, bg_mult=1.0, male_frac=None):
    """df: time (months), event, arm (0 control, 1 treatment). Returns numpy dict.
    Background hazard: ONS UK life tables when male_frac is given, else the Gompertz approximation."""
    lt = np.stack([life_table_np(df.time.values[df.arm == a], df.event.values[df.arm == a], H_IN) for a in (0, 1)])
    h = bg_hazard_lt(age, male_frac) if male_frac is not None else bg_hazard(age, bg_mult)
    Sbg = np.exp(-np.concatenate([[0], np.cumsum(h[:-1])]))
    n = [(df.arm == a).sum() for a in (0, 1)]
    meta = np.array([age / 70, np.log(max(n[0], 1)) / 6, np.log(max(n[1], 1)) / 6, io, 1.0, 0.0], dtype=np.float32)
    return dict(lt=lt.astype(np.float32), Sbg=Sbg.astype(np.float32), maxfu=np.float32(df.time.max()), meta=meta, h=h,
                loghr=cox_loghr(df))


def cox_loghr(df):
    """Cox log HR (treatment vs control, Efron ties) of the observed early-cut data; NaN if not estimable.
    Centres the trial-specific effect prior of the main LIFT setting (eb.main_samples)."""
    import warnings
    from lifelines import CoxPHFitter
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = float(CoxPHFitter().fit(df[["time", "event", "arm"]], "time", "event").params_["arm"])
        return b if np.isfinite(b) else np.nan
    except Exception:
        return np.nan


def to_torch(items, device="cuda"):
    from model import featurize
    lt = torch.tensor(np.stack([x["lt"] for x in items]), device=device)
    Sbg = torch.tensor(np.stack([x["Sbg"] for x in items]), device=device)
    maxfu = torch.tensor(np.array([x["maxfu"] for x in items]), device=device)
    meta = torch.tensor(np.stack([x["meta"] for x in items]), device=device)
    f, pad = featurize(lt, Sbg, maxfu, meta)
    return f, pad, meta, Sbg


def km_grid(time, event, grid):
    o = np.argsort(time, kind="stable"); t, e = time[o], event[o]
    ut = np.unique(t[e == 1]); S = 1.0; st, ss = [0.0], [1.0]
    for u in ut:
        r = (t >= u).sum(); d = ((t == u) & (e == 1)).sum(); S *= 1 - d / r
        st.append(u); ss.append(S)
    return np.array(ss)[np.searchsorted(np.array(st), grid, side="right") - 1]


def rmst_np(S, tau):
    t = np.arange(len(S), dtype=float)
    seg = 0.5 * (S[1:] + S[:-1]); frac = np.clip(tau - t[:-1], 0, 1)
    return (seg * frac).sum()


def write_r_inputs(trials, out_dir):
    """trials: dict id -> (df, inputs)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for tid, (df, inp) in trials.items():
        df[["arm", "time", "event"]].to_csv(out_dir / f"{tid}.csv", index=False)
        pd.DataFrame(dict(t=np.arange(H_OUT + 1), h=inp["h"])).to_csv(out_dir / f"{tid}_bg.csv", index=False)


def rmst_var_km(time, event, tau):
    """Greenwood-type variance of the KM RMST up to tau (Klein & Moeschberger 4.5)."""
    o = np.argsort(time, kind="stable"); t, e = time[o], event[o]
    ut = np.unique(t[(e == 1) & (t <= tau)])
    if len(ut) == 0: return 0.0
    S = 1.0; st, ss, n_d = [0.0], [1.0], []
    for u in ut:
        r = (t >= u).sum(); d = ((t == u) & (e == 1)).sum(); S *= 1 - d / r
        st.append(u); ss.append(S); n_d.append((r, d))
    st = np.array(st + [tau]); ss = np.array(ss)
    area = ss * np.diff(st)                                 # piece areas after each jump
    A = np.cumsum(area[::-1])[::-1][1:]                     # area from each event time to tau
    v = sum(A[i] ** 2 * d / (r * (r - d)) for i, (r, d) in enumerate(n_d) if r > d)
    return float(v)


_LT = None


_WHO = None


def bg_hazard_country(age=63.0, male_frac=0.6, weights=None):
    """Monthly general-population hazard for a multinational cohort: survival mixture over countries x sex,
    S(t) = sum_c w_c [p S_cm(t) + (1-p) S_cf(t)], from WHO GHO 2019 life tables (nMx, 5-year age groups;
    log mx interpolated between group midpoints 0.5..82.5 and extrapolated log-linearly (Gompertz slope of
    62.5-82.5) beyond, ignoring the open 85+ group). weights: {iso3: share}; None -> {'GBR': 1}."""
    global _WHO
    if _WHO is None:
        _WHO = pd.read_csv(ROOT / "data/raw/lifetables/who_mx_2019.csv")
    weights = weights or {"GBR": 1.0}
    t = np.arange(H_OUT + 1, dtype=float); att = age + t / 12
    S = 0; tot = 0
    for iso, wc in weights.items():
        g = _WHO[(_WHO.iso3 == iso) & (_WHO.age_hi < 999)]
        if g.empty or wc <= 0: continue
        tot += wc
        for sex, ws in (("male", male_frac), ("female", 1 - male_frac)):
            x = g[g.sex == sex].sort_values("age_lo")
            mid = np.where(x.age_lo == 0, 0.5, (x.age_lo + x.age_hi + 1) / 2).astype(float); lmx = np.log(x.mx.values)
            sel = mid >= 62; slope = np.polyfit(mid[sel], lmx[sel], 1)[0]
            lm = np.where(att <= mid[-1], np.interp(att, mid, lmx), lmx[-1] + slope * (att - mid[-1]))
            h = np.exp(lm) / 12
            S = S + wc * ws * np.exp(-np.concatenate([[0], np.cumsum(h[:-1])]))
    S = S / tot
    hz = -np.diff(np.log(S))
    return np.append(hz, hz[-1])


def bg_hazard_lt(age=63.0, male_frac=0.6, period="2017-2019"):
    """Monthly general-population hazard for a cohort starting at `age`, from ONS UK national life tables:
    the cohort survival is the sex mixture S(t) = p S_m(t) + (1-p) S_f(t) (so the mix shifts towards women
    with time), and the hazard is -dlog S. Ages beyond the table are extrapolated log-linearly."""
    global _LT
    if _LT is None:
        _LT = pd.read_csv(ROOT / "data/raw/lifetables/ons_uk_mx.csv")
    t = np.arange(H_OUT + 1, dtype=float)
    S = 0
    for sex, w in (("male", male_frac), ("female", 1 - male_frac)):
        tab = _LT[(_LT.period == period) & (_LT.sex == sex)].sort_values("age")
        ages, lmx = tab.age.values.astype(float), np.log(tab.mx.values)
        slope = np.polyfit(ages[-15:], lmx[-15:], 1)[0]
        att = age + t / 12
        lm = np.where(att <= ages[-1], np.interp(att, ages, lmx), lmx[-1] + slope * (att - ages[-1]))
        h = np.exp(lm) / 12
        S = S + w * np.exp(-np.concatenate([[0], np.cumsum(h[:-1])]))
    hz = -np.diff(np.log(S))
    return np.append(hz, hz[-1])
