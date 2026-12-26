"""Mechanism analyses on the most mature cut of each randomised comparison.

M1  Does the treatment effect wane?  Piecewise-exponential log hazard ratios per follow-up interval,
    pooled by random effects (IO and non-IO separately), plus a per-comparison 'waning index'
    = logHR(>=24 months) - logHR(0-12 months), pooled.
M2  Do long-term survivors approach general-population mortality?  Per arm and year since randomisation:
    observed death rate vs expected rate from ONS life tables for the trial's median age and sex mix
    (standardised mortality ratio, SMR = O/E), pooled on the log scale.

python src/mechanisms.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_real import control_flags, demographics, is_io, load_curve, CUT_ORDER
from realdata import bg_hazard_lt

INTERVALS = [(0, 6), (6, 12), (12, 24), (24, 36), (36, 60), (60, 120)]


def events_pt(d, a, b):
    t, e = d.time.values, d.event.values.astype(int)
    pt = np.clip(np.minimum(t, b) - a, 0, None).sum() / 12.0               # person-years
    ev = ((t >= a) & (t < b) & (e == 1)).sum()
    return ev, pt


def re_pool(y, v):
    y, v = np.asarray(y, float), np.asarray(v, float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0); y, v = y[ok], v[ok]
    if len(y) < 3: return dict(k=len(y), est=np.nan, lo=np.nan, hi=np.nan, tau2=np.nan)
    w = 1 / v; mf = (w * y).sum() / w.sum(); Q = (w * (y - mf) ** 2).sum()
    t2 = max(0, (Q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (v + t2); m = (wr * y).sum() / wr.sum(); se = np.sqrt(1 / wr.sum())
    return dict(k=len(y), est=m, lo=m - 1.96 * se, hi=m + 1.96 * se, tau2=t2)


def comparisons():
    """most mature full-population cut per trial; one comparison per experimental arm."""
    from run_real import set_filter
    cv = pd.read_csv(ROOT / "data/real/curves.csv"); cv = set_filter(cv[cv.file.notna()])
    excl = ROOT / "data/real/exclude.csv"
    if excl.exists(): cv = cv[~cv.trial.isin(pd.read_csv(excl).trial)]
    out = []
    for trial, g in cv.groupby("trial"):
        res = _trial_comparisons(trial, g)
        if not res and g.comparison.nunique() > 1:
            # multi-arm trial whose comparisons have their own control populations (KEYNOTE-048: EXTREME N 300 for
            # pembrolizumab alone, N 278 for pembrolizumab-chemotherapy): take each comparison separately (2026-12-10)
            for _, gs in g.groupby("comparison"): res += _trial_comparisons(trial, gs)
        out += res
    return out


def _trial_comparisons(trial, g):
    out = []
    best = None
    bycut = {}
    for c, gc in g.groupby("cut"):
        gc = gc.drop_duplicates(["arm", "n"])
        bycut[c] = (gc, control_flags(trial, list(gc.arm), list(gc.is_control)))
    # reference (ITT) control N of the trial: the control N that recurs in the most cuts, then the largest
    # (as in run_real.build_items); keeps pooled populations such as CheckMate 017+057 (N 427) out
    cn = [n for gc, fl in bycut.values() for n in gc[np.array(fl)].n]
    recur = lambda n: sum(any(abs(m - n) <= 0.03 * n for m in gc[np.array(fl)].n) for gc, fl in bycut.values())
    ref_n = max(cn, key=lambda n: (recur(n), n)) if cn else None
    for c, (gc, fl) in bycut.items():
        if sum(fl) > 1 and "population" in gc:
            # a cut can hold the ITT curves and subgroup curves (PRIMA overall + BRCAwt, SOLO2 FAS + gBRCAm, ...):
            # keep the population whose control arm matches the reference N. Before 2026-12-10 such cuts were
            # skipped, which dropped ordinary two-arm trials (ADAURA, PRIMA, SOLO2, ALSYMPCA, EV-302, ...).
            ctl = gc[np.array(fl)]
            ctl = ctl[(ctl.n - ref_n).abs() <= 0.03 * ref_n]
            if len(ctl) == 0: continue
            pop = gc.population.fillna("")
            gc = gc[pop == pop.loc[ctl.n.idxmax()]]
            fl = control_flags(trial, list(gc.arm), list(gc.is_control))
        if sum(fl) != 1: continue
        ctrl = gc[np.array(fl)].iloc[0]
        fu = max(load_curve(f).time.max() for f in gc.file)
        key = (ctrl.n, fu)                                             # full population first, then maturity
        if best is None or key > best[0]: best = (key, c, gc, fl)
    if best is None: return out
    _, c, gc, fl = best
    ctrl = gc[np.array(fl)].iloc[0]
    age, male = demographics(trial)
    canc = str(gc.cancer.iloc[0]).lower()
    if "prostat" in canc: male = 1.0
    elif "breast" in canc: male = 0.0
    for (_, r), f in zip(gc.iterrows(), fl):
        if f: continue
        # only arms as randomised: groups defined after randomisation (later therapy, ctDNA status, completers) differ in population
        if str(r.get("population", "")) != str(ctrl.get("population", "")): continue
        out.append(dict(trial=trial, cut=c, io=is_io(r.drug_class), cancer=r.cancer, drug_class=r.drug_class,
                        ctrl=load_curve(ctrl.file), trt=load_curve(r.file), arm=r.arm, age=age, male=male,
                        fu=max(load_curve(r.file).time.max(), load_curve(ctrl.file).time.max())))
    return out


def main():
    comps = comparisons()
    print(f"{len(comps)} comparisons from {len({c['trial'] for c in comps})} trials (IO {sum(c['io'] for c in comps)}); "
          f"median follow-up of the most mature cut {np.median([c['fu'] for c in comps]):.0f} months")
    # ---------------- M1: piecewise HR ----------------
    rows = []
    for c in comps:
        for a, b in INTERVALS:
            dt, pt_t = events_pt(c["trt"], a, b); dc, pt_c = events_pt(c["ctrl"], a, b)
            if min(dt, dc) < 3 or min(pt_t, pt_c) <= 0: continue
            rows.append(dict(trial=c["trial"], arm=c["arm"], io=c["io"], cancer=c["cancer"], interval=f"{a}-{b}", a=a,
                             loghr=np.log((dt / pt_t) / (dc / pt_c)), v=1 / dt + 1 / dc, dt=dt, dc=dc))
    hr = pd.DataFrame(rows)
    hr.to_csv(ROOT / "results/m1_piecewise_hr.csv", index=False)
    print("\nM1  pooled hazard ratio by interval (months since randomisation)")
    for io in (True, False):
        for iv, g in hr[hr.io == io].groupby("interval", sort=False):
            p = re_pool(g.loghr, g.v)
            print(f"  {'IO   ' if io else 'nonIO'} {iv:>7s}: HR {np.exp(p['est']):.2f} ({np.exp(p['lo']):.2f}-{np.exp(p['hi']):.2f})  k={p['k']}")
    # waning index per comparison
    wi = []
    for (t, arm), g in hr.groupby(["trial", "arm"]):
        e = g[g.a < 12]; l = g[g.a >= 24]
        if len(e) == 0 or len(l) == 0: continue
        # inverse-variance average within early and late windows
        me = (e.loghr / e.v).sum() / (1 / e.v).sum(); ve = 1 / (1 / e.v).sum()
        ml = (l.loghr / l.v).sum() / (1 / l.v).sum(); vl = 1 / (1 / l.v).sum()
        wi.append(dict(trial=t, arm=arm, io=g.io.iloc[0], d=ml - me, v=ve + vl, hr_early=np.exp(me), hr_late=np.exp(ml)))
    wi = pd.DataFrame(wi); wi.to_csv(ROOT / "results/m1_waning_index.csv", index=False)
    for io in (True, False):
        p = re_pool(wi[wi.io == io].d, wi[wi.io == io].v)
        print(f"  waning index {'IO   ' if io else 'nonIO'}: ratio of late (>=24 mo) to early (0-12 mo) HR = {np.exp(p['est']):.2f} "
              f"({np.exp(p['lo']):.2f}-{np.exp(p['hi']):.2f}), k={p['k']}  [>1 = effect wanes, <1 = effect strengthens]")
    # ---------------- M2: SMR vs general population ----------------
    rows = []
    for c in comps:
        h = bg_hazard_lt(c["age"], c["male"])                            # monthly hazard, months 0..240
        for arm_name, d in (("control", c["ctrl"]), ("experimental", c["trt"])):
            for y in range(0, 10):
                a, b = 12 * y, 12 * (y + 1)
                ev, pt = events_pt(d, a, b)
                if pt < 5: continue
                # expected deaths = sum over person-time of background hazard (approx. with interval mean)
                exp_rate = h[a:b].mean() * 12
                E = exp_rate * pt
                if ev < 1: continue
                rows.append(dict(trial=c["trial"], io=c["io"], cancer=c["cancer"], arm=arm_name, year=y + 1, O=ev, E=E, pt=pt,
                                 logsmr=np.log(ev / E), v=1 / ev))
    sm = pd.DataFrame(rows); sm.to_csv(ROOT / "results/m2_smr.csv", index=False)
    print("\nM2  standardised mortality ratio vs general population (O/E), by year since randomisation")
    for io in (True, False):
        for arm in ("experimental", "control"):
            line = []
            for y, g in sm[(sm.io == io) & (sm.arm == arm)].groupby("year"):
                p = re_pool(g.logsmr, g.v)
                if p["k"] >= 3: line.append(f"y{y}: {np.exp(p['est']):.1f} ({np.exp(p['lo']):.1f}-{np.exp(p['hi']):.1f}) k={p['k']}")
            print(f"  {'IO   ' if io else 'nonIO'} {arm:12s} " + " | ".join(line))


def robustness():
    hr = pd.read_csv(ROOT / "results/m1_piecewise_hr.csv"); sm = pd.read_csv(ROOT / "results/m2_smr.csv")
    st = pd.read_csv(ROOT / "data/real/subsequent_therapy.csv"); st["trial"] = st.trial.str.replace("_", " ")
    xo = st.groupby("trial").crossover_permitted.apply(lambda s: (s.astype(str).str.lower() == "yes").any())
    hr["xover"] = hr.trial.map(xo)
    def wan(h):
        out = []
        for (t, arm), g in h.groupby(["trial", "arm"]):
            e = g[g.a < 12]; l = g[g.a >= 24]
            if len(e) == 0 or len(l) == 0: continue
            me = (e.loghr / e.v).sum() / (1 / e.v).sum(); ml = (l.loghr / l.v).sum() / (1 / l.v).sum()
            out.append((ml - me, 1 / (1 / e.v).sum() + 1 / (1 / l.v).sum()))
        if not out: return "k=0"
        p = re_pool([x[0] for x in out], [x[1] for x in out])
        return f"{np.exp(p['est']):.2f} ({np.exp(p['lo']):.2f}-{np.exp(p['hi']):.2f}) k={p['k']}"
    print("\nRobustness of M1 waning index (late/early HR ratio) for IO comparisons")
    io = hr[hr.io]
    print("  all IO                    ", wan(io))
    print("  intervals with >=10 events", wan(io[(io.dt >= 10) & (io.dc >= 10)]))
    for canc in ["Melanoma", "Lung", "Renal", "NSCLC"]:
        g = io[io.cancer.astype(str).str.contains(canc, case=False)]
        if g.trial.nunique() >= 3: print(f"  cancer ~ {canc:9s}         ", wan(g))
    print("  crossover permitted       ", wan(io[io.xover == True]))
    print("  crossover not permitted   ", wan(io[io.xover == False]))
    print(f"  (crossover status not annotated: {io[io.xover.isna()].trial.nunique()} IO trials, excluded from this split)")
    print("\nRobustness of M2: IO experimental arms, intervals with >=10 deaths")
    g = sm[(sm.io) & (sm.arm == "experimental") & (sm.O >= 10)]
    print("  " + " | ".join(f"y{y}: {np.exp(re_pool(x.logsmr, x.v)['est']):.1f} k={len(x)}" for y, x in g.groupby("year") if len(x) >= 3))
    for canc in ["Melanoma", "Lung", "Renal"]:
        g = sm[(sm.io) & (sm.arm == "experimental") & sm.cancer.astype(str).str.contains(canc, case=False)]
        if g.trial.nunique() >= 2:
            print(f"  {canc:9s}: " + " | ".join(f"y{y}: {np.exp(re_pool(x.logsmr, x.v)['est']):.1f} k={len(x)}" for y, x in g.groupby("year") if len(x) >= 2))


if __name__ == "__main__":
    main()
    robustness()
