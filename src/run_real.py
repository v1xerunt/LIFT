"""E3 / E4 on real multi-data-cut pairs.

Data: data/real/curves.csv (one OS curve per arm per cut per comparison; columns trial, comparison,
cut, arm, is_control, n, events, maxfu_months, file, qc_flag, year_pub, drug_class, cancer, line, median_age).

Test item = (comparison, early cut, a later cut). Input = early-cut reconstructed IPD; truth = later-cut KM
RMST per arm up to tau (last month with >= max(10, 5% of N) at risk in every arm of the later cut; a pair needs tau > early follow-up + 6 mo).

Historical evidence for the lambda posterior is restricted to what was published before the test trial's
early-cut publication (prospective temporal validation):
  * KMDATA artificial-cut trials (published 2014-2016),
  * real pairs whose later cut was published before the test early cut,
  * long-term curves (published before) with an artificial early cut (evidence only, never test items).

python src/run_real.py runs/syn_v4/model.pt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from realdata import trial_inputs, km_grid, rmst_np, rmst_var_km, write_r_inputs
from eb import load, Bank, samples, main_samples, score_matrix, lam_candidates, posterior_weights, mixture_samples, score
from build_e2 import early_cut
from run_e2 import e2_bank

CUT_ORDER = {"early": 0, "mid": 1, "mid2": 2, "mid3": 3, "mid4": 4, "late": 5, "late2": 6}   # mid3/mid4 added 2026-11-22 (CheckMate 214 / 9LA)
IO_CLASSES = ("IO", "IO+chemo", "IO+TKI")


TRIAL_SET = __import__("os").environ.get("TRIAL_SET", "main")    # main = NICE-frame trials only; all = + out-of-frame trials


def set_filter(cv):
    """keep the analysis population (DATASET_STANDARD 3.1): NICE-frame trials ('main'), or all eligible trials when
    TRIAL_SET=all; trials marked 'excluded' are always dropped."""
    f = ROOT / "data/real/trial_sets.csv"
    if not f.exists():
        return cv
    ts = pd.read_csv(f)
    keep = set(ts[ts.set == "main"].trial) if TRIAL_SET == "main" else set(ts[ts.set.isin(["main", "extended"])].trial)
    miss = sorted(set(cv.trial) - set(ts.trial))
    if miss:   # a trial with curves but no set assignment would silently drop out of every analysis (2026-11-22)
        print(f"WARNING set_filter: {len(miss)} trials with curves have no row in trial_sets.csv: {miss}", flush=True)
    return cv[cv.trial.isin(keep)]


def is_io(cls):
    return "IO" in str(cls)


def load_curve(f):
    return pd.read_csv(ROOT / "data/real" / f)


def tau_common(dfs, frac=0.05, nmin=10):
    """last time where every arm still has >= max(nmin, frac * N) patients at risk (RMST truth horizon)."""
    out = []
    for d in dfs:
        t = np.sort(d.time.values); k = int(max(nmin, frac * len(t)))
        out.append(t[len(t) - k] if len(t) > k else t[-1])
    return float(min(min(out), 240.0))


STOP = {"plus", "and", "alone", "with", "or", "+", "/", "-", "group", "arm"}


ADDON = frozenset({"ipi", "che", "tre", "bev", "len", "axi", "cab", "eve", "rel", "sun", "doc", "pla"})   # distinguishing drug tokens


def arm_key(name):
    """drug-token signature of an arm label, e.g. 'Nivolumab Plus Ipilimumab' and 'NIVO + IPI' -> {niv, ipi}."""
    toks = [t for t in str(name).lower().replace("+", " ").replace("/", " ").replace("-", " ").split() if t not in STOP]
    return frozenset(t[:3] for t in toks)


def parse_age(col):
    """first number in the median-age text (e.g. '62 (nivolumab 61, docetaxel 64)' -> 62); default 63."""
    import re
    for v in col.dropna().astype(str):
        m = re.search(r"\d+(\.\d+)?", v)
        if m: return float(m.group())
    return 63.0


_FACTS = None


def demographics(trial):
    """(median age, male fraction) of a trial from paper_facts (any cut, pooled over arms); default (63, 0.6)."""
    global _FACTS
    import re
    if _FACTS is None:
        f = ROOT / "data/real/paper_facts.csv"
        _FACTS = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["trial", "field", "value"])
    g = _FACTS[_FACTS.trial == trial]
    def vals(field):
        out = []
        for v in g[g.field == field].value.astype(str):
            m = re.search(r"\d+(\.\d+)?", v)
            if m: out.append(float(m.group()))
        return out
    a = [x for x in vals("median_age_years") if 30 <= x <= 90]
    pm = [x for x in vals("pct_male") if 0 <= x <= 100]
    return (float(np.median(a)) if a else 63.0, float(np.median(pm)) / 100 if pm else 0.6)


GENERIC_CTRL = r"placebo|control|chemo|standard|investigator|bsc|best supportive|docetaxel|sunitinib|dacarbazine|dtic|cetuximab|extreme|^ct$|soc$|^soc|vemurafenib|crizotinib|trastuzumab emtansine|capecitabine|lapatinib|gefitinib|erlotinib|gemcitabine$"


def control_flags(trial, arms, given):
    """is_control per arm: explicit per-trial rule > existing flags (if exactly one control) > generic regex."""
    import re
    rules = ROOT / "data/real/control_rules.csv"
    rr = pd.read_csv(rules) if rules.exists() else pd.DataFrame(columns=["trial", "control_regex"])
    rx = rr[rr.trial == trial].control_regex
    if len(rx):
        return [bool(re.search(rx.iloc[0], str(a).strip().lower())) for a in arms]
    g = [x == 1 for x in given]
    if sum(g) == 1: return g
    gen = [bool(re.search(GENERIC_CTRL, str(a).strip().lower())) and not re.search(r"plus|\\+", str(a).lower()) for a in arms]
    if sum(gen) == 1: return gen
    gen = [bool(re.search(GENERIC_CTRL, str(a).strip().lower())) for a in arms]
    return gen if sum(gen) == 1 else g


def build_items(cv, rng, ntol=0.03):
    """Test pairs (early -> later cut of the same arms) and long-term evidence items.
    Arms are matched across cuts by drug tokens AND randomised N within ntol, so subgroup or broken curves can
    never pair with ITT curves; comparison labels are not trusted."""
    cv = set_filter(cv[cv.file.notna()].copy())
    excl = ROOT / "data/real/exclude.csv"
    if excl.exists():
        cv = cv[~cv.trial.isin(pd.read_csv(excl).trial)]
    pairs, evid = [], []
    if "population" in cv:
        cv["population"] = cv.population.fillna("")
    for trial, g in cv.groupby("trial"):
        age, male = demographics(trial)
        canc = str(g.cancer.iloc[0]).lower()
        if "prostat" in canc: male = 1.0
        elif "breast" in canc: male = 0.0
        info = dict(trial=trial, drug_class=g.drug_class.iloc[0], cancer=g.cancer.iloc[0], age=age, male=male)
        cuts = sorted(g.cut.unique(), key=lambda c: CUT_ORDER.get(c, 9))
        arms = {}                                    # cut -> list of (row, is_control)
        for c in cuts:
            gc = g[g.cut == c].drop_duplicates(["arm", "n"])
            fl = control_flags(trial, list(gc.arm), list(gc.is_control))
            arms[c] = [(r, f) for (_, r), f in zip(gc.iterrows(), fl)]   # all populations of the cut are kept
        def match(r, cand):
            c = [x for x in cand if abs(x[0].n - r.n) <= ntol * max(x[0].n, r.n)]
            # different add-on drugs on the two labels (e.g. 'NIVO + chemo' vs 'Nivolumab+ipilimumab', N 321 vs 325) are
            # different arms even when N matches (2026-11-22, CheckMate 648)
            ka = arm_key(r.arm)
            c = [x for x in c if not ((ka - arm_key(x[0].arm)) & ADDON and (arm_key(x[0].arm) - ka) & ADDON)]
            if len(c) > 1:
                exact = [x for x in c if arm_key(x[0].arm) == arm_key(r.arm)]
                over = [x for x in c if len(arm_key(x[0].arm) & arm_key(r.arm)) > 0]
                c = exact if len(exact) == 1 else (over if len(over) == 1 else c)
            return c[0] if len(c) == 1 else None
        # experimental arms of the latest cut define the comparisons
        # reference cut = the one with the largest control N (the full randomised population); cuts whose arms
        # are subgroups (N not within ntol) are then excluded by the N check
        # a cut may hold several populations (ITT and PD-L1 subgroups, or all patients and M1 only): the reference is
        # the largest control arm of the latest cut; every other cut uses the population whose control N matches it,
        # and experimental arms are taken from that same population (2026-11-22)
        okc = [c for c in cuts if any(f for _, f in arms[c])]
        if not okc: continue
        # reference population: the control arm whose N recurs in the most cuts (then the largest N, then the
        # latest cut); the latest cut containing it defines the comparisons (2026-11-22)
        def n_match(x):
            return sum(any(f and abs(y.n - x[0].n) <= ntol * x[0].n for y, f in arms[c]) for c in okc)
        cands = [(x, c) for c in okc for x in arms[c] if x[1]]
        ref, _ = max(cands, key=lambda xc: (n_match(xc[0]), xc[0][0].n, CUT_ORDER.get(xc[1], 9)))
        latest = max((c for c in okc if any(f and abs(y.n - ref[0].n) <= ntol * ref[0].n for y, f in arms[c])),
                     key=lambda c: CUT_ORDER.get(c, 9))
        ref = [x for x in arms[latest] if x[1] and abs(x[0].n - ref[0].n) <= ntol * ref[0].n][0]
        ctrl_latest = [ref]
        for trt_ref, isc in arms[latest]:
            if isc or trt_ref.population != ref[0].population: continue
            seq = {}
            for c in cuts:
                ctl = [x for x in arms[c] if x[1] and abs(x[0].n - ref[0].n) <= ntol * ref[0].n]
                if len(ctl) != 1: continue
                pop = ctl[0][0].population
                tr = match(trt_ref, [x for x in arms[c] if not x[1] and x[0].population == pop])
                if tr is None: continue
                seq[c] = (load_curve(ctl[0][0].file), load_curve(tr[0].file), g[g.cut == c], tr[0])
            comp = f"{trt_ref.arm} vs {ctrl_latest[0][0].arm}"
            cs = [c for c in cuts if c in seq]
            for i, ce in enumerate(cs):
                for cl in cs[i + 1:]:
                    c0, c1, ge, _ = seq[ce]; l0, l1, gl, _ = seq[cl]
                    tau = tau_common([l0, l1])
                    fu = max(c0.time.max(), c1.time.max())
                    if tau <= fu + 6: continue                   # need >= 6 months beyond early follow-up
                    early = pd.concat([c0.assign(arm=0), c1.assign(arm=1)])
                    truth = [rmst_np(km_grid(d.time.values, d.event.values, np.arange(241.0)), tau) for d in (l0, l1)]
                    sd = [np.sqrt(rmst_var_km(d.time.values, d.event.values, tau)) for d in (l0, l1)]
                    pairs.append(dict(info, comparison=comp, early_cut=ce, late_cut=cl, year_early=int(ge.year_pub.min()),
                                      year_late=int(gl.year_pub.min()), df=early, truth=truth, sd=sd, tau=tau, fu_early=fu,
                                      qc=bool(ge.qc_flag.any() or gl.qc_flag.any()), late=(l0, l1)))
            if cs:
                l0, l1, gl, _ = seq[cs[-1]]
                full = pd.concat([l0.assign(arm=0), l1.assign(arm=1)])
                if full.time.max() >= 48:
                    e, _ = early_cut(full, 0.5, rng)
                    tau = tau_common([l0, l1])
                    truth = [rmst_np(km_grid(d.time.values, d.event.values, np.arange(241.0)), tau) for d in (l0, l1)]
                    evid.append(dict(info, comparison=comp, year_late=int(gl.year_pub.min()), df=e, truth=truth, tau=tau,
                                     sd=[np.sqrt(rmst_var_km(d.time.values, d.event.values, tau)) for d in (l0, l1)],
                                     fu_early=e.time.max()))
    return pairs, evid


def pair_id(p):
    import re
    return re.sub(r"[^A-Za-z0-9]+", "-", f"{p['trial']}-{p['comparison']}-{p['early_cut']}-{p['late_cut']}").strip("-")


def export_baseline_inputs(pairs, out="data/proc/r_in/real"):
    """early-cut IPD + background hazard for the R / survextrap / SurvivalPFN baselines."""
    write_r_inputs({pair_id(p): (p["df"], trial_inputs(p["df"], age=p["age"], male_frac=p.get("male"))) for p in pairs}, ROOT / out)


def bank_of(items):
    b = Bank([trial_inputs(x["df"], age=x["age"], male_frac=x.get("male")) for x in items], [x["truth"] for x in items], [x["tau"] for x in items])
    b.sds = np.array([x["sd"] for x in items]); return b


ALPHAS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)


def inflate(x, a):
    med = np.median(x, 1, keepdims=True); return med + a * (x - med)


def learn_alpha(model, banks_idx, cands, weights):
    """alpha (epistemic dispersion scale) minimising CRPS on the allowed historical evidence;
    observation noise of each evidence item is added on top (as in run_e2)."""
    sc = np.zeros(len(ALPHAS)); n = 0
    for bank, idx in banks_idx:
        if len(idx) == 0: continue
        x = mixture_samples(model, bank, cands, weights, idx, M=200).cpu().numpy()
        noise = np.random.default_rng(0).normal(size=x.shape) * bank.sds[idx][:, None, :]
        it = torch.as_tensor(idx, device="cuda")
        for j, a in enumerate(ALPHAS):
            sc[j] += score(torch.tensor(inflate(x, a) + noise, device="cuda", dtype=torch.float32),
                           bank.truth[it], bank.taus[it]).sum().item()
        n += len(idx)
    return ALPHAS[int(np.argmin(sc))]


def main(mp, seed=0, kappa=0.3):
    rng = np.random.default_rng(seed)
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    pairs, evid = build_items(cv, rng)
    print(f"test pairs: {len(pairs)} (IO {sum(is_io(p['drug_class']) for p in pairs)}); long-term evidence items: {len(evid)}")
    model = load(mp)
    km_meta, km_bank = e2_bank("e2_f50")                              # KMDATA artificial cuts (2014-2017 publications)
    km_year = km_meta.year.values.astype(int)
    pool = pairs + evid
    pool_bank = bank_of(pool)
    cands = lam_candidates(512, seed=seed)
    S_km = score_matrix(model, km_bank, cands)
    S_pool = score_matrix(model, pool_bank, cands)
    test_bank = bank_of(pairs)
    # main LIFT prediction = trial-specific effect prior (eb.main_samples; label kept as "ours_unk" for the
    # downstream scripts); "ours_unif" = previous main setting (lambda unknown). The borrowing (ours_gb*) variants
    # are unchanged and still fall back to the lambda-unknown prediction.
    s_unk = main_samples(model, test_bank, M=400, seed=0).cpu().numpy()
    torch.manual_seed(0)
    s_unif = samples(model, test_bank, None, M=400).cpu().numpy()
    names = ["ours_unk", "ours_unif", "ours_gb", "ours_gb_cal", "ours_gb_cls", "ours_gb_cls_cal", "ours_gb_noIO_cal", "ours_gb_real_cal", "ours_gb_loo_cal"]
    preds = {k: np.zeros_like(s_unk) for k in names}; preds["ours_unk"] = s_unk; preds["ours_unif"] = s_unif
    log = []
    for i, p in enumerate(pairs):
        # prospective: only evidence published strictly before the test trial's early-cut paper, other trials only
        ok_km = np.where(km_year < p["year_early"])[0]
        ok_pool = np.where([(q["year_late"] < p["year_early"]) and (q["trial"] != p["trial"]) for q in pool])[0]
        S_hist = np.concatenate([S_km[:, ok_km], S_pool[:, ok_pool]], 1)
        grp = np.array(["nonIO"] * len(ok_km) + ["IO" if is_io(pool[j]["drug_class"]) else "nonIO" for j in ok_pool])
        tgt = "IO" if is_io(p["drug_class"]) else "nonIO"
        allidx = np.arange(S_hist.shape[1])
        w_pool = posterior_weights(S_hist, allidx, w=1.0)
        has_grp = (grp == tgt).any()
        w_cls = posterior_weights(S_hist, allidx, group=tgt, groups=grp, kappa=kappa, w=1.0) if has_grp else w_pool
        hist = [(km_bank, ok_km), (pool_bank, ok_pool)]
        # evidence-type test: posterior and alpha from REAL early->later / long-term evidence only (no KMDATA
        # artificial cuts); fall back to the synthetic prior (lambda unknown) when < 3 real items are available
        if len(ok_pool) >= 3:
            w_real = posterior_weights(S_pool[:, ok_pool], np.arange(len(ok_pool)), w=1.0)
            a_real = learn_alpha(model, [(pool_bank, ok_pool)], cands, w_real)
            preds["ours_gb_real_cal"][i] = inflate(mixture_samples(model, test_bank, cands, w_real, [i]).cpu().numpy(), a_real)[0]
        else:
            preds["ours_gb_real_cal"][i] = s_unif[i]
        # temporal-drift test: same real evidence WITHOUT the publication-date restriction (leave-one-trial-out)
        loo = np.where([q["trial"] != p["trial"] for q in pool])[0]
        w_loo = posterior_weights(S_pool[:, loo], np.arange(len(loo)), w=1.0)
        a_loo = learn_alpha(model, [(pool_bank, loo)], cands, w_loo)
        preds["ours_gb_loo_cal"][i] = inflate(mixture_samples(model, test_bank, cands, w_loo, [i]).cpu().numpy(), a_loo)[0]
        # E4 control: posterior from non-IO evidence only (IO history removed)
        non = np.where(grp == "nonIO")[0]
        S_non = S_hist[:, non]
        w_non = posterior_weights(S_non, np.arange(S_non.shape[1]), w=1.0)
        hist_non = [(km_bank, ok_km), (pool_bank, np.array([j for j in ok_pool if not is_io(pool[j]["drug_class"])], dtype=int))]
        a_non = learn_alpha(model, hist_non, cands, w_non)
        preds["ours_gb_noIO_cal"][i] = inflate(mixture_samples(model, test_bank, cands, w_non, [i]).cpu().numpy(), a_non)[0]
        a_pool = learn_alpha(model, hist, cands, w_pool)
        a_cls = learn_alpha(model, hist, cands, w_cls)
        sp = mixture_samples(model, test_bank, cands, w_pool, [i]).cpu().numpy()
        sc_ = mixture_samples(model, test_bank, cands, w_cls, [i]).cpu().numpy()
        preds["ours_gb"][i] = sp[0]; preds["ours_gb_cal"][i] = inflate(sp, a_pool)[0]
        preds["ours_gb_cls"][i] = sc_[0]; preds["ours_gb_cls_cal"][i] = inflate(sc_, a_cls)[0]
        log.append(dict(pair=pair_id(p), n_hist_km=len(ok_km), n_hist_real=len(ok_pool),
                        n_hist_IO=int((grp == "IO").sum()), alpha_pool=a_pool, alpha_cls=a_cls, alpha_noIO=a_non, n_real_evidence=len(ok_pool),
                        lam_pool=np.round(cands[w_pool.argmax()], 2).tolist(), lam_cls=np.round(cands[w_cls.argmax()], 2).tolist()))
    print(pd.DataFrame(log).to_string())
    from evaluate import collect, summarize
    ids = [pair_id(p) for p in pairs]
    taus = np.array([p["tau"] for p in pairs]); truth = np.array([p["truth"] for p in pairs]); sds = np.array([p["sd"] for p in pairs])
    rows = []
    for name, sm in preds.items():
        rows += [r for r in collect(ids, taus, truth, sm, ROOT / "results/r_real", name, sds) if r["method"] == name]
    for d in ("r_real", "sx_real", "pfn_real"):
        rows += collect(ids, taus, truth, None, ROOT / f"results/{d}", "x", sds)
    rr = pd.DataFrame(rows)
    sdm = {pair_id(p): p["sd"] for p in pairs}
    rr["sd_c"] = rr.id.map(lambda i: sdm[i][0]); rr["sd_t"] = rr.id.map(lambda i: sdm[i][1])
    tag = Path(mp).parent.name + ("" if TRIAL_SET == "main" else f"_{TRIAL_SET}")   # sensitivity runs do not overwrite the main results
    pd.DataFrame([dict(id=pair_id(p), trial=p["trial"], drug_class=p["drug_class"], cancer=p["cancer"],
                       early_cut=p["early_cut"], late_cut=p["late_cut"], year_early=p["year_early"], tau=p["tau"],
                       fu_early=p["fu_early"], ratio=p["tau"] / p["fu_early"], qc=p["qc"]) for p in pairs]
                 ).to_csv(ROOT / f"results/real_pairs_{tag}_meta.csv", index=False)
    rr.to_csv(ROOT / f"results/real_pairs_{tag}_rows.csv", index=False)
    pd.DataFrame(log).to_csv(ROOT / f"results/real_pairs_{tag}_log.csv", index=False)
    print(summarize(rows).round(3).to_string())
    pv = rr.pivot_table(index="id", columns="method", values="d_est").round(2)
    pv["TRUTH"] = rr.groupby("id").d_true.first().round(2)
    print(pv.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "export":
        cv = pd.read_csv(ROOT / "data/real/curves.csv")
        pairs, _ = build_items(cv, np.random.default_rng(0)); export_baseline_inputs(pairs); print(len(pairs), "exported")
    else:
        main(*sys.argv[1:])
