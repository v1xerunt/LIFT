"""Forecast accuracy by tumour type, and whether supplying the tumour type improves the forecasts.

LIFT sees only the two arms' early curves (life tables), background mortality and N; not the cancer type or drug class.
A.  Accuracy of LIFT (main setting, eb.main_samples) by disease group on E3 (real early->late pairs) and E2 (KMDATA),
    against the baselines; trial-level permutation tests of whether the error depends on the disease.
B1. Additive disease correction of the errors: shift each prediction by its disease's mean signed error
    (in-sample = upper bound for any disease-specific offset; leave-one-trial-out = what could be learned).
B2. Disease-informed hyperprior (the closest no-retraining analogue of giving the model the disease): the posterior
    over the five mechanism dimensions of lambda (cure, response shift, waning, delayed onset, scale) is learned from
    OTHER trials of the same disease (power prior kappa on other diseases); the effect dimension stays centred on the
    trial's own early HR as in the main setting. Compared with the same machinery on all other trials pooled (kappa=1)
    and with the main setting (no history). Leave-one-trial-out, no publication-date restriction (favourable to borrowing).
Disease groups: src/disease_map.py.  Output: results/disease_eval.txt (stdout), results/disease_b2_e3.csv,
results/disease_b2_landmark.csv, results/disease_b2_e2.csv.
E2_DEMO=1 python src/disease_eval.py   (E2_DEMO as for the reported E2 results)
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from disease_map import disease, setting
from run_real import build_items, bank_of, pair_id
from run_e2 import e2_bank
from realdata import km_grid
from eb import load, self_lams, samples, score, lam_candidates, HR_LO, HR_HI, HR_DIM
from model import rmst
import evaluate
from evaluate import collect
BASE0 = list(evaluate.BASE)

NB, NP = 2000, 10000
K, MPER = 100, 4
KAPPAS = (0.3, 0.0)


# ----------------------------------------------------------------------------- helpers
def boot_idx(trials, B=NB, seed=0):
    g = np.random.default_rng(seed); u = pd.unique(trials); pos = {t: np.where(trials == t)[0] for t in u}
    return [np.concatenate([pos[t] for t in g.choice(u, len(u))]) for _ in range(B)]


def ci(vals):
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)


def fmt(x, lo, hi, p=2, pct=False):
    if pct: return f"{x:.0%} ({lo:.0%} to {hi:.0%})"
    return f"{x:.{p}f} ({lo:.{p}f} to {hi:.{p}f})"


def perm_test(trial, grp, v, B=NP, seed=1):
    """between-disease sum of squares of trial-level means; disease labels permuted across trials."""
    t = pd.DataFrame(dict(trial=trial, g=grp, v=v)).dropna().groupby("trial").agg(v=("v", "mean"), g=("g", "first"))
    x = t.v.values; g = pd.factorize(t.g)[0]
    def stat(gg):
        n = np.bincount(gg); m = np.bincount(gg, x) / n
        return (n * (m - x.mean()) ** 2).sum()
    s0 = stat(g); r = np.random.default_rng(seed)
    p = (1 + sum(stat(r.permutation(g)) >= s0 for _ in range(B))) / (B + 1)
    return p, len(t)


def perm_test_adj(trial, grp, v, X, B=NP, seed=1):
    """as perm_test, on trial-level residuals of v after OLS on covariates X (n, k), e.g. log extrapolation multiple
    and size of the true benefit: does the disease matter beyond how hard the extrapolation is?"""
    d = pd.DataFrame(np.column_stack([v, X]), columns=["v"] + [f"x{j}" for j in range(X.shape[1])])
    d["trial"] = np.asarray(trial); d["g"] = np.asarray(grp); d = d.dropna()
    t = d.groupby("trial").agg({**{c: "mean" for c in d.columns if c not in ("trial", "g")}, "g": "first"})
    A = np.column_stack([np.ones(len(t))] + [t[f"x{j}"].values for j in range(X.shape[1])])
    beta = np.linalg.lstsq(A, t.v.values, rcond=None)[0]
    return perm_test(t.index.values, t.g.values, t.v.values - A @ beta, B=B, seed=seed)


def by_group(df, grp, lift, comps, label, unit="mo"):
    """per-group LIFT MAE / bias and relative reduction vs comparators (trial-cluster bootstrap)."""
    print(f"\n   {label}: rows = {unit} error; MAE (95% CI) | bias | reduction of LIFT vs comparator (95% CI)")
    for g, d in sorted(df.groupby(grp), key=lambda kv: -len(kv[1])):
        tr = d.trial.values; I = boot_idx(tr)
        a = d[lift].values
        mae = np.abs(a).mean(); m_ci = ci([np.abs(a[i]).mean() for i in I])
        bias = a.mean(); b_ci = ci([a[i].mean() for i in I])
        s = f"   {g:20s} n={len(d):3d} trials={d.trial.nunique():2d} | LIFT {fmt(mae, *m_ci)} | bias {fmt(bias, *b_ci)}"
        for c in comps:
            ok = d[c].notna().values; b = d[c].values
            if ok.sum() == 0: continue
            red = 1 - np.abs(a[ok]).mean() / np.abs(b[ok]).mean()
            rc = ci([1 - np.abs(a[i][ok[i]]).mean() / np.abs(b[i][ok[i]]).mean() for i in I])
            s += f" | {c} {np.abs(b[ok]).mean():.2f}, {fmt(red, *rc, pct=True)}"
        print(s)


def additive(df, col, grp="dis"):
    """MAE raw / after in-sample disease shift / after leave-one-trial-out disease shift; CI of LOO - raw.
    Also the disease-agnostic control: leave-one-trial-out shift by the mean error of ALL other trials."""
    t = df.groupby([grp, "trial"])[col].mean().reset_index()
    sh_in = df[grp].map(t.groupby(grp)[col].mean())
    sh_loo = np.array([t[(t[grp] == g) & (t.trial != tr)][col].mean() if ((t[grp] == g) & (t.trial != tr)).any() else 0.0
                       for g, tr in zip(df[grp], df.trial)])
    tg = df.groupby("trial")[col].mean()
    sh_glob = np.array([tg.drop(tr).mean() for tr in df.trial])
    e = df[col].values; e_in = e - sh_in.values; e_loo = e - sh_loo; e_glob = e - sh_glob
    I = boot_idx(df.trial.values)
    d = np.abs(e_loo).mean() - np.abs(e).mean(); dc = ci([np.abs(e_loo[i]).mean() - np.abs(e[i]).mean() for i in I])
    dg = np.abs(e_loo).mean() - np.abs(e_glob).mean(); dgc = ci([np.abs(e_loo[i]).mean() - np.abs(e_glob[i]).mean() for i in I])
    return np.abs(e).mean(), np.abs(e_in).mean(), np.abs(e_loo).mean(), d, dc, np.abs(e_glob).mean(), dg, dgc


def landmark_targets(pairs, S, label):
    """same rule as landmark_e3.py: landmarks beyond the early follow-up with enough patients at risk in the later cut."""
    rows = []
    for i, p in enumerate(pairs):
        for arm in (0, 1):
            d = p["late"][arm]; n = len(d); fu = p["df"][p["df"].arm == arm].time.max()
            for lab, L in (("24", 24.0), ("36", 36.0), ("60", 60.0), ("tau", float(np.floor(p["tau"])))):
                if L <= fu or (d.time.values >= L).sum() < max(10, 0.05 * n): continue
                obs = float(km_grid(d.time.values, d.event.values, np.array([L]))[0]); s = S[i, :, arm, int(L)]
                rows.append(dict(id=pair_id(p), trial=p["trial"], dis=disease(p["cancer"]), arm=arm, landmark=lab, variant=label,
                                 err=100 * (np.median(s) - obs), cover=float(np.quantile(s, .025) <= obs <= np.quantile(s, .975))))
    return rows


# ----------------------------------------------------------------------------- B2 machinery
def hr_unit(lh):
    x = np.where(np.isfinite(lh), lh, 0.5 * (HR_LO + HR_HI))
    return (np.clip(x, HR_LO, HR_HI) - HR_LO) / (HR_HI - HR_LO)


@torch.no_grad()
def score_matrix_self(model, bank, cands, M=96, seed=1):
    """(n_cand, B) CRPS scores of historical items; effect dimension fixed at each item's own early HR."""
    u = hr_unit(bank.lh); out = []
    for c in cands:
        lam = np.tile(c, (bank.B, 1)); lam[:, HR_DIM] = u
        torch.manual_seed(seed)
        out.append(score(samples(model, bank, lam, M=M), bank.truth, bank.taus).cpu().numpy())
    return np.stack(out)


def post_w(S, hist, same, kappa):
    tot = S[:, hist & same].sum(1) + kappa * S[:, hist & ~same].sum(1)
    p = np.exp(-(tot - tot.min())); return p / p.sum()


@torch.no_grad()
def predict(model, bank, cands, W=None, seed=0):
    """K x MPER samples per item. W None = main setting (identical to eb.main_samples); else (B, n_cand) weights:
    mechanism dims drawn from each item's lambda posterior, effect dim self-centred."""
    lams = self_lams(bank.lh, K, seed)
    if W is not None:
        g = np.random.default_rng(seed + 7)
        for i in range(bank.B):
            lams[:, i, :HR_DIM] = cands[g.choice(len(cands), size=K, p=W[i]), :HR_DIM]
    S = []
    for k in range(K):
        torch.manual_seed(seed * 1000 + k)
        S.append(model(bank.f, bank.pad, bank.meta(lams[k]), bank.Sbg, M=MPER))
    S = torch.cat(S, 1)
    return S.cpu().numpy(), rmst(S, bank.taus).cpu().numpy()


def drmst_rows(ids, taus, truth, sds, R, res_dir, name):
    return [r for r in collect(ids, taus, truth, R, res_dir, name, sds) if r["method"] == name]


def compare(rows, ref, label, extra=None):
    d = pd.DataFrame(rows); d["e"] = d.d_est - d.d_true; d["cov"] = (d.d_lo <= d.d_true) & (d.d_true <= d.d_hi)
    W = d.pivot_table(index=["id", "trial"], columns="method", values="e").reset_index()
    I = boot_idx(W.trial.values)
    print(f"\n   {label}: dRMST MAE | bias | coverage | median 95% width | difference in MAE vs {ref} (95% CI)")
    for m in d.method.unique():
        x = d[d.method == m]; a = W[m].values; r = W[ref].values
        diff = np.abs(a).mean() - np.abs(r).mean(); dc = ci([np.abs(a[i]).mean() - np.abs(r[i]).mean() for i in I])
        print(f"      {m:16s} {np.abs(x.e).mean():.3f} | {x.e.mean():+.2f} | {x['cov'].mean():.2f} | {(x.d_hi - x.d_lo).median():.1f}"
              + ("" if m == ref else f" | {diff:+.3f} ({dc[0]:+.3f} to {dc[1]:+.3f})"))
    if extra is not None:
        W["dis"] = W.id.map(extra)
        print(f"      by disease (MAE): " + "; ".join(
            f"{g} n={len(x)}: " + "/".join(f"{np.abs(x[m]).mean():.2f}" for m in d.method.unique())
            for g, x in sorted(W.groupby("dis"), key=lambda kv: -len(kv[1]))) + f"   [{'/'.join(d.method.unique())}]")
    return d


# ----------------------------------------------------------------------------- main
def main():
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    pairs, evid = build_items(cv, np.random.default_rng(0))
    meta = pd.read_csv(ROOT / "results/real_pairs_syn_v4_meta.csv")
    dis_of = dict(zip(meta.id, meta.cancer.map(disease))); set_of = dict(zip(meta.id, meta.cancer.map(setting)))

    # ---------------- A. E3 dRMST by disease
    rows = pd.read_csv(ROOT / "results/real_pairs_syn_v4_rows.csv")
    ours = rows[rows.method == "ours_unk"].set_index("id").loc[meta.id]
    evaluate.BASE = ["sxj_vague"]
    jr = collect(list(meta.id), ours.tau.values, ours[["c_true", "t_true"]].values, None, ROOT / "results/joint_real", "x",
                 ours[["sd_c", "sd_t"]].values)
    rows = pd.concat([rows, pd.DataFrame(jr)]); rows["e"] = rows.d_est - rows.d_true
    W = rows.pivot_table(index="id", columns="method", values="e").reindex(meta.id)
    W = W.rename(columns={"ours_unk": "LIFT"}).reset_index()
    W["trial"] = W.id.map(dict(zip(meta.id, meta.trial))); W["dis"] = W.id.map(dis_of); W["setting"] = W.id.map(set_of)
    comps = ["survextrap", "sxj_vague", "std_avg", "spline_rel_aic"]
    print(f"E3: {len(W)} pairs / {W.trial.nunique()} trials. Disease groups (src/disease_map.py): "
          + ", ".join(f"{g} {len(d)}/{d.trial.nunique()}" for g, d in sorted(W.groupby("dis"), key=lambda kv: -len(kv[1]))) + " (pairs/trials)")
    print("\nA. Accuracy by disease group (sxj_vague = survextrap joint two-arm fit)")
    by_group(W, "dis", "LIFT", comps, "E3 dRMST by disease")
    by_group(W, "setting", "LIFT", comps, "E3 dRMST by setting")
    gain = rows[rows.method == "ours_unk"].set_index("id").d_true.abs()
    print("\n   relative error by disease: sum |error| / sum |true gain| (E3 dRMST); median true gain (months)")
    for g, d in sorted(W.groupby("dis"), key=lambda kv: -len(kv[1])):
        gs = gain.reindex(d.id).values
        print(f"   {g:12s} n={len(d):3d} median gain {np.median(gs):5.1f} | " + " | ".join(
            f"{c} {np.nansum(np.abs(d[c].values)) / gs[d[c].notna().values].sum():.2f}" for c in ["LIFT"] + comps))
    print("\n   heterogeneity across diseases, trial-level permutation test (p):")
    for c in ["LIFT"] + comps:
        pa, nt = perm_test(W.trial, W.dis, W[c].abs()); ps, _ = perm_test(W.trial, W.dis, W[c])
        print(f"      {c:15s} |error| p={pa:.3f}   signed error p={ps:.3f}   ({nt} trials)")
    for c in ("survextrap", "sxj_vague", "std_avg"):
        p, _ = perm_test(W.trial, W.dis, W.LIFT.abs() - W[c].abs())
        print(f"      LIFT advantage over {c:10s} (|e_LIFT| - |e_comp|) p={p:.3f}")
    W["lratio"] = np.log(W.id.map(dict(zip(meta.id, meta.ratio)))); W["gain"] = (rows[rows.method == "ours_unk"].set_index("id").d_true.abs()).reindex(W.id).values
    X = W[["lratio", "gain"]].values
    print("   adjusted for log extrapolation multiple (tau / early follow-up) and size of the true gain, trial-level permutation (p):")
    for c in ["LIFT"] + comps:
        pa, _ = perm_test_adj(W.trial, W.dis, W[c].abs(), X); ps, _ = perm_test_adj(W.trial, W.dis, W[c], X)
        print(f"      {c:15s} |error| p={pa:.3f}   signed error p={ps:.3f}")

    # arm-level landmarks (461 targets common to all methods)
    Lm = pd.read_csv(ROOT / "results/joint_landmark.csv"); Lm["dis"] = Lm.id.map(dis_of); Lm["setting"] = Lm.id.map(set_of)
    cols = [c for c in Lm.columns if c.startswith("err_")]; Lm = Lm.dropna(subset=cols)
    Lm = Lm.rename(columns={"err_ours": "LIFT", "err_survextrap": "survextrap", "err_sxj_vague": "sxj_vague", "err_std_avg": "std_avg",
                            "err_spline_rel_aic": "spline_rel_aic"})
    by_group(Lm, "dis", "LIFT", comps, f"E3 arm-level landmark survival by disease ({len(Lm)} targets)", unit="pp")
    print("\n   heterogeneity across diseases (landmarks), trial-level permutation test (p):")
    for c in ["LIFT"] + comps:
        pa, nt = perm_test(Lm.trial, Lm.dis, Lm[c].abs()); ps, _ = perm_test(Lm.trial, Lm.dis, Lm[c])
        print(f"      {c:15s} |error| p={pa:.3f}   signed error p={ps:.3f}   ({nt} trials)")
    XL = np.column_stack([np.log(Lm.L / Lm.fu), Lm.obs])
    print("   adjusted for log extrapolation multiple (landmark / early follow-up) and observed survival, trial-level permutation (p):")
    for c in ["LIFT"] + comps:
        pa, _ = perm_test_adj(Lm.trial, Lm.dis, Lm[c].abs(), XL); ps, _ = perm_test_adj(Lm.trial, Lm.dis, Lm[c], XL)
        print(f"      {c:15s} |error| p={pa:.3f}   signed error p={ps:.3f}")

    # ---------------- A. E2 by disease
    model = load(ROOT / "runs/syn_v4/model.pt")
    km_meta, km_bank = e2_bank("e2_f50")
    e2_ids = [i.replace("_", "-") for i in km_meta.id]; e2_dis = dict(zip(e2_ids, km_meta.cancer.map(disease)))
    e2_tr = dict(zip(e2_ids, km_meta.trial.astype(str)))
    taus2 = km_bank.taus.cpu().numpy(); truth2 = km_bank.truth.cpu().numpy()
    evaluate.BASE = BASE0
    base2 = []
    for dname in ("r_e2_f50_demo", "sx_e2_f50_demo"):
        base2 += collect(e2_ids, taus2, truth2, None, ROOT / "results" / dname, "x", km_bank.sds)
    o2 = pd.read_csv(ROOT / "results/e2_f50_syn_v4_demo_rows.csv"); o2 = o2[(o2.obs_noise == True) & (o2.method == "ours_unk")]
    r2 = pd.concat([pd.DataFrame(base2), o2]); r2["e"] = r2.d_est - r2.d_true
    W2 = r2.pivot_table(index="id", columns="method", values="e").rename(columns={"ours_unk": "LIFT"}).reset_index()
    W2["trial"] = W2.id.map(e2_tr); W2["dis"] = W2.id.map(e2_dis)
    by_group(W2, "dis", "LIFT", ["survextrap", "spline_aic", "std_avg"], f"E2 (KMDATA) dRMST by disease ({len(W2)} curves)")
    print("\n   heterogeneity across diseases (E2), trial-level permutation test (p):")
    for c in ("LIFT", "survextrap", "spline_aic", "std_avg"):
        pa, nt = perm_test(W2.trial, W2.dis, W2[c].abs()); ps, _ = perm_test(W2.trial, W2.dis, W2[c])
        print(f"      {c:15s} |error| p={pa:.3f}   signed error p={ps:.3f}   ({nt} trials)")

    # ---------------- B1. additive disease correction
    print("\nB1. Additive disease correction: MAE raw | after in-sample disease shift (upper bound) | after leave-one-trial-out shift"
          " | LOO - raw (95% CI) || control: LOO shift by ALL other trials (no disease) | disease LOO - global LOO (95% CI)")
    for lab, df, c in (("E3 dRMST LIFT", W, "LIFT"), ("E3 dRMST survextrap", W, "survextrap"), ("E3 dRMST survextrap joint", W, "sxj_vague"),
                       ("E3 landmarks LIFT (pp)", Lm, "LIFT"), ("E3 landmarks survextrap (pp)", Lm, "survextrap"),
                       ("E2 dRMST LIFT", W2, "LIFT"), ("E2 dRMST survextrap", W2, "survextrap")):
        x = df.dropna(subset=[c])
        raw, ins, loo, d, dc, glob, dg, dgc = additive(x, c)
        print(f"   {lab:30s} {raw:.3f} | {ins:.3f} ({ins / raw - 1:+.0%}) | {loo:.3f} ({loo / raw - 1:+.0%}) | {d:+.3f} ({dc[0]:+.3f} to {dc[1]:+.3f})"
              f" || {glob:.3f} ({glob / raw - 1:+.0%}) | {dg:+.3f} ({dgc[0]:+.3f} to {dgc[1]:+.3f})")

    # ---------------- B2. disease-informed hyperprior
    print("\nB2. Disease-informed hyperprior (mechanism dims of lambda learned from other trials; effect dim self-centred)")
    cands = lam_candidates(512, seed=0)
    pool = pairs + evid
    pool_bank = bank_of(pool); test_bank = bank_of(pairs)
    S_pool = score_matrix_self(model, pool_bank, cands)
    p_tr = np.array([q["trial"] for q in pool]); p_dis = np.array([disease(q["cancer"]) for q in pool])
    Ws = {"pooled": [], **{f"disease_k{k}": [] for k in KAPPAS}}
    n_same = []
    for p in pairs:
        hist = p_tr != p["trial"]; same = p_dis == disease(p["cancer"]); n_same.append((hist & same).sum())
        Ws["pooled"].append(post_w(S_pool, hist, same, 1.0))
        for k in KAPPAS: Ws[f"disease_k{k}"].append(post_w(S_pool, hist, same, k))
    print(f"   E3: history = {len(pool)} items (126 pairs + {len(evid)} long-term evidence items), other trials only; "
          f"same-disease history items per test pair: median {int(np.median(n_same))} (min {min(n_same)})")
    ids = [pair_id(p) for p in pairs]; taus = np.array([p["tau"] for p in pairs]); truth = np.array([p["truth"] for p in pairs])
    sds = np.array([p["sd"] for p in pairs])
    evaluate.BASE = []
    rows_b2, lm_b2 = [], []
    for name, Wl in (("main", None),) + tuple((k, np.array(v)) for k, v in Ws.items()):
        S, R = predict(model, test_bank, cands, Wl)
        rows_b2 += drmst_rows(ids, taus, truth, sds, R, ROOT / "results/r_real", name)
        lm_b2 += landmark_targets(pairs, S, name)
        if Wl is not None:
            ent = np.exp(-(Wl * np.log(Wl + 1e-300)).sum(1))
            print(f"   {name}: effective number of lambda candidates per test pair, median {np.median(ent):.1f}")
    tmap = dict(zip(ids, [p["trial"] for p in pairs]))
    for r in rows_b2: r["trial"] = tmap[r["id"]]
    d3 = compare(rows_b2, "pooled", "E3", extra=dis_of)
    d3.to_csv(ROOT / "results/disease_b2_e3.csv", index=False)
    L2 = pd.DataFrame(lm_b2); L2.to_csv(ROOT / "results/disease_b2_landmark.csv", index=False)
    LW = L2.pivot_table(index=["id", "trial", "arm", "landmark"], columns="variant", values="err").reset_index()
    I = boot_idx(LW.trial.values)
    print(f"\n   E3 arm-level landmarks ({len(LW)} targets): MAE pp | bias | 95% coverage | difference vs pooled (95% CI)")
    for m in ("main", "pooled") + tuple(f"disease_k{k}" for k in KAPPAS):
        a = LW[m].values; r = LW["pooled"].values; cov = L2[L2.variant == m].cover.mean()
        dc = ci([np.abs(a[i]).mean() - np.abs(r[i]).mean() for i in I])
        print(f"      {m:16s} {np.abs(a).mean():.2f} | {a.mean():+.2f} | {cov:.2f}"
              + ("" if m == "pooled" else f" | {np.abs(a).mean() - np.abs(r).mean():+.2f} ({dc[0]:+.2f} to {dc[1]:+.2f})"))

    # E2: history = other E2 trials (KMDATA), disease = breast / lung / GI / prostate
    S_e2 = score_matrix_self(model, km_bank, cands)
    k_tr = km_meta.trial.astype(str).values; k_dis = km_meta.cancer.map(disease).values
    Ws2 = {"pooled": [], **{f"disease_k{k}": [] for k in KAPPAS}}
    for i in range(km_bank.B):
        hist = k_tr != k_tr[i]; same = k_dis == k_dis[i]
        Ws2["pooled"].append(post_w(S_e2, hist, same, 1.0))
        for k in KAPPAS: Ws2[f"disease_k{k}"].append(post_w(S_e2, hist, same, k))
    rows_e2 = []
    for name, Wl in (("main", None),) + tuple((k, np.array(v)) for k, v in Ws2.items()):
        _, R = predict(model, km_bank, cands, Wl)
        rows_e2 += drmst_rows(e2_ids, taus2, truth2, km_bank.sds, R, ROOT / "results/r_e2_f50_demo", name)
    for r in rows_e2: r["trial"] = e2_tr[r["id"]]
    d2 = compare(rows_e2, "pooled", f"E2 ({km_bank.B} curves, history = other KMDATA trials)", extra=e2_dis)
    d2.to_csv(ROOT / "results/disease_b2_e2.csv", index=False)


if __name__ == "__main__":
    main()
