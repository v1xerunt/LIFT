"""Calibration of LIFT's intervals.

1 2,000 new simulated trials (seed 20261227): coverage and width of the 50/80/95% intervals of the RMST gain and of both arms' survival
  at 2, 5, 10, 20 years (main setting), overall and by extrapolation multiple.
2 Widening factor for the gain learned on simulated trials only: 95% quantile regression of log(|truth - median| / distance to the
  95% limit) on log(extrapolation multiple), fitted on 1,000 trials, checked on the other 1,000, then applied unchanged to the 126
  real pairs (before the observation-noise widening). Nothing is tuned on the real pairs.
3 Why real intervals cover ~100%: simulated LATER data cuts of the same patients, evaluated with the same observation-noise widening.
python src/calibration.py -> results/calibration_sim.csv, results/calibration_real.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from scipy.optimize import linprog
from eval_common import ROOT, LIFT, Boot, ci, decision_metrics, load_rows
from sim_trials import coverage, cum_rmst, draw, lift_S, long_table, quantiles, targets
from eb import load, main_S
from run_real import bank_of, build_items, pair_id

MONTHS = (24, 60, 120, 240); MULT = (1.15, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0)


def quantreg(x, y, q):
    """linear quantile regression y ~ b0 + b1 x by linear programming."""
    n = len(y); X = np.column_stack([np.ones(n), x]); from scipy.sparse import csr_matrix, eye, hstack
    A = hstack([csr_matrix(X), csr_matrix(-X), eye(n), -eye(n)], format="csr"); c = np.r_[np.zeros(4), np.full(n, q), np.full(n, 1 - q)]
    r = linprog(c, A_eq=A, b_eq=y, bounds=(0, None), method="highs"); return r.x[:2] - r.x[2:4]


def gain_at(S, h):
    """gain samples (B, M) at a horizon h (B,) in months (fractional), S (B, M, 2, 241)."""
    R = cum_rmst(S); g = R[:, :, 1] - R[:, :, 0]; k = np.floor(h).astype(int).clip(0, 239); w = torch.tensor(h - k, dtype=g.dtype)[:, None]
    i = torch.arange(len(h)); return g[i, :, k] * (1 - w) + g[i, :, k + 1] * w


def greenwood_rmst(lt, tau):
    """sampling SD of the KM RMST up to tau (B,) from monthly life tables lt (B, 120, 3); step areas as realdata.rmst_var_km."""
    ar, ev, ce = lt[..., 0], lt[..., 1], lt[..., 2]; r = np.maximum(ar - ce / 2, 1); q = np.minimum(ev / r, 1); S = np.cumprod(1 - q, 1)
    t = np.arange(1, 121); L = np.clip(np.minimum(tau[:, None], t + 1) - t, 0, 1); A = np.cumsum((S * L)[:, ::-1], 1)[:, ::-1]
    v = np.where((r > ev) & (t[None] <= tau[:, None]), A ** 2 * ev / (r * np.maximum(r - ev, 1e-9)), 0); return np.sqrt(v.sum(1))


def main(B=2000):
    d = draw(B, seed=20261227); fu = d["maxfu"].cpu().numpy(); ac = d["all_cured"].cpu().numpy(); St = d["S"].cpu(); true = targets(St[:, None], MONTHS)[:, 0].numpy()
    print(f"1. {B} new simulated trials: follow-up median {np.median(fu):.0f} months (IQR {np.quantile(fu, .25):.0f}-{np.quantile(fu, .75):.0f}), deaths median {d['events'].median():.0f}; {ac.sum()} trials without excess mortality (gain exactly 0, counted as covered within 0.001)")
    model = load(ROOT / "runs/syn_v4/model.pt"); S = lift_S(model, d); t = long_table(quantiles(targets(S, MONTHS)), true, MONTHS, "LIFT", fu, dict(all_cured=ac, fu=fu))
    t["mult_bin"] = pd.cut(t.mult, [0, 1, 1.5, 2.5, 5, 99], labels=["inside follow-up", "1-1.5", "1.5-2.5", "2.5-5", ">5"]); out = []
    for lab, q in (("all trials", t), ("trials with excess mortality", t[~t.all_cured])):
        for (tg, mo, m), g in q.groupby(["target", "month", "method"], sort=False): out.append(dict(trials=lab, target=tg, month=mo, multiple="all", method=m, **coverage(g)))
        for (tg, mb, m), g in q.groupby(["target", "mult_bin", "method"], sort=False, observed=True): out.append(dict(trials=lab, target=tg, month="all four", multiple=mb, method=m, **coverage(g)))
    c = pd.DataFrame(out); c.to_csv(ROOT / "results/calibration_sim.csv", index=False)
    for lab in c.trials.unique():
        print(f"\n   [{lab}] coverage 50/80/95% (95% CI of the last), median 95% width")
        for (tg, mo, mb), g in c[c.trials == lab].groupby(["target", "month", "multiple"], sort=False):
            k = 1 if tg == "gain" else 100; g = g.set_index("method"); f = lambda r: f"{r.cov50:.2f}/{r.cov80:.2f}/{r.cov95:.3f} ({r.cov95_lo:.2f}-{r.cov95_hi:.2f}), {k * r.width95:.1f}"
            print(f"     {tg:15s} {str(mo) + ' mo' if mb == 'all' else 'multiple ' + str(mb):26s} n={g.n.iloc[0]:4d}: " + f(g.loc["LIFT"]))

    print("\n2. Widening factor learned on simulated trials only (gain)")
    tab = []
    for r in MULT:
        h = fu * r; ok = (h <= 240) & ~ac; g = gain_at(S[ok], h[ok]); tg = gain_at(St[ok][:, None], h[ok])[:, 0].numpy(); q = np.quantile(g.numpy(), [.025, .5, .975], axis=1)
        tab.append(pd.DataFrame(dict(trial=np.where(ok)[0], mult=r, true=tg, med=q[1], lo=q[0], hi=q[2])))
    z = pd.concat(tab, ignore_index=True); up = z.true >= z.med; z["z"] = (z.true - z.med).abs() / np.where(up, z.hi - z.med, z.med - z.lo).clip(1e-3); tr, te = z[z.trial < B // 2], z[z.trial >= B // 2]
    b0, b1 = quantreg(np.log(tr.mult.values), np.log(tr.z.values.clip(1e-4)), 0.95); fac = lambda r: np.exp(b0 + b1 * np.log(r))
    bt = np.random.default_rng(0); draws = []
    for _ in range(200):
        i = bt.integers(0, B // 2, B // 2); w = tr.set_index("trial").loc[np.intersect1d(i, tr.trial.unique())].reset_index(); draws.append(quantreg(np.log(w.mult.values), np.log(w.z.values.clip(1e-4)), 0.95))
    dr = np.array(draws); fc = lambda r: np.nanpercentile(np.exp(dr[:, 0] + dr[:, 1] * np.log(r)), [2.5, 97.5])
    print("   factor = " + f"{np.exp(b0):.3f} x multiple^{b1:+.3f}; " + ", ".join(f"at {r:g}x {fac(r):.2f} ({fc(r)[0]:.2f}-{fc(r)[1]:.2f})" for r in (1.25, 1.5, 2, 3, 4)) + f"  [{tr.trial.nunique()} trials]")
    print("   simulated coverage of the 95% interval, before -> after widening: training trials | held-out trials")
    for r in MULT:
        cv = lambda q, f: ((q.med - f * (q.med - q.lo) <= q.true) & (q.true <= q.med + f * (q.hi - q.med))).mean(); a, b = tr[tr.mult == r], te[te.mult == r]
        print(f"      {r:4g}x: {cv(a, 1):.3f} -> {cv(a, fac(r)):.3f} (n={len(a)}) | {cv(b, 1):.3f} -> {cv(b, fac(r)):.3f} (n={len(b)}); median width {(b.hi - b.lo).median():.1f} -> {(fac(r) * (b.hi - b.lo)).median():.1f}")

    # ---------------- 3 simulated later cuts with the real-data scoring rule
    t2 = np.minimum(d["tau2"].cpu().numpy(), 119.0); ok = (t2 > fu + 6) & ~ac; km = d["km2"].cpu()[ok]; h = t2[ok]; lt2 = d["lt_late"].cpu().numpy()[ok]
    obs = gain_at(km[:, None], h)[:, 0].numpy(); tg = gain_at(St[ok][:, None], h)[:, 0].numpy(); sd = np.hypot(greenwood_rmst(lt2[:, 0], h), greenwood_rmst(lt2[:, 1], h))
    g = np.quantile(gain_at(S[ok], h).numpy(), [.025, .5, .975], axis=1); z95 = 1.96 * sd; lo, hi = g[1] - np.hypot(g[1] - g[0], z95), g[1] + np.hypot(g[2] - g[1], z95); f = fac(h / fu[ok])
    cvr = lambda a, b, y: f"{((a <= y) & (y <= b)).mean():.3f}"
    print(f"\n3. Simulated later data cuts of the same patients ({ok.sum()} trials with at least 6 months more follow-up, horizon median {np.median(h):.0f} months, multiple median {np.median(h / fu[ok]):.2f}); coverage of LIFT's 95% interval")
    print(f"   true gain, interval as predicted: {cvr(g[0], g[2], tg)}; OBSERVED later-cut gain, interval as predicted: {cvr(g[0], g[2], obs)}; observed gain, interval widened by the sampling SD (rule used for the real pairs): {cvr(lo, hi, obs)}")
    e_obs = obs - g[1]; print(f"   sampling SD of the observed gain, median {np.median(sd):.2f} months; correlation of its sampling error (observed - true) with LIFT's error (LIFT - true): {np.corrcoef(obs - tg, g[1] - tg)[0, 1]:+.2f} -> the later cut contains the patients LIFT has already seen, so adding the full sampling variance double counts")

    # ---------------- 2b real pairs
    rows, meta = load_rows(); pairs, _ = build_items(pd.read_csv(ROOT / "data/real/curves.csv"), np.random.default_rng(0)); ids = [pair_id(p) for p in pairs]; assert ids == list(meta.id)
    Sr = main_S(model, bank_of(pairs), M=400, seed=0).cpu(); tau = np.array([p["tau"] for p in pairs]); q = np.quantile(gain_at(Sr, tau).numpy(), [.025, .5, .975], axis=1); L = rows[rows.method == LIFT].set_index("id").loc[ids]
    assert np.abs(q[1] - L.d_est).max() < 1e-3
    sdr = np.hypot(L.sd_c, L.sd_t).values; ratio = meta.ratio.values; F = fac(ratio); b = Boot(meta.trial.values); R = []
    print(f"\n2b. The same factor applied unchanged to the {len(ids)} real pairs (factor median {np.median(F):.2f}, range {F.min():.2f}-{F.max():.2f}); intervals then widened by the sampling SD as always")
    res = {}
    for lab, k in (("as reported", np.ones_like(F)), ("with the simulated widening factor", F)):
        # interval widened by the sampling SD, vectorised evaluate.widen
        lo, hi = q[1] - np.hypot(k * (q[1] - q[0]), 1.96 * sdr), q[1] + np.hypot(k * (q[2] - q[1]), 1.96 * sdr); res[lab] = decision_metrics(b, q[1], lo, hi, L.d_true.values)
        raw = ((q[1] - k * (q[1] - q[0]) <= L.d_true) & (L.d_true <= q[1] + k * (q[2] - q[1]))).astype(float).values; rw = (k * (q[2] - q[0])); res[lab]["coverage_95_without_noise_widening"] = (raw.mean(), b.mean(raw)); res[lab]["median_width_95_without_noise_widening"] = (np.median(rw), b.median(rw))
    for m in ("coverage_50", "coverage_80", "coverage_95", "median_width_95", "coverage_95_without_noise_widening", "median_width_95_without_noise_widening", "brier_ge3mo", "brier_ge6mo", "brier_skill_ge3mo", "brier_skill_ge6mo"):
        a, c = res["as reported"][m], res["with the simulated widening factor"][m]; f3 = lambda v: f"{v[0]:.3f} ({ci(v[1])[0]:.3f} to {ci(v[1])[1]:.3f})"; dl, dh = ci(c[1] - a[1])
        print(f"      {m:40s} {f3(a)} -> {f3(c)}; difference {c[0] - a[0]:+.3f} ({dl:+.3f} to {dh:+.3f})")
        for lab in res: v = res[lab][m]; R.append(dict(version=lab, metric=m, estimate=v[0], ci_lo=ci(v[1])[0], ci_hi=ci(v[1])[1], n_pairs=len(ids), n_trials=meta.trial.nunique()))
    R += [dict(version="factor", metric=f"widening factor at multiple {r}", estimate=fac(r), ci_lo=fc(r)[0], ci_hi=fc(r)[1], n_trials=tr.trial.nunique()) for r in (1.25, 1.5, 2, 3, 4)]
    pd.DataFrame(R).to_csv(ROOT / "results/calibration_real.csv", index=False)


if __name__ == "__main__":
    main()
