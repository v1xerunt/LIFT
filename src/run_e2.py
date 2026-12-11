"""E2 with lambda-conditioned models: unknown-lambda (marginal prior) vs empirical-Bayes lambda
fitted on held-out-trial folds (grouped by ClinicalTrial), vs R baselines.

python src/run_e2.py runs/syn_v2/model.pt [tag]
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from realdata import trial_inputs, km_grid, rmst_np, rmst_var_km
from eb import load, Bank, samples, main_samples, fit_lambda, score_matrix, lam_candidates, posterior_weights, mixture_samples, score
from evaluate import collect, summarize


# typical trial demographics (median age, male fraction) per cancer, used only when E2_DEMO is set
DEMO = {"Breast": (55.0, 0.0), "Prostate": (70.0, 1.0), "Lung": (63.0, 0.65), "Colorectal": (62.0, 0.6), "Lung/Colorectal": (63.0, 0.6)}


def e2_bank(tag="e2_f50"):
    base = ROOT / "data/proc" / tag
    meta = pd.read_csv(base / "meta.csv")
    meta = meta[meta.endpoint.isin(["OS"]) & (meta.tau_truth >= 12) & (meta.events_early >= 20)].reset_index(drop=True)
    items, truth, taus, sds = [], [], [], []
    for _, r in meta.iterrows():
        df = pd.read_csv(base / "early" / f"{r.id}.csv")
        full = pd.read_csv(base / "early" / f"{r.id}_full.csv")
        tau = min(r.tau_truth, 240.0)
        grid = np.arange(241.0)
        truth.append([rmst_np(km_grid(full.time.values[full.arm == a], full.event.values[full.arm == a], grid), tau) for a in (0, 1)])
        sds.append([np.sqrt(rmst_var_km(full.time.values[full.arm == a], full.event.values[full.arm == a], tau)) for a in (0, 1)])
        if os.environ.get("E2_DEMO"):        # cancer-specific demographics + ONS life tables (KMDATA has no age/sex)
            age, male = DEMO.get(r.cancer, (63.0, 0.6))
            items.append(trial_inputs(df, age=age, male_frac=male))
        else:
            items.append(trial_inputs(df))
        taus.append(tau)
    bank = Bank(items, truth, taus); bank.sds = np.array(sds)
    return meta, bank


def main(mp, tag="e2_f50", k=5, seed=0):
    meta, bank = e2_bank(tag)
    model = load(mp)
    ids = [i.replace("_", "-") for i in meta.id]
    taus = bank.taus.cpu().numpy(); truth = bank.truth.cpu().numpy()
    s_unk = main_samples(model, bank, M=400).cpu().numpy()        # main setting (trial-specific effect prior)
    torch.manual_seed(0)
    s_unif = samples(model, bank, None, M=400).cpu().numpy()      # previous main setting (lambda unknown)
    # grouped k-fold EB
    trials = meta.trial.astype(str).values
    ut = np.unique(trials); rng = np.random.default_rng(seed); rng.shuffle(ut)
    fold = {t: i % k for i, t in enumerate(ut)}
    fid = np.array([fold[t] for t in trials])
    s_eb = np.zeros_like(s_unk); lams = []
    for f in range(k):
        tr = np.where(fid != f)[0]; te = np.where(fid == f)[0]
        lam, v, v0 = fit_lambda(model, bank, idx=tr)
        lams.append(lam); print(f"fold {f}: train score EB {v:.4f} vs unknown {v0:.4f}; lam={np.round(lam, 2)}", flush=True)
        torch.manual_seed(0)
        s_eb[te] = samples(model, bank, lam, M=400, idx=torch.as_tensor(te, device="cuda")).cpu().numpy()
    # generalised-Bayes posterior over lambda (score matrix computed once, re-weighted per fold)
    cands = lam_candidates(512, seed=seed, refine_from=np.array(lams), n_local=128)
    S = score_matrix(model, bank, cands)
    np.save(ROOT / f"results/{tag}_{Path(mp).parent.name}_S.npy", S); np.save(ROOT / f"results/{tag}_{Path(mp).parent.name}_cands.npy", cands)
    # dispersion recalibration alpha (learned on training folds): x' = med + alpha (x - med)
    def inflate(x, a):
        med = np.median(x, 1, keepdims=True); return med + a * (x - med)
    ALPHAS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
    s_gba = np.zeros_like(s_unk); alphas = []
    for f in range(k):
        tr = np.where(fid != f)[0]; te = np.where(fid == f)[0]
        pw = posterior_weights(S, tr, w=1.0)
        s_tr = mixture_samples(model, bank, cands, pw, tr, M=200).cpu().numpy()
        # alpha scales epistemic spread only; observation noise (Greenwood SD of the later KM) is added on top
        noise = np.random.default_rng(f).normal(size=s_tr.shape) * bank.sds[tr][:, None, :]
        sc = [score(torch.tensor(inflate(s_tr, a) + noise, device="cuda", dtype=torch.float32), bank.truth[tr], bank.taus[tr]).mean().item() for a in ALPHAS]
        a_best = ALPHAS[int(np.argmin(sc))]; alphas.append(a_best)
        s_gba[te] = inflate(mixture_samples(model, bank, cands, pw, te).cpu().numpy(), a_best)
    print("alpha per fold:", alphas, flush=True)
    s_gb = {}
    for wgt in (0.3, 1.0, 3.0):
        s_gb[wgt] = np.zeros_like(s_unk)
        for f in range(k):
            tr = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            pw = posterior_weights(S, tr, w=wgt)
            s_gb[wgt][te] = mixture_samples(model, bank, cands, pw, te).cpu().numpy()
        print(f"w={wgt}: ESS of last fold posterior = {1 / (pw ** 2).sum():.1f}", flush=True)
    rows = []
    for noise in (False, True):
        sd = bank.sds if noise else None
        rr = collect(ids, taus, truth, s_unk, ROOT / f"results/r_{tag}", "ours_unk", sd)
        rr += [r for r in collect(ids, taus, truth, s_unif, ROOT / f"results/r_{tag}", "ours_unif", sd) if r["method"] == "ours_unif"]
        rr += collect(ids, taus, truth, None, ROOT / f"results/sx_{tag}", "x", sd)
        rr += collect(ids, taus, truth, None, ROOT / f"results/pfn_{tag}", "x", sd)
        rr += [r for r in collect(ids, taus, truth, s_eb, ROOT / f"results/r_{tag}", "ours_eb", sd) if r["method"] == "ours_eb"]
        rr += [r for r in collect(ids, taus, truth, s_gba, ROOT / f"results/r_{tag}", "ours_gb_cal", sd) if r["method"] == "ours_gb_cal"]
        for wgt, sg in s_gb.items():
            rr += [r for r in collect(ids, taus, truth, sg, ROOT / f"results/r_{tag}", f"ours_gb{wgt}", sd) if r["method"] == f"ours_gb{wgt}"]
        for r in rr: r["obs_noise"] = noise
        rows += rr
        print("== observation noise added:", noise)
        print(summarize(rr).round(3).to_string())
    s = summarize([r for r in rows if r["obs_noise"]])
    name = Path(mp).parent.name + ("_demo" if os.environ.get("E2_DEMO") else "")
    pd.DataFrame(rows).to_csv(ROOT / f"results/{tag}_{name}_rows.csv", index=False)
    s.to_csv(ROOT / f"results/{tag}_{name}_summary.csv")
    np.save(ROOT / f"results/{tag}_{name}_lams.npy", np.array(lams))


if __name__ == "__main__":
    main(*sys.argv[1:])
