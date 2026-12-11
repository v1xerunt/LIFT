"""E2 (KMDATA, e2_demo_compare set): LIFT main setting vs baselines and vs the previous main setting, trial-cluster bootstrap CI of the relative MAE reduction (2026-12-11)."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1]); sys.path.insert(0, ROOT + "/src")
import numpy as np, pandas as pd
from run_e2 import e2_bank
from evaluate import collect
meta, bank = e2_bank("e2_f50")
ids = [i.replace("_", "-") for i in meta.id]; tr = dict(zip(ids, meta.trial.astype(str)))
taus = bank.taus.cpu().numpy(); truth = bank.truth.cpu().numpy()
base = []
for d in ("r_e2_f50_demo", "sx_e2_f50_demo", "pfn_e2_f50"):
    base += collect(ids, taus, truth, None, f"{ROOT}/results/{d}", "x", bank.sds)
base = pd.DataFrame(base)
for lab, f in (("OLD", f"{ROOT}/results/_pre_selfprior_20261211/e2_f50_syn_v4_demo_rows.csv"), ("NEW", f"{ROOT}/results/e2_f50_syn_v4_demo_rows.csv")):
    o = pd.read_csv(f); o = o[(o.obs_noise == True) & o.method.isin(["ours_unk", "ours_unif"])]
    r = pd.concat([base, o]); r["ae"] = (r.d_est - r.d_true).abs()
    W = r.pivot_table(index="id", columns="method", values="ae"); W["trial"] = W.index.map(tr); W = W.reset_index(drop=True)
    rng = np.random.default_rng(0); T = W.trial.unique(); G = {t: g.index.values for t, g in W.groupby("trial")}
    idx = [np.concatenate([G[t] for t in rng.choice(T, len(T))]) for _ in range(2000)]
    print(lab, len(W), "curves", len(T), "trials")
    for b in ("survextrap", "mixcure_aic", "spline_aic", "std_avg", "std_aic", "spline_rel_aic", "survivalpfn", "ours_unif"):
        if b not in W: continue
        ok = W[["ours_unk", b]].notna().all(1)
        red = [1 - W.loc[i][ok.loc[i].values].ours_unk.mean() / W.loc[i][ok.loc[i].values][b].mean() for i in idx]
        w = W[ok]
        print(f"   ours {w.ours_unk.mean():.3f} vs {b:14s} {w[b].mean():.3f} (n={len(w)}): reduction {1 - w.ours_unk.mean() / w[b].mean():.0%} ({np.percentile(red, 2.5):.0%} to {np.percentile(red, 97.5):.0%})")
