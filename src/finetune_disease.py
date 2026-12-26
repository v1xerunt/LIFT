"""Tumour type as an additional network input, learned by further training on real trials.

The synthetic training trials carry no disease, so the disease can only enter through real trials. We fine-tune the
pretrained network (runs/syn_v4) on KMDATA (E2: breast / lung / GI / prostate) with an embedding added to the metadata
token, in two variants with identical capacity and identical batches / seeds:
  ft_global   one shared learned vector for every real trial (learns "real trials" in general)
  ft_disease  one learned vector per disease (learns disease-specific behaviour)
Both start from zero (= the pretrained model), use the main-setting metadata (eb.self_lams: mechanism dims uniform,
effect dim self-centred) for real batches, and mix synthetic batches (embedding off) to keep the prior.
Predictions use the main setting (K=100 lambda draws x 4).
  (1) E2: grouped 5-fold CV by trial several seeds.
  (2) E3 transfer: fine-tune on all E2 trials except the 6 that are also in E3; predict the 126 E3 pairs. Diseases not
      in E2 (melanoma, kidney, urothelial, other) get the mean of the four disease vectors in ft_disease.
E2_DEMO=1 python src/finetune_disease.py   -> results/finetune_disease_{e2,e3,e3_landmark}.csv
"""
import sys, copy, os
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings; warnings.filterwarnings("ignore")
from eb import load, score, self_lams
from run_e2 import e2_bank
from run_real import build_items, bank_of, pair_id
from evaluate import collect
from model import rmst, score_loss
from train_syn import batch as syn_batch
from disease_map import disease
from disease_eval import landmark_targets, boot_idx, ci

DIS = ["breast", "lung", "GI", "prostate"]
OVERLAP = {"CLEOPATRA", "Checkmate017", "Checkmate057", "KEYNOTE024", "PREVAIL", "TH3RESA"}
SEEDS = tuple(range(int(os.environ.get("FT_SEEDS", 3))))
STEPS = int(os.environ.get("FT_STEPS", 400))
_STEPS, LR, LR_EMB, BS, MFT = 400, 2e-5, 1e-3, 32, 32
K, MPER = 100, 4


def folds(meta, k=5, seed=0):
    """cross-validation folds grouped by trial."""
    trials = meta.trial.astype(str).values
    ut = np.unique(trials); rng = np.random.default_rng(seed); rng.shuffle(ut)
    fold = {t: i % k for i, t in enumerate(ut)}
    return np.array([fold[t] for t in trials])


class DisNet(nn.Module):
    """pretrained Extrapolator + an additive vector on the metadata token. idx: -2 none (synthetic), -1 mean of the
    disease rows (disease not seen), >= 0 row of the table."""
    def __init__(self, base, n_rows):
        super().__init__()
        self.m = copy.deepcopy(base)
        self.emb = nn.Parameter(torch.zeros(n_rows, self.m.cls.shape[-1], device="cuda"))

    def vec(self, idx):
        idx = torch.as_tensor(idx, device="cuda")
        v = self.emb[idx.clamp_min(0)]
        v = torch.where((idx == -1)[:, None], self.emb.mean(0, keepdim=True).expand_as(v), v)
        return torch.where((idx == -2)[:, None], torch.zeros_like(v), v)

    def forward(self, f, pad, meta, Sbg, M, idx):
        m = self.m; B = f.shape[0]
        x = torch.cat([m.cls.expand(B, -1, -1), (m.meta(meta) + self.vec(idx))[:, None], m.inp(f)], 1)
        mask = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=f.device), pad], 1)
        return m.sample(m.norm(m.enc(x, src_key_padding_mask=mask)[:, 0]), M, Sbg)


def finetune(base, bank, tr, idx_all, n_rows, seed):
    torch.manual_seed(seed)
    net = DisNet(base, n_rows).train()
    opt = torch.optim.AdamW([{"params": net.m.parameters(), "lr": LR, "weight_decay": 0.01},
                             {"params": [net.emb], "lr": LR_EMB, "weight_decay": 0.0}])
    g = np.random.default_rng(seed); gen = torch.Generator(device="cuda"); gen.manual_seed(seed)
    for step in range(STEPS):
        sel = g.choice(tr, size=min(BS, len(tr)), replace=False); it = torch.as_tensor(sel, device="cuda")
        lam = self_lams(bank.lh[sel], K=1, seed=seed * 100000 + step)[0]
        meta = torch.cat([bank.base[it], torch.ones(len(sel), 1, device="cuda"), torch.as_tensor(lam, device="cuda", dtype=torch.float32)], -1)
        S = net(bank.f[it], bank.pad[it], meta, bank.Sbg[it], MFT, idx_all[sel])
        loss = score(rmst(S, bank.taus[it]), bank.truth[it], bank.taus[it]).mean()
        d, f, pad, sm = syn_batch(64, gen, v2=True)
        Ss = net(f, pad, sm, d["Sbg"], MFT, np.full(f.shape[0], -2))
        B = f.shape[0]
        taus = [torch.full((B,), 60.0, device="cuda"), torch.full((B,), 120.0, device="cuda"),
                d["maxfu"] + (240 - d["maxfu"]) * torch.rand(B, device="cuda", generator=gen)]
        ls, _ = score_loss(Ss, d["S"], torch.ones(B, Ss.shape[-1], device="cuda"), taus)
        loss = loss + ls
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, bank, idx, sel=None, seed=0):
    """main-setting predictive samples: S (n, K*MPER, 2, T) and RMST (n, K*MPER, 2) for items sel."""
    sel = np.arange(bank.B) if sel is None else np.asarray(sel); it = torch.as_tensor(sel, device="cuda")
    lams = self_lams(bank.lh, K, seed)[:, sel]
    S = []
    for k in range(K):
        torch.manual_seed(seed * 1000 + k)
        meta = torch.cat([bank.base[it], torch.ones(len(sel), 1, device="cuda"), torch.as_tensor(lams[k], device="cuda", dtype=torch.float32)], -1)
        S.append(torch.cat([net(bank.f[it][i:i + 128], bank.pad[it][i:i + 128], meta[i:i + 128], bank.Sbg[it][i:i + 128], MPER, idx[sel][i:i + 128])
                            for i in range(0, len(sel), 128)]))
    S = torch.cat(S, 1)
    return S.cpu().numpy(), rmst(S, bank.taus[it]).cpu().numpy()


def rows_of(ids, taus, truth, sds, R, res_dir, name):
    return [r for r in collect(ids, taus, truth, R, res_dir, name, sds) if r["method"] == name]


def report(df, trial_of, dis_of, label):
    df = df.copy(); df["e"] = df.d_est - df.d_true; df["cov"] = (df.d_lo <= df.d_true) & (df.d_true <= df.d_hi)
    df["trial"] = df.id.map(trial_of); df["dis"] = df.id.map(dis_of)
    W = df.pivot_table(index=["id", "trial", "dis"], columns="method", values="e").reset_index()
    I = boot_idx(W.trial.values)
    print(f"\n{label}: dRMST MAE | bias | coverage | median 95% width | ft_disease - this (95% CI)")
    for m in df.method.unique():
        x = df[df.method == m]; a = W[m].values; r = W["ft_disease"].values
        dc = ci([np.abs(r[i]).mean() - np.abs(a[i]).mean() for i in I])
        print(f"   {m:12s} {np.abs(x.e).mean():.3f} | {x.e.mean():+.2f} | {x['cov'].mean():.2f} | {(x.d_hi - x.d_lo).median():.1f}"
              + ("" if m == "ft_disease" else f" | {np.abs(r).mean() - np.abs(a).mean():+.3f} ({dc[0]:+.3f} to {dc[1]:+.3f})"))
    print("   by disease (MAE " + "/".join(df.method.unique()) + "): " + "; ".join(
        f"{g} n={len(x)}: " + "/".join(f"{np.abs(x[m]).mean():.2f}" for m in df.method.unique())
        for g, x in sorted(W.groupby("dis"), key=lambda kv: -len(kv[1]))))


def main():
    import model as _m; _m.MARG_W = 1.0
    base = load(ROOT / "runs/syn_v4/model.pt")
    meta, bank = e2_bank("e2_f50")
    ids = [i.replace("_", "-") for i in meta.id]; trials = meta.trial.astype(str).values
    dis = meta.cancer.map(disease).values
    idx_dis = np.array([DIS.index(d) for d in dis]); idx_glob = np.zeros(bank.B, dtype=int)
    taus = bank.taus.cpu().numpy(); truth = bank.truth.cpu().numpy()
    fid = folds(meta)
    print(f"E2: {bank.B} curves / {len(set(trials))} trials; diseases " + ", ".join(f"{d} {(dis == d).sum()}" for d in DIS), flush=True)

    # ---------------- (1) E2 grouped 5-fold CV
    rows = []
    _, R0 = predict(DisNet(base, 1).eval(), bank, idx_glob)
    rows += rows_of(ids, taus, truth, bank.sds, R0, ROOT / "results/r_e2_f50_demo", "pretrained")
    for seed in SEEDS:
        P = {"ft_global": np.zeros((bank.B, K * MPER, 2), np.float32), "ft_disease": np.zeros((bank.B, K * MPER, 2), np.float32)}
        for f in range(5):
            tr = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            for name, idx, n_rows in (("ft_global", idx_glob, 1), ("ft_disease", idx_dis, len(DIS))):
                net = finetune(base, bank, tr, idx, n_rows, seed=1000 * seed + f)
                P[name][te] = predict(net, bank, idx, te)[1]
            print(f"   seed {seed} fold {f} done", flush=True)
        for name, R in P.items():
            rows += rows_of(ids, taus, truth, bank.sds, R, ROOT / "results/r_e2_f50_demo", name)
            for r in rows[-bank.B:]: r["seed"] = seed
    e2 = pd.DataFrame(rows); e2.to_csv(ROOT / "results/finetune_disease_e2.csv", index=False)
    tmap, dmap = dict(zip(ids, trials)), dict(zip(ids, dis))
    for seed in SEEDS:
        report(pd.concat([e2[e2.method == "pretrained"], e2[e2.seed == seed]]), tmap, dmap, f"(1) E2 grouped 5-fold CV, seed {seed}")
    avg = e2[e2.method != "pretrained"].groupby(["id", "method"], as_index=False)[["d_est", "d_lo", "d_hi", "d_true"]].mean()
    report(pd.concat([e2[e2.method == "pretrained"][avg.columns], avg]), tmap, dmap, "(1) E2, predictions averaged over seeds")

    # ---------------- (2) E3 transfer
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    pairs, _ = build_items(cv, np.random.default_rng(0))
    tb = bank_of(pairs)
    pid = [pair_id(p) for p in pairs]; ptau = np.array([p["tau"] for p in pairs]); ptruth = np.array([p["truth"] for p in pairs])
    psd = np.array([p["sd"] for p in pairs]); pdis = [disease(p["cancer"]) for p in pairs]
    e3_idx_dis = np.array([DIS.index(d) if d in DIS else -1 for d in pdis]); e3_idx_glob = np.zeros(len(pairs), dtype=int)
    tr = np.where(~np.isin(trials, list(OVERLAP)))[0]
    print(f"\n(2) E3 transfer: fine-tune on {len(tr)} E2 curves (6 trials shared with E3 removed); E3 pairs in E2 diseases: "
          f"{(e3_idx_dis >= 0).sum()} of {len(pairs)}", flush=True)
    rows3, lms = [], []
    S0, R0 = predict(DisNet(base, 1).eval(), tb, e3_idx_glob)
    rows3 += rows_of(pid, ptau, ptruth, psd, R0, ROOT / "results/r_real", "pretrained"); lms += landmark_targets(pairs, S0, "pretrained")
    for seed in SEEDS:
        for name, idx_tr, idx_te, n_rows in (("ft_global", idx_glob, e3_idx_glob, 1), ("ft_disease", idx_dis, e3_idx_dis, len(DIS))):
            net = finetune(base, bank, tr, idx_tr, n_rows, seed=5000 + seed)
            S, R = predict(net, tb, idx_te)
            rr = rows_of(pid, ptau, ptruth, psd, R, ROOT / "results/r_real", name)
            for r in rr: r["seed"] = seed
            rows3 += rr
            ll = landmark_targets(pairs, S, name)
            for r in ll: r["seed"] = seed
            lms += ll
        print(f"   E3 seed {seed} done", flush=True)
    e3 = pd.DataFrame(rows3); e3.to_csv(ROOT / "results/finetune_disease_e3.csv", index=False)
    L = pd.DataFrame(lms); L.to_csv(ROOT / "results/finetune_disease_e3_landmark.csv", index=False)
    tm3, dm3 = dict(zip(pid, [p["trial"] for p in pairs])), dict(zip(pid, pdis))
    avg = e3[e3.method != "pretrained"].groupby(["id", "method"], as_index=False)[["d_est", "d_lo", "d_hi", "d_true"]].mean()
    report(pd.concat([e3[e3.method == "pretrained"][avg.columns], avg]), tm3, dm3, "(2) E3 transfer, predictions averaged over seeds")
    sub = avg[avg.id.map(dm3).isin(DIS)]
    report(pd.concat([e3[(e3.method == "pretrained") & e3.id.map(dm3).isin(DIS)][avg.columns], sub]), tm3, dm3,
           "(2) E3 transfer, only pairs in the four E2 diseases")
    La = L.groupby(["id", "trial", "dis", "arm", "landmark", "variant"], as_index=False).err.mean()
    LW = La.pivot_table(index=["id", "trial", "dis", "arm", "landmark"], columns="variant", values="err").reset_index()
    I = boot_idx(LW.trial.values)
    print(f"\n(2) E3 arm-level landmarks ({len(LW)} targets), MAE pp | bias | ft_disease - this (95% CI); by disease MAE")
    for m in ("pretrained", "ft_global", "ft_disease"):
        a = LW[m].values; r = LW["ft_disease"].values; dc = ci([np.abs(r[i]).mean() - np.abs(a[i]).mean() for i in I])
        print(f"   {m:12s} {np.abs(a).mean():.2f} | {a.mean():+.2f}" + ("" if m == "ft_disease" else f" | {np.abs(r).mean() - np.abs(a).mean():+.2f} ({dc[0]:+.2f} to {dc[1]:+.2f})"))
    print("   " + "; ".join(f"{g} n={len(x)}: " + "/".join(f"{np.abs(x[m]).mean():.1f}" for m in ("pretrained", "ft_global", "ft_disease"))
                           for g, x in sorted(LW.groupby("dis"), key=lambda kv: -len(kv[1]))))


if __name__ == "__main__":
    main()
