"""Empirical-Bayes calibration of the hyper-prior lambda on historical (early -> later) trials.

The pretrained network q(. | early data, lambda) is frozen. For a set of historical trials we
choose lambda (6-d, unit cube) minimising the mean CRPS of the later-cut RMST functionals
(per arm and the between-arm difference). Optionally one lambda per group (e.g. drug class).
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import Extrapolator, featurize, rmst
from realdata import trial_inputs, km_grid, rmst_np


LAMDIM = 6      # set by load() from the checkpoint (meta width = 4 + lambda dim)


def load(path, n_meta=None):
    import model as _m
    global LAMDIM
    _m.NO_BG = "nobg" in str(path)          # ablation runs are named runs/abl_nobg
    sd = torch.load(path, map_location="cuda")
    if n_meta is None:
        n_meta = sd["meta.0.weight"].shape[1]
    LAMDIM = n_meta - 4
    m = Extrapolator(n_meta=n_meta).cuda()
    m.load_state_dict(sd)
    return m.eval()


class Bank:
    """Encoded-once inputs for a set of trials (meta is rebuilt per lambda)."""
    def __init__(self, items, truth, taus):
        dev = "cuda"
        self.lt = torch.tensor(np.stack([x["lt"] for x in items]), device=dev)
        self.Sbg = torch.tensor(np.stack([x["Sbg"] for x in items]), device=dev)
        self.maxfu = torch.tensor(np.array([x["maxfu"] for x in items]), device=dev)
        self.base = torch.tensor(np.stack([x["meta"][:3] for x in items]), device=dev)
        self.f, self.pad = featurize(self.lt, self.Sbg, self.maxfu, None)
        self.truth = torch.tensor(np.array(truth), device=dev, dtype=torch.float32)    # (B,2)
        self.taus = torch.tensor(np.array(taus), device=dev, dtype=torch.float32)
        self.lh = np.array([x.get("loghr", np.nan) for x in items], dtype=float)   # early-cut Cox log HR
        self.B = len(items)

    def meta(self, lam_unit):
        """lam_unit: None (unknown) or (6,) or (B,6) in [0,1]."""
        B = self.B
        if lam_unit is None:
            return torch.cat([self.base, torch.zeros(B, 1 + LAMDIM, device="cuda")], -1)
        lu = torch.as_tensor(lam_unit, device="cuda", dtype=torch.float32)
        if lu.dim() == 1: lu = lu[None].expand(B, -1)
        return torch.cat([self.base, torch.ones(B, 1, device="cuda"), lu], -1)


@torch.no_grad()
def samples(model, bank, lam_unit, M=200, idx=None):
    meta = bank.meta(lam_unit)
    sl = slice(None) if idx is None else idx
    out = []
    f, pad, Sbg, taus, meta = bank.f[sl], bank.pad[sl], bank.Sbg[sl], bank.taus[sl], meta[sl]
    for i in range(0, f.shape[0], 128):
        S = model(f[i:i+128], pad[i:i+128], meta[i:i+128], Sbg[i:i+128], M=M)
        out.append(rmst(S, taus[i:i+128]))
    return torch.cat(out)                                              # (B,M,2)


# ---------------------------------------------------------------------------
# Main LIFT setting (2026-12-11): trial-specific effect prior.
# The other five hyper-prior dimensions stay unknown (uniform over the training box, one draw shared by all
# trials within a Monte-Carlo replicate); the treatment-effect centre loghr_mid (dimension 5) is drawn per trial
# from N(early-cut Cox log HR, 0.16^2) truncated to the training range [log 0.45, log 1.05].
# 0.16 = between-trial SD of the log HR net of sampling error in E2 (results/e2_empirical_hr.csv).
# LIFT_PRIOR=unif restores the previous main setting (lambda unknown, meta flag 0).
# ---------------------------------------------------------------------------
PRIOR = os.environ.get("LIFT_PRIOR", "self")
HR_LO, HR_HI, HR_SD, K_SELF = float(np.log(0.45)), float(np.log(1.05)), 0.16, 100
HR_DIM = 5                                  # index of loghr_mid in sim.LAM_NAMES


def self_lams(lh, K=K_SELF, seed=0):
    """(K, B, LAMDIM) unit-cube lambda draws of the trial-specific prior."""
    from scipy.stats import truncnorm
    g = np.random.default_rng(seed)
    B = len(lh)
    lam = np.repeat(g.uniform(0, 1, (K, 1, LAMDIM)), B, 1)
    ok = np.isfinite(lh)
    if ok.any():
        m = np.clip(lh[ok], HR_LO - 4 * HR_SD, HR_HI + 4 * HR_SD)
        a, b = (HR_LO - m) / HR_SD, (HR_HI - m) / HR_SD
        x = truncnorm.rvs(a[None], b[None], loc=m[None], scale=HR_SD, size=(K, ok.sum()), random_state=g)
        lam[:, ok, HR_DIM] = (np.clip(x, HR_LO, HR_HI) - HR_LO) / (HR_HI - HR_LO)   # not estimable -> stays uniform
    return lam


def _split(M):
    K = min(K_SELF, M); assert M % K == 0, f"M={M} must be a multiple of {K}"
    return K, M // K


@torch.no_grad()
def main_samples(model, bank, M=400, idx=None, seed=0, prior=None):
    """RMST samples (B, M, 2) of the main LIFT prediction (no historical borrowing)."""
    if (prior or PRIOR) == "unif":
        torch.manual_seed(seed); return samples(model, bank, None, M=M, idx=idx)
    K, mper = _split(M); lams = self_lams(bank.lh, K, seed); out = []
    for k in range(K):
        torch.manual_seed(seed * 1000 + k)
        out.append(samples(model, bank, lams[k], M=mper, idx=idx))
    return torch.cat(out, 1)


@torch.no_grad()
def main_S(model, bank, M=800, idx=None, seed=0, prior=None):
    """survival-curve samples (B, M, 2, T) of the main LIFT prediction."""
    sl = slice(None) if idx is None else torch.as_tensor(np.atleast_1d(idx), device="cuda")
    f, pad, Sbg = bank.f[sl], bank.pad[sl], bank.Sbg[sl]
    if (prior or PRIOR) == "unif":
        torch.manual_seed(seed); return model(f, pad, bank.meta(None)[sl], Sbg, M=M)
    K, mper = _split(M); lams = self_lams(bank.lh, K, seed); out = []
    for k in range(K):
        torch.manual_seed(seed * 1000 + k)
        meta = bank.meta(lams[k])[sl]
        out.append(torch.cat([model(f[i:i + 128], pad[i:i + 128], meta[i:i + 128], Sbg[i:i + 128], M=mper)
                              for i in range(0, f.shape[0], 128)]))
    return torch.cat(out, 1)


def crps_t(x, y):
    a = (x - y[:, None]).abs().mean(1)
    xs = x.sort(1).values; M = x.shape[1]
    w = (2 * torch.arange(1, M + 1, device=x.device) - M - 1).float()
    b = (xs * w).sum(1) / (M * M)                                     # = 0.5 E|X-X'|
    return a - b


def score(rs, truth, taus):
    """mean CRPS (scaled by tau in years) of arm RMSTs and dRMST."""
    d = rs[..., 1] - rs[..., 0]
    td = truth[:, 1] - truth[:, 0]
    sc = (taus / 12).clamp_min(1)
    s = (crps_t(rs[..., 0], truth[:, 0]) + crps_t(rs[..., 1], truth[:, 1]) + 2 * crps_t(d, td)) / sc
    return s


def fit_lambda(model, bank, idx=None, n_rand=384, n_local=3, M=96, seed=0):
    g = np.random.default_rng(seed)
    idx_t = None if idx is None else torch.as_tensor(idx, device="cuda")
    tr, ta = (bank.truth, bank.taus) if idx is None else (bank.truth[idx_t], bank.taus[idx_t])

    def obj(lu):
        torch.manual_seed(1)
        return score(samples(model, bank, lu, M=M, idx=idx_t), tr, ta).mean().item()
    cands = g.uniform(0, 1, (n_rand, LAMDIM))
    vals = np.array([obj(c) for c in cands])
    best = cands[vals.argmin()].copy(); bv = vals.min()
    step = 0.15
    for _ in range(n_local):
        for _ in range(48):
            c = np.clip(best + g.normal(0, step, LAMDIM), 0, 1)
            v = obj(c)
            if v < bv: best, bv = c, v
        step /= 2
    return best, bv, obj(None)


# ---------------------------------------------------------------------------
# Generalised-Bayes (scoring-rule) posterior over lambda, with power-prior borrowing.
# weight(lam | group g) ∝ exp(-w * [sum_{i in g} S_i(lam) + kappa * sum_{i not in g} S_i(lam)])
# where S_i is the CRPS-based score of historical trial i (early -> later cut).
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_matrix(model, bank, cands, M=96, seed=1):
    """(n_cand, B) per-trial scores for every candidate lambda (unit cube)."""
    out = []
    for c in cands:
        torch.manual_seed(seed)
        out.append(score(samples(model, bank, c, M=M), bank.truth, bank.taus).cpu().numpy())
    return np.stack(out)


def lam_candidates(n=512, seed=0, refine_from=None, n_local=128, step=0.1, dim=None):
    dim = dim or LAMDIM
    g = np.random.default_rng(seed)
    c = g.uniform(0, 1, (n, dim))
    if refine_from is not None:
        loc = np.clip(refine_from[g.integers(0, len(refine_from), n_local)] + g.normal(0, step, (n_local, dim)), 0, 1)
        c = np.concatenate([c, loc])
    return c


def posterior_weights(S, train_idx, group=None, groups=None, kappa=1.0, w=1.0):
    """S (n_cand,B). groups: array of group labels (B,); group: target group label or None (pooled)."""
    St = S[:, train_idx]
    if group is None or groups is None:
        tot = St.sum(1)
    else:
        gi = np.asarray(groups)[train_idx] == group
        tot = St[:, gi].sum(1) + kappa * St[:, ~gi].sum(1)
    lw = -w * (tot - tot.min())
    p = np.exp(lw); return p / p.sum()


@torch.no_grad()
def mixture_samples(model, bank, cands, weights, idx, M=400, top=24, seed=0):
    """Posterior-predictive RMST samples (len(idx),M,2) mixing over the top-weighted lambdas."""
    o = np.argsort(weights)[::-1][:top]
    wt = weights[o] / weights[o].sum()
    counts = np.random.default_rng(seed).multinomial(M, wt)
    idx_t = torch.as_tensor(idx, device="cuda")
    parts = []
    for k, cnt in zip(o, counts):
        if cnt == 0: continue
        torch.manual_seed(seed + int(k))
        parts.append(samples(model, bank, cands[k], M=int(cnt), idx=idx_t))
    return torch.cat(parts, 1)
