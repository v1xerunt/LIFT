"""Simulated trials for the calibration check: drawing them, LIFT predictions, coverage summaries."""
import numpy as np, pandas as pd, torch
from sim import simulate, sample_lam
from model import featurize
from eb import Bank, main_S

LEVELS = (0.5, 0.8, 0.95)


def cox_loghr_np(t, e, a, it=30):
    """Cox log HR (and SE) of a binary covariate by Newton steps; no tied event times in simulated data (= Efron)."""
    o = np.argsort(t, kind="stable"); e, a = e[o].astype(bool), a[o].astype(float)
    r1 = np.cumsum(a[::-1])[::-1][e]; r0 = np.cumsum(1 - a[::-1])[::-1][e]; x = a[e]
    if x.sum() == 0 or x.sum() == len(x): return np.nan, np.nan
    b = 0.0
    for _ in range(it):
        p = r1 * np.exp(b) / (r1 * np.exp(b) + r0); info = (p * (1 - p)).sum()
        if info <= 1e-12: return np.nan, np.nan
        step = np.clip((x - p).sum() / info, -1, 1); b += step
        if abs(step) < 1e-9: break
    return (b, 1 / np.sqrt(info)) if abs(b) < 10 else (np.nan, np.nan)


def draw(B, seed, chunk=250):
    """B simulated trials: life tables, truth on months 0..240, early Cox log HR."""
    g = torch.Generator(device="cuda").manual_seed(seed); torch.manual_seed(seed); out = []
    for i in range(0, B, chunk):
        n = min(chunk, B - i); d = simulate(n, gen=g, lam=sample_lam(n, "cuda", g)); m = d["enrolled"]
        tm, ev, en = [d[k].cpu().numpy() for k in ("time", "event", "enrolled")]; lh = []
        for j in range(n):
            a = np.concatenate([np.full(en[j, k].sum(), k) for k in (0, 1)])
            lh.append(cox_loghr_np(np.concatenate([tm[j, k][en[j, k]] for k in (0, 1)]), np.concatenate([ev[j, k][en[j, k]] for k in (0, 1)]), a))
        nn = m.float().sum(-1); sc = d["sc"]
        out.append(dict(lt=d["lt"], S=d["S"], Sbg=d["Sbg"], maxfu=d["maxfu"], lh=torch.tensor(np.array(lh)), n=nn,
                        base=torch.stack([sc["age"] / 70, torch.log(nn[:, 0].clamp_min(1)) / 6, torch.log(nn[:, 1].clamp_min(1)) / 6], -1),
                        km2=d["km2"], tau2=d["tau2"], lt_late=d["lt_late"], events=d["lt"][..., 1].sum((1, 2)), all_cured=((sc["w"] * sc["cured"]).sum(1) > 0.999)))
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def bank(d, idx=None):
    """eb.Bank view of simulated trials (same attributes as the bank of real trials)."""
    s = slice(None) if idx is None else idx; b = object.__new__(Bank)
    b.lt, b.Sbg, b.maxfu, b.base = d["lt"][s], d["Sbg"][s], d["maxfu"][s], d["base"][s].float()
    b.f, b.pad = featurize(b.lt, b.Sbg, b.maxfu, None); b.lh = d["lh"][s][:, 0].numpy(); b.B = b.lt.shape[0]; return b


def lift_S(model, d, M=1000, seed=0, chunk=250):
    """LIFT survival samples (B, M, 2, 241) on CPU, main setting."""
    n = d["lt"].shape[0]
    return torch.cat([main_S(model, bank(d, slice(i, i + chunk)), M=M, seed=seed + i).cpu() for i in range(0, n, chunk)])


def cum_rmst(S):
    """RMST at every month 0..240, trapezoid; S (..., 241)."""
    seg = 0.5 * (S[..., 1:] + S[..., :-1]); return torch.cat([torch.zeros_like(seg[..., :1]), torch.cumsum(seg, -1)], -1)


def targets(S, months):
    """(B, M, 3 * len(months)): gain in RMST, control and experimental survival at each month. S (B, M, 2, 241)."""
    R = cum_rmst(S)[..., list(months)]; s = S[..., list(months)]
    return torch.cat([R[:, :, 1] - R[:, :, 0], s[:, :, 0], s[:, :, 1]], -1)


def quantiles(X, chunk=500):
    """median and central 50/80/95% limits over draws: (B, 7, J) in the order .025 .1 .25 .5 .75 .9 .975."""
    q = torch.tensor([.025, .1, .25, .5, .75, .9, .975], dtype=X.dtype)
    return torch.cat([torch.quantile(X[i:i + chunk], q, dim=1).permute(1, 0, 2) for i in range(0, X.shape[0], chunk)]).numpy()


def long_table(Q, true, months, method, fu, extra=None):
    """one row per trial x target with the limits, truth and extrapolation multiple."""
    J = len(months); rows = []
    for j in range(3 * J):
        kind = ("gain", "S control", "S experimental")[j // J]; m = months[j % J]
        rows.append(pd.DataFrame(dict(trial=np.arange(Q.shape[0]), method=method, target=kind, month=m, true=true[:, j], est=Q[:, 3, j],
                                      lo95=Q[:, 0, j], lo80=Q[:, 1, j], lo50=Q[:, 2, j], hi50=Q[:, 4, j], hi80=Q[:, 5, j], hi95=Q[:, 6, j], mult=m / fu)))
    t = pd.concat(rows, ignore_index=True)
    if extra is not None:
        for k, v in extra.items(): t[k] = np.tile(v, 3 * J)
    return t


def coverage(t, tol=1e-3):
    """coverage of the central intervals (limits widened by tol: trials without excess mortality have a true gain of exactly 0)."""
    f = lambda q: ((t[f"lo{q}"] - tol <= t.true) & (t.true <= t[f"hi{q}"] + tol))
    n = t.trial.nunique(); c = {q: f(q).mean() for q in (50, 80, 95)}
    se = np.sqrt(c[95] * (1 - c[95]) / len(t))
    return dict(n=len(t), cov50=c[50], cov80=c[80], cov95=c[95], cov95_lo=max(0, c[95] - 1.96 * se), cov95_hi=min(1, c[95] + 1.96 * se), width95=(t.hi95 - t.lo95).median(),
                width95_mean=(t.hi95 - t.lo95).mean(), mae=(t.est - t.true).abs().mean(), bias=(t.est - t.true).mean())
