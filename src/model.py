"""Amortised probabilistic extrapolator.

Encoder: transformer over monthly life-table tokens of both arms (+ metadata token).
Decoder: generator g(context, z) -> log *excess* hazard on a knot grid per arm; total hazard
= excess + known background hazard, so the background-mortality floor is built in and a
cure-like plateau corresponds to excess hazard -> 0.
Trained with a proper scoring rule (energy score + CRPS on RMST functionals) so that the
sample distribution is a calibrated predictive distribution.
"""
import math
import torch
import torch.nn as nn

KNOTS = torch.tensor([0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 30, 36, 42, 48, 60, 72, 84,
                      96, 120, 150, 180, 210, 240], dtype=torch.float32)
H_OUT = 240
N_META = 6
MARG_W = 0.0   # set >0 to add marginal CRPS on yearly survival
NO_BG = False  # ablation: no background-mortality input feature and no background floor in the decoder


def featurize(lt, Sbg, maxfu, meta):
    """lt (B,2,Hin,3) at_risk, events, censored; Sbg (B,Hout+1) background survival on monthly grid;
    maxfu (B,) months; meta (B,N_META). Returns tokens (B,Hin,F) and key padding mask (B,Hin)."""
    B, A, Hin, _ = lt.shape
    ar, ev, ce = lt[..., 0], lt[..., 1], lt[..., 2]
    n0 = ar[..., :1].clamp_min(1)
    haz = ev / ar.clamp_min(1)
    km = torch.cumprod(1 - haz, -1)
    t = torch.arange(Hin, device=lt.device).float()
    hbg = -torch.diff(torch.log(Sbg.clamp_min(1e-30)), dim=-1)[:, :Hin]     # (B,Hin) per month
    f_arm = torch.stack([torch.log1p(ar), torch.log1p(ev), torch.log1p(ce), ar / n0,
                         torch.log(km.clamp_min(1e-4)), haz * 10], -1)        # (B,2,Hin,6)
    lhbg = torch.log(hbg.clamp_min(1e-8))[..., None] / 5
    if NO_BG: lhbg = torch.zeros_like(lhbg)
    f = torch.cat([f_arm[:, 0], f_arm[:, 1], lhbg,
                   (torch.log1p(t) / 5).expand(B, -1)[..., None], (t / 60).expand(B, -1)[..., None]], -1)
    pad = (t[None, :] >= maxfu[:, None]) | (ar.min(1).values < 1)
    pad[:, 0] = False
    return f, pad


class Extrapolator(nn.Module):
    def __init__(self, d=256, L=6, heads=8, zdim=32, n_meta=N_META, f_in=15, drop=0.0):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Linear(d, d))
        self.meta = nn.Sequential(nn.Linear(n_meta, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L)
        self.norm = nn.LayerNorm(d)
        self.zdim = zdim
        nk = len(KNOTS)
        self.gen = nn.Sequential(nn.Linear(d + zdim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                 nn.Linear(512, 2 * nk))
        self.register_buffer("knots", KNOTS.clone())

    def encode(self, f, pad, meta):
        B = f.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1), self.meta(meta)[:, None], self.inp(f)], 1)
        m = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=f.device), pad], 1)
        h = self.enc(x, src_key_padding_mask=m)
        return self.norm(h[:, 0])

    def sample(self, c, M, Sbg):
        """c (B,d) -> survival samples (B,M,2,Hout+1) incl. background."""
        B = c.shape[0]
        z = torch.randn(B, M, self.zdim, device=c.device)
        out = self.gen(torch.cat([c[:, None].expand(-1, M, -1), z], -1))
        nk = len(self.knots)
        logh = out.view(B, M, 2, nk) - 3.0                                    # log excess hazard /month at knots
        t = torch.arange(H_OUT + 1, device=c.device).float()
        # linear interpolation in t between knots
        idx = torch.searchsorted(self.knots, t, right=True).clamp(1, nk - 1)
        t0, t1 = self.knots[idx - 1], self.knots[idx]
        wgt = ((t - t0) / (t1 - t0)).clamp(0, 1)
        lh = logh[..., idx - 1] * (1 - wgt) + logh[..., idx] * wgt           # (B,M,2,T)
        hx = torch.exp(lh.clamp(-14, 3))
        Hx = torch.cumsum(hx[..., :-1], -1)
        Hx = torch.cat([torch.zeros_like(Hx[..., :1]), Hx], -1)
        if NO_BG: return torch.exp(-Hx)                                        # decoder hazard = total hazard
        return torch.exp(-Hx) * Sbg[:, None, None, :]

    def forward(self, f, pad, meta, Sbg, M=16):
        return self.sample(self.encode(f, pad, meta), M, Sbg)


def rmst(S, tau):
    """S (...,T) monthly grid from 0; tau (B,) months (broadcast over leading B). Trapezoid up to tau."""
    T = S.shape[-1]
    t = torch.arange(T, device=S.device).float()
    seg = 0.5 * (S[..., 1:] + S[..., :-1])                                    # (..., T-1)
    shape = [tau.shape[0]] + [1] * (S.dim() - 2) + [T - 1]
    lo = t[:-1].view(*([1] * (S.dim() - 1)), T - 1)
    frac = (tau.view(*shape[:-1], 1) - lo).clamp(0, 1)
    return (seg * frac).sum(-1)


def crps(x, y):
    """x (B,M) samples, y (B,) -> (B,)"""
    a = (x - y[:, None]).abs().mean(1)
    b = (x[:, :, None] - x[:, None, :]).abs().mean((1, 2))
    return a - 0.5 * b


def energy(x, y, w):
    """x (B,M,D), y (B,D), w (B,D) mask weights -> (B,)"""
    xs, ys = x * w[:, None], y * w
    a = (xs - ys[:, None]).norm(dim=-1).mean(1)
    M = x.shape[1]
    d = (xs[:, :, None] - xs[:, None, :]).norm(dim=-1)
    b = d.sum((1, 2)) / (M * (M - 1))
    return a - 0.5 * b


def score_loss(Ssamp, Strue, wmask, taus):
    """Ssamp (B,M,2,T); Strue (B,2,T); wmask (B,T) 1 where truth is known; taus list of (B,) horizons
    (each <= last known time). Returns scalar loss and dict."""
    B, M = Ssamp.shape[:2]
    grid = slice(0, None, 3)
    x = Ssamp[..., grid].reshape(B, M, -1)
    y = Strue[..., grid].reshape(B, -1)
    w = wmask[:, grid].repeat(1, 2)
    es = energy(x, y, w)
    cr = 0
    for tau in taus:
        rs = rmst(Ssamp, tau)                        # (B,M,2)
        rt = rmst(Strue, tau)                        # (B,2)
        sc = tau / 12                                # in years-ish scale
        cr = cr + (crps(rs[..., 0], rt[:, 0]) + crps(rs[..., 1], rt[:, 1])
                   + 2 * crps(rs[..., 1] - rs[..., 0], rt[:, 1] - rt[:, 0])) / sc.clamp_min(1)
    # marginal CRPS on survival at yearly grid points (counteracts energy-score under-dispersion per arm)
    yr = torch.arange(12, Ssamp.shape[-1], 12, device=Ssamp.device)
    xs = Ssamp[..., yr]                                         # (B,M,2,K)
    ys = Strue[..., yr]
    wk = wmask[:, yr][:, None, :].expand(-1, 2, -1)
    a = (xs - ys[:, None]).abs().mean(1)
    b = (xs[:, :, None] - xs[:, None, :]).abs().mean((1, 2))
    mc = ((a - 0.5 * b) * wk).sum((1, 2)) / wk.sum((1, 2)).clamp_min(1)
    loss = (es + cr / len(taus) + MARG_W * 10 * mc).mean()
    return loss, dict(es=es.mean().item(), crps=(cr / len(taus)).mean().item())
