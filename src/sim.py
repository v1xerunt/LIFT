"""Synthetic two-arm oncology trial simulator (vectorised in torch).

Time unit: months. Survival of each arm = background (general-population, Gompertz in
attained age) x disease-specific survival. Disease survival is a mixture of up to three
latent sub-populations, each with a parametric hazard (Weibull / log-logistic / lognormal /
Gompertz) or cured (zero excess hazard). Treatment acts per sub-population through a
time-varying hazard ratio (delayed onset, waning), and can shift the mixing weights
(e.g. more long-term responders under immunotherapy).

The simulator returns, per trial and arm, a monthly life table (at risk, events, censored)
of the *early* data cut, and the true survival on the output grid (0..H months).
"""
import math
import torch

DT = 0.25                 # fine grid step (months) for numerics
H_OUT = 240               # output horizon (months)
H_IN = 120                # max input horizon (months)


def gompertz_bg_hazard(age, t, a=-10.5, b=0.095, mult=None):
    """General-population hazard per month. age: (B,) years at entry; t: (T,) months."""
    att = age[:, None] + t[None, :] / 12.0
    h = torch.exp(a + b * att) / 12.0
    if mult is not None:
        h = h * mult[:, None]
    return h


def _family_cumhaz(fam, p1, p2, t):
    """Cumulative hazard for 4 families. fam (B,K) int; p1 = scale (median-ish, months), p2 = shape.
    t: (T,). Returns (B,K,T)."""
    tt = t[None, None, :].clamp_min(1e-6)
    s = p1[..., None]
    k = p2[..., None]
    # Weibull: H = (t/s)^k
    H_w = (tt / s) ** k
    # log-logistic: S = 1/(1+(t/s)^k)
    H_ll = torch.log1p((tt / s) ** k)
    # lognormal: S = 1 - Phi((log t - log s)/sigma), sigma = 1/k
    z = (torch.log(tt) - torch.log(s)) * k
    S_ln = 0.5 * torch.erfc(z / math.sqrt(2.0))
    H_ln = -torch.log(S_ln.clamp_min(1e-30))
    # Gompertz: h = r exp(g t); parametrise via s (time where H=1 for g~0) and shape g in [-0.1, 0.1]
    g = (k - 1.0) * 0.05  # k in ~[0.3,3] -> g in [-0.035,0.1]/month
    r = 1.0 / s
    gs = torch.where(g.abs() < 1e-4, torch.full_like(g, 1e-4), g)
    H_g = r / gs * (torch.exp((gs * tt).clamp(max=50)) - 1.0)
    H_g = H_g.clamp_min(0)
    # for negative g, Gompertz plateaus (cure-like) -- that is allowed
    out = torch.where(fam[..., None] == 0, H_w,
          torch.where(fam[..., None] == 1, H_ll,
          torch.where(fam[..., None] == 2, H_ln, H_g)))
    return out.clamp(max=60.0)


def _hr_profile(t, hr, delay, wane_start, wane_rate):
    """log-HR over time: 0 before delay (sigmoid onset), full after, decays to 0 after wane_start.
    all params (B,K) except t (T,). Returns (B,K,T) log HR."""
    tt = t[None, None, :]
    onset = torch.sigmoid((tt - delay[..., None]) / 0.75)
    onset = torch.where(delay[..., None] <= 0, torch.ones_like(onset), onset)
    wane = torch.exp(-wane_rate[..., None] * (tt - wane_start[..., None]).clamp_min(0))
    return torch.log(hr)[..., None] * onset * wane


LAM_NAMES = ["p_cure", "shift_max", "p_wane", "p_delay", "log_scale_hi", "loghr_mid"]
LAM_LO = torch.tensor([0.0, 0.0, 0.0, 0.0, math.log(25.0), math.log(0.45)])
LAM_HI = torch.tensor([0.8, 0.4, 0.7, 0.8, math.log(150.0), math.log(1.05)])


def sample_lam(B, device, gen=None):
    """Hyper-prior: uniform box over lambda. Returns (B,6) natural-scale lambda."""
    u = torch.rand(B, 6, device=device, generator=gen)
    return LAM_LO.to(device) + (LAM_HI - LAM_LO).to(device) * u


def lam_to_unit(lam):
    return (lam - LAM_LO.to(lam.device)) / (LAM_HI - LAM_LO).to(lam.device)


def sample_scenarios(B, device, gen=None, io_frac=0.4, lam=None):
    """Sample hyper-parameters for B trials. If lam (B,6) is given, the scenario prior is
    conditioned on it (v2); otherwise the v1 fixed prior is used. Returns dict of tensors."""
    def U(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, device=device, generator=gen)
    if lam is not None:
        return _scenarios_lam(B, device, gen, lam, U)
    K = 3
    # mixture components
    n_comp = torch.randint(1, K + 1, (B,), device=device, generator=gen)
    logits = torch.randn(B, K, device=device, generator=gen) * 1.0
    logits = torch.where(torch.arange(K, device=device)[None] < n_comp[:, None], logits, torch.full_like(logits, -1e9))
    w = torch.softmax(logits, -1)
    fam = torch.randint(0, 4, (B, K), device=device, generator=gen)
    # component scale: log-uniform median 2..120 months, components differ
    scale = torch.exp(U(math.log(2.0), math.log(90.0), B, K))
    shape = torch.exp(U(math.log(0.5), math.log(3.0), B, K))
    # cure: with prob 0.35 one component is cured (zero excess hazard)
    has_cure = torch.rand(B, device=device, generator=gen) < 0.35
    cure_idx = torch.randint(0, K, (B,), device=device, generator=gen) % n_comp
    cured = torch.zeros(B, K, dtype=torch.bool, device=device)
    cured[torch.arange(B, device=device), cure_idx] = has_cure
    # treatment effect type
    is_io = torch.rand(B, device=device, generator=gen) < io_frac
    hr = torch.exp(U(math.log(0.45), math.log(1.15), B, K))
    hr_shared = torch.rand(B, device=device, generator=gen) < 0.5
    hr = torch.where(hr_shared[:, None], hr[:, :1].expand(-1, K), hr)
    delay = torch.where((torch.rand(B, 1, device=device, generator=gen) < torch.where(is_io, 0.5, 0.1)[:, None]),
                        U(1.0, 6.0, B, 1), torch.zeros(B, 1, device=device)).expand(-1, K)
    wane = torch.rand(B, 1, device=device, generator=gen) < 0.3
    wane_start = torch.where(wane, U(6.0, 60.0, B, 1), torch.full((B, 1), 1e4, device=device)).expand(-1, K)
    wane_rate = U(0.01, 0.15, B, 1).expand(-1, K)
    # IO: shift mixture weight towards the slowest / cured component in treatment arm
    slow = torch.argmax(torch.where(cured, torch.full_like(scale, 1e4), scale) * (w > 0), -1)
    shift = torch.where(is_io, U(0.0, 0.25, B), U(0.0, 0.05, B))
    w_t = w.clone()
    onehot = torch.nn.functional.one_hot(slow, K).float()
    w_t = w_t * (1 - shift[:, None]) + shift[:, None] * onehot
    # trial design
    age = U(52.0, 72.0, B)
    bg_mult = torch.exp(U(math.log(0.8), math.log(1.6), B))  # comorbidity / sex mix
    n_arm = torch.exp(U(math.log(80), math.log(700), B)).round()
    ratio2 = torch.rand(B, device=device, generator=gen) < 0.25       # 2:1 randomisation
    accrual = U(8.0, 40.0, B)
    ramp = U(0.0, 1.0, B)                                             # 0=uniform, 1=linear ramp-up
    dropout = torch.exp(U(math.log(1e-4), math.log(5e-3), B))         # per month
    # early cut: chosen later to hit a target event maturity; store desired control event frac
    mat = U(0.25, 0.85, B)
    return dict(w=w, w_t=w_t, fam=fam, scale=scale, shape=shape, cured=cured, hr=hr, delay=delay,
                wane_start=wane_start, wane_rate=wane_rate, age=age, bg_mult=bg_mult, n_arm=n_arm,
                ratio2=ratio2, accrual=accrual, ramp=ramp, dropout=dropout, mat=mat, is_io=is_io)


def _scenarios_lam(B, device, gen, lam, U):
    K = 3
    p_cure, shift_max, p_wane, p_delay, lsh, lhr = [lam[:, i] for i in range(6)]
    R = lambda: torch.rand(B, device=device, generator=gen)
    n_comp = torch.randint(1, K + 1, (B,), device=device, generator=gen)
    logits = torch.randn(B, K, device=device, generator=gen)
    logits = torch.where(torch.arange(K, device=device)[None] < n_comp[:, None], logits, torch.full_like(logits, -1e9))
    w = torch.softmax(logits, -1)
    fam = torch.randint(0, 4, (B, K), device=device, generator=gen)
    u = torch.rand(B, K, device=device, generator=gen)
    scale = torch.exp(math.log(2.0) + (lsh[:, None] - math.log(2.0)) * u)
    shape = torch.exp(U(math.log(0.5), math.log(3.0), B, K))
    has_cure = R() < p_cure
    cure_idx = torch.randint(0, K, (B,), device=device, generator=gen) % n_comp
    cured = torch.zeros(B, K, dtype=torch.bool, device=device)
    cured[torch.arange(B, device=device), cure_idx] = has_cure
    # log HR ~ N(lhr, 0.25^2) per component, shared with prob 0.5
    hr = torch.exp(lhr[:, None] + 0.25 * torch.randn(B, K, device=device, generator=gen)).clamp(0.2, 1.6)
    hr_shared = R() < 0.5
    hr = torch.where(hr_shared[:, None], hr[:, :1].expand(-1, K), hr)
    delay = torch.where((R() < p_delay)[:, None], U(1.0, 6.0, B, 1), torch.zeros(B, 1, device=device)).expand(-1, K)
    wane = (R() < p_wane)[:, None]
    wane_start = torch.where(wane, U(6.0, 60.0, B, 1), torch.full((B, 1), 1e4, device=device)).expand(-1, K)
    wane_rate = U(0.01, 0.15, B, 1).expand(-1, K)
    slow = torch.argmax(torch.where(cured, torch.full_like(scale, 1e4), scale) * (w > 0), -1)
    shift = shift_max * R()
    onehot = torch.nn.functional.one_hot(slow, K).float()
    w_t = w * (1 - shift[:, None]) + shift[:, None] * onehot
    age = U(52.0, 72.0, B)
    bg_mult = torch.exp(U(math.log(0.8), math.log(1.6), B))
    n_arm = torch.exp(U(math.log(80), math.log(700), B)).round()
    ratio2 = R() < 0.25
    return dict(w=w, w_t=w_t, fam=fam, scale=scale, shape=shape, cured=cured, hr=hr, delay=delay,
                wane_start=wane_start, wane_rate=wane_rate, age=age, bg_mult=bg_mult, n_arm=n_arm,
                ratio2=ratio2, accrual=U(8.0, 40.0, B), ramp=U(0.0, 1.0, B),
                dropout=torch.exp(U(math.log(1e-4), math.log(5e-3), B)), mat=U(0.25, 0.85, B),
                is_io=shift > 0.1, lam=lam)


def arm_survival(sc, t):
    """True survival (B,2,T) on grid t (months) for control (0) and treatment (1). Also excess-only."""
    Hc = _family_cumhaz(sc["fam"], sc["scale"], sc["shape"], t)                 # (B,K,T)
    Hc = torch.where(sc["cured"][..., None], torch.zeros_like(Hc), Hc)
    # treatment: hazard x HR(t); integrate numerically on t (assumed uniform fine grid)
    hz = torch.diff(Hc, dim=-1, prepend=torch.zeros_like(Hc[..., :1]))
    lhr = _hr_profile(t, sc["hr"], sc["delay"], sc["wane_start"], sc["wane_rate"])
    Ht = torch.cumsum(hz * torch.exp(lhr), -1)
    Sc = (sc["w"][..., None] * torch.exp(-Hc)).sum(1)
    St = (sc["w_t"][..., None] * torch.exp(-Ht)).sum(1)
    Sx = torch.stack([Sc, St], 1)
    hbg = gompertz_bg_hazard(sc["age"], t, mult=sc["bg_mult"])
    dt = t[1] - t[0]
    Sbg = torch.exp(-torch.cumsum(hbg, -1) * dt + hbg[:, :1] * dt)
    return Sx * Sbg[:, None, :], Sx, Sbg


def simulate(B, device="cuda", gen=None, io_frac=0.4, n_max=1400, lam=None):
    """Simulate B trials; returns life tables of the early cut and true survival on monthly grid."""
    sc = sample_scenarios(B, device, gen, io_frac, lam)
    t_f = torch.arange(0, H_OUT + DT, DT, device=device)               # fine grid
    S, Sx, Sbg = arm_survival(sc, t_f)                                  # (B,2,Tf)
    # patients: (B, 2, n_max) masked
    n0 = sc["n_arm"]
    n1 = torch.where(sc["ratio2"], 2 * n0, n0).clamp(max=n_max)
    n0 = torch.where(sc["ratio2"], n0, n0).clamp(max=n_max)
    nn = torch.stack([n0, n1], 1)
    idx = torch.arange(n_max, device=device)
    valid = idx[None, None, :] < nn[..., None]
    # event time via inverse transform on fine grid
    u = torch.rand(B, 2, n_max, device=device, generator=gen)
    # S decreasing: find first index where S <= u
    negS = -S.contiguous()
    pos = torch.searchsorted(negS, -u.contiguous())                     # first S < u
    T = torch.where(pos >= S.shape[-1], torch.full_like(u, 1e4), t_f[pos.clamp(max=S.shape[-1] - 1)] - DT * torch.rand_like(u))
    T = T.clamp_min(0.01)
    # entry times: mixture of uniform and linear ramp (density ~ t)
    v = torch.rand(B, 2, n_max, device=device, generator=gen)
    e_unif = v
    e_ramp = torch.sqrt(v)
    ramp = sc["ramp"][:, None, None]
    e = torch.where(torch.rand_like(v) < ramp, e_ramp, e_unif) * sc["accrual"][:, None, None]
    drop = -torch.log(torch.rand_like(v)) / sc["dropout"][:, None, None]
    # choose data cut so that the pooled event fraction ~ mat (bisection on calendar time)
    lo = sc["accrual"] * 0 + 6.0
    hi = torch.clamp(sc["accrual"] + 60.0, max=H_IN - 2.0)
    for _ in range(20):
        mid = (lo + hi) / 2
        fu = (mid[:, None, None] - e).clamp_min(0)
        ev = (T <= torch.minimum(fu, drop)) & valid & (e < mid[:, None, None])
        frac = ev.float().sum((1, 2)) / valid.float().sum((1, 2))
        too_many = frac > sc["mat"] * 0.75   # event fraction target (mat scaled)
        hi = torch.where(too_many, mid, hi)
        lo = torch.where(too_many, lo, mid)
    cut = (lo + hi) / 2
    cut = torch.maximum(cut, sc["accrual"] * 0.6 + 6)                  # at least 6 months after 60% accrual
    enrolled = valid & (e < cut[:, None, None])
    fu = (cut[:, None, None] - e).clamp_min(0)
    cens = torch.minimum(fu, drop)
    time = torch.minimum(T, cens)
    event = (T <= cens) & enrolled
    lt = life_table(time, event, enrolled, H_IN)
    t_out = torch.arange(0, H_OUT + 1, device=device).float()
    S_out = S[..., ::int(1 / DT)]
    Sbg_out = Sbg[..., ::int(1 / DT)]
    maxfu = (time * enrolled).amax((1, 2))
    # later data cut on the same patients: observed KM (actuarial, monthly) and its support
    cut2 = cut + 24.0 + 96.0 * torch.rand(B, device=device, generator=gen)
    enr2 = valid & (e < cut2[:, None, None])
    cens2 = torch.minimum((cut2[:, None, None] - e).clamp_min(0), drop)
    time2 = torch.minimum(T, cens2).clamp(max=H_OUT - 1e-3)
    event2 = (T <= cens2) & enr2
    lt2 = life_table(time2, event2, enr2, H_OUT)                      # (B,2,H_OUT,3)
    ar, ev2, ce2 = lt2[..., 0], lt2[..., 1], lt2[..., 2]
    q = ev2 / (ar - ce2 / 2).clamp_min(1)
    km2 = torch.cumprod(1 - q, -1)
    km2 = torch.cat([torch.ones_like(km2[..., :1]), km2], -1)         # (B,2,H_OUT+1)
    n_arm = enr2.float().sum(-1, keepdim=True)
    ok = (ar >= 0.1 * n_arm).all(1)                                    # both arms >=10% at risk
    tau2 = ok.float().cumprod(-1).sum(-1)                              # months of support
    return dict(lt=lt, S=S_out, Sbg=Sbg_out, t=t_out, cut=cut, maxfu=maxfu, sc=sc,
                time=time, event=event, enrolled=enrolled, km2=km2, tau2=tau2, cut2=cut2,
                lt_late=lt2[:, :, :H_IN].contiguous(), maxfu_late=(time2 * enr2).amax((1, 2)).clamp(max=H_IN))


def life_table(time, event, mask, H, width=1.0):
    """Monthly life table. time/event/mask (B,2,N). Returns (B,2,H,3): at_risk, events, censored."""
    nb = int(H / width)
    b = (time / width).floor().long().clamp(max=nb)                    # bin index; nb = beyond H
    B, A, N = time.shape
    ev = torch.zeros(B, A, nb + 1, device=time.device)
    ce = torch.zeros(B, A, nb + 1, device=time.device)
    ev.scatter_add_(2, b, (event & mask).float())
    ce.scatter_add_(2, b, (~event & mask).float())
    n0 = mask.float().sum(-1, keepdim=True)
    leaving = ev + ce
    at_risk = n0 - torch.cumsum(leaving, -1) + leaving
    return torch.stack([at_risk[..., :nb], ev[..., :nb], ce[..., :nb]], -1)


def life_table_np(time, event, H=H_IN):
    """Same for a single arm with numpy arrays (real data)."""
    import numpy as np
    nb = int(H)
    b = np.minimum(np.floor(time).astype(int), nb)
    ev = np.bincount(b, weights=event.astype(float), minlength=nb + 1)
    ce = np.bincount(b, weights=1 - event.astype(float), minlength=nb + 1)
    leaving = ev + ce
    ar = len(time) - np.cumsum(leaving) + leaving
    return np.stack([ar[:nb], ev[:nb], ce[:nb]], -1)
