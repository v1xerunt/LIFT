"""Compare the extrapolator against R baselines on E1 (synthetic) and E2 (KMDATA truncation).

python src/evaluate.py e1 runs/syn_v1/model.pt
python src/evaluate.py e2 runs/syn_v1/model.pt
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import Extrapolator, featurize, rmst
from realdata import trial_inputs, to_torch, km_grid, rmst_np

BASE = ["survivalpfn", "survextrap", "std_aic", "std_avg", "spline_aic", "spline_rel_aic", "mixcure_aic", "nmixcure_aic", "all_aic", "all_avg"]


def load_model(path, **kw):
    m = Extrapolator(**kw).cuda()
    m.load_state_dict(torch.load(path, map_location="cuda"))
    return m.eval()


@torch.no_grad()
def model_rmst(model, f, pad, meta, Sbg, taus, M=400):
    """taus: (B,) -> arrays (B,M,2) rmst samples."""
    out = []
    for i in range(0, f.shape[0], 100):
        S = model(f[i:i+100], pad[i:i+100], meta[i:i+100], Sbg[i:i+100], M=M)
        out.append(rmst(S, torch.as_tensor(taus[i:i+100], device=S.device, dtype=torch.float32)).cpu().numpy())
    return np.concatenate(out)


def r_rows(res_dir, tid, tau):
    p = Path(res_dir) / f"{tid}.csv"
    if not p.exists(): return {}
    r = pd.read_csv(p)
    r = r[r.stat.isin(["RMST", "dRMST"])]
    out = {}
    for m, g in r.groupby("method"):
        d = {}
        for arm, key in ((0, "c"), (1, "t"), (9, "d")):
            gg = g[g.arm == arm].sort_values("tau")
            if len(gg) == 0: continue
            d[key] = tuple(np.interp(tau, gg.tau, gg[c]) for c in ("est", "lo", "hi"))
        out[m] = d
    return out


def summarize(rows):
    df = pd.DataFrame(rows)
    g = df.groupby("method")
    s = pd.DataFrame(dict(
        n=g.size(),
        dRMST_mae=g.apply(lambda x: (x.d_est - x.d_true).abs().mean()),
        dRMST_medae=g.apply(lambda x: (x.d_est - x.d_true).abs().median()),
        dRMST_cov=g.apply(lambda x: ((x.d_lo <= x.d_true) & (x.d_true <= x.d_hi)).mean()),
        dRMST_width=g.apply(lambda x: (x.d_hi - x.d_lo).median()),
        RMST_relerr=g.apply(lambda x: pd.concat([(x.c_est - x.c_true).abs() / x.c_true, (x.t_est - x.t_true).abs() / x.t_true]).mean()),
        RMST_cov=g.apply(lambda x: pd.concat([(x.c_lo <= x.c_true) & (x.c_true <= x.c_hi), (x.t_lo <= x.t_true) & (x.t_true <= x.t_hi)]).mean()),
    ))
    return s.sort_values("dRMST_mae")


def widen(est, lo, hi, sd):
    """add independent N(0, sd^2) observation noise to an interval (normal approx per side)."""
    if sd is None or sd == 0: return lo, hi
    z = 1.96 * sd
    return est - np.sqrt((est - lo) ** 2 + z ** 2), est + np.sqrt((hi - est) ** 2 + z ** 2)


def collect(ids, taus, truth, model_samples, res_dir, label="ours", sds=None):
    """sds: optional (B,2) sampling SDs of the observed truth RMST per arm; intervals of all methods
    are widened by the same observation noise, so they become prediction intervals for the observed value."""
    rows = []
    for i, tid in enumerate(ids):
        tc, tt = truth[i]
        base = dict(id=tid, tau=taus[i], c_true=tc, t_true=tt, d_true=tt - tc)
        if model_samples is not None:
            s = model_samples[i]; d = s[:, 1] - s[:, 0]
            rows.append(dict(base, method=label, c_est=np.median(s[:, 0]), t_est=np.median(s[:, 1]), d_est=np.median(d),
                             c_lo=np.quantile(s[:, 0], .025), c_hi=np.quantile(s[:, 0], .975),
                             t_lo=np.quantile(s[:, 1], .025), t_hi=np.quantile(s[:, 1], .975),
                             d_lo=np.quantile(d, .025), d_hi=np.quantile(d, .975)))
        for m, d in r_rows(res_dir, tid, taus[i]).items():
            if m not in BASE or len(d) < 3: continue
            rows.append(dict(base, method=m, c_est=d["c"][0], c_lo=d["c"][1], c_hi=d["c"][2], t_est=d["t"][0],
                             t_lo=d["t"][1], t_hi=d["t"][2], d_est=d["d"][0], d_lo=d["d"][1], d_hi=d["d"][2]))
    if sds is not None:
        pos = {tid: i for i, tid in enumerate(ids)}
        for r in rows:
            sc, st = sds[pos[r["id"]]]
            r["c_lo"], r["c_hi"] = widen(r["c_est"], r["c_lo"], r["c_hi"], sc)
            r["t_lo"], r["t_hi"] = widen(r["t_est"], r["t_lo"], r["t_hi"], st)
            r["d_lo"], r["d_hi"] = widen(r["d_est"], r["d_lo"], r["d_hi"], np.hypot(sc, st))
    return rows


def e1(model_path, n=300, run="syn_v1", lam_known=True, n_meta=None):
    d = torch.load(ROOT / f"runs/{run}/test_meta.pt")
    v2 = "meta" in d and d["meta"].shape[1] == 10
    model = load_model(model_path, n_meta=n_meta or (10 if v2 else 6))
    lt, Sbg, maxfu = d["lt"][:n].cuda(), d["Sbg"][:n].cuda(), d["maxfu"][:n].cuda()
    if v2:
        meta = d["meta"][:n].cuda().clone()
        meta[:, 3] = float(lam_known)
        if not lam_known: meta[:, 4:] = 0
    else:
        from train_syn import batch
        torch.manual_seed(0)
        dd, f_all, pad_all, meta_all = batch(2000, torch.Generator(device="cuda").manual_seed(12345))
        assert torch.allclose(dd["lt"][:n].cpu(), d["lt"][:n]), "test batch mismatch"
        meta = meta_all[:n]
    f, pad = featurize(lt, Sbg, maxfu, meta)
    out = {}
    for tau in (60.0, 120.0):
        taus = np.full(n, tau)
        samp = model_rmst(model, f, pad, meta, Sbg, taus)
        tr = rmst(d["S"][:n], torch.full((n,), tau)).numpy()
        sid = [f"s{i:04d}" for i in range(n)]
        rows = collect(sid, taus, tr, samp, ROOT / f"results/r_{run}")
        for bdir in (f"sx_{run}", f"pfn_{run}"):
            rows += collect(sid, taus, tr, None, ROOT / "results" / bdir, "x")
        out[tau] = summarize(rows)
        print(f"== E1 tau={tau}\n", out[tau].round(3).to_string())
    return out


def e2(model_path, tag="e2_f50", meta_fn=None, label="ours"):
    base = ROOT / "data/proc" / tag
    meta = pd.read_csv(base / "meta.csv")
    meta = meta[meta.endpoint.isin(["OS"]) & (meta.tau_truth >= 12) & (meta.events_early >= 20)].reset_index(drop=True)
    items, truth, taus = [], [], []
    for _, r in meta.iterrows():
        df = pd.read_csv(base / "early" / f"{r.id}.csv")
        full = pd.read_csv(base / "early" / f"{r.id}_full.csv")
        tau = min(r.tau_truth, 240.0)
        grid = np.arange(241.0)
        tr = [rmst_np(km_grid(full.time.values[full.arm == a], full.event.values[full.arm == a], grid), tau) for a in (0, 1)]
        items.append(trial_inputs(df, io=float(r.cls == "Immunotherapy")))
        truth.append(tr); taus.append(tau)
    model = load_model(model_path)
    f, pad, mt, Sbg = to_torch(items)
    samp = model_rmst(model, f, pad, mt, Sbg, np.array(taus))
    rows = collect([i.replace("_", "-") for i in meta.id], np.array(taus), truth, samp, ROOT / f"results/r_{tag}", label)
    df = pd.DataFrame(rows).merge(meta[["id", "year", "cls", "cancer"]].assign(id=lambda x: x.id.str.replace("_", "-")), on="id")
    # extrapolation share: restrict to trials where tau > early max follow-up
    s = summarize(rows)
    print("== E2 all\n", s.round(3).to_string())
    return df, s


if __name__ == "__main__":
    which, mp = sys.argv[1], sys.argv[2]
    {"e1": e1, "e2": e2}[which](mp)
