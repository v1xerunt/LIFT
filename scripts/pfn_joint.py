#!/usr/bin/env python
"""SurvivalPFN JOINT two-arm baseline (2026-12-11): both arms in ONE context, covariate = arm indicator (0/1),
queried at arm = 0 and arm = 1, so both arms' predictions come from the same context (and the same bootstrap draw).
Copy of pfn_baseline.py; differences are marked 'joint'. Method name: survivalpfn_joint.
Bootstrap: rows resampled with replacement WITHIN each arm (arm sizes fixed), one context per draw.
Usage (joint):  python scripts/pfn_joint.py <in_dir> <out_dir> [--B 50] [--ids a,b] [--limit N]   -> method survivalpfn_joint

Original description of the single-arm version follows.
SurvivalPFN baseline for per-trial OS extrapolation (no covariates).

Usage:  python scripts/pfn_baseline.py <in_dir> <out_dir> [--B 50] [--ids a,b] [--limit N]

in_dir/<id>.csv : columns arm,time,event (months; arm 0 = control, 1 = treatment). <id>_bg.csv is ignored.
out_dir/<id>.csv: columns method,arm,stat,tau,est,lo,hi  (same schema as scripts/baselines.R), method = "survivalpfn"
    stat="RMST"  arm 0/1   tau in TAUS            est = full-context prediction, lo/hi = 2.5/97.5% bootstrap quantiles
    stat="dRMST" arm 9     (arm 1 minus arm 0; bootstrap draws paired by index)
    stat="S"     arm 0/1   tau = 0..240 (month grid) est = full-context S(t); lo/hi = NA (as in baselines.R)
Trials whose out_dir/<id>.csv already exists are skipped.

Model: SurvivalPFN release checkpoint (shi-ang/SurvivalPFN, survivalpfn_v0.1.pt) via third_party/SurvivalPFN.
 * One arm = one context table: covariates = a single constant 0 column (dummy), T = time, delta = event.
   A single query row (the same constant covariate, event-time query) gives the arm's posterior-predictive
   event-time distribution (1024-bin histogram, last bin = residual mass beyond the last finite edge).
 * Time axis: the checkpoint's own default "lognormal" transform (lognormal2normal; z-grid [-5, 5] with 1023 finite bins),
   moment-matched to mean/std of the context times. It is NOT the quantile (ECDF) axis, so the grid extends past
   max(t_i). S(t) = linear interpolation of the histogram tail sum between bin edges; for t beyond the last finite
   edge S = residual mass of the last bin. No temperature calibration (SurvivalEstimator default, T=1).
 * RMST(tau) = trapezoid area of S on the monthly grid 0..tau.
 * Uncertainty: nonparametric bootstrap of the arm's context (rows resampled with replacement, size n), B resamples,
   each one a separate forward pass (batched). This reflects sampling uncertainty of the context, not the PPD spread.
"""
import argparse
import glob
import os
import sys
import time
import zlib

# GPU policy: default to GPU 5 only; never GPU 7. (set CUDA_VISIBLE_DEVICES yourself to override, except 7)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")
if "7" in os.environ["CUDA_VISIBLE_DEVICES"].replace(" ", "").split(","):
    sys.exit("refusing to use GPU 7")

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "SurvivalPFN"))
from survivalpfn import SurvivalEstimator  # noqa: E402
from survivalpfn.models.utils import HistogramDistribution  # noqa: E402

TAUS = np.array([24, 36, 48, 60, 72, 84, 96, 108, 120, 180, 240])
TGRID = np.arange(0, 241)
METHOD = "survivalpfn_joint"
MAX_TOKENS = 40000  # context rows per forward chunk (keeps GPU memory well below 10 GB)
GPU_MEM_CAP_GB = 9.0


def rmst_grid(S, taus=TAUS):
    """S: (..., 241) on the monthly grid; trapezoid area up to each tau -> (..., len(taus))."""
    cum = np.concatenate([np.zeros(S.shape[:-1] + (1,)), np.cumsum((S[..., 1:] + S[..., :-1]) / 2, axis=-1)], axis=-1)
    return cum[..., taus]


def load_model(device):
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download("shi-ang/SurvivalPFN", "survivalpfn_v0.1.pt", local_files_only=True)
    except Exception:
        path = hf_hub_download("shi-ang/SurvivalPFN", "survivalpfn_v0.1.pt")
    est = SurvivalEstimator(device=device, model_path=path)  # local path -> no download into ~/.cache
    est.load_model()
    est.icl_model.eval()
    assert est.icl_model.time_transform == "lognormal"
    return est, path


@torch.no_grad()
def predict_S(est, T, D, X, tgrid_t):
    """joint: T, D, X: (b, n) arrays (b contexts of size n; X = arm 0/1). Returns S (b, 2, G) for queries arm 0 / arm 1,
    and per-context medians (b, 2)."""
    dev = est.device
    b, n = T.shape
    chunk = max(1, MAX_TOKENS // (n + 2))
    S_all, med_all = [], []
    for s in range(0, b, chunk):
        Tc = torch.from_numpy(T[s : s + chunk]).to(dev, torch.float32)
        Dc = torch.from_numpy(D[s : s + chunk]).to(dev, torch.float32)
        Xc = torch.from_numpy(X[s : s + chunk]).to(dev, torch.float32)[..., None]
        k = Tc.shape[0]
        Xq = torch.tensor([[0.0], [1.0]], device=dev)[None].expand(k, 2, 1).contiguous()
        logits, centers, edges = est.icl_model.predict(
            X_context=Xc, delta_context=Dc, T_context=Tc, X_query=Xq,
            temperature=torch.tensor([est.temperature], device=dev),
        )  # (k,1,2,nbins)
        Sq, mq = [], []
        for q in (0, 1):
            dist = HistogramDistribution(logits=logits[:, 0, q], bin_edges=edges[:, 0, q], bin_centers=centers[:, 0, q])
            Sq.append(dist.survival_function(tgrid_t).cpu().numpy()); mq.append(dist.median().cpu().numpy())
        S_all.append(np.stack(Sq, 1)); med_all.append(np.stack(mq, 1))
    return np.concatenate(S_all).astype(np.float64), np.concatenate(med_all)


def km_summary(T, D):
    """KM median and KM S / RMST at the largest observed time (sanity checks only)."""
    from lifelines import KaplanMeierFitter

    km = KaplanMeierFitter().fit(T, D)
    tmax = float(T.max())
    ts = np.linspace(0, tmax, 4001)
    S = km.survival_function_at_times(ts).values
    return float(km.median_survival_time_), float(S[-1]), float(np.trapezoid(S, ts)), tmax


def run_trial(est, df, B, rng, tgrid_t):
    """joint: one context with both arms; stratified bootstrap (within arm)."""
    T = df.time.values.astype(np.float64); D = df.event.values.astype(np.float64); A = df.arm.values.astype(np.float64)
    n = len(T)
    pos = [np.where(A == a)[0] for a in (0, 1)]
    idx = np.empty((B, n), dtype=int)
    for b in range(B):
        while True:
            idx[b] = np.concatenate([rng.choice(p, size=len(p), replace=True) for p in pos])
            if all(D[idx[b]][A[idx[b]] == a].sum() > 0 for a in (0, 1)): break
    Tb = np.concatenate([T[None], T[idx]]).astype(np.float32)
    Db = np.concatenate([D[None], D[idx]]).astype(np.float32)
    Xb = np.concatenate([A[None], A[idx]]).astype(np.float32)
    S, med = predict_S(est, Tb, Db, Xb, tgrid_t)
    S = np.clip(S, 0.0, 1.0)
    res = {a: (S[0, a], S[1:, a]) for a in (0, 1)}
    diag = [dict(arm=a, n=len(pos[a]), events=int(D[pos[a]].sum()), pfn_median=float(med[0, a]), S240=float(S[0, a, 240]))
            for a in (0, 1)]
    rows = []
    r = {a: (rmst_grid(res[a][0]), rmst_grid(res[a][1])) for a in (0, 1)}
    for a in (0, 1):
        est_a, dr = r[a]
        rows.append(pd.DataFrame(dict(method=METHOD, arm=a, stat="RMST", tau=TAUS, est=est_a,
                                      lo=np.quantile(dr, 0.025, axis=0), hi=np.quantile(dr, 0.975, axis=0))))
        rows.append(pd.DataFrame(dict(method=METHOD, arm=a, stat="S", tau=TGRID, est=res[a][0], lo=np.nan, hi=np.nan)))
    dd = r[1][1] - r[0][1]  # same bootstrap context for both arms
    rows.append(pd.DataFrame(dict(method=METHOD, arm=9, stat="dRMST", tau=TAUS, est=r[1][0] - r[0][0],
                                  lo=np.quantile(dd, 0.025, axis=0), hi=np.quantile(dd, 0.975, axis=0))))
    return pd.concat(rows, ignore_index=True), diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--B", type=int, default=50, help="bootstrap resamples per arm")
    ap.add_argument("--ids", default=None, help="comma-separated trial ids (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="process at most N not-yet-done trials")
    ap.add_argument("--device", default="cuda:0", help="device index within CUDA_VISIBLE_DEVICES")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(args.in_dir, "*.csv")) if not f.endswith("_bg.csv"))
    if args.ids:
        ids = [i for i in ids if i in set(args.ids.split(","))]
    todo = [i for i in ids if not os.path.exists(os.path.join(args.out_dir, i + ".csv"))]
    if args.limit:
        todo = todo[: args.limit]
    print(f"trials: {len(ids)}, to do: {len(todo)}, B={args.B}, device={args.device}, "
          f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    if not todo:
        return
    if args.device.startswith("cuda"):
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_MEM_CAP_GB * 1e9 / tot))
    est, ckpt = load_model(args.device)
    print("checkpoint:", ckpt, flush=True)
    tgrid_t = torch.from_numpy(TGRID.astype(np.float32)).to(args.device)

    diag_path = os.path.join(ROOT, "logs", f"{os.path.basename(os.path.normpath(args.out_dir))}_diag.csv")
    os.makedirs(os.path.dirname(diag_path), exist_ok=True)
    t_start = time.time()
    for k, tid in enumerate(todo):
        t0 = time.time()
        try:
            df = pd.read_csv(os.path.join(args.in_dir, tid + ".csv"))
            rng = np.random.default_rng(zlib.crc32(tid.encode()))
            out, diag = run_trial(est, df, args.B, rng, tgrid_t)
        except Exception as e:  # keep going; failed trials have no output and are retried on the next run
            print(f"[{tid}] FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        tmp = os.path.join(args.out_dir, tid + ".csv.tmp")
        out.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(args.out_dir, tid + ".csv"))
        dg = pd.DataFrame(diag)
        dg.insert(0, "id", tid)
        dg.to_csv(diag_path, mode="a", header=not os.path.exists(diag_path), index=False)
        if (k + 1) % 10 == 0 or k < 3 or k + 1 == len(todo):
            print(f"[{k+1}/{len(todo)}] {tid} {time.time()-t0:.1f}s (elapsed {time.time()-t_start:.0f}s, "
                  f"peak GPU {torch.cuda.max_memory_allocated()/1e9:.2f} GB)", flush=True)
    print(f"done in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
