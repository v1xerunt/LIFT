"""Arm-level landmark survival accuracy on the E3 real pairs (complements the RMST-based E3 and E6b).

For every E3 pair and arm: S(L) at L = 24, 36, 60 months and at the truth horizon tau (only where the later cut has
>= max(10, 5% N) at risk and L is beyond the early cut's follow-up). Ours = median of the frozen v4 model samples
(main setting: trial-specific effect prior, eb.main_S); standard methods = the same R fits used in E3 (results/r_real). Error in percentage points.
Also reports the tail error split by input maturity (median follow-up proxy: early-cut max FU) and by drug class.

python src/landmark_e3.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_real import build_items, bank_of, pair_id, is_io
from realdata import km_grid
from eb import load, main_S

rng = np.random.default_rng(5)
METHODS = ["std_aic", "std_avg", "spline_rel_aic", "spline_aic", "mixcure_aic"]


def boot(df, f, B=3000):
    ids = df.trial.unique(); G = {k: g for k, g in df.groupby("trial")}
    v = [f(pd.concat([G[k] for k in rng.choice(ids, len(ids))])) for _ in range(B)]
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


@torch.no_grad()
def main():
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    pairs, _ = build_items(cv, np.random.default_rng(0))
    model = load(ROOT / "runs/syn_v4/model.pt"); b = bank_of(pairs)
    S = main_S(model, b, M=800).cpu().numpy()          # (n, M, 2, 241)
    rows = []
    for i, p in enumerate(pairs):
        pid = pair_id(p); f = ROOT / "results/r_real" / f"{pid}.csv"
        R = pd.read_csv(f) if f.exists() else None
        for arm in (0, 1):
            d = p["late"][arm]; n = len(d)
            fu = p["df"][p["df"].arm == arm].time.max()
            for lab, L in (("24", 24.0), ("36", 36.0), ("60", 60.0), ("tau", float(np.floor(p["tau"])))):
                if L <= fu or (d.time.values >= L).sum() < max(10, 0.05 * n): continue
                obs = float(km_grid(d.time.values, d.event.values, np.array([L]))[0])
                s = S[i, :, arm, int(L)]
                row = dict(id=pid, trial=p["trial"], io=is_io(p["drug_class"]), arm="control" if arm == 0 else "experimental",
                           landmark=lab, L=L, mult=L / fu, fu=fu, obs=obs, ours=float(np.median(s)),
                           cover=float(np.quantile(s, .025) <= obs <= np.quantile(s, .975)), err_ours=100 * (np.median(s) - obs))
                if R is not None:
                    for m in METHODS:
                        x = R[(R.method == m) & (R.stat == "S") & (R.arm == arm)].sort_values("tau")
                        if len(x): row[f"err_{m}"] = 100 * (float(np.interp(L, x.tau, x.est)) - obs)
                rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(ROOT / "results/landmark_e3.csv", index=False)
    print(f"{len(d)} arm-landmark targets from {d.id.nunique()} pairs / {d.trial.nunique()} trials")
    cols = ["err_ours"] + [f"err_{m}" for m in METHODS]
    for lab in ("24", "36", "60", "tau", "all"):
        x = d if lab == "all" else d[d.landmark == lab]
        if len(x) < 5: continue
        out = []
        for c in cols:
            y = x.dropna(subset=[c]); lo, hi = boot(y, lambda z: z[c].abs().mean())
            out.append(f"{c[4:]} {y[c].abs().mean():.1f} ({lo:.1f}-{hi:.1f}) bias {y[c].mean():+.1f}")
        print(f"L={lab:4s} n={len(x):3d} | " + " | ".join(out))
    print("\nby arm (all landmarks): MAE / bias")
    for a, x in d.groupby("arm"):
        print(f"  {a:12s} n={len(x):3d} " + " | ".join(f"{c[4:]} {x[c].abs().mean():.1f}/{x[c].mean():+.1f}" for c in cols))
    print("\nby input maturity (early-cut max FU) and extrapolation multiple, ours vs std_avg / spline_rel_aic (MAE pp)")
    d["fu_bin"] = pd.cut(d.fu, [0, 20, 30, 300], labels=["FU<=20", "20-30", ">30"])
    d["mult_bin"] = pd.cut(d.mult, [0, 1.5, 2.5, 99], labels=["<=1.5x", "1.5-2.5x", ">2.5x"])
    for k in ("fu_bin", "mult_bin"):
        for v, x in d.groupby(k, observed=True):
            print(f"  {k} {v:9s} n={len(x):3d} ours {x.err_ours.abs().mean():.1f} (bias {x.err_ours.mean():+.1f}) | std_avg "
                  f"{x.err_std_avg.abs().mean():.1f} ({x.err_std_avg.mean():+.1f}) | spline_rel {x.err_spline_rel_aic.abs().mean():.1f} "
                  f"({x.err_spline_rel_aic.mean():+.1f})")
    print(f"\nours 95% interval coverage of observed landmark: {100 * d.cover.mean():.0f}%")
    print("\nlargest ours errors:")
    print(d.reindex(d.err_ours.abs().sort_values(ascending=False).index).head(12)[
        ["trial", "arm", "landmark", "fu", "mult", "obs", "ours", "err_ours", "err_std_avg", "err_spline_rel_aic"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
