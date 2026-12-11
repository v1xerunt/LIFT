"""Robustness to the background-mortality source: each trial's own country mix instead of UK-only life tables.

Country mix: data/real/trial_country_weights.csv (ClinicalTrials.gov site shares, or region shares from the paper,
scripts/country_weights.py).  Background hazard (primary, 'ratio-adjusted'): ONS UK hazard x [WHO country-mix hazard /
WHO GBR hazard] at every month, so that the ONS/WHO source difference cancels and only the country mix changes;
'who' = the WHO country-mix hazard itself (secondary).
  A. per-trial background mortality: 5- and 10-year cumulative, UK vs country mix
  B. M2: SMR by year since randomisation (IO experimental / control arms), UK vs country mix
  C. E3: our model (main setting, eb.main_S) RMST gain / per-arm error, UK vs country mix; arm-level landmarks (landmark_e3 rule)

CUDA_VISIBLE_DEVICES=5 python src/country_bg.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from realdata import bg_hazard_lt, bg_hazard_country, trial_inputs, km_grid
from run_real import build_items, pair_id, is_io
from mechanisms import comparisons, events_pt, re_pool
from eb import load, Bank, main_S
from model import rmst

rng = np.random.default_rng(31)
W = pd.read_csv(ROOT / "data/real/trial_country_weights.csv")
WT = {t: dict(zip(g.iso3, g.weight)) for t, g in W.groupby("trial")}
BASIS = W.groupby("trial").basis.first().to_dict()


def h_country(trial, age, male, mode="ratio"):
    w = WT.get(trial)
    if w is None: return bg_hazard_lt(age, male)
    hw = bg_hazard_country(age, male, w)
    if mode == "who": return hw
    return bg_hazard_lt(age, male) * hw / bg_hazard_country(age, male, {"GBR": 1.0})


def with_bg(x, h):
    x = dict(x); x["h"] = h.astype(np.float32)
    x["Sbg"] = np.exp(-np.concatenate([[0], np.cumsum(h[:-1])])).astype(np.float32); return x


def part_a():
    print("A. background mortality by trial (cohort at the trial's median age / sex mix)")
    from run_real import demographics
    out = []
    for t in sorted(WT):
        age, male = demographics(t)
        hu, hc = bg_hazard_lt(age, male), h_country(t, age, male)
        cu = lambda h, y: 1 - np.exp(-h[:12 * y].sum())
        out.append(dict(trial=t, basis=BASIS[t], age=age, male=male, uk5=cu(hu, 5), mix5=cu(hc, 5), uk10=cu(hu, 10), mix10=cu(hc, 10)))
    a = pd.DataFrame(out); a["ratio5"] = a.mix5 / a.uk5
    print(f"   5-y background death, country mix / UK: median {a.ratio5.median():.2f}, range {a.ratio5.min():.2f}-{a.ratio5.max():.2f}; "
          f"trials with |ratio-1| > 20%: {int(((a.ratio5 - 1).abs() > 0.2).sum())}/{len(a)}")
    print(a.sort_values("ratio5").iloc[np.r_[0:4, -6:0]][["trial", "basis", "uk5", "mix5", "ratio5"]].round(3).to_string(index=False))
    a.to_csv(ROOT / "results/country_bg_trials.csv", index=False)


def part_b():
    print("\nB. M2 SMR (observed / expected deaths), pooled random effects, by year since randomisation")
    comps = comparisons(); rows = []
    for c in comps:
        hs = {"uk": bg_hazard_lt(c["age"], c["male"]), "mix": h_country(c["trial"], c["age"], c["male"]),
              "who": h_country(c["trial"], c["age"], c["male"], "who")}
        for arm, d in (("control", c["ctrl"]), ("experimental", c["trt"])):
            for y in range(10):
                a, b = 12 * y, 12 * (y + 1); ev, pt = events_pt(d, a, b)
                if pt < 5 or ev < 1: continue
                r = dict(trial=c["trial"], io=c["io"], cancer=c["cancer"], arm=arm, year=y + 1, O=ev, v=1 / ev)
                for k, h in hs.items(): r[f"logsmr_{k}"] = np.log(ev / (h[a:b].mean() * 12 * pt))
                rows.append(r)
    sm = pd.DataFrame(rows); sm.to_csv(ROOT / "results/m2_smr_country.csv", index=False)
    for io in (True, False):
        for arm in ("experimental", "control"):
            g = sm[(sm.io == io) & (sm.arm == arm)]; line = []
            for y, gy in g.groupby("year"):
                if len(gy) < 3: continue
                p = {k: re_pool(gy[f"logsmr_{k}"], gy.v) for k in ("uk", "mix", "who")}
                line.append(f"y{y} {np.exp(p['uk']['est']):.1f} -> {np.exp(p['mix']['est']):.1f} "
                            f"({np.exp(p['mix']['lo']):.1f}-{np.exp(p['mix']['hi']):.1f}; who {np.exp(p['who']['est']):.1f}) k={p['uk']['k']}")
            print(f"   {'IO   ' if io else 'nonIO'} {arm:12s} UK -> country: " + " | ".join(line[:7]))
    mel = sm[sm.cancer.astype(str).str.contains("elanoma") & (sm.arm == "experimental") & (sm.year >= 7)]
    if len(mel): print(f"   melanoma experimental arms, years 7-10: SMR UK {np.exp(mel.logsmr_uk).round(1).tolist()} -> country "
                       f"{np.exp(mel.logsmr_mix).round(1).tolist()}")


@torch.no_grad()
def part_c():
    print("\nC. E3 with country-mix background (our model, main setting: trial-specific effect prior); identical seeds for UK and country runs")
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    pairs, _ = build_items(cv, np.random.default_rng(0))
    model = load(ROOT / "runs/syn_v4/model.pt")
    base = [trial_inputs(p["df"], age=p["age"], male_frac=p.get("male")) for p in pairs]
    variants = {"uk": base, "mix": [with_bg(x, h_country(p["trial"], p["age"], p.get("male") if p.get("male") is not None else 0.6))
                                    for x, p in zip(base, pairs)]}
    res = {}
    for k, items in variants.items():
        b = Bank(items, [p["truth"] for p in pairs], [p["tau"] for p in pairs]); S = main_S(model, b, M=800)
        res[k] = (rmst(S, b.taus).cpu().numpy(), S.cpu().numpy())
    truth = np.array([p["truth"] for p in pairs]); trials = np.array([p["trial"] for p in pairs])
    out = pd.DataFrame(dict(id=[pair_id(p) for p in pairs], trial=trials, d_true=truth[:, 1] - truth[:, 0]))
    for k, (R, _) in res.items():
        med = np.median(R, 1); dd = np.median(R[:, :, 1] - R[:, :, 0], 1)
        out[f"d_{k}"] = dd; out[f"c_{k}"] = med[:, 0] - truth[:, 0]; out[f"t_{k}"] = med[:, 1] - truth[:, 1]
    for k in res:
        e = (out[f"d_{k}"] - out.d_true).abs()
        print(f"   {k:4s} gain MAE {e.mean():.3f} | per-arm RMST MAE control {out[f'c_{k}'].abs().mean():.2f} experimental {out[f't_{k}'].abs().mean():.2f}")
    diff = (out.d_mix - out.d_true).abs() - (out.d_uk - out.d_true).abs()
    ids = out.trial.unique(); G = {t: g for t, g in out.assign(diff=diff).groupby("trial")}
    v = [pd.concat([G[t] for t in rng.choice(ids, len(ids))])["diff"].mean() for _ in range(3000)]
    print(f"   gain MAE change (country - UK): {diff.mean():+.3f} months ({np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f}); "
          f"largest |change in predicted gain|: {(out.d_mix - out.d_uk).abs().max():.2f} months ({out.trial[(out.d_mix - out.d_uk).abs().idxmax()]})")
    # arm-level landmarks (same rule as landmark_e3)
    L_rows = []
    for i, p in enumerate(pairs):
        for arm in (0, 1):
            d = p["late"][arm]; fu = p["df"][p["df"].arm == arm].time.max()
            for lab, L in (("24", 24.0), ("36", 36.0), ("60", 60.0), ("tau", float(np.floor(p["tau"])))):
                if L <= fu or (d.time.values >= L).sum() < max(10, 0.05 * len(d)): continue
                obs = float(km_grid(d.time.values, d.event.values, np.array([L]))[0])
                L_rows.append(dict(trial=p["trial"], fu=fu, **{f"e_{k}": 100 * (np.median(res[k][1][i, :, arm, int(L)]) - obs) for k in res}))
    L = pd.DataFrame(L_rows)
    for k in res:
        print(f"   {k:4s} arm-level landmark MAE {L[f'e_{k}'].abs().mean():.2f} pp, bias {L[f'e_{k}'].mean():+.2f} (n={len(L)})")
    out.to_csv(ROOT / "results/country_bg_e3.csv", index=False)


if __name__ == "__main__":
    part_a(); part_b(); part_c()
