"""Extra error of Guyot without numbers-at-risk (N + total events only) on KMDATA validation panels.
Uses the same digitised curves as reconstruct.py val; compares RMST at last common time vs KMDATA IPD."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import reconstruct as R, guyot as G

ROOT = R.ROOT
val = pd.read_csv(ROOT / "data/real/_work/val/validation.csv")
val = val[val.status == "ok"].drop_duplicates(["task", "arm"])
tasks = pd.read_csv(R.FIG / "reading_tasks.csv")
key = pd.read_csv(ROOT / "data/raw/kmdata_key.csv")
rows = []
for tid, g in val.groupby("task"):
    t = tasks[tasks.task_id == tid].iloc[0]
    res = R.process_task(t, json.load(open(ROOT / t.out_json)))
    for _, v in g.iterrows():
        a = next((x for x in res["arms"] if x["name"] == v.arm), None)
        if a is None:
            continue
        k = key[key.name == v.kmdata].iloc[0]
        kd = pd.read_csv(ROOT / "data/raw/kmdata" / (re.sub(r"[()\-]", "_", k["name"]) + ".csv"))
        n_km = int(v.n_km)
        # unit factor used by the validator (data-range based)
        um = sorted(set(R.U2M.values()), key=lambda u: abs(np.log((a["time"].max() / u) / kd.time.max())))[0]
        km_arm = kd.groupby("arm").filter(lambda x: len(x) == n_km)
        if km_arm.arm.nunique() != 1:
            # several arms with same N: use the one matched by the validator (order of kmdata_arm)
            names = [s.strip() for s in str(k.arm_names).split("|")]
            ai = names.index(v.kmdata_arm) if v.kmdata_arm in names else 0
            km_arm = kd[kd.arm == ai]
        tk0, Sk0 = G.km(km_arm.time.values, km_arm.event.values)
        E = int(km_arm.event.sum())
        dt, dS = a["digit_t"] / um, a["digit_S"]
        out = dict(kmdata=v.kmdata, arm=v.arm, outcome=v.outcome, N=a["n0"], E_true=E)
        variants = {"with_atrisk": (a["time"] / um, a["event"]),
                    "noatrisk_E_uniform": G.reconstruct_noatrisk(dt, dS, a["n0"], E, "uniform"),
                    "noatrisk_E_late": G.reconstruct_noatrisk(dt, dS, a["n0"], E, "late"),
                    "noatrisk_noE": G.reconstruct_noatrisk(dt, dS, a["n0"], None)}
        tau = min(dt.max(), km_arm.time.max())
        r0 = G.rmst(tk0, Sk0, tau)
        for nm, (tt, ee) in variants.items():
            tk, Sk = G.km(tt, ee)
            out[f"rmst_{nm}"] = (G.rmst(tk, Sk, tau) - r0) / r0
            out[f"ev_{nm}"] = int(ee.sum())
            # tail check: S at 75% of follow-up
            tq = 0.75 * tau
            out[f"dS75_{nm}"] = float(G.surv_at(tk, Sk, tq)[0] - G.surv_at(tk0, Sk0, tq)[0])
            # numbers at risk at 25/50/75% of follow-up vs KMDATA truth (information content of the IPD)
            qs = [0.25 * tau, 0.5 * tau, 0.75 * tau]
            out[f"risk_{nm}"] = float(np.mean([abs((tt >= q).sum() - (km_arm.time.values >= q).sum()) for q in qs]) / a["n0"])
            out[f"evrel_{nm}"] = (int(ee.sum()) - E) / E
        rows.append(out)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data/real/_work/val/validation_noatrisk.csv", index=False)
pd.set_option("display.width", 250)
print(df[["kmdata", "arm", "N", "E_true"] + [c for c in df if c.startswith("rmst_")]].round(4).to_string())
for c in [c for c in df if c.split("_")[0] in ("rmst", "dS75", "risk", "evrel")]:
    print(f"{c:28s} median|.| {100*df[c].abs().median():.2f}%  max|.| {100*df[c].abs().max():.2f}%")
