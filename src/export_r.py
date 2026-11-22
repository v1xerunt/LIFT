"""Export synthetic test trials and E2 early cuts to R-baseline input dirs."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from realdata import trial_inputs, write_r_inputs


def syn(n=300, src="runs/syn_v1/test_meta.pt", out="data/proc/r_in/syn"):
    d = torch.load(ROOT / src)
    o = ROOT / out; o.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        m = d["enrolled"][i]
        rows = []
        for a in (0, 1):
            t = d["time"][i, a][m[a]].numpy(); e = d["event"][i, a][m[a]].numpy().astype(int)
            rows.append(pd.DataFrame(dict(arm=a, time=np.maximum(t, 1e-3), event=e)))
        df = pd.concat(rows)
        Sbg = d["Sbg"][i].numpy().astype(float)
        h = np.append(-np.diff(np.log(Sbg)), -np.diff(np.log(Sbg))[-1])
        df.to_csv(o / f"s{i:04d}.csv", index=False)
        pd.DataFrame(dict(t=np.arange(241), h=h)).to_csv(o / f"s{i:04d}_bg.csv", index=False)


def e2(tag="e2_f50", endpoints=("OS",)):
    base = ROOT / "data/proc" / tag
    meta = pd.read_csv(base / "meta.csv")
    meta = meta[meta.endpoint.isin(endpoints) & (meta.tau_truth >= 12) & (meta.events_early >= 20)]
    trials = {}
    for _, r in meta.iterrows():
        df = pd.read_csv(base / "early" / f"{r.id}.csv")
        trials[r.id.replace("_", "-")] = (df, trial_inputs(df, io=float(r.cls == "Immunotherapy")))
    write_r_inputs(trials, ROOT / "data/proc/r_in" / tag)
    print(len(trials))


if __name__ == "__main__":
    {"syn": syn, "e2": e2}[sys.argv[1]]()
