"""Supplementary long-horizon test (NOT a substitute for real pairs): the latest long-term cut of every modern trial
(median FU ~66 months) is cut artificially at 50% of its events (simulated accrual), and methods are scored on the
full later curve. Same protocol as E2 but on IO-era long-term curves.

python src/run_lt_trunc.py prepare   # -> data/proc/r_in/lt_trunc
python src/run_lt_trunc.py run       # after baselines.R / survextrap_bl.R
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_real import build_items, is_io
from realdata import trial_inputs, write_r_inputs
from eb import load, samples, Bank
from evaluate import collect, summarize


def items():
    cv = pd.read_csv(ROOT / "data/real/curves.csv")
    _, evid = build_items(cv, np.random.default_rng(0))
    for e in evid:
        e["id"] = re.sub(r"[^A-Za-z0-9]+", "-", f"{e['trial']}-{e['comparison']}").strip("-")[:90]
    return evid


def main(cmd):
    ev = items()
    if cmd == "prepare":
        write_r_inputs({e["id"]: (e["df"], trial_inputs(e["df"], age=e["age"], male_frac=e.get("male"))) for e in ev}, ROOT / "data/proc/r_in/lt_trunc")
        r = [e["tau"] / e["fu_early"] for e in ev]
        print(len(ev), "items; IO", sum(is_io(e["drug_class"]) for e in ev), "; extrapolation multiple median", round(float(np.median(r)), 2))
        return
    model = load(ROOT / "runs/syn_v4/model.pt")
    bank = Bank([trial_inputs(e["df"], age=e["age"], male_frac=e.get("male")) for e in ev], [e["truth"] for e in ev], [e["tau"] for e in ev])
    torch.manual_seed(0)
    s = samples(model, bank, None, M=400).cpu().numpy()
    ids = [e["id"] for e in ev]; taus = np.array([e["tau"] for e in ev]); truth = np.array([e["truth"] for e in ev])
    sds = np.array([e["sd"] for e in ev])
    rows = [x for x in collect(ids, taus, truth, s, ROOT / "results/r_lt_trunc", "ours_unk", sds) if x["method"] == "ours_unk"]
    for d in ("r_lt_trunc", "sx_lt_trunc"):
        rows += collect(ids, taus, truth, None, ROOT / "results" / d, "x", sds)
    out = summarize(rows)
    print(out.round(3).to_string())
    pd.DataFrame(rows).to_csv(ROOT / "results/lt_trunc_rows.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
