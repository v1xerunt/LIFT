#!/usr/bin/env python3
"""Incremental baseline refresh (2026-11-22): re-export the real-pair R inputs (TRIAL_SET=all superset) to a temp dir,
compare with data/proc/r_in/real file by file, delete the baseline outputs (results/r_real, sx_real, pfn_real) of every
pair whose input changed, is new, or disappeared, then replace data/proc/r_in/real. The baseline runners skip existing
outputs, so rerunning them afterwards fits only the affected pairs (no stale fits survive an input change).
usage: python scripts/refresh_baseline_inputs.py"""
import hashlib, os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
cur, tmp = ROOT / "data/proc/r_in/real", ROOT / "data/proc/r_in/real_new"
shutil.rmtree(tmp, ignore_errors=True)
env = dict(os.environ, TRIAL_SET="all")
code = ("import sys; sys.path.insert(0,'src'); import numpy as np, pandas as pd, run_real as R; "
        "cv=pd.read_csv('data/real/curves.csv'); p,_=R.build_items(cv,np.random.default_rng(0)); "
        "R.export_baseline_inputs(p, out='data/proc/r_in/real_new'); print(len(p),'exported')")
print(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True).stdout.strip())
h = lambda d: {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in d.glob("*.csv")} if d.exists() else {}
a, b = h(cur), h(tmp)
ids = lambda files: {f.replace("_bg.csv", "").replace(".csv", "") for f in files}
changed = ids(f for f in set(a) | set(b) if a.get(f) != b.get(f))
removed = 0
for d in ("r_real", "sx_real", "pfn_real"):
    for f in (ROOT / "results" / d).glob("*"):
        if any(f.name.startswith(i + ".") or f.name.startswith(i + "_") for i in changed):
            f.unlink(); removed += 1
shutil.rmtree(cur, ignore_errors=True); tmp.rename(cur)
print(f"pairs with changed/new/removed input: {len(changed)}; baseline output files deleted: {removed}")
print("\n".join(sorted(changed)))
