#!/usr/bin/env python3
"""Reading batches for the NICE-frame upload: priority-1 KM panels (OS caption, not subgroup) of NICE__ stems plus any
explicitly added pages, that have no read JSON yet -> data/raw/figs/batch_nice<k>.csv (~45 panels each).
usage: python make_nice_batches.py [--size 45] [--include-p2 TRIAL_REGEX]"""
import re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 45
p2 = sys.argv[sys.argv.index("--include-p2") + 1] if "--include-p2" in sys.argv else None
t = pd.read_csv(ROOT / "data/raw/figs/user_tasks.csv")
new = t.task_id.str.contains("NICE__") | t.get("manual_add", pd.Series(False, index=t.index)).fillna(False).astype(bool)
pick = new & (t.priority == 1)
if p2:
    pick |= new & (t.priority == 2) & t.trial.str.contains(p2, regex=True)
todo = t[pick & ~t.out_json.map(lambda p: (ROOT / p).exists())].copy()
todo = todo.sort_values(["trial", "pdf", "page", "panel"])
cols = ["task_id", "full_image", "panel_image", "axes_image", "risk_image", "out_json"]
for f in (ROOT / "data/raw/figs").glob("batch_nice*.csv"):
    f.unlink()
n = 0
for k in range(0, len(todo), size):
    todo.iloc[k:k + size][cols].to_csv(ROOT / f"data/raw/figs/batch_nice{n}.csv", index=False); n += 1
print(f"{len(todo)} unread panels -> {n} batches; by trial:", todo.groupby("trial").size().to_dict())
print("priority counts among NICE tasks:", t[new].priority.value_counts().to_dict())
