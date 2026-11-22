"""Add a page of a user PDF to user_tasks.csv (pages missed by the candidate scan). usage: add_user_page.py <stem> <page> [--force]
--force keeps panels the KM classifier rejected (page checked by eye, e.g. NEJM full-page figures)."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import prepare_user_tasks as P

stem, page = sys.argv[1], int(sys.argv[2])
us = pd.read_csv(P.ROOT / "data/raw/figs/user_sources.csv").fillna("")
srow = us[us.stem == stem].iloc[0].to_dict()
txt = P.page_texts(stem)[page - 1]
caps = P.captions(txt)
rec = dict(stem=stem, pdf=srow["pdf"], page=page, boxes=[], caps=caps, cls=P.classify(txt, caps), text_len=len(txt.strip()),
           mentions=True)
rows = P.build_page((rec, srow))
df = pd.DataFrame(rows)
df["priority"] = 1
df["manual_add"] = True
u = pd.read_csv(P.ROOT / "data/raw/figs/user_tasks.csv")
keep = df if "--force" in sys.argv else df[df.km_likely]
u = pd.concat([u[~u.task_id.isin(df.task_id)], keep], ignore_index=True)
u.to_csv(P.ROOT / "data/raw/figs/user_tasks.csv", index=False)
print(df[["task_id", "km_likely", "panel_image"]].to_string())
