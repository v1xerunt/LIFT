"""Write data/raw/figs/reread_tasks.csv: panels whose reading is suspect, or which were never read
(new panels detected after the first batch). Same columns as reading_tasks.csv + 'problem' + 'priority'.
Diagnoses come from curate.py inspection (documented in data/real/README.md).
"""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "data/raw/figs"

SUSPECT = {  # task suffix -> (priority, problem)
    "late_PMC9937094_jco-41-1200-g002_p0": (1, "CheckMate 227 5y OS (PD-L1>=1%): the at-risk rows for 'Nivolumab Plus Ipilimumab' and 'Nivolumab' are identical in the read (copy error). Re-read all three rows from the risk table; also confirm arm colours."),
    "mid_PMC8718224_jco-40-127-g003_p1": (1, "CheckMate 067 6.5y OS (ITT, 3 arms): at-risk table nearly illegible in the crop, many nulls; the Nivolumab row stops after 4 values. Re-read the full table (use full_image / zoom), row order = legend order; confirm colours (curves fit rows in a different order than the names)."),
    "late_PMC10082311_jco-41-1992-g002_p0": (1, "KEYNOTE-189 5y OS (ITT): last at-risk column read as 0 for both arms, but both curves continue past that time (curve implies ~67 and ~19 at risk). Check the last column value / x position of the at-risk columns."),
    "late_PMC12166824_gr1ac_p0": (2, "CheckMate 9LA 6y OS: reader gave NIVO+IPI+chemo = dark blue and Chemo = dark red, but the curves only fit the at-risk rows the other way round (the red curve is labelled 'NIVO + IPI + chemo' in the plot). Pipeline relabelled automatically; please confirm colours."),
    "late_PMC11046044_gr2_p0": (3, "CheckMate 9ER OS (ITT): reader noted low-resolution risk table; 42-month column (97/83) looked like an odd drop. Verify the risk table."),
    "kmdata_val__PMC4961874_gr2_p1": (3, "CHHiP OS validation panel: the dotted purple 57 Gy curve is fragmented; confirm colours/styles of the three arms."),
}
NEW_PRIMARY = {  # unread panels that carry the main (ITT) OS curve of a trial/cut
    "mid_PMC7703447_esmoopen-2020-001079f01_p0": "CheckMate 214 4y OS ITT panel (A) - new panel (light-gray axes, missed in batch 1)",
    "late_PMC12532709_41591_2025_3867_Fig2_HTML_p0": "KEYNOTE-426 final OS ITT panel (a) - new panel (missed in batch 1)",
    "mid_PMC10862253_jitc-2023-008189f01_p0": "CheckMate 9LA 4y OS all randomized panel (A) - not read in batch 1 (km_likely was False)",
    "late_PMC10469877_13058_2023_1701_Fig1a_HTML_p0": "MONALEESA-3 updated OS - new panel",
    "late_PMC10469877_13058_2023_1701_Fig1a_HTML_p1": "MONALEESA-3 updated OS - new panel",
    "mid_PMC11471150_gr2_p0": "EMPOWER-Lung 1 3y OS - new panel (check population: PD-L1>=50% primary)",
    "kmdata_val__PMC4478975_mdv19001_p1": "TCOG0701 OS (panel A) validation panel - new panel",
}


def main():
    t = pd.read_csv(FIG / "reading_tasks.csv")
    t["has_read"] = [isinstance(f, str) and os.path.exists(ROOT / f) for f in t.out_json]
    rows = []
    for _, r in t.iterrows():
        suf = r.task_id.split("__", 1)[1]
        key = r.task_id if r.task_id in SUSPECT else suf
        if key in SUSPECT:
            p, prob = SUSPECT[key]
            rows.append(dict(r, problem=prob, priority=p))
        elif key in NEW_PRIMARY or r.task_id in NEW_PRIMARY:
            rows.append(dict(r, problem="UNREAD: " + NEW_PRIMARY.get(key, NEW_PRIMARY.get(r.task_id)), priority=1))
        elif not r.has_read and r.panel >= 0 and r.km_likely:
            rows.append(dict(r, problem="UNREAD new panel (secondary figure; read if capacity allows)", priority=4))
    df = pd.DataFrame(rows).drop(columns=["has_read"]).drop_duplicates("out_json")
    df = df.sort_values(["priority", "task_id"])
    df.to_csv(FIG / "reread_tasks.csv", index=False)
    print(df.groupby("priority").size())
    print(df[df.priority <= 2][["task_id", "problem"]].to_string(max_colwidth=90))


if __name__ == "__main__":
    main()
