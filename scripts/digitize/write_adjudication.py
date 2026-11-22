"""Write data/real/qc_adjudication_resolved.csv from the adjudication decisions (2026-11-21)."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
q = pd.read_csv(ROOT / "data/real/qc_adjudication.csv")

CV_ACHROM = ("CV extraction error", "km_extract: black/grey arms built after colour arms; black vs grey split by darkness; "
             "slate-grey (low-chroma) pixels added; table rules/legend boxes without attached vertical strokes dropped "
             "(drop_free_rules)")
CV_DASH = ("CV extraction error", "dashed/dotted arms: dash-preserving cleaning (clean_mask broken=True, words removed), "
           "same-colour arms split by line style (split_by_style after removing reference lines), wider closing for "
           "dashed median reference lines")
CV_FILL = ("CV extraction error", "overlap fill restricted to true overlaps (other arm must meet this arm's trace at both "
           "ends of the gap); previously hidden-curve gaps were filled from another arm's line")
D = {
 ("CA184-024", "crosscut"): ("CV extraction error", "early: achromatic-mask fixes; late (Maio JCO 2015): blue ipilimumab line broken into short fragments by overlaid black censor diamonds and the fragments were discarded as 'small components' -> coloured arms now keep short fragments (text words removed instead); KMDATA validation unchanged (median 0.39%, max 1.77% RMST, 36 arms)",
                            "late ipilimumab at-risk consistency 0.32 -> 0.01; S8 0.587 -> 0.659 (early 0.70); placebo median 9.06 (paper 9.1), S12 0.364 (0.363), S24 0.180 (0.179)"),
 ("CA184-024", "median_OS"): CV_ACHROM + ("placebo median 9.06 vs paper 9.1",),
 ("CA184-024", "S12"): CV_ACHROM + ("S12 0.364 vs 0.363",),
 ("CA184-024", "S24"): CV_ACHROM + ("S24 0.180 vs 0.179",),
 ("CLEAR", "crosscut"): ("genuine (cross-cut matching artefact)", "none: early 3-arm panel; the late paper has only LEN+PEMBRO vs SUN, and crosscut paired lenvatinib+everolimus (N 357) with sunitinib (N 357) by N",
                         "early arms reproduce the at-risk table exactly (consistency 0.00); arm names differ"),
 ("CLEOPATRA", "crosscut"): ("arm-label/control mis-assignment (no swap of curves)", "arm label 'Control' was not matched by the trial's control regex (placebo), so is_control=0 and crosscut compared the early control arm with the late pertuzumab arm; '^control' added to every control regex (user_sources.py, sources.csv)",
                         "early deaths 97/69 vs paper 96/69; late 281/237 vs 280/235; late medians 41.1/56.4 vs 40.8/57.1; flag cleared"),
 ("CheckMate 141", "crosscut"): CV_ACHROM + ("standard-therapy median 4.86 (paper 5.1), S12 0.158 (0.166)",),
 ("CheckMate 141", "median_OS"): CV_ACHROM + ("median 4.86 vs 5.1",),
 ("CheckMate 141", "S12"): CV_ACHROM + ("S12 0.158 vs 0.166",),
 ("CheckMate 9LA", "crosscut"): ("CV extraction error (mid2) + wrong panel (mid)", "mid2 (Carbone JITC 2024, user PDF): grey dashed chemo arm now kept by the dash-preserving cleaning and the stricter overlap fill (no longer copied from the NIVO+IPI arm); mid (Reck ESMO Open 2021 PDF): only a TRAE-discontinuation panel was read -> exclude_tasks, the paper's PMC version (all randomised) is used",
                                 "mid2 chemo 305 deaths, median 11.1 (paper 11.0), S48 0.157 (16%); early chemo S12 0.46 (paper 47%) was already fine"),
 ("CheckMate 9LA", "S48"): ("CV extraction error (mid2)", "see crosscut item", "mid2 chemo S48 0.157 vs paper 0.16"),
 ("CheckMate 9LA", "median_OS"): ("wrong panel selected by curate", "late (Carbone ESMO Open 2025) user panels are KRAS/STK11/discontinuation subgroups -> exclude_tasks; all-randomised OS taken from the PMC version of the same paper (PMC12166824 gr1ac A)",
                                  "selected panel had N 105/86 (KRAS wild-type)"),
 ("CheckMate 743", "crosscut"): ("wrong panel selected by curate + CV", "ITT panel Figure 1A (p31_k0, not read in the batches) read manually; subgroup panels p33/p34/p36 -> exclude_tasks; grey-arm table-rule fix (drop_free_rules)",
                                 "ITT reconstruction: medians 18.10 / 14.09 vs paper 18.1 / 14.1; S12 68.2/58.2 vs 68/58; S24 41.0/27.0 vs 41/27"),
 ("CheckMate 743", "S12"): ("wrong panel selected by curate + CV", "see crosscut item", "S12 0.582 vs 0.58"),
 ("CheckMate 743", "S24"): ("wrong panel selected by curate + CV", "see crosscut item", "S24 0.270 vs 0.27"),
 ("HIMALAYA", "crosscut"): CV_ACHROM + ("sorafenib (black) arm: S24 0.325 (paper 0.326), S36 0.200 (0.202), median 13.7 (13.77)",),
 ("HIMALAYA", "S24"): CV_ACHROM + ("S24 0.325 vs 0.326",),
 ("HIMALAYA", "S36"): CV_ACHROM + ("S36 0.200 vs 0.202",),
 ("JAVELIN Bladder 100", "crosscut"): ("arm-label/control mis-assignment (no swap of curves)", "early arm label 'Control' not matched by the control regex (^bsc) -> is_control=0 -> crosscut paired it with the mid avelumab arm; '^control' added to every control regex",
                                     "early control median 14.3 (paper 14.3), mid BSC 15.2 (paper 15.0); flag cleared"),
 ("LATITUDE", "crosscut"): CV_ACHROM + ("black (abiraterone) and grey (placebo) arms previously received the same achromatic mask (identical traces); placebo now median 35.0 (paper 34.7), S36 0.488 (0.49)",),
 ("LATITUDE", "S36"): CV_ACHROM + ("S36 0.488 vs 0.49",),
 ("TITAN", "crosscut"): CV_DASH + ("placebo (black dashed) previously traced along the solid arm / median reference line; now 115 deaths (paper 117), S24 0.740 (0.735)",),
 ("TITAN", "S24"): CV_DASH + ("S24 0.740 vs 0.735",),
 ("ALEX", "median_OS"): ("CV extraction error", "crizotinib line fragmented by overlaid censor marks; coloured arms now keep short fragments (km_extract/digitize, KMDATA validation unchanged)",
                         "crizotinib median 57.4 (paper 57.4); S36 0.561 vs 0.570; S60 0.455 vs 0.455"),
 ("CheckMate 067", "S36"): ("wrong panel selected by curate", "early (Wolchok NEJM 2017) ITT OS panel Figure 1B (p6_k1, page classed PFS, not read) read manually; BRAF subgroup panels -> exclude_tasks",
                            "S36 57.5/51.3/33.5 vs paper 58/52/34; medians NR / 37.3 / 20.0 vs NR / 37.6 / 19.9"),
 ("ESCORT-1st", "S12"): CV_ACHROM + ("slate-grey placebo arm (chroma>15) was unassigned; now S12 0.518 (0.517), S24 0.238 (0.238), S36 0.128 (0.128)",),
 ("ESCORT-1st", "S24"): CV_ACHROM + ("S24 0.238 vs 0.238",),
 ("ESCORT-1st", "S36"): CV_ACHROM + ("S36 0.128 vs 0.128",),
 ("IMpower110", "median_OS"): ("genuine (population mismatch in facts matching)", "none: both cuts use the any-PD-L1 WT panel (N 277/277); the reported 20.2 / S12 64.9% belong to the TC3/IC3-WT primary population (N 107/98)",
                               "reconstructed any-PD-L1 median 17.5 matches the paper's 17.5 for that population"),
 ("IMpower110", "S12"): ("genuine (population mismatch in facts matching)", "see median item", ""),
 ("KEYNOTE-006", "S12"): ("genuine (arm mismatch in facts matching)", "none: Q2W (N 279) and Q3W (N 277) differ by 2, so N-based matching picked the Q2W rate (74.1%) for Q3W",
                          "reconstructed Q3W S12 0.686 vs paper 68.4%; Q2W 0.739 vs 74.1%"),
 ("KEYNOTE-189", "S60"): ("genuine (arm mismatch in facts matching)", "none: 19.4% is the pembrolizumab arm; placebo 5-year OS is 11.3% in the paper",
                          "reconstructed placebo S60 0.113 vs paper 11.3%"),
 ("MPACT", "median_OS"): CV_ACHROM[:1] + (CV_ACHROM[1] + "; grey arms also keep short antialiased fragments (digitize.py, KM_KEEP_GREY_FRAGMENTS)",
                          "gemcitabine median early 6.9 (paper 6.7), late 7.05 (6.6, +6.8%, below the 8% flag); late gem deaths 373 vs 394 (-5.3%, residual)"),
 ("MPACT", "S12"): CV_ACHROM[:1] + (CV_ACHROM[1] + "; grey arms keep short fragments", "gem S12 early 0.228 vs 0.22, late 0.228 vs 0.22 (late was 0.245 before the grey fix)"),
 ("MPACT", "S24"): CV_ACHROM + ("gem S24 early 0.042 vs 0.04, late 0.048 vs 0.05",),
 ("OAK", "median_OS"): ("wrong panel selected by curate", "early (Rittmeyer Lancet 2017) ITT panel Figure 2A (page 15, missed by the candidate scan) added (add_user_page.py) and read manually; subgroup panels -> exclude_tasks",
                        "ITT medians 13.7 / 9.6 vs paper 13.8 / 9.6; S12 54.8/41.4 vs 55/41; S18 40.4/26.6 vs 40/27"),
 ("POSEIDON", "S60"): ("wrong panel selected by curate", "late (Peters JTO 2025) ITT panels Figure 2A/B (p6, not read) read manually; mutation-subgroup panels (Figure 5, N 22/23/6) -> exclude_tasks",
                       "S60 15.6/12.8/6.7 vs paper 15.7/13.0/6.8; medians 14.1/13.5/11.9 vs 14.0/13.3/11.6"),
 ("STAMPEDE (docetaxel arm)", "median_OS"): ("genuine (arm mismatch in facts matching)", "none: 71 months is the SOC-only median; the paper text gives no SOC+ZA median and N-matching (593 vs 592) picked another arm",
                                             "reconstructed SOC median 67.7 vs paper 71 (-4.6%)"),
}

EXTRA = [  # fixes made while re-checking the QC outputs (not in qc_adjudication.csv)
 ("KEYNOTE-590", "", "early", "qc_facts N/median/S24 (CPS>=10 panel used)", "reading error",
  "ITT panel (Fig 2D, p5_k3) failed with 'ticks missing': y tick labels are not printed on the right-hand panels; override y_ticks = 0-100 (shared scale of the left panel, 11 tick marks) in p5_k1/p5_k3 read.json (ADJUDICATED); curate's N-match fallback had picked the CPS>=10 panel",
  "ITT 373/376: medians 12.3/9.8 vs 12.4/9.8; S24 0.278/0.160 vs 0.28/0.16"),
 ("POPLAR", "", "early", "qc_facts N (gene-signature subgroup used)", "wrong panel selected by curate (ITT panel unread)",
  "Figure 3A ITT (p6_k0, never read) read manually (ADJUDICATED); fallback had chosen the Figure 4B T-effector subgroup",
  "medians 12.65/9.75 vs 12.6/9.7; at-risk table reproduced"),
 ("ORIENT-11", "", "early", "qc_facts deaths 94/54 vs 51/39", "reading error",
  "y axis prints only 0.25/0.50/0.75; calibration matched them to the wrong tick marks (curves started at S=0.74); override y_ticks [0,0.25,0.5,0.75,1] (unlabelled 1.00 tick, 0 at the axis) (ADJUDICATED)",
  "deaths 50/39 vs 51/39; at-risk consistency 0.53 -> 0.00"),
 ("IMvigor211", "", "early", "crosscut early IC2/3 vs late ITT", "wrong panel selected by curate (ITT panel unread)",
  "Figure 3 OS in the ITT population (p9_k0, never read) read manually (ADJUDICATED); the early cut had used the IC2/3 panel while later cuts are ITT",
  "deaths 323/349 vs 324/350; medians 8.7/8.1 vs 8.6/8.0; S12 0.398/0.325 vs 0.392/0.324"),
 ("MONALEESA-3", "", "late", "crosscut early ITT vs late first-line subgroup", "wrong panel selected by curate",
  "curate SPEC used PMC10469877 Fig1 panel A (first-line subgroup 237/128); switched to panel B (ITT 484/242)",
  "medians 52.4/41.8 vs 52.2/41.5; S60 0.465/0.351 vs 0.456/0.350"),
 ("EMPOWER-Lung 1", "", "late", "crosscut cemiplimab early vs late", "wrong panel selected by curate (wrong paper)",
  "SPEC row removed: PMC11471150 gr2 is a real-world first-line pembrolizumab cohort (PD-L1 TPS >=90% vs 50-89%), not EMPOWER-Lung 1; trial keeps early + mid (user PDFs)",
  "removed 2 curves (median 5.8/9.2 vs figure 18.6/30.4 had been flagged)"),
 ("(grey arms, all)", "", "", "residual MPACT late gem flags", "CV extraction error",
  "grey (non-black achromatic) arms keep short antialiased fragments (digitize.py); overlap fill on MPACT late gem 406 -> 28 columns",
  "KMDATA validation median |RMST rel diff| 0.39% -> 0.37%, max 1.77% (MARIANNE(b) T-DM1+P 1.36% -> 0.01%)"),
]


def key(r):
    s = r.source
    if s.startswith("crosscut"):
        return (r.trial, "crosscut")
    for k in ("median_OS", "S12", "S24", "S36", "S48", "S60"):
        if f"mismatch: {k} " in s:
            return (r.trial, k)
    return (r.trial, "?")


rows = []
for i, r in q.iterrows():
    k = key(r)
    dec, fix, ev = D.get(k, ("UNRESOLVED", "", ""))
    rows.append(dict(item=i + 1, trial=r.trial, arm=r.arm, cut=r.cut, source=r.source, decision=dec, fix=fix, evidence=ev))
for n, (trial, arm, cut, src, dec, fix, ev) in enumerate(EXTRA, 1):
    rows.append(dict(item=f"extra-{n}", trial=trial, arm=arm, cut=cut, source=src, decision=dec, fix=fix, evidence=ev))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "data/real/qc_adjudication_resolved.csv", index=False)
print(out.decision.value_counts().to_string())
print(out[out.decision == "UNRESOLVED"].to_string())
