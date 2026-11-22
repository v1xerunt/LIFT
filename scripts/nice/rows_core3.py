#!/usr/bin/env python3
"""Hand-curated rows for TA655(+TA483), TA713(+TA484), TA531(+TA447) -> data/nice/rows/<TA>.csv
Page refs: <TA folder>/<file>:p<N>, N = PDF page (pdftotext page index).  CP = committee_papers.
Run: python3 -I scripts/nice/rows_core3.py"""
import csv, os
OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/data/nice/rows"
HDR = "TA,appraisal_stage,year,drug,comparator,indication,trial,data_cut_used,os_base_case_model_intervention,os_base_case_model_comparator,committee_preferred_model,extrapolated_landmark_os,mean_os_or_life_years,time_horizon,figure_digitizable,redaction_notes,notes".split(",")
def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, HDR, quoting=csv.QUOTE_ALL); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in HDR})

# ---------------------------------------------------------------- TA655 / TA483
ta483 = dict(
 TA="TA483", appraisal_stage="original (CDF entry, values quoted inside TA655 CDF-review papers)", year="2017",
 drug="nivolumab", comparator="docetaxel", indication="previously treated locally advanced/metastatic squamous NSCLC", trial="CheckMate 017",
 data_cut_used="3-year CM017 data (database lock) presented to ACM Apr-Aug 2017 and used for CDF entry (TA655/CP:p7); initial DBL Dec 2014 (min FU 11-12 mo) and 18-mo FU used in the earlier ACMs (TA655/CP:p8-9).",
 os_base_case_model_intervention="Company: log-logistic, PH, with mortality cap/long-term survival (TA655/CP:p7-8); later 2-knot spline hazard OS (ACM3 Aug 2016, TA655/CP:p9).",
 os_base_case_model_comparator="Company: same log-logistic (PH, treatment covariate) as nivolumab (TA655/CP:p8).",
 committee_preferred_model="Committee (CDF entry 2017): DSU-advised 'intermediate' curve = generalised gamma, 2-year stopping rule + 3-year continued treatment effect after stopping (TA655/CP:p7, p29, p169; TA655 guidance:p10). Earlier ACMs 1-3 had accepted ERG: KM to 40 weeks then exponential (hybrid exponential) (TA655/CP:p8). Docetaxel-arm committee model values not found.",
 extrapolated_landmark_os="NIVOLUMAB ARM ONLY, % alive at 1/2/3/4/5/6/10/15 y (TA655/CP:p16, Table 6): BMS log-logistic 42.34/23.53/16.08/12.17/9.77/8.16/4.90/3.26; AC (committee) intermediary generalised gamma 43.31/22.56/13.53/8.82/6.08/4.37/1.51/0.55; ERG exponential 42.22/23.25/11.79/6.23/3.30/1.74/0.14/0.01. Observed CM017 KM 1-5y in same table REDACTED (xx.x); CM003 KM REDACTED. Docetaxel-arm model landmarks not found.",
 mean_os_or_life_years="Total LYG per arm REDACTED (xxxx). Incremental LYG nivolumab vs docetaxel in the replication of the CDF-entry (committee-preferred) analysis: 0.80 (TA655/CP:p40, p139 'analysis 1a/1b/1c'); discounting not stated in the table. Mean OS not found.",
 time_horizon="not found in text",
 figure_digitizable="No. Fig 1 (TA655/CP:p17) OS committee-/ERG-/BMS-preferred extrapolations vs 5-y KM is a solid black rectangle (checked visually).",
 redaction_notes="Observed KM landmark OS REDACTED; total LYG REDACTED; figures blacked out. Model-implied landmarks for the NIVOLUMAB arm are un-redacted.",
 notes="This row is reconstructed from the 2019-20 CDF-review documents because the original TA483 committee papers are archived on nice.org.uk (TA483 page redirects to TA655). Table 6 is the most usable item in the whole TA set: model-implied % alive per year to 15 y for the accepted + company + ERG curves at the time of the original decision, to be compared with later observed 5-y KM (published 5-y OS, Borghaei JCO 2021 / data/real/checkmate017).")
ta655 = dict(
 TA="TA655", appraisal_stage="CDF review (of TA483)", year="2020",
 drug="nivolumab", comparator="docetaxel", indication="previously treated locally advanced/metastatic squamous NSCLC (all-comers; PD-L1 subgroups also discussed)", trial="CheckMate 017",
 data_cut_used="Targeted database lock May 2019, minimum follow-up 5 years (TA655/CP:p18); CM003 6-year DBL (May 2018).",
 os_base_case_model_intervention="Company: spline hazard 2-knot fitted to 5-y KM data, treatment as covariate (PH not rejected, Grambsch-Therneau p=0.88) (TA655/CP:p29, p41); 2-year stopping rule; lifetime continued treatment effect (no waning) (TA655/CP:p41, p120, p169).",
 os_base_case_model_comparator="Company: spline hazard 2-knot (same model, docetaxel arm) (TA655/CP:p33 Table 11 lists spline 2-knot for both arms).",
 committee_preferred_model="Committee: spline 2-knot hazard OS plausible (ERG: spline 2-knot, spline 1-knot or Gompertz all plausible; generalised gamma from TA483 now underestimates) (TA655 guidance:p10-11 s3.8). Treatment effect: 2-year stopping rule + continued benefit for at least 3 years after stopping (TA655 guidance:p11-12 s3.9-3.10; CP:p156, p169-170: after 3 y all patients switch instantly to docetaxel hazard). ICER GBP 35,710/QALY (guidance s3.13).",
 extrapolated_landmark_os="ALL REDACTED. TA655/CP:p33 Table 11 (spline 2-knot, AC generalised gamma on 5-y data, ERG hybrid exponential; nivolumab and docetaxel; 1-10 y) = xxxx; observed CM017/CM003 KM = xxxx; 5-y OS CM017 'xx.x%' (p18).",
 mean_os_or_life_years="Mean and median OS both arms REDACTED ('***' months; TA655/CP:p137). Total LYG REDACTED. Incremental LYG nivolumab vs docetaxel (un-redacted): company base case (spline 2-knot, 2y stop, lifetime effect) 1.49 (CS Table 16, TA655/CP:p40) / 1.48 after model-error correction (TA655/CP:p143); updated gen-gamma OS + hybrid-exp PFS 0.66 (p40/p143); NICE-requested AC-preferred gen-gamma OS + spline-1-knot PFS 0.70 (p143). Discounting not stated.",
 time_horizon="not found in text",
 figure_digitizable="No. 5-y OS KM and extrapolation figures are black boxes (p17 checked visually; p18, p32, p35 have >20% black pixels).",
 redaction_notes="All model-implied OS % for the review cut and all observed 5-y KM OS values REDACTED; mean OS REDACTED; incremental LYG not redacted.",
 notes="CDF review rather than original appraisal. Docs: company CS (Aug 2019), ERG report + addendum, technical report (Jan 2020), technical engagement responses.")
write("TA655.csv", [ta483, ta655])

# ---------------------------------------------------------------- TA713 / TA484
ta484 = dict(
 TA="TA484", appraisal_stage="original (CDF entry, values quoted inside TA713 CDF-review papers)", year="2017",
 drug="nivolumab", comparator="docetaxel (also nintedanib+docetaxel, BSC in original)", indication="previously treated locally advanced/metastatic non-squamous NSCLC (CDF entry only for PD-L1 >=1%)", trial="CheckMate 057",
 data_cut_used="3-year CM057 data (+5-y CM003) presented to ACM Apr 2017 and used for CDF entry (TA713/FAD1:p11-12); initial DBL Mar 2015 (12-mo min FU); 24-mo data at ACM2.",
 os_base_case_model_intervention="Company: generalised gamma (12-mo data) -> lognormal (24-mo) -> BMS-preferred log-logistic by ACM4 (TA713/FAD1:p9, p11); Table 6 row labelled 'BMS-preferred Lognormal' (p18); with treatment-waning scenarios at 3, 5, 10 y (p11-12).",
 os_base_case_model_comparator="Not found separately (same family, PH not stated).",
 committee_preferred_model="Committee (FAD Sept 2017): ERG hybrid KM/exponential OS ('ERG exponential (AC preferred)' in TA713/FAD1:p18 Table 6; FAD notes 'ERG hybrid exponential most plausible; declining hazard / crossing general population not plausible' p12); 2-year stopping rule, PD-L1 >=1% only; continued treatment effect up to 3 years after stopping (TA713 guidance s3.10). DSU 'intermediary' generalised gamma was presented but not adopted.",
 extrapolated_landmark_os="NIVOLUMAB ARM ONLY, % alive at 1/2/3/4/5/6/10/15 y (TA713/FAD1:p18, Table 6): BMS-preferred lognormal 46.78/27.78/18.75/13.61/10.35/7.11/3.83/1.93; intermediary generalised gamma 47.64/27.35/17.58/12.08/8.70/5.09/2.47/0.98; ERG exponential (AC preferred) 51.61/26.63/13.74/7.09/3.66/1.89/0.13/0.00. Observed CM057 KM 1-5y REDACTED (XX.X); CM003 KM 1-6y: 41.8/24.8/18.4/15.6/15.6/14.7 (any histology, p18). Docetaxel-arm model landmarks not found.",
 mean_os_or_life_years="Total LYG REDACTED. Incremental LYG nivolumab vs docetaxel in replication of CDF-entry analysis (analysis 1a): all-comers 0.44; PD-L1>=1% 1.11; PD-L1<1% 0.18 (TA713/FAD1:p211-213). Discounting not stated.",
 time_horizon="20 years (TA713/FAD1:p206)",
 figure_digitizable="No. Fig 1 (TA713/FAD1:p19) committee-preferred extrapolation vs 5-y data is a black box (p19 ~43% black pixels).",
 redaction_notes="Observed CM057 KM landmark OS REDACTED; total LYG and mean OS REDACTED; model-implied nivolumab landmarks un-redacted.",
 notes="Original TA484 committee papers archived (TA484 redirects to TA713); reconstructed from CDF-review papers. Original appraisal itself was an iterative multi-ACM process (5 meetings).")
ta713 = dict(
 TA="TA713", appraisal_stage="CDF review (of TA484)", year="2021",
 drug="nivolumab", comparator="docetaxel", indication="previously treated locally advanced/metastatic non-squamous NSCLC, PD-L1 >=1% subgroup used for decision (all-comers and PD-L1<1% also modelled)", trial="CheckMate 057",
 data_cut_used="Targeted database lock May 2019, minimum follow-up 5 years (TA713/FAD1:p18-20 sections D.6.1; min FU 64.5 mo per publication); CM003 6-y DBL.",
 os_base_case_model_intervention="Company: lognormal (common to both arms, chosen on statistical fit) fitted to 5-y KM; scenario: spline hazard 3-knot for nivolumab (TA713/FAD1:p36 Table 12 discussion). 2-year stopping rule; lifetime continued treatment effect (TA713/FAD1:p206, p235).",
 os_base_case_model_comparator="Company: lognormal (common); scenario spline normal 1-knot for docetaxel (p36).",
 committee_preferred_model="Committee: company lognormal AND spline 3-knot hazard for nivolumab both clinically plausible (3-knot slightly better visual fit, improves ICER); 2-year stopping rule; continued benefit of 3 years after stopping (TA713 guidance s3.7, s3.9-3.10); utility 0.569. Company ICER GBP 33,191/QALY (PD-L1>=1%) before committee assumptions (s3.13). ERG preferred spline 3-knot for visual fit but said choice of curve has little ICER effect.",
 extrapolated_landmark_os="ALL REDACTED. TA713/FAD1:p36 Table 12: lognormal, generalised gamma, spline normal 1-knot (nivolumab and docetaxel) at 1,2,3,4,5,6,10 y = XX.X; observed CM057 KM = XX.X. Technical report notes company predicts ~** % of PD-L1>=1% patients treated 2 y alive at 20 y (TA713/FAD1:p235: redacted).",
 mean_os_or_life_years="Mean and median OS per arm REDACTED (TA713/FAD1:p208-209 Table 7; all-comers, PD-L1>=1%, PD-L1<1%). Total LYG REDACTED. Incremental LYG (un-redacted) PD-L1>=1% subgroup: new company base case (analysis 3) 2.24; analysis 2 (hybrid-exp OS+PFS on 5-y data) 1.27, ERG-corrected analysis 2: 1.57. All-comers: base case 1.23 (ERG-corrected 1.09); PD-L1<1%: see p213 (analysis 2 0.25). TA713/FAD1:p211-213. Discounting not stated.",
 time_horizon="20 years (TA713/FAD1:p206)",
 figure_digitizable="No. OS extrapolation figures (Fig 1 p19; Figs 13-15 p36-37; Figs 19-20 p44; Fig 25 ERG vs company) are black boxes.",
 redaction_notes="All review-cut model OS % and all 5-y observed OS REDACTED; mean OS REDACTED; incremental LYG not redacted.",
 notes="CDF review. 'Final appraisal determination 1/2 committee papers' PDFs; FAD2 (8 pp) not relevant for OS.")
write("TA713.csv", [ta484, ta713])

# ---------------------------------------------------------------- TA531 / TA447
ta447 = dict(
 TA="TA447", appraisal_stage="original (CDF entry; values quoted inside TA531 CDF-review papers)", year="2017",
 drug="pembrolizumab", comparator="standard care (platinum doublet chemotherapy; later-line immunotherapy NOT included in base case)", indication="untreated PD-L1 >=50% metastatic NSCLC", trial="KEYNOTE-024",
 data_cut_used="IA2 data cut 9 May 2016 (TA531/CP:p70, p245).",
 os_base_case_model_intervention="Company CS1: KM to week 33 then exponential (separate per arm); 2-year stopping rule (TA531/CP:p129, p245; model details in TA531 guidance s3.9).",
 os_base_case_model_comparator="Company CS1: KM to week 33 then exponential, SOC arm adjusted for crossover (2-stage switching adjustment) (TA531/CP:p129).",
 committee_preferred_model="Committee (TA447): considered ~5% 5-y survival for SOC plausible; 5-y SOC OS 2.4%/2.7%/4.5% when extrapolated from 22/14/30 weeks (TA531 guidance s3.12). Precise committee-preferred model for TA447 not in these docs.",
 extrapolated_landmark_os="SOC arm 5-y OS: 1.9% in CS1 (TA531/CP:p256); 2.4% / 2.7% / 4.5% for KM cut points 22/14/30 weeks (TA531 guidance:p12-13 s3.12). 10-y and pembrolizumab-arm values not found.",
 mean_os_or_life_years="Original submission base case: mean OS 3.08 y pembrolizumab vs 1.46 y SOC (TA531/CP:p163-164 Table 60); incremental LYG = 1.62 (computed by difference, not printed); discounting label ambiguous (table titled 'discounted').",
 time_horizon="20 years (TA531/CP:p58, p122, p161)",
 figure_digitizable="No (original-stage figures not in docs).", redaction_notes="not redacted: mean OS; pembro-arm landmarks not given.",
 notes="Original TA447 papers archived; only what TA531 papers quote.")
ta531 = dict(
 TA="TA531", appraisal_stage="CDF review (of TA447)", year="2018",
 drug="pembrolizumab", comparator="standard care (chemotherapy; with ~later-line immunotherapy in updated base case)", indication="untreated PD-L1 >=50% metastatic NSCLC", trial="KEYNOTE-024",
 data_cut_used="Final OS analysis, data cut 10 July 2017, median follow-up 25.2 months (TA531/CP:p14, p70); 169 deaths; ERG notes trial data cover only ~10% of the 20-year horizon (TA531/CP:p270).",
 os_base_case_model_intervention="Company CS2: KM up to week 33 then exponential (scenarios week 23 and 43); 2-year stopping rule; treatment effect not waned in base case (scenarios: HR=1 after 3 y or 5 y) (TA531 guidance s3.9, s3.11; CP:p129).",
 os_base_case_model_comparator="Company CS2: KM to week 33 then exponential, SOC arm UNADJUSTED for crossover ('updated base case' reflecting immunotherapy after chemo) (TA531/CP:p129, p256).",
 committee_preferred_model="Committee: company's exponential extrapolation plausible but highly uncertain; 23/33/43-week KM cut points all plausible (ERG prefers 43 weeks); 5-y SOC OS 8-11% reasonable; treatment-effect duration uncertain, 3 y / 5 y waning scenarios taken into account; ICER range GBP 30,244-44,483 (TA531 guidance:p10-15 s3.9-3.16).",
 extrapolated_landmark_os="SOC arm (company CS2 base case, 33-week cut): 9.1% alive at 5 y, 0.9% at 10 y (TA531/CP:p43, p263); ERG 43-week exponential: 9.6% at 5 y, 1.5% at 10 y (TA531/CP:p44, p264); committee: 8-11% at 5 y across 23/33/43-wk cuts (guidance s3.12). Pembrolizumab-arm landmark OS: not found (no table located); 5-y KM from trial not in docs.",
 mean_os_or_life_years="Updated base case (Table 60, TA531/CP:p164): SOC 1.86 LYG, pembrolizumab 3.08 LYG (company; 'discounted' per table title but equals the 'mean OS' quoted in text p163, so discounting status ambiguous); incremental LYG = 1.22 (computed by difference). Original-submission base case (SOC 1.46): incremental 1.62 (computed). Company mean life expectancy SOC 22.3 months; ERG 43-week exponential 23.4 months (TA531/CP:p269). 0.44% pembrolizumab and 0.01% SOC alive at 20 y (p163).",
 time_horizon="20 years (TA531/CP:p58, p122, p161)",
 figure_digitizable="No. ERG Fig 2/3 (OS extrapolations, pembrolizumab and SOC arms; TA531/CP:p262) and ERG Fig 4-6 pre-meeting briefing slide (p44) are black boxes ('Figure is academic in confidence').",
 redaction_notes="Figures blacked out; CS tables of mean OS and landmark values largely un-redacted; some utilities/others 'XXX'.",
 notes="CDF review (Aug 2018). Best-quality NICE numbers found for mean OS in both arms. Pembrolizumab arm model-landmark OS may be derivable only from figure (redacted).")
write("TA531.csv", [ta447, ta531])
print("rows written")
