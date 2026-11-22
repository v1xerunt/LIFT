"""Curate data/real/index.csv -> data/real/curves.csv (one primary OS curve per arm per cut per comparison)
plus sanity checks against reported numbers (reader 'reported' field = numbers printed in the panel).

The selection below is manual (documented per entry); re-run after reconstruct.py bench.
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import guyot as G
import provenance as PV

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "data/real"
FIG = ROOT / "data/raw/figs"

# (trial, comparison, cut, panel task suffix, control regex on arm label, population note)
SPEC = [
    ("CASPIAN", "D+EP vs EP", "late", "late_PMC9161394_gr1_p0", r"^ep$", "ITT"),
    ("CASPIAN", "D+T+EP vs EP", "late", "late_PMC9161394_gr2_p0", r"^ep$", "ITT"),
    ("CLEAR", "LEN+PEMBRO vs SUN", "late", "late_PMC11095851_jco-42-1222-g001_p0", r"^sun", "ITT"),
    ("CheckMate 057", "NIVO vs DOC", "early", "early_PMC5705936_nihms922145f1a_p0", r"docetaxel", "ITT"),
    ("CheckMate 057", "NIVO vs DOC", "late", "late_PMC8078445_jco-39-723-g001_p2", r"docetaxel", "ITT (NSQ panel of pooled 017/057 paper)"),
    ("CheckMate 017", "NIVO vs DOC", "late", "late_PMC8078445_jco-39-723-g001_p1", r"docetaxel", "ITT (SQ panel of pooled 017/057 paper)"),
    ("CheckMate 066", "NIVO vs DTIC", "late", "late_PMC7676881_JCO.20.00995-g001_p0", r"dtic|dacarbazine", "ITT"),
    ("CheckMate 067", "NIVO+IPI / NIVO vs IPI", "mid", "mid_PMC8718224_jco-40-127-g003_p1", r"^ipi", "ITT"),
    ("CheckMate 067", "NIVO+IPI / NIVO vs IPI", "late", "late_PMC12080919_nihms-2020982-f0001_p0", r"^ipi", "ITT"),
    ("CheckMate 214", "NIVO+IPI vs SUN", "mid", "mid_PMC7703447_esmoopen-2020-001079f01_p0", r"^sun", "ITT (4y update)"),
    ("CheckMate 214", "NIVO+IPI vs SUN", "mid", "mid2_PMC9543316_CNCR-128-2085-g003_p0", r"^sun", "ITT (5y update)"),
    ("CheckMate 9LA", "NIVO+IPI+chemo vs chemo", "mid", "mid_PMC10862253_jitc-2023-008189f01_p0", r"^chemo", "all randomized"),
    ("KEYNOTE-426", "PEMBRO+AXI vs SUN", "late", "late_PMC12532709_41591_2025_3867_Fig2_HTML_p0", r"sunitinib", "ITT"),
    # ADJUDICATED 2026-11-21: p0 is the first-line subgroup (237/128); p1 (Fig 1B) is the ITT population (484/242)
    ("MONALEESA-3", "RIB+FUL vs PBO+FUL", "late", "late_PMC10469877_13058_2023_1701_Fig1a_HTML_p1", r"placebo|pbo",
     "ITT (all randomised; Fig. 1B)"),
    # ADJUDICATED 2026-11-21: PMC11471150 gr2 removed -- a real-world first-line pembrolizumab cohort (PD-L1 TPS >=90% vs
    # 50-89%), not EMPOWER-Lung 1; EMPOWER-Lung 1 keeps the early (Sezer 2021) and mid (Ozguroglu 2023) user-PDF cuts.
    ("CheckMate 227", "NIVO+IPI / NIVO vs chemo (PD-L1>=1%)", "late", "late_PMC9937094_jco-41-1200-g002_p0", r"^chemo",
     "PD-L1>=1% (primary population of part 1a; ITT of all part 1 not plotted)"),
    ("CheckMate 649", "NIVO+chemo vs chemo (all randomized)", "late", "late_PMC11185916_jco-42-2012-g001_p1", r"^chemo", "all randomized"),
    ("CheckMate 649", "NIVO+chemo vs chemo (PD-L1 CPS>=5)", "late", "late_PMC11185916_jco-42-2012-g001_p0", r"^chemo", "PD-L1 CPS>=5 (primary)"),
    ("CheckMate 743", "NIVO+IPI vs chemo", "late", "late_PMC13001902_jco-44-742-g002_p0", r"^chemo", "ITT"),
    ("CheckMate 9ER", "NIVO+CABO vs SUN", "late", "late_PMC11046044_gr2_p0", r"^sun", "ITT"),
    ("CheckMate 9LA", "NIVO+IPI+chemo vs chemo", "early", "early_PMC8493593_gr1ab_p0", r"^chemo", "all randomized"),
    ("CheckMate 9LA", "NIVO+IPI+chemo vs chemo", "late", "late_PMC12166824_gr1ac_p0", r"^chemo", "all randomized"),
    ("IMpower133", "ATEZO+CP/ET vs PBO+CP/ET", "late", "late_PMC8078320_jco-39-619-g002_p0", r"placebo", "ITT"),
    ("JAVELIN Bladder 100", "AVE+BSC vs BSC", "mid", "mid_PMC10306435_jco-41-3486-g002_p0", r"^bsc", "overall population"),
    ("JAVELIN Renal 101", "AVE+AXI vs SUN", "mid", "mid_PMC8436592_nihms-1731789-f0001_p3", r"sunitinib", "ITT"),
    ("KEYNOTE-024", "PEMBRO vs chemo", "late", "late_PMC8280089_jco-39-2339-g003_p0", r"^chemo", "ITT"),
    ("KEYNOTE-045", "PEMBRO vs chemo", "mid", "mid_PMC6594457_mdz127f1_p0", r"^chemo", "ITT"),
    ("KEYNOTE-048", "PEMBRO vs EXTREME (total)", "late", "late_PMC9902012_jco-41-790-g002_p2", r"cetuximab", "total population"),
    ("KEYNOTE-048", "PEMBRO+chemo vs EXTREME (total)", "late", "late_PMC9902012_jco-41-790-g002_p5", r"cetuximab", "total population"),
    ("KEYNOTE-189", "PEMBRO+chemo vs PBO+chemo", "late", "late_PMC10082311_jco-41-1992-g002_p0", r"placebo", "ITT"),
    ("KEYNOTE-407", "PEMBRO+chemo vs PBO+chemo", "late", "late_PMC10082300_jco-41-1999-g002_p0", r"placebo", "ITT"),
    ("KEYNOTE-590", "PEMBRO+chemo vs PBO+chemo", "late", "late_PMC12670541_gr2af_p0", r"placebo", "ITT"),
    ("MONALEESA-7", "RIB+ET vs PBO+ET", "late", "late_PMC9377723_851fig1_p0", r"pbo|placebo", "ITT"),
    ("PACIFIC", "DURVA vs PBO", "late", "late_PMC9015199_jco-40-1301-g002_p0", r"placebo", "ITT"),
    ("POSEIDON", "D+CT vs CT", "early", "early_PMC9937097_jco-41-1213-g003_p1", r"^ct$", "ITT"),
    ("POSEIDON", "T+D+CT vs CT", "early", "early_PMC9937097_jco-41-1213-g003_p3", r"^ct$", "ITT"),
    ("SPARTAN", "APA vs PBO", "late", "late_PMC6927320_mdz397f1a_p0", r"placebo", "ITT (panel A, unadjusted)"),
    ("STAMPEDE (docetaxel arm)", "SOC+Doc vs SOC", "early", "early_PMC4800035_gr2_p3", r"^soc$", "all patients (M0+M1)"),
    ("STAMPEDE (docetaxel arm)", "SOC+ZA vs SOC", "early", "early_PMC4800035_gr2_p1", r"^soc$", "all patients (M0+M1)"),
    ("STAMPEDE (docetaxel arm)", "SOC+ZA+Doc vs SOC", "early", "early_PMC4800035_gr2_p5", r"^soc$", "all patients (M0+M1)"),
    ("STAMPEDE (docetaxel arm)", "SOC+Doc vs SOC (M1)", "late", "late_PMC6938598_mdz396f2_p0", r"^control", "M1 only (late paper reports M1 only; not comparable with early all-patient cut)"),
]
# panels deliberately NOT used (documented in README): subgroup / PD-L1 / responder / landmark / DOR / IPCW /
# historical comparator panels; JAVELIN Bladder 100 2025/2026 papers (only age/BMI/DM subgroups plotted);
# JAVELIN Merkel 200 (single arm + historical cohorts); KEYNOTE-426 (main OS fig not parsed yet -> reread list).


def parse_reported(rep):
    """reader 'reported' {arm: {median, other}} -> {arm: dict(median, events, n_ev_den, milestones{months: pct})}"""
    out = {}
    if not isinstance(rep, dict):
        return out
    for arm, r in rep.items():
        if not isinstance(r, dict):
            continue
        o = str(r.get("other", ""))
        d = dict(median=r.get("median"))
        m = re.search(r"(?:events?|deaths?)[^0-9]{0,12}(\d+)\s*/\s*(\d+)|(\d+)\s*/\s*(\d+)\s*events", o, re.I)
        if m:
            g = [x for x in m.groups() if x]
            d["events"], d["n"] = int(g[0]), int(g[1])
        ms = {}
        m = re.search(r"OS\s*([\d/ ]+)\s*(mo|months|yr|years?)[^:]*:\s*([\d.%/ ]+)", o, re.I)
        if m:
            ts = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
            ps = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(3))]
            f = 12 if m.group(2).lower().startswith("y") else 1
            for a, b in zip(ts, ps):
                ms[a * f] = b
        # "68% at 12 mo"
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%\s*(?:\([^)]*\)\s*)?at\s*(\d+(?:\.\d+)?)\s*-?\s*(mo|months?|yr|years?)", o, re.I):
            f = 12 if m.group(3).lower().startswith("y") else 1
            ms.setdefault(float(m.group(2)) * f, float(m.group(1)))
        # "36 mo 58%", "6-yr OS 16%", "OS 24 mo 80.4%"
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*-?\s*(mo|months?|yr|years?)\b\s*(?:OS|OS rate)?\s*:?\s*(\d+(?:\.\d+)?)\s*%", o, re.I):
            f = 12 if m.group(2).lower().startswith("y") else 1
            ms.setdefault(float(m.group(1)) * f, float(m.group(3)))
        d["milestones"] = ms
        out[arm] = d
    return out


PROV_COLS = ["origin", "nct_id", "doi", "pmcid", "pdf", "page", "figure", "panel", "endpoint_text", "source_image",
             "source_sha256", "render_dpi", "reader", "reader_version", "reader_escalated", "manual_overrides",
             "reconstruction", "deaths_source", "data_cutoff_date", "median_followup", "facts_key", "task_id"]

# trial -> its own ClinicalTrials.gov registration (overrides the NCT number parsed from the paper text)
# (verified 2026-11-21 against each registration's ClinicalTrials.gov title; the wrong ones were other trials cited in the
# paper text: CheckMate 017 in the pooled 017/057 and 078 papers, PEACE-1 in CHAARTED, COMBI-d in COMBI-v, SECOMBIT in CheckMate 067)
NCT_FIX = {"CheckMate 057": "NCT01673867", "CheckMate 017": "NCT01642004", "OAK": "NCT02008227",
           "STAMPEDE (docetaxel arm)": "NCT00268476", "CHAARTED": "NCT00309985", "COMBI-v": "NCT01597908",
           "CheckMate 067": "NCT01844505", "CheckMate 078": "NCT02613507",
           # NICE-frame additions, verified 2026-11-22 with scripts/ctgov_verify_nct.py (data/real/nct_check.csv): wrong ids
           # were CHAARTED cited in ARCHES, BRF113220 in COLUMBUS, KEYNOTE-061 in KEYNOTE-811, NIRVANA-1 in PAOLA-1;
           # the others had no id in the paper text
           "ARCHES": "NCT02677896", "COLUMBUS": "NCT01909453", "KEYNOTE-811": "NCT03615326", "PAOLA-1": "NCT02477644",
           "ATTRACTION-3": "NCT02569242", "EMPOWER-Cervical 1": "NCT03257267", "KEYNOTE-522": "NCT03036488",
           "PRIME": "NCT00364013"}

# trials with several primary comparisons: experimental-arm regex -> comparison name (used for user-PDF panels)
COMP_RULES = {
    "CASPIAN": [(r"treme", "D+T+EP vs EP"), (r"durva", "D+EP vs EP")],
    "POSEIDON": [(r"\bt\b|treme|t ?\+ ?d", "T+D+CT vs CT"), (r"\bd\b|durva", "D+CT vs CT")],
    "KEYNOTE-048": [(r"chemo|platinum|combination", "PEMBRO+chemo vs EXTREME (total)"), (r"pembro", "PEMBRO vs EXTREME (total)")],
    "STAMPEDE (docetaxel arm)": [(r"za.*doc|doc.*za", "SOC+ZA+Doc vs SOC"), (r"doc", "SOC+Doc vs SOC"), (r"za|zoledron", "SOC+ZA vs SOC")],
    # two experimental arms sharing one chemotherapy control (2026-11-22: without the rule only one comparison per paper was kept)
    "CheckMate 648": [(r"ipi", "NIVO+IPI vs chemo"), (r"chemo", "NIVO+chemo vs chemo")],
}


def _norm(x):
    return re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()


def facts_checks(r, d, tk, Sk, med):
    """compare one reconstructed arm with paper_facts (N, deaths, median, landmarks). Returns (dict, [msgs])."""
    out, msgs = {}, []
    fr = PV.match_arm_facts(r.facts_key, r.arm_label, r.n) if isinstance(r.facts_key, str) and r.facts_key else None
    if fr is None or fr.empty:
        return out, msgs
    n, _ = PV.fact_value(fr, "n_randomised")
    e, _ = PV.fact_value(fr, "deaths")
    m, _ = PV.fact_value(fr, "median_os_months")
    out.update(reported_n=n, reported_deaths=e, reported_median_os=m)
    if n is not None and abs(len(d) - n) > 0:
        msgs.append(f"N {len(d)} vs paper {int(n)}")
    if e is not None and abs(int(d.event.sum()) - e) > max(5, 0.05 * e):
        msgs.append(f"deaths {int(d.event.sum())} vs paper {int(e)}")
    if m is not None and np.isfinite(med) and abs(med - m) > max(0.6, 0.06 * m):
        msgs.append(f"median {med:.1f} vs paper {m}")
    for _, x in fr[fr.field.str.startswith("os_rate_")].iterrows():
        mt = PV._num(re.sub(r"os_rate_|mo", "", x.field))
        p = PV._num(x.value)
        if mt and p is not None and mt <= d.time.max():
            sv = float(G.surv_at(tk, Sk, mt)[0]) * 100
            if abs(sv - p) > 3.0:
                msgs.append(f"S({mt:g}mo) {sv:.1f}% vs paper {p}%")
    return out, msgs


def hr_cox(rows):
    """Cox HR (experimental vs control) from reconstructed IPD, for 2-arm comparisons."""
    from lifelines import CoxPHFitter
    ctl = [r for r in rows if r.get("is_control") == 1]
    exp = [r for r in rows if r.get("is_control") == 0]
    if len(ctl) != 1 or len(exp) != 1:
        return None
    a = pd.read_csv(REAL / exp[0]["file"]).assign(x=1)
    b = pd.read_csv(REAL / ctl[0]["file"]).assign(x=0)
    try:
        cph = CoxPHFitter().fit(pd.concat([a, b]), "time", "event")
        return float(np.exp(cph.params_["x"]))
    except Exception:
        return None


def user_rows(idx, src_user, spec_names):
    """automatic selection of primary-population OS panels from the user PDFs (one per comparison per paper)."""
    allu = idx[(idx.origin == "user_pdf") & idx.file.notna() & (idx.file.astype(str) != "")].copy()
    ex_p = ROOT / "data/real/exclude_tasks.csv"
    if ex_p.exists():                       # panels excluded by task (e.g. a different trial reported in the same paper)
        allu = allu[~allu.task_id.isin(pd.read_csv(ex_p).task_id)]
    # fallback when a paper has no panel flagged as primary population: take its OS panel whose total N best
    # matches the randomised N reported in the paper (paper_facts), and log the choice
    facts_p = ROOT / "data/real/paper_facts.csv"
    facts = pd.read_csv(facts_p) if facts_p.exists() else pd.DataFrame(columns=["pdf", "field", "value"])
    keep = []
    for (trial, pdf), g in allu.groupby(["trial", "pdf"]):
        if (g.is_primary == 1).any():
            keep.append(g[g.is_primary == 1]); continue
        et = g.endpoint_text.fillna("").str.lower() if "endpoint_text" in g else pd.Series("", index=g.index)
        g = g[~et.str.contains("progression|pfs|response|event-free|disease-free|failure")]
        if g.empty: continue
        nf = facts[(facts.pdf.astype(str).str.endswith(str(pdf).split("/")[-1])) & (facts.field == "n_randomised")]
        target = pd.to_numeric(nf.value.astype(str).str.extract(r"(\d+)")[0], errors="coerce").dropna()
        tot = g.groupby("task_id").n.sum()
        best = (tot - target.sum()).abs().idxmin() if len(target) else tot.idxmax()
        gb = g[g.task_id == best].copy()
        gb["qc_notes"] = gb.qc_notes.fillna("").astype(str) + " | selected by N-match fallback (no panel labelled ITT)"
        keep.append(gb)
    u = pd.concat(keep) if keep else allu.iloc[:0]
    sel = []
    for (trial, pdf), g in u.groupby(["trial", "pdf"]):
        sr = src_user[src_user.pdf == pdf].iloc[0]
        cr = sr.control_regex or "^$"
        g = g.assign(itt=g.population.fillna("").str.lower().str.contains(r"itt|intention|all|overall|total|not printed"))
        per_comp = {}
        for tid, p in g.sort_values(["itt", "page", "panel"], ascending=[False, True, True]).groupby("task_id", sort=False):
            arms = list(p.arm_label)
            ctl = [a for a in arms if re.search(cr, str(a).strip().lower())]
            exp = [a for a in arms if a not in ctl]
            if not exp:
                continue
            rules = COMP_RULES.get(trial)
            if rules:
                names = {next((n for rx, n in rules if re.search(rx, str(a).lower())), None) for a in exp}
                names.discard(None)
                comp = " | ".join(sorted(names)) if names else " / ".join(exp) + " vs " + " / ".join(ctl)
            elif len(spec_names.get(trial, [])) == 1:
                comp = spec_names[trial][0]
            else:
                comp = None  # resolved per trial below (single-comparison trials share one name)
            per_comp.setdefault(comp or f"__auto__{len(arms)}", (tid, p, exp, ctl))
        for comp, (tid, p, exp, ctl) in per_comp.items():
            sel.append(dict(trial=trial, pdf=pdf, comparison=comp, task_id=tid, exp=exp, ctl=ctl, year=sr.year,
                            cut=sr.cut, cut_order=sr.cut_order, dup=sr.dup_of_pmcid, pub_ref=sr.pub_ref))
    S = pd.DataFrame(sel)
    if S.empty:
        return S
    # auto names: one comparison per trial -> name from the earliest paper's labels
    for trial, g in S[S.comparison.str.startswith("__auto__")].groupby("trial"):
        first = g.sort_values("cut_order").iloc[0]
        name = " / ".join(first.exp) + " vs " + " / ".join(first.ctl)
        S.loc[g.index, "comparison"] = name
    return S


def _curve_row(r, trial, comp, cut, cut_order, popnote, pubinfo, ctl_regex, source_task, rep):
    d = pd.read_csv(REAL / r.file)
    tk, Sk = G.km(d.time.values, d.event.values)
    med = G.median(tk, Sk)
    arm = str(r.arm_label)
    isc = int(bool(re.search(ctl_regex, arm.strip().lower()))) if ctl_regex else ""
    notes = [str(r.qc_notes)] if isinstance(r.qc_notes, str) else []
    chk = []
    # (a) numbers printed in the panel (reader 'reported' field)
    rp = next((v for k, v in rep.items() if k.strip().lower() == arm.strip().lower()), None) if rep else None
    if rp:
        if rp.get("median") not in (None, "") and np.isfinite(med):
            try:
                pm = float(rp["median"])
                if abs(med - pm) > max(0.6, 0.06 * pm):
                    chk.append(f"median {med:.1f} vs figure {pm}")
            except Exception:
                pass
        if rp.get("events") is not None:
            if abs(int(d.event.sum()) - rp["events"]) > max(5, 0.05 * rp["events"]):
                chk.append(f"events {int(d.event.sum())} vs figure {rp['events']}")
        for mt, p in rp.get("milestones", {}).items():
            if mt <= d.time.max():
                sv = float(G.surv_at(tk, Sk, mt)[0]) * 100
                if abs(sv - p) > 3.0:
                    chk.append(f"S({mt:g}mo) {sv:.1f}% vs figure {p}%")
    # (b) paper text (data/real/paper_facts.csv)
    fo, fmsg = facts_checks(r, d, tk, Sk, med)
    chk += fmsg
    row = dict(trial=trial, comparison=comp, cut=cut, cut_order=cut_order, arm=arm, is_control=isc, n=len(d),
               events=int(d.event.sum()), maxfu_months=round(float(d.time.max()), 2), median_os=round(med, 2),
               file=r.file, qc_flag=bool(r.qc_flag) or bool(chk),
               qc_notes=" | ".join(([f"REPORTED MISMATCH: {'; '.join(chk)}"] if chk else []) + notes),
               population=popnote, source_task=source_task, median_age=r.get("median_age", ""), **pubinfo, **fo)
    for c in PROV_COLS:
        if c not in row:
            row[c] = r.get(c, "")
    return row, dict(trial=trial, comparison=comp, cut=cut, arm=arm, n=len(d), events=int(d.event.sum()),
                     median=round(med, 2), reported_figure=json.dumps(rp) if rp else "",
                     reported_paper=json.dumps({k: v for k, v in fo.items() if v is not None}), discrepancies="; ".join(chk))


def main():
    idx = pd.read_csv(REAL / "index.csv")
    tasks = pd.read_csv(FIG / "reading_tasks.csv")
    src = pd.read_csv(FIG / "sources.csv")
    cm = pd.read_csv(FIG / "sources_cutmerged.csv") if (FIG / "sources_cutmerged.csv").exists() else None
    us = pd.read_csv(FIG / "user_sources.csv").fillna("") if (FIG / "user_sources.csv").exists() else None
    rows, checks = [], []
    spec_names = {}
    for trial, comp, *_ in SPEC:
        spec_names.setdefault(trial, [])
        if comp not in spec_names[trial]:
            spec_names[trial].append(comp)
    # ---- user-PDF panels (automatic selection) -------------------------------------------------------------
    S = user_rows(idx, us, spec_names) if us is not None and "origin" in idx else pd.DataFrame()
    user_pubs = set()
    for _, sel in S.iterrows():
        sub = idx[idx.task_id == sel.task_id]
        sub = sub[sub.file.notna()]
        sr = us[us.pdf == sel.pdf].iloc[0]
        pubinfo = dict(pub_ref=sr.pub_ref, pmid=sub.iloc[0].pmid, year_pub=int(sr.year), drug_class=sr.drug_class,
                       cancer=sr.cancer, line=sr.line)
        tk_row = None
        try:
            ut = pd.read_csv(FIG / "user_tasks.csv")
            tk_row = ut[ut.task_id == sel.task_id].iloc[0]
            rep = parse_reported(json.load(open(ROOT / tk_row.out_json)).get("reported"))
        except Exception:
            rep = {}
        grp = []
        for _, r in sub.iterrows():
            row, chk = _curve_row(r, sel.trial, sel.comparison, sel.cut, int(sel.cut_order), str(r.population),
                                  pubinfo, sr.control_regex, sel.task_id.split("__", 1)[1], rep)
            grp.append(row); checks.append(chk)
        hr = hr_cox(grp)
        for row in grp:
            row["hr_reconstructed"] = hr
        rows += grp
        user_pubs.add((sel.trial, sel.comparison, sel.dup))
    # ---- PMC panels (manual SPEC) ----------------------------------------------------------------------------
    for trial, comp, cut, suf, ctl, popnote in SPEC:
        sub = idx[(idx.trial == trial) & idx.task_id.str.endswith("__" + suf, na=False) & idx.file.notna()]
        if sub.empty:
            # e.g. CheckMate 017 SQ panel is filed under the CheckMate 057 task in index (shared figure)
            sub = idx[idx.task_id.str.endswith("__" + suf, na=False) & idx.file.notna()]
            sub = sub.drop_duplicates("arm_label")
        tk_rows = tasks[tasks.task_id.str.endswith("__" + suf)]
        pmcid = tk_rows.iloc[0].pmcid if len(tk_rows) else ""
        if (trial, comp, pmcid) in user_pubs:
            continue  # same paper supplied as a PDF by the user: the higher-resolution PDF version is used
        if sub.empty:
            rows.append(dict(trial=trial, comparison=comp, cut=cut, arm="", qc_flag=True,
                             qc_notes=f"MISSING: panel {suf} not reconstructed"))
            continue
        rd = json.load(open(ROOT / tk_rows.iloc[0].out_json))
        rep = parse_reported(rd.get("reported"))
        s = src[src.pmcid == pmcid].iloc[0]
        if cm is not None:
            c2 = cm[(cm.pmcid == pmcid) & (cm.trial == trial)]
            cut, cut_order = (c2.iloc[0].cut_merged, c2.iloc[0].cut_order) if len(c2) else (cut, None)
        else:
            cut_order = None
        pubinfo = dict(pub_ref=s.pub_ref, pmid=s.pmid,
                       year_pub=int(re.search(r"(19|20)\d\d", s.pub_ref).group(0)) if re.search(r"(19|20)\d\d", s.pub_ref) else "",
                       drug_class=s.drug_class, cancer=s.cancer, line=s.line)
        grp = []
        for _, r in sub.iterrows():
            row, chk = _curve_row(r, trial, comp, cut, cut_order, popnote, pubinfo, ctl, suf, rep)
            grp.append(row); checks.append(chk)
        hr = hr_cox(grp)
        for row in grp:
            row["hr_reconstructed"] = hr
        rows += grp
    cv = pd.DataFrame(rows)
    # reported HR (experimental arm) from paper facts, for 2-arm comparisons
    hrs = []
    for _, r in cv.iterrows():
        h = None
        if r.get("is_control") == 0 and isinstance(r.get("facts_key"), str) and r.get("facts_key"):
            fr = PV.match_arm_facts(r.facts_key, r.arm, r.n)
            h, _ = PV.fact_value(fr, "hr_os") if fr is not None and len(fr) else (None, "")
        hrs.append(h)
    cv["hr_reported"] = hrs
    # median age: from the papers (paper_facts) via index; keep manual values from a previous curves.csv
    old = REAL / "curves.csv"
    if old.exists():
        o = pd.read_csv(old)
        if "median_age" in o:
            ma = {(a, b): c for a, b, c in zip(o.trial, o.arm, o.median_age) if pd.notna(c) and c != ""}
            cv["median_age"] = [m if isinstance(m, str) and m else ma.get((a, b), "") for m, a, b in
                                zip(cv.median_age.fillna(""), cv.trial, cv.arm)]
    # cut_order: publication order within trial (merged PMC + user PDFs)
    cols = ["trial", "comparison", "cut", "cut_order", "arm", "is_control", "n", "events", "maxfu_months", "median_os",
            "file", "qc_flag", "qc_notes", "population", "pub_ref", "pmid", "year_pub", "drug_class", "cancer", "line",
            "median_age", "source_task", "reported_n", "reported_deaths", "reported_median_os", "hr_reconstructed",
            "hr_reported"] + PROV_COLS
    cv = cv.reindex(columns=cols)
    # NCT id is parsed as the first NCT number in the paper text: wrong for pooled papers (CheckMate 017/057 5-y paper)
    # and absent for some; the trial's own registration number is set explicitly here.
    for t, nct in NCT_FIX.items():
        cv.loc[cv.trial == t, "nct_id"] = nct
    # cuts whose paper text gave no id inherit the trial's single id from its other cuts
    one = cv.dropna(subset=["nct_id"]).groupby("trial").nct_id.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None).dropna()
    cv["nct_id"] = cv.nct_id.fillna(cv.trial.map(one))
    cv = cv.sort_values(["trial", "comparison", "cut_order", "arm"], na_position="last")
    cv.to_csv(REAL / "curves.csv", index=False)
    pd.DataFrame(checks).to_csv(REAL / "_work/sanity_checks.csv", index=False)
    print(cv[["trial", "comparison", "cut", "arm", "is_control", "n", "events", "maxfu_months", "median_os", "origin", "qc_flag"]].to_string())
    return cv


if __name__ == "__main__":
    main()
