"""Disease group and setting of a free-text cancer label (E3 curves.csv / KMDATA meta), for src/disease_eval.py."""
import re, pandas as pd
def disease(c):
    c = str(c).lower()
    if "uveal" in c: return "other"
    if "melanoma" in c: return "melanoma"
    if re.search(r"nsclc|non-small|sclc|lung", c): return "lung"
    if re.search(r"breast|mbc|her2|hr\+", c): return "breast"
    if re.search(r"rcc|renal", c): return "kidney"
    if re.search(r"prostate|hspc|crpc|mcspc", c): return "prostate"
    if re.search(r"urothelial|bladder", c): return "urothelial"
    if re.search(r"oesophag|esophag|gastric|gej|hcc|hepato|biliary|colorectal|pancrea", c): return "GI"
    return "other"
def setting(c):
    c = str(c).lower()
    return "non-metastatic" if re.search(r"early|resect|adjuvant|neoadjuvant|stage iii|high risk of recurrence|non-metastatic|nmcrpc", c) and "unresectable" not in c else "advanced/metastatic"
