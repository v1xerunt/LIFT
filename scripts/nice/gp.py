#!/usr/bin/env python3
"""grep with PDF page numbers on pdftotext output (pages split by form feed).
usage: python3 -I gp.py FILE REGEX [CONTEXT_LINES] [MAX_HITS]"""
import re, sys
f, rx = sys.argv[1], re.compile(sys.argv[2], re.I)
ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
mx = int(sys.argv[4]) if len(sys.argv) > 4 else 60
pages = open(f, encoding="utf-8", errors="replace").read().split("\f")
n = 0
for pi, p in enumerate(pages, 1):
    ls = p.split("\n")
    for i, l in enumerate(ls):
        if rx.search(l):
            n += 1
            if n > mx: print("... truncated"); sys.exit()
            print(f"--- p{pi} L{i}")
            print("\n".join(x.rstrip() for x in ls[max(0, i-ctx): i+ctx+1]))
