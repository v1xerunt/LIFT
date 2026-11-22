#!/usr/bin/env python3
"""print given PDF pages (1-based) from a pdftotext file. usage: python3 -I pg.py FILE START [END]"""
import sys
f = sys.argv[1]; a = int(sys.argv[2]); b = int(sys.argv[3]) if len(sys.argv) > 3 else a
pages = open(f, encoding="utf-8", errors="replace").read().split("\f")
for i in range(a, b + 1):
    print(f"======== PAGE {i} ========"); print("\n".join(l.rstrip() for l in pages[i-1].split("\n") if l.strip()))
