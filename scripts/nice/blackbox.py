#!/usr/bin/env python3
"""Report fraction of near-black pixels per PDF page (flags redacted black-box figures).
usage: python3 -I blackbox.py PDF PAGE [PAGE ...]   (needs pdftoppm; renders to a temp dir; PIL+numpy)"""
import sys, subprocess, tempfile, os, glob
import numpy as np
from PIL import Image
pdf, pages = sys.argv[1], [int(p) for p in sys.argv[2:]]
with tempfile.TemporaryDirectory() as d:
    for p in pages:
        subprocess.run(["pdftoppm", "-f", str(p), "-l", str(p), "-r", "40", "-gray", "-png", pdf, os.path.join(d, "x")], check=True)
        f = glob.glob(os.path.join(d, "x*.png"))[0]
        a = np.asarray(Image.open(f).convert("L"))
        # largest axis-aligned fully-black row-run fraction
        blk = a < 25
        rows = blk.mean(axis=1) > 0.5
        print(f"p{p}: black_frac={blk.mean():.3f} rows_mostly_black={rows.sum()}/{a.shape[0]}")
        os.remove(f)
