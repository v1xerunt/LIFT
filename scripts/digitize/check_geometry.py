"""Report figures whose detected panels differ from the stored *_panels.json (after CV changes)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import km_extract as K
ROOT = Path(__file__).resolve().parents[2]
for f in sorted((ROOT / "data/raw/figs").glob("*/*_panels.json")):
    g = json.load(open(f))
    im, _ = K.load(ROOT / g["source"])
    H, W = im.shape[:2]
    P = [p for p in K.find_panels(im) if (p["x1"] - p["x0"]) < 0.97 * W or (p["y1"] - p["y0"]) < 0.95 * H]
    old = [(round(p["x0"]), round(p["y1"])) for p in g["panels"]]
    new = [(round(p["x0"]), round(p["y1"])) for p in P]
    if old != new:
        print(f.relative_to(ROOT), "old", old, "new", new)
