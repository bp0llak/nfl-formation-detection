"""How close to the sidelines do your LABELED players stand? Use it to choose --sideline-margin.

  python scripts/check_sideline_margin.py --labels data/labels
y = yards from the near sideline (0 .. 53.33). For each margin m it counts labeled players that a sideline cut at m would
wrongly remove. Pick the largest m that removes 0 (or almost 0) real players.
"""
import argparse, json, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.field import FIELD_W

ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="data/labels")
a = ap.parse_args()
rows = []
for f in sorted(pathlib.Path(a.labels).glob("*.json")):
    L = json.loads(f.read_text())
    for p in L.get("players", []):
        rows.append((L["image"], p["team"], p["field"][1]))
if not rows:
    sys.exit("no labeled players found")
y = np.array([r[2] for r in rows])
print(f"{len(y)} labeled players | y range {y.min():.1f} .. {y.max():.1f} (field is 0 .. {FIELD_W:.1f})")
print("closest to near sideline:", sorted((round(r[2], 1), r[1], r[0][:20]) for r in rows)[:3])
print("closest to far sideline :", sorted(((round(FIELD_W - r[2], 1), r[1], r[0][:20]) for r in rows))[:3])
print("\nmargin(yd)  real players a cut would remove")
for m in (1, 2, 3, 4, 5, 6):
    n = int(((y < m) | (y > FIELD_W - m)).sum())
    print(f"   {m:>4}      {n}")
