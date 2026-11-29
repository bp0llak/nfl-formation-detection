"""Prints what is actually in your data folder (columns, team info, frame files)."""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data_loader import NFLData

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--frames", default=None, help="folder of extracted PNG frames")
a = ap.parse_args()
d = NFLData(a.data)
for name in ("labels", "tracking", "meta"):
    df = getattr(d, name)
    print(f"\n=== {name} ===")
    if df is None:
        print("  (not found - fine, we can still run detection; ground truth will need hand labels)")
    else:
        print(df.shape); print(list(df.columns)); print(df.head(3).to_string())
if d.tracking is not None and "team" in d.tracking:
    print("\nteam values derived/present:", d.tracking["team"].value_counts().to_dict())
if a.frames:
    from collections import Counter
    fs = [f for f in pathlib.Path(a.frames).rglob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg")]
    print(f"\n{len(fs)} images under {a.frames} (searched recursively) in {len({f.parent for f in fs})} folders")
    print("first 3:", [str(f.relative_to(a.frames)) for f in sorted(fs)[:3]])
