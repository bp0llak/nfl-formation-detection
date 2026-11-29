"""Pick ONE frame per play/video from a big folder of extracted frames.

Works whether frames are in one folder per video (…/57584_000336_Sideline/001.png)
or all in one flat folder (57584_000336_Sideline_001.png). Frames are grouped by
(game, play, view) when the name allows, otherwise by parent folder.

  python scripts/select_frames.py --root data/frames --out data/selected --view Sideline
Writes the chosen images to --out and a manifest.csv.
"""
import argparse, csv, re, shutil, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data_loader import parse_frame_name

EXT = {".png", ".jpg", ".jpeg"}


def frame_no(p):
    m = re.search(r"(\d+)$", p.stem)
    return int(m.group(1)) if m else 10**9


def group_key(p):
    info = parse_frame_name(p)
    return (info["game"], info["play"], info["view"]) if info else ("folder", str(p.parent))


def choose(files, target):
    files = sorted(files, key=lambda p: (frame_no(p), p.name))
    exact = [p for p in files if frame_no(p) == target]
    if exact:
        return exact[0]
    later = [p for p in files if frame_no(p) >= target]
    return later[0] if later else files[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/frames")
    ap.add_argument("--out", default="data/selected")
    ap.add_argument("--frame", type=int, default=1, help="frame number to take (video starts near the snap, so 1 is pre-snap)")
    ap.add_argument("--view", default="any", help="Sideline | Endzone | any")
    ap.add_argument("--limit", type=int, default=0, help="stop after N plays (0 = all)")
    ap.add_argument("--sample", type=int, default=0, help="take N plays at RANDOM (seeded) instead of the first N")
    ap.add_argument("--seed", type=int, default=0, help="random seed for --sample (record it with your results)")
    ap.add_argument("--exclude-from", default=None, help="folder of already-used frames: their GAMES are excluded so a test set is unseen")
    a = ap.parse_args()

    root, out = pathlib.Path(a.root), pathlib.Path(a.out)
    groups = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in EXT and p.is_file() and out not in p.parents:
            if a.view.lower() != "any" and a.view.lower() not in str(p.relative_to(root)).lower():
                continue
            groups.setdefault(group_key(p), []).append(p)
    if not groups:
        sys.exit(f"No images found under {root} (view filter: {a.view})")

    if a.exclude_from:
        used = {parse_frame_name(f)["game"] for f in pathlib.Path(a.exclude_from).glob("*") if parse_frame_name(f)}
        before = len(groups)
        groups = {k: v for k, v in groups.items() if not (isinstance(k[0], int) and k[0] in used)}
        print(f"excluded {before - len(groups)} plays from {len(used)} games already in {a.exclude_from}")
    keys = sorted(groups, key=str)
    if a.sample:
        import random
        keys = random.Random(a.seed).sample(keys, min(a.sample, len(keys)))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in keys:
        src = choose(groups[key], a.frame)
        dst_name = src.name if parse_frame_name(src.name) and re.match(r"^\d+_\d+_", src.name) else f"{src.parent.name}_{src.name}"
        shutil.copy2(src, out / dst_name)
        rows.append(dict(src=str(src), dst=str(out / dst_name), group=str(key), frame=frame_no(src), frames_in_group=len(groups[key])))
        if a.limit and len(rows) >= a.limit:
            break
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"Selected {len(rows)} frames from {sum(len(v) for v in groups.values())} images -> {out}")