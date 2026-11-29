"""Score jersey-color team clustering against your offense/defense labels, comparing feature/cluster variants.

  python scripts/evaluate_teams.py --config yolo:2x2:0.15 --device auto
  python scripts/evaluate_teams.py --variants torso_lab:kmeans torso_pants:kmeans torso_lab:gmm
Detection runs once per image; every variant is scored on the same detections. Cluster ids are arbitrary, so accuracy
is permutation-invariant. Only detections matched to a labeled offense/defense player are scored ('other' ignored).
--dump-crops also writes a montage per image (rows = predicted cluster, colored border = true team) so you can SEE
why a frame fails (e.g. similar uniforms, shadows, a referee, a mislabeled player).
"""
import argparse, json, sys, pathlib
import cv2
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.detection import YoloDetector, FastSamDetector
from src.evaluate import evaluate_image
from src.teams import cluster_teams, team_accuracy, torso_feature

TRUE_BGR = {"offense": (0, 0, 230), "defense": (230, 140, 0)}


def split_accuracy(labels, truth, iso):
    """Correct counts for (all, isolated, in-pile) using ONE permutation chosen on all scored players.
    labels: cluster ids (>=0), truth: bool offense, iso: bool 'no opposing labeled player within the isolation radius'."""
    labels, truth, iso = np.asarray(labels), np.asarray(truth, int), np.asarray(iso, bool)
    agree = labels == truth
    ok = agree if agree.sum() >= (~agree).sum() else ~agree
    return dict(all=(int(ok.sum()), len(ok)), iso=(int(ok[iso].sum()), int(iso.sum())), pile=(int(ok[~iso].sum()), int((~iso).sum())))


def montage(img, items, out_path, tile=(64, 104)):
    """items: list of (box, cluster, true_team). One row per cluster id."""
    rows = []
    for cl in (0, 1):
        tiles = []
        for box, c, team in items:
            if c != cl:
                continue
            x1, y1, x2, y2 = map(int, box)
            t = cv2.resize(img[max(y1, 0):y2, max(x1, 0):x2], tile)
            t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=TRUE_BGR[team])
            h, w = t.shape[:2]
            tiles.append(t)
        rows.append(np.hstack(tiles) if tiles else np.zeros((tile[1] + 8, 8, 3), np.uint8))
    W = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    cv2.imwrite(str(out_path), np.vstack(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--images", default="data/selected")
    ap.add_argument("--config", default="yolo:2x2:0.15", help="<model>:<cols>x<rows>[:<conf>]")
    ap.add_argument("--variants", nargs="+", default=["palette:kmeans", "palette_16:kmeans", "torso_lab:kmeans",
                                                      "torso_hsv:kmeans", "torso_lab_chroma:kmeans"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--yolo-weights", default="yolov8s.pt")
    ap.add_argument("--dump-crops", action="store_true")
    ap.add_argument("--iso-yd", type=float, default=2.5, help="players with no opposing-team label within this many yards count as isolated")
    ap.add_argument("--out", default="outputs/teams")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    parts = a.config.split(":")
    name, t = parts[0], (parts[1] if len(parts) > 1 else "1x1")
    cols, rows_ = (int(v) for v in t.split("x"))
    det = YoloDetector(a.yolo_weights, device=a.device) if name == "yolo" else FastSamDetector(device=a.device)
    if len(parts) > 2:
        det.conf = float(parts[2])

    per_image = {v: [] for v in a.variants}
    split_tot = {v: dict(all=[0, 0], iso=[0, 0], pile=[0, 0]) for v in a.variants}
    for f in sorted(pathlib.Path(a.labels).glob("*.json")):
        L = json.loads(f.read_text())
        if not L.get("players"):
            continue
        img = cv2.imread(str(pathlib.Path(a.images) / L["image"]))
        dets = det.detect(img, tiles=(cols, rows_))
        _, _, pairs, _ = evaluate_image(dets, L)
        pairs = [(i, j) for i, j in pairs if L["players"][j]["team"] in ("offense", "defense")]
        sub = [dets[i] for i, _ in pairs]
        truth = [L["players"][j]["team"] == "offense" for _, j in pairs]
        # isolation: no labeled player of the OPPOSING team within --iso-yd yards of this player (field coordinates).
        # In a pile, opposing linemen are ~1-2 yd apart, so a detection can be paired with the wrong neighbour and get
        # the wrong 'true team': those cases are not colour errors, so they are scored separately.
        gf = np.array([p["field"] for p in L["players"]]); gteam = [p["team"] for p in L["players"]]
        iso = []
        for _, j in pairs:
            opp = [k for k in range(len(gf)) if gteam[k] in ("offense", "defense") and gteam[k] != gteam[j]]
            iso.append(bool(not opp or np.min(np.linalg.norm(gf[opp] - gf[j], axis=1)) >= a.iso_yd))
        for v in a.variants:
            feat, algo = v.split(":")
            labels, _ = cluster_teams(img, sub, feature=feat, algo=algo)
            ok = labels >= 0
            c, n = team_accuracy(labels[ok], np.array(truth)[ok]) if ok.any() else (0, 0)
            per_image[v].append(dict(image=L["image"], scored=n, correct=c))
            if ok.any():
                sp = split_accuracy(labels[ok], np.array(truth)[ok], np.array(iso)[ok])
                for key in sp:
                    split_tot[v][key][0] += sp[key][0]; split_tot[v][key][1] += sp[key][1]
            if a.dump_crops and v == a.variants[0]:
                items = [(d.box, int(l), "offense" if tr else "defense") for d, l, tr in zip(sub, labels, truth) if l >= 0]
                montage(img, items, out / f"{pathlib.Path(L['image']).stem}_crops.png")

    imgs = [r["image"] for r in per_image[a.variants[0]]]
    table = pd.DataFrame({"image": imgs})
    for v in a.variants:
        table[v] = [r["correct"] / r["scored"] if r["scored"] else np.nan for r in per_image[v]]
    print(table.to_string(index=False, float_format="{:.2f}".format))
    print("\nOVERALL (pooled over players):")
    for v in a.variants:
        c = sum(r["correct"] for r in per_image[v]); n = sum(r["scored"] for r in per_image[v])
        sp = split_tot[v]
        f = lambda t: f"{t[0]}/{t[1]}={t[0] / max(t[1], 1):.2f}"
        print(f"  {v:28s} {c}/{n} = {c / max(n, 1):.3f}   worst image: {np.nanmin(table[v]):.2f}   | clear of opponents: {f(sp['iso'])}   in pile: {f(sp['pile'])}")
    table.to_csv(out / "team_variants.csv", index=False)
    if a.dump_crops:
        print(f"\nCrop montages in {out}/ (top row = cluster 0, bottom = cluster 1; border color = TRUE team: red offense, blue defense)")