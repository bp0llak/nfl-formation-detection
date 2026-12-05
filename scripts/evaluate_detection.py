"""Score player detection against your hand labels, using your manual homography (oracle calibration).

  python scripts/evaluate_detection.py --configs yolo:1x1 yolo:2x2 fastsam:2x2 --device auto
  python scripts/evaluate_detection.py --configs oracle          # harness self-test: should be perfect

config = <model>:<cols>x<rows>[:<conf>]   model in {yolo, fastsam, oracle}, e.g. yolo:2x2:0.15
Outputs (in --out): summary.csv, per_player.csv, and per-image overlays + field comparison diagrams.
"""
import argparse, json, sys, pathlib
import cv2
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.detection import YoloDetector, FastSamDetector, Detection
from src.evaluate import evaluate_image, summarize
from src.render import draw_comparison


def draw_eval(img, dets, label, df):
    vis = img.copy()
    matched_det = set(df.loc[df["matched"], "det_idx"].astype(int))
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0) if i in matched_det else (0, 0, 255), 1)
    for j, p in enumerate(label["players"]):
        c = tuple(int(round(v)) for v in p["px"])
        hit = bool(df.loc[df["gt_idx"] == j, "matched"].iloc[0])
        cv2.circle(vis, c, 4, (0, 255, 0) if hit else (255, 128, 0), -1 if not hit else 1)
        if not hit:
            cv2.putText(vis, "miss", (c[0] + 5, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 128, 0), 1, cv2.LINE_AA)
    return vis


def oracle_dets(label, w=36, h=70):
    return [Detection((p["px"][0] - w / 2, p["px"][1] - h, p["px"][0] + w / 2, p["px"][1]), 1.0) for p in label["players"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--images", default="data/selected")
    ap.add_argument("--configs", nargs="+", default=["yolo:1x1", "yolo:2x2"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--yolo-weights", default="yolov8s.pt")
    ap.add_argument("--fastsam-weights", default="FastSAM-s.pt")
    ap.add_argument("--text-prompt", default=None)
    ap.add_argument("--use-pipeline-filters", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--sideline-margin", type=float, default=2.0,
                    help="drop detections whose foot is within this many yards of either sideline")
    ap.add_argument("--use-length-filter", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--field-x-min", type=float, default=-60.0,
                    help="minimum field-x bound in yards for length filter")
    ap.add_argument("--field-x-max", type=float, default=60.0,
                    help="maximum field-x bound in yards for length filter")
    ap.add_argument("--field-x-margin", type=float, default=0.0,
                    help="extra margin (yards) added to field-x bounds")
    ap.add_argument("--no-sanity", action="store_true",
                    help="turn OFF shape sanity filter")
    ap.add_argument("--out", default="outputs/eval")
    a = ap.parse_args()

    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    labels = []
    for f in sorted(pathlib.Path(a.labels).glob("*.json")):
        L = json.loads(f.read_text())
        if L.get("players"):
            labels.append(L)
    if not labels:
        sys.exit(f"No labeled images with players in {a.labels}. Run label_tool.py first.")
    print(f"{len(labels)} labeled images")

    models, defaults, summaries, all_rows, all_fps = {}, {}, [], [], []
    for cfg in a.configs:
        parts = cfg.split(":")
        name, t = parts[0], (parts[1] if len(parts) > 1 else "1x1")
        conf = float(parts[2]) if len(parts) > 2 else None
        cols, rows_ = (int(v) for v in t.split("x"))
        if name not in models and name != "oracle":
            models[name] = (YoloDetector(a.yolo_weights, device=a.device) if name == "yolo"
                            else FastSamDetector(a.fastsam_weights, device=a.device, text_prompt=a.text_prompt))
            defaults[name] = models[name].conf
        if name in models and conf is not None:
            models[name].conf = conf
        elif name in models:
            models[name].conf = defaults[name]
        if name in models:
            models[name].sideline_margin = a.sideline_margin
            models[name].use_sanity_filter = not a.no_sanity
            models[name].field_x_min = a.field_x_min
            models[name].field_x_max = a.field_x_max
            models[name].field_x_margin = a.field_x_margin
        dfs, fp_dfs = [], []
        side_drop_total, len_drop_total, sanity_drop_total = 0, 0, 0
        for L in labels:
            img = cv2.imread(str(pathlib.Path(a.images) / L["image"]))
            if img is None:
                print(f"  missing image {L['image']}, skipping"); continue
            if name == "oracle":
                dets = oracle_dets(L)
            else:
                H = np.array(L["H_img_to_field"], float)
                dets = models[name].detect(img, tiles=(cols, rows_), H_field=H)
                stats = getattr(models[name], "last_filter_stats", {})
                side_drop_total += int(stats.get("sideline_dropped", 0))
                len_drop_total += int(stats.get("length_dropped", 0))
                sanity_drop_total += int(stats.get("sanity_dropped", 0))
            df, fp_df, pairs, det_field = evaluate_image(dets, L)
            dfs.append(df); fp_dfs.append(fp_df)
            tag = f"{pathlib.Path(L['image']).stem}_{name}_{cols}x{rows_}"
            cv2.imwrite(str(out / f"{tag}_overlay.jpg"), draw_eval(img, dets, L, df))
            draw_comparison(L["players"], det_field, {i for i, _ in pairs}, out / f"{tag}_field.png", title=tag)
        big = pd.concat(dfs, ignore_index=True)
        big.insert(0, "config", cfg)
        fps = pd.concat(fp_dfs, ignore_index=True) if fp_dfs else pd.DataFrame()
        fps.insert(0, "config", cfg)
        all_rows.append(big); all_fps.append(fps)
        summ = summarize(big, len(fps))
        if name != "oracle":
            summ["sideline_dropped"] = int(side_drop_total)
            summ["length_dropped"] = int(len_drop_total)
            summ["sanity_dropped"] = int(sanity_drop_total)
        if len(fps):
            summ["fp_near_a_player"] = int((fps["kind"] != "isolated").sum())
            summ["fp_isolated"] = int((fps["kind"] == "isolated").sum())
        summaries.append(dict(config=cfg, **summ))
        print(f"done {cfg}")

    S = pd.DataFrame(summaries).set_index("config")
    S.to_csv(out / "summary.csv"); pd.concat(all_rows).to_csv(out / "per_player.csv", index=False)
    pd.concat(all_fps).to_csv(out / "false_positives.csv", index=False)
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 200):
        print("\n" + S.T.to_string())
    print(f"\nWrote {out}/summary.csv, per_player.csv, false_positives.csv and overlays. Green = matched, red box = false positive, orange = missed player.")
