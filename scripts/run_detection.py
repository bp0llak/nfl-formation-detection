"""Run YOLO and/or FastSAM on one frame and save overlays.
Example:
  python scripts/run_detection.py --image data/frames/57584_000336_Sideline_001.png --tiles 2 2
"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cv2
from src.detection import YoloDetector, FastSamDetector, match_to_helmets
from src.data_loader import NFLData

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | cpu")
ap.add_argument("--data", default="data", help="folder with competition CSVs (optional)")
ap.add_argument("--models", nargs="+", default=["yolo", "fastsam"])
ap.add_argument("--tiles", nargs=2, type=int, default=[1, 1], help="cols rows, e.g. 2 2 for small players")
ap.add_argument("--yolo-weights", default="yolov8s.pt")
ap.add_argument("--fastsam-weights", default="FastSAM-s.pt")
ap.add_argument("--text-prompt", default=None, help='FastSAM text prompt, e.g. "a football player"')
ap.add_argument("--out", default="outputs")
a = ap.parse_args()

sample = NFLData(a.data).load_frame(a.image)
img, helmets = sample.image, sample.helmets
print(f"{sample.name}: {img.shape[1]}x{img.shape[0]} | helmet GT: "
      f"{'none' if helmets is None else len(helmets)} | tracking GT: {'none' if sample.tracking is None else len(sample.tracking)}")

pathlib.Path(a.out).mkdir(exist_ok=True)
for m in a.models:
    det = (YoloDetector(a.yolo_weights, device=a.device) if m == "yolo"
           else FastSamDetector(a.fastsam_weights, device=a.device, text_prompt=a.text_prompt))
    dets = det.detect(img, tiles=tuple(a.tiles))
    vis = img.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 1)
        cv2.circle(vis, tuple(map(int, d.foot)), 3, (0, 0, 255), -1)
    msg = f"{m}: {len(dets)} detections (expect ~22 players + any officials)"
    if helmets is not None and len(helmets):
        tp, fn, fp = match_to_helmets(dets, helmets)
        msg += f" | helmets matched {tp}/{tp+fn}, extra boxes {fp}"
    print(msg)
    cv2.imwrite(f"{a.out}/{pathlib.Path(a.image).stem}_{m}.jpg", vis)
