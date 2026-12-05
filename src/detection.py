"""M1: player detection. Two interchangeable backends, same output format.

`foot` = bottom-center of the box (ground-contact approximation from the proposal).
Sideline/all-22 style frames have small players (~35-70 px tall at 720p), so both
detectors support tiled inference (`tiles=(cols, rows)`): each overlapping tile is
upscaled by the model, then results are merged with NMS.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .device import resolve_device, describe_device
from .filters import drop_sideline, drop_field_length, sanity_filter


@dataclass
class Detection:
    box: tuple          # (x1, y1, x2, y2) full-image pixels
    score: float

    @property
    def foot(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, y2)


# ---------------------------------------------------------------- helpers
def field_roi(img: np.ndarray, min_green_frac: float = 0.15):
    """Rows containing mostly-green field. Falls back to the full frame when the
    green test is unreliable (muted turf, no overlays). Returns (y0, y1, green_mask)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (25, 20, 25), (100, 255, 255))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    rows = np.where(green.mean(axis=1) / 255.0 > min_green_frac)[0]
    if len(rows) < 0.4 * img.shape[0]:
        return 0, img.shape[0], green
    return int(rows.min()), int(rows.max()) + 1, green


def make_tiles(W: int, H: int, cols: int, rows: int, overlap: float = 0.55):
    """Create overlapping tiles with overlap variable as the amount of overlap"""
    tw = W / (cols - (cols - 1) * overlap)
    th = H / (rows - (rows - 1) * overlap)
    xs = [int(round(i * tw * (1 - overlap))) for i in range(cols)]
    ys = [int(round(j * th * (1 - overlap))) for j in range(rows)]
    return [(x, y, min(int(round(x + tw)), W), min(int(round(y + th)), H)) for y in ys for x in xs]


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _contain(a, b) -> float:
    """intersection / smaller area (catches tile-border partial boxes)."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / m if m > 0 else 0.0


def nms(dets: List[Detection], iou_thr=0.7, contain_thr=0.95) -> List[Detection]:
    """Sorts detections by score and only keeps a box if its IOU with anothe box is less than
    iou_thr and IOS less than contain_thr"""
    keep: List[Detection] = []
    for d in sorted(dets, key=lambda d: d.score, reverse=True):
        if all(iou(d.box, k.box) < iou_thr and _contain(d.box, k.box) < contain_thr for k in keep):
            keep.append(d)
    return keep


def suppress_fragments(dets: List[Detection], contain_thr=0.5, area_ratio=0.6) -> List[Detection]:
    """Drop a box that is a *fragment* of a neighbour: much smaller than another box
    and mostly lying inside it (e.g. a thin sliver over half a lineman). Players in a
    pile overlap but are rarely < half the size of the one in front, so this is a
    gentler rule than raising the NMS IoU. contain_thr>=1 disables it."""
    if contain_thr >= 1:
        return list(dets)
    def area(b): return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    keep = []
    for d in sorted(dets, key=lambda d: d.score, reverse=True):
        frag = any(o is not d and area(d.box) <= area_ratio * area(o.box)
                   and _contain(d.box, o.box) >= contain_thr for o in dets)
        # weak duplicate: clearly smaller, mostly inside a much more confident box (typically a player's shadow)
        frag = frag or any(o is not d and area(d.box) <= 0.7 * area(o.box)
                           and _contain(d.box, o.box) >= 0.55 and d.score <= 0.6 * o.score for o in dets)
        if not frag:
            keep.append(d)
    return keep


# ---------------------------------------------------------------- detectors
class BaseDetector:
    def _infer(self, crop: np.ndarray) -> List[Detection]:  # boxes in crop coords
        raise NotImplementedError

    frag_contain = 0.75   # set to 1.0 to disable fragment suppression
    sideline_margin = 2.0
    use_sanity_filter = True
    use_length_filter = True
    field_x_min = -60.0
    field_x_max = 60.0
    field_x_margin = 0.0

    def detect(self, img, crop_to_field=True, tiles: Tuple[int, int] = (1, 1), H_field=None) -> List[Detection]:
        y0, y1, _ = field_roi(img) if crop_to_field else (0, img.shape[0], None)
        sub = img[y0:y1]
        H, W = sub.shape[:2]
        out: List[Detection] = []
        for tx0, ty0, tx1, ty1 in make_tiles(W, H, tiles[0], tiles[1]):
            for d in self._infer(sub[ty0:ty1, tx0:tx1]):
                x1, a, x2, b = d.box
                out.append(Detection((x1 + tx0, a + ty0 + y0, x2 + tx0, b + ty0 + y0), d.score))
        out = nms(out) if (tiles[0] * tiles[1] > 1) else out
        out = suppress_fragments(out, self.frag_contain)

        side_dropped = len_dropped = sanity_dropped = 0
        if H_field is not None:
            out, side = drop_sideline(out, H_field, self.sideline_margin)
            side_dropped = len(side)
            if self.use_length_filter:
                out, leng = drop_field_length(out, H_field, self.field_x_min, self.field_x_max, self.field_x_margin)
                len_dropped = len(leng)
            if self.use_sanity_filter:
                out, san = sanity_filter(out, img.shape)
                sanity_dropped = len(san)
        self.last_filter_stats = {
            "sideline_dropped": side_dropped,
            "length_dropped": len_dropped,
            "sanity_dropped": sanity_dropped,
        }
        return out


class YoloDetector(BaseDetector):
    """Baseline: off-the-shelf person detector."""

    def __init__(self, weights="yolov8s.pt", device="auto", conf=0.25, imgsz=1280):
        from ultralytics import YOLO
        self.device = resolve_device(device)
        print(f"[YOLO] {weights} on {describe_device(self.device)}")
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz

    def _infer(self, crop):
        res = self.model.predict(crop, device=self.device, conf=self.conf, imgsz=self.imgsz,
                                 classes=[0], verbose=False)[0]
        return [Detection(tuple(map(float, b)), float(s))
                for b, s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]


class FastSamDetector(BaseDetector):
    """FastSAM proposes class-agnostic segments; we keep player-sized/shaped ones.

    WARNING: on this view it will also segment painted yard numbers, the logo and
    line fragments. `text_prompt` (e.g. "a football player") uses CLIP to rank
    segments and is the first fix to try (needs the ultralytics CLIP package)."""

    def __init__(self, weights="FastSAM-s.pt", device="auto", conf=0.3, iou=0.9, imgsz=1024,
                 min_h=20, max_h_frac=0.4, min_aspect=0.6, max_aspect=4.5, text_prompt: Optional[str] = None):
        from ultralytics import FastSAM
        self.device = resolve_device(device)
        print(f"[FastSAM] {weights} on {describe_device(self.device)}")
        self.model = FastSAM(weights)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.min_h, self.max_h_frac = min_h, max_h_frac
        self.min_aspect, self.max_aspect = min_aspect, max_aspect
        self.text_prompt = text_prompt

    def _infer(self, crop):
        kw = dict(device=self.device, retina_masks=True, imgsz=self.imgsz, conf=self.conf,
                  iou=self.iou, verbose=False)
        if self.text_prompt:
            kw["texts"] = self.text_prompt
        res = self.model(crop, **kw)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        H = crop.shape[0]
        out = []
        for b, s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            x1, ya, x2, yb = map(float, b)
            w, h = x2 - x1, yb - ya
            if w <= 0 or h < self.min_h or h > self.max_h_frac * H:
                continue
            if not (self.min_aspect <= h / w <= self.max_aspect):
                continue
            out.append(Detection((x1, ya, x2, yb), float(s)))
        return nms(out, 0.5)


# ---------------------------------------------------------------- scoring
def match_to_helmets(dets: List[Detection], helmets, head_frac: float = 0.3):
    """Detections vs helmet-box GT (no full-body GT in the dataset). A helmet is 'found'
    if its center lies in the top `head_frac` of exactly one unused detection.
    Returns (true_pos, false_neg, false_pos)."""
    centers = [(r.left + r.width / 2, r.top + r.height / 2) for r in helmets.itertuples()]
    used, tp = set(), 0
    for cx, cy in centers:
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = d.box
            if i not in used and x1 <= cx <= x2 and y1 <= cy <= y1 + head_frac * (y2 - y1):
                used.add(i)
                tp += 1
                break
    return tp, len(centers) - tp, len(dets) - len(used)