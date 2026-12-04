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


def make_tiles(W: int, H: int, cols: int, rows: int, overlap: float = 0.25):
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


def nms(dets: List[Detection], iou_thr=0.5, contain_thr=0.8) -> List[Detection]:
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
    for d in dets:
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

    frag_contain = 0.5   # set to 1.0 to disable fragment suppression

    def detect(self, img, crop_to_field=True, tiles: Tuple[int, int] = (1, 1)) -> List[Detection]:
        y0, y1, _ = field_roi(img) if crop_to_field else (0, img.shape[0], None)
        sub = img[y0:y1]
        H, W = sub.shape[:2]
        out: List[Detection] = []
        for tx0, ty0, tx1, ty1 in make_tiles(W, H, tiles[0], tiles[1]):
            for d in self._infer(sub[ty0:ty1, tx0:tx1]):
                x1, a, x2, b = d.box
                out.append(Detection((x1 + tx0, a + ty0 + y0, x2 + tx0, b + ty0 + y0), d.score))
        out = nms(out) if (tiles[0] * tiles[1] > 1) else out
        return suppress_fragments(out, self.frag_contain)


class YoloDetector(BaseDetector):
    """Baseline: off-the-shelf person detector."""

    def __init__(self, weights="yolov8s.pt", device="auto", conf=0.25, imgsz=1280,
                 split_refine=False, split_width_ratio=1.8, split_area_ratio=2.2,
                 split_expand=0.30, split_conf=None, split_max_boxes=8):
        from ultralytics import YOLO
        self.device = resolve_device(device)
        print(f"[YOLO] {weights} on {describe_device(self.device)}")
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.split_refine = split_refine
        self.split_width_ratio = split_width_ratio
        self.split_area_ratio = split_area_ratio
        self.split_expand = split_expand
        self.split_conf = split_conf
        self.split_max_boxes = split_max_boxes

    def _predict(self, crop, conf=None, imgsz=None):
        res = self.model.predict(crop, device=self.device,
                                 conf=self.conf if conf is None else conf,
                                 imgsz=self.imgsz if imgsz is None else imgsz,
                                 classes=[0], verbose=False)[0]
        return [Detection(tuple(map(float, b)), float(s))
                for b, s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]

    def _infer(self, crop):
        return self._predict(crop)

    @staticmethod
    def _box_area(box):
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    @staticmethod
    def _box_dims(box):
        return max(0.0, box[2] - box[0]), max(0.0, box[3] - box[1])

    def _find_suspicious(self, dets: List[Detection], y0: int, y1: int) -> List[int]:
        if len(dets) < 6:
            return []
        roi_h = max(1.0, float(y1 - y0))
        bins = np.linspace(0.0, roi_h, 7)
        widths = np.array([self._box_dims(d.box)[0] for d in dets], dtype=float)
        areas = np.array([self._box_area(d.box) for d in dets], dtype=float)
        feet_y = np.array([d.box[3] - y0 for d in dets], dtype=float)

        med_w = np.full(6, np.nan, dtype=float)
        med_a = np.full(6, np.nan, dtype=float)
        for bi in range(6):
            m = (feet_y >= bins[bi]) & (feet_y < bins[bi + 1])
            if m.any():
                med_w[bi] = float(np.median(widths[m]))
                med_a[bi] = float(np.median(areas[m]))

        global_w = float(np.median(widths))
        global_a = float(np.median(areas))
        suspicious = []
        for i, d in enumerate(dets):
            w, h = self._box_dims(d.box)
            if w <= 0 or h <= 0:
                continue
            bi = int(np.clip(np.searchsorted(bins, feet_y[i], side="right") - 1, 0, 5))
            exp_w = med_w[bi] if np.isfinite(med_w[bi]) else global_w
            exp_a = med_a[bi] if np.isfinite(med_a[bi]) else global_a
            # Merged linemen are usually too wide and too large for nearby perspective.
            if ((w > self.split_width_ratio * exp_w) or (areas[i] > self.split_area_ratio * exp_a)) and (w / h > 0.9):
                suspicious.append(i)
        suspicious.sort(key=lambda i: areas[i], reverse=True)
        return suspicious[:max(0, int(self.split_max_boxes))]

    def _refine_splits(self, img: np.ndarray, dets: List[Detection], y0: int, y1: int) -> List[Detection]:
        idxs = self._find_suspicious(dets, y0, y1)
        if not idxs:
            return dets

        split_conf = self.split_conf if self.split_conf is not None else max(0.05, 0.7 * self.conf)
        replace = set()
        children: List[Detection] = []
        H, W = img.shape[:2]

        for i in idxs:
            parent = dets[i]
            x1, y1p, x2, y2p = parent.box
            pw, ph = self._box_dims(parent.box)
            ex = self.split_expand * pw
            ey = self.split_expand * ph
            cx1 = int(max(0, np.floor(x1 - ex)))
            cy1 = int(max(0, np.floor(y1p - ey)))
            cx2 = int(min(W, np.ceil(x2 + ex)))
            cy2 = int(min(H, np.ceil(y2p + ey)))
            if cx2 <= cx1 or cy2 <= cy1:
                continue

            crop = img[cy1:cy2, cx1:cx2]
            local = self._predict(crop, conf=split_conf, imgsz=max(self.imgsz, 1536))
            if len(local) < 2:
                continue

            mapped = []
            for d in local:
                lx1, ly1, lx2, ly2 = d.box
                gx1, gy1, gx2, gy2 = lx1 + cx1, ly1 + cy1, lx2 + cx1, ly2 + cy1
                aw = max(0.0, gx2 - gx1)
                ah = max(0.0, gy2 - gy1)
                if aw <= 0 or ah <= 0:
                    continue
                # Keep plausible children: mostly inside the expanded parent and smaller than it.
                if _contain((gx1, gy1, gx2, gy2), (cx1, cy1, cx2, cy2)) < 0.7:
                    continue
                if self._box_area((gx1, gy1, gx2, gy2)) >= 0.9 * self._box_area(parent.box):
                    continue
                mapped.append(Detection((gx1, gy1, gx2, gy2), float(d.score)))

            if len(mapped) < 2:
                continue
            feet_x = sorted([d.foot[0] for d in mapped])
            if feet_x[-1] - feet_x[0] < 0.2 * pw:
                continue

            replace.add(i)
            children.extend(mapped)

        if not children:
            return dets
        out = [d for j, d in enumerate(dets) if j not in replace]
        out.extend(children)
        out = nms(out)
        return suppress_fragments(out, self.frag_contain)

    def detect(self, img, crop_to_field=True, tiles: Tuple[int, int] = (1, 1)) -> List[Detection]:
        base = super().detect(img, crop_to_field=crop_to_field, tiles=tiles)
        if not self.split_refine:
            return base
        y0, y1, _ = field_roi(img) if crop_to_field else (0, img.shape[0], None)
        return self._refine_splits(img, base, y0, y1)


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