"""False-positive filters for player detections (painted yard numbers, hash ticks, logos).

Rules are deliberately CONSERVATIVE (recall is the bottleneck) and individually switchable so evaluate_pipeline.py can
ablate them. Tuned by eye on ONE frame -> validate on your 10 labeled frames before trusting them.
  off_field : foot projects outside the field (needs the auto-calibration homography)
  tick      : small AND narrow box (hash tick / line fragment). Crouched linemen are small but wide, so they survive.
  number    : squat box (w/h > 1) whose pixels look like plain turf+paint (few pixels of a clearly different hue/darkness
              than the turf just above/below the box). Painted yard-number digits fit; jerseys/helmets/pants do not.
"""
import cv2
import numpy as np

from .calibration import project
from .field import FIELD_W


def turf_contrast(img, box):
    """Fraction of box pixels with a clearly different hue or much darker than the turf ring just outside the box."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return 1.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    inner = hsv[y1 + 2:y2 - 2, x1 + 2:x2 - 2].reshape(-1, 3)
    rings = [hsv[max(0, y1 - 8):max(0, y1 - 2), x1:x2].reshape(-1, 3), hsv[min(H, y2 + 2):min(H, y2 + 8), x1:x2].reshape(-1, 3)]
    rings = [r for r in rings if len(r)]
    if not rings or len(inner) == 0:
        return 1.0
    ref = np.median(np.concatenate(rings), axis=0)
    dh = np.minimum(abs(inner[:, 0] - ref[0]), 180 - abs(inner[:, 0] - ref[0]))
    odd = ((dh > 14) & (inner[:, 1] > 40)) | (inner[:, 2] < ref[2] * 0.55)
    return float(odd.mean())


def filter_detections(img, dets, H=None, rules=("off_field", "tick", "number"),
                      tick_h_frac=0.6, tick_aspect=0.55, number_aspect=1.0, number_contrast=0.11, field_margin_yd=1.5):
    """Returns (kept, dropped) where dropped is a list of (det, reason)."""
    if not dets:
        return [], []
    hs = np.array([d.box[3] - d.box[1] for d in dets])
    ref_h = float(np.median(np.sort(hs)[-max(3, len(hs) // 3):]))      # typical (upper-third) player height at this zoom
    kept, dropped = [], []
    for d in dets:
        x1, y1, x2, y2 = d.box
        w, h = x2 - x1, y2 - y1
        reason = None
        if "off_field" in rules and H is not None:
            fy = project(H, [d.foot])[0, 1]
            if fy < -field_margin_yd or fy > FIELD_W + field_margin_yd:
                reason = "off_field"
        if reason is None and "tick" in rules and h < tick_h_frac * ref_h and w / max(h, 1) < tick_aspect:
            reason = "tick"
        if reason is None and "number" in rules and w / max(h, 1) > number_aspect and turf_contrast(img, d.box) < number_contrast:
            reason = "number"
        (dropped.append((d, reason)) if reason else kept.append(d))
    return kept, dropped


def drop_sideline(dets, H, margin_yd=2.0):
    """Remove detections whose FOOT lands within `margin_yd` of (or beyond) either sideline: coaches, staff, refs and fans
    behind the boundary. Pure geometry from the calibration homography, so it needs no appearance cues.
    margin_yd <= 0 disables it. Check the margin against your labels with scripts/check_sideline_margin.py.
    Returns (kept, dropped)."""
    if margin_yd <= 0 or not dets:
        return list(dets), []
    kept, dropped = [], []
    for d in dets:
        fy = project(H, [d.foot])[0, 1]
        (dropped if (fy < margin_yd or fy > FIELD_W - margin_yd) else kept).append(d)
    return kept, dropped


def drop_field_length(dets, H, min_x=-60.0, max_x=60.0, margin_yd=0.0):
    """Remove detections whose FOOT projects outside field length bounds in yards.

    With the repo's field frame (x from midfield), full field including end zones is
    typically [-60, +60]. `margin_yd` expands the accepted interval.
    Returns (kept, dropped).
    """
    if not dets:
        return [], []
    lo, hi = float(min_x) - float(margin_yd), float(max_x) + float(margin_yd)
    kept, dropped = [], []
    for d in dets:
        fx = project(H, [d.foot])[0, 0]
        (dropped if (fx < lo or fx > hi) else kept).append(d)
    return kept, dropped


def sanity_filter(dets, img_shape, rules=("aspect", "edge"), min_aspect=0.2, max_aspect=2.6, edge_px=2, edge_h_frac=0.5):
    """Shape-only sanity checks (no appearance cues, so they are safe for real players). Returns (kept, dropped).
      aspect : width/height outside [min_aspect, max_aspect]. Standing players are ~0.3-0.7 and crouched linemen up to
               ~1.6, so slivers (<0.2) and flat boxes (>2.6, e.g. merged hash ticks / line fragments) are not players.
      edge   : box clipped by the TOP image edge (a fragment of someone mostly out of frame), or touching any edge while
               smaller than `edge_h_frac` of a typical player height (a partial box). Full-size players cut by the left or
               right edge are kept.
    """
    if not dets:
        return [], []
    Himg, Wimg = img_shape[:2]
    hs = np.array([d.box[3] - d.box[1] for d in dets])
    ref_h = float(np.median(np.sort(hs)[-max(3, len(hs) // 3):]))
    kept, dropped = [], []
    for d in dets:
        x1, y1, x2, y2 = d.box
        w, h = x2 - x1, y2 - y1
        reason = None
        if "aspect" in rules:
            ar = w / max(h, 1e-6)
            if ar < min_aspect or ar > max_aspect:
                reason = "aspect"
        if reason is None and "edge" in rules:
            touches_any = x1 <= edge_px or y1 <= edge_px or x2 >= Wimg - edge_px or y2 >= Himg - edge_px
            if y1 <= edge_px or (touches_any and h < edge_h_frac * ref_h):
                reason = "edge"
        (dropped.append((d, reason)) if reason else kept.append(d))
    return kept, dropped