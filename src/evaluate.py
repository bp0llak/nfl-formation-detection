"""Scoring: detections vs hand labels, in pixels (matching) and yards (error).

Two matchings per image:
  * pixel-gated  (gate = max(gate_min px, gate_frac * box height)) -> precision/recall + position error
  * yard-gated   (gate = success_yd, default 3.0 yd, in FIELD space) -> `success_3yd`, the proposal's criterion
The pixel gate caps the error of matched pairs, so position error is only meaningful where players were found;
`success_3yd` is the honest end-to-end-style number (a missed player or one >3 yd off counts as a failure).
Yard error projects the detected foot through the labeled (manual) homography ("oracle calibration").
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .calibration import project

Y_BINS = [(0, 20, "err_y_lt20_near"), (20, 30, "err_y_20_30_mid"), (30, 99, "err_y_gt30_far")]


def _assign(cost, gate):
    """Hungarian assignment on cost (n_det x n_gt); pairs with cost > gate are dropped; gate: scalar or (n_det,1)."""
    if cost.size == 0:
        return []
    big = 1e6
    C = np.where(cost <= gate, cost, big)
    r, c = linear_sum_assignment(C)
    return [(int(i), int(j)) for i, j in zip(r, c) if C[i, j] < big]


def match_feet(det_feet, det_h, gt_feet, gate_min=15.0, gate_frac=0.5):
    """Pixel-space matching. Returns [(det_idx, gt_idx)]."""
    d = np.asarray(det_feet, float).reshape(-1, 2)
    g = np.asarray(gt_feet, float).reshape(-1, 2)
    if len(d) == 0 or len(g) == 0:
        return []
    D = np.linalg.norm(d[:, None, :] - g[None, :, :], axis=2)
    return _assign(D, np.maximum(gate_min, gate_frac * np.asarray(det_h, float))[:, None])


def evaluate_image(dets, label, cluster_yd=2.0, gate_min=15.0, gate_frac=0.5, success_yd=3.0):
    """Returns (gt_df, fp_df, pairs, det_field).
    gt_df: one row per labeled player. fp_df: one row per unmatched detection (with diagnostics).
    det_field: every detection's foot projected to yards."""
    H = np.array(label["H_img_to_field"], float)
    gt = label["players"]
    gt_px = np.array([p["px"] for p in gt], float).reshape(-1, 2)
    gt_f = np.array([p["field"] for p in gt], float).reshape(-1, 2)
    feet = np.array([d.foot for d in dets], float).reshape(-1, 2)
    heights = [d.box[3] - d.box[1] for d in dets]
    det_field = project(H, feet) if len(feet) else np.zeros((0, 2))

    pairs = match_feet(feet, heights, gt_px, gate_min, gate_frac)
    by_gt = {j: i for i, j in pairs}
    if len(feet) and len(gt):
        Dy = np.linalg.norm(det_field[:, None, :] - gt_f[None, :, :], axis=2)
        pairs3 = _assign(Dy, success_yd)
    else:
        Dy, pairs3 = np.zeros((len(feet), len(gt))), []
    by_gt3 = {j: i for i, j in pairs3}

    dist = np.linalg.norm(gt_f[:, None, :] - gt_f[None, :, :], axis=2) if len(gt) else np.zeros((0, 0))
    clustered = ((dist < cluster_yd) & ~np.eye(len(gt), dtype=bool)).any(axis=1) if len(gt) else []

    rows = []
    for j, p in enumerate(gt):
        r = dict(image=label["image"], gt_idx=j, team=p["team"], occluded=bool(p.get("occluded", False)),
                 clustered=bool(clustered[j]), gt_x=gt_f[j, 0], gt_y=gt_f[j, 1],
                 matched=j in by_gt, matched3=j in by_gt3)
        if j in by_gt:
            i = by_gt[j]
            dx, dy = det_field[i] - gt_f[j]
            r.update(det_idx=i, dx=dx, dy=dy, err_yd=float(np.hypot(dx, dy)), score=dets[i].score)
        rows.append(r)

    used = {i for i, _ in pairs}
    fps = []
    for i in range(len(dets)):
        if i in used:
            continue
        near = float(Dy[i].min()) if Dy.size else np.nan
        fps.append(dict(image=label["image"], det_idx=i, score=dets[i].score,
                        x1=dets[i].box[0], y1=dets[i].box[1], x2=dets[i].box[2], y2=dets[i].box[3],
                        foot_x=feet[i, 0], foot_y=feet[i, 1], field_x=det_field[i, 0], field_y=det_field[i, 1],
                        nearest_gt_yd=near, kind="near_a_player(<2yd)" if near < 2.0 else "isolated"))
    return pd.DataFrame(rows), pd.DataFrame(fps), pairs, det_field


def summarize(df, n_fp):
    n, tp = len(df), int(df["matched"].sum())
    m = df[df["matched"]]
    out = dict(images=df["image"].nunique(), gt_players=n, tp=tp, fn=n - tp, fp=n_fp,
               precision=tp / (tp + n_fp) if tp + n_fp else np.nan, recall=tp / n if n else np.nan,
               success_3yd=df["matched3"].sum() / n if n else np.nan)
    for name, mask in [("recall_isolated", ~df["clustered"]), ("recall_clustered", df["clustered"]),
                       ("recall_visible_feet", ~df["occluded"]), ("recall_est_feet", df["occluded"])]:
        out[name] = df.loc[mask, "matched"].mean() if mask.any() else np.nan
    out.update(err_mean_yd=m["err_yd"].mean(), err_median_yd=m["err_yd"].median(), err_p90_yd=m["err_yd"].quantile(0.9),
               mean_abs_dx_yd=m["dx"].abs().mean(), mean_abs_dy_yd=m["dy"].abs().mean())
    for occ, name in [(False, "err_visible_feet"), (True, "err_est_feet")]:
        s = m[m["occluded"] == occ]["err_yd"]
        out[name] = s.mean() if len(s) else np.nan
    for lo, hi, name in Y_BINS:
        s = m[(m["gt_y"] >= lo) & (m["gt_y"] < hi)]["err_yd"]
        out[name] = s.mean() if len(s) else np.nan
    return out
