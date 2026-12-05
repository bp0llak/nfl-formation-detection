"""M5: END-TO-END experiment. image -> YOLO detect -> AUTO calibration -> (filter) -> team clusters -> field positions,
scored against your hand labels with the proposal's criteria.

  python scripts/evaluate_pipeline.py --config yolo:2x2:0.15 --device auto
Only x is anchored with your manual landmarks (auto calibration is relative; see evaluate_calibration.py). Everything
else is automatic. Per image, the team-cluster permutation is chosen as the best of the two (clusters are unnamed).
Success per labeled player = detected, within --thr yards (field space, 1:1 Hungarian match) AND right team cluster.
Proposal criteria reported: (a) 'all visible players correct' images (visible = feet not flagged EST), (b) share of
visible players within 3 yd. Reported with AND without the false-positive filter.
"""
import argparse, json, sys, pathlib
import cv2
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scipy.optimize import linear_sum_assignment
from src.detection import YoloDetector, FastSamDetector
from src.autocalib import calibrate
from src.calibration import project
from src.filters import filter_detections
from src.teams import cluster_teams
from src.render import draw_diagram, draw_comparison


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion (treats players as independent - optimistic, see image_bootstrap)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def image_bootstrap(per_image_k, per_image_n, B=2000, seed=0):
    """95% interval for the pooled rate when whole FRAMES are resampled (players in a frame are correlated, so this is the
    honest interval)."""
    k, n = np.asarray(per_image_k, float), np.asarray(per_image_n, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(k), (B, len(k)))
    r = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return tuple(np.percentile(r, [2.5, 97.5]))


def per_image_table(D, fp_map):
    """One row per image: why it is (not) 'all visible players correct'. 'est' = hidden-feet (guessed) players."""
    rows = []
    for image, g in D.groupby("image", sort=False):
        vis, est = g[~g["occluded"]], g[g["occluded"]]
        rows.append(dict(image=image, players=len(g), visible=len(vis),
                         missed_visible=int((~vis["within_thr"]).sum()),
                         wrong_team_visible=int((vis["within_thr"] & (vis["team_ok"] == False)).sum()),
                         missed_est=int((~est["within_thr"]).sum()), wrong_team_est=int((est["within_thr"] & (est["team_ok"] == False)).sum()),
                         false_pos=int(fp_map.get(image, 0)), all_visible_ok=bool(vis["success"].all())))
    return pd.DataFrame(rows)


def build_run_summary(D, fp_total, thr, mode_name):
    """Run-level metrics suitable for a single CSV row per mode.

    Positive class here is a labeled player that should be recovered.
    TN is not well-defined for open-world detection, so it is reported as NaN.
    """
    vis = D[~D["occluded"]]
    found = D[D["within_thr"]]
    tp_visible = int(vis["within_thr"].sum())
    fn_visible = int((~vis["within_thr"]).sum())
    tp_team_visible = int(vis["success"].sum())
    fn_team_visible = int((~vis["success"]).sum())
    tn = np.nan
    precision_visible = tp_visible / max(tp_visible + int(fp_total), 1)
    recall_visible = tp_visible / max(tp_visible + fn_visible, 1)
    f1_visible = 2 * precision_visible * recall_visible / max(precision_visible + recall_visible, 1e-12)
    precision_team_visible = tp_team_visible / max(tp_team_visible + int(fp_total), 1)
    recall_team_visible = tp_team_visible / max(tp_team_visible + fn_team_visible, 1)
    f1_team_visible = 2 * precision_team_visible * recall_team_visible / max(precision_team_visible + recall_team_visible, 1e-12)
    return dict(
        mode=mode_name,
        threshold_yd=float(thr),
        players_total=int(len(D)),
        players_visible=int(len(vis)),
        players_occluded=int(D["occluded"].sum()),
        tp_visible=tp_visible,
        fp=int(fp_total),
        fn_visible=fn_visible,
        tn=tn,
        precision_visible=precision_visible,
        recall_visible=recall_visible,
        f1_visible=f1_visible,
        tp_team_visible=tp_team_visible,
        fp_team_assumed=int(fp_total),
        fn_team_visible=fn_team_visible,
        tn_team=np.nan,
        precision_team_visible=precision_team_visible,
        recall_team_visible=recall_team_visible,
        f1_team_visible=f1_team_visible,
        success_rate_all=float(D["success"].mean()),
        success_rate_visible=float(vis["success"].mean()) if len(vis) else np.nan,
        within_thr_rate_visible=float(vis["within_thr"].mean()) if len(vis) else np.nan,
        team_accuracy_found=float(found["team_ok"].dropna().mean()) if len(found) else np.nan,
        mean_error_yd=float(D["err_yd"].mean()) if "err_yd" in D else np.nan,
        median_error_yd=float(D["err_yd"].median()) if "err_yd" in D else np.nan,
    )


def build_per_image_stats(D, fp_map, thr, mode_name):
    """One row per image with confusion-style counts and useful rates."""
    rows = []
    for image, g in D.groupby("image", sort=False):
        vis = g[~g["occluded"]]
        found_vis = vis[vis["within_thr"]]
        tp = int(vis["within_thr"].sum())
        fn = int((~vis["within_thr"]).sum())
        fp = int(fp_map.get(image, 0))
        tn = np.nan
        tp_team = int(vis["success"].sum())
        fn_team = int((~vis["success"]).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        rows.append(dict(
            mode=mode_name,
            image=image,
            threshold_yd=float(thr),
            players_total=int(len(g)),
            players_visible=int(len(vis)),
            players_occluded=int(g["occluded"].sum()),
            tp_visible=tp,
            fp=fp,
            fn_visible=fn,
            tn=tn,
            precision_visible=precision,
            recall_visible=recall,
            f1_visible=f1,
            tp_team_visible=tp_team,
            fn_team_visible=fn_team,
            success_rate_all=float(g["success"].mean()),
            success_rate_visible=float(vis["success"].mean()) if len(vis) else np.nan,
            within_thr_rate_visible=float(vis["within_thr"].mean()) if len(vis) else np.nan,
            team_accuracy_found=float(found_vis["team_ok"].dropna().mean()) if len(found_vis) else np.nan,
            mean_error_yd=float(g["err_yd"].mean()) if "err_yd" in g else np.nan,
            median_error_yd=float(g["err_yd"].median()) if "err_yd" in g else np.nan,
            all_visible_ok=bool(vis["success"].all()),
        ))
    return pd.DataFrame(rows)


def score_image(dets, img, H_auto, off, L, thr, team_feature, team_algo):
    """Returns (per_player_df, n_fp, field_pts, labels)."""
    gt = L["players"]
    gf = np.array([p["field"] for p in gt]); pf = project(H_auto, [d.foot for d in dets]) + [off, 0] if dets else np.zeros((0, 2))
    labels, _ = cluster_teams(img, dets, feature=team_feature, algo=team_algo) if len(dets) >= 2 else (np.full(len(dets), -1), None)
    D = np.linalg.norm(pf[:, None, :] - gf[None, :, :], axis=2) if len(dets) and len(gt) else np.zeros((len(dets), len(gt)))
    C = np.where(D <= thr, D, 1e6)
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(C)) if C[i, j] < 1e6] if C.size else []
    # best permutation of the 2 cluster ids on matched offense/defense players
    sc = [(labels[i], gt[j]["team"] == "offense") for i, j in pairs if gt[j]["team"] in ("offense", "defense") and labels[i] >= 0]
    agree = sum(1 for c, o in sc if c == int(o)); flip = len(sc) - agree
    mapping = {0: 1, 1: 0} if flip > agree else {0: 0, 1: 1}      # cluster id -> 1 if offense
    by_gt = {j: i for i, j in pairs}
    rows = []
    for j, p in enumerate(gt):
        r = dict(image=L["image"], gt_idx=j, occluded=bool(p.get("occluded", False)), team=p["team"], within_thr=j in by_gt, team_ok=np.nan)
        if j in by_gt:
            i = by_gt[j]
            r["err_yd"] = float(D[i, j])
            if p["team"] in ("offense", "defense"):
                r["team_ok"] = bool(labels[i] >= 0 and mapping.get(int(labels[i]), -1) == int(p["team"] == "offense"))
        r["success"] = bool(r["within_thr"] and (r["team_ok"] is True or p["team"] == "other"))
        rows.append(r)
    return pd.DataFrame(rows), len(dets) - len(pairs), pf, labels


def drop_field_length_after_offset(dets, H_auto, off, min_x=-60.0, max_x=60.0, margin_yd=0.0):
    """Drop detections whose projected FOOT x falls outside [min_x, max_x] after x-offset is applied."""
    if not dets:
        return [], []
    lo, hi = float(min_x) - float(margin_yd), float(max_x) + float(margin_yd)
    feet = np.array([d.foot for d in dets], float)
    fx = project(H_auto, feet)[:, 0] + float(off)
    kept, dropped = [], []
    for d, x in zip(dets, fx):
        (dropped if (x < lo or x > hi) else kept).append(d)
    return kept, dropped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels"); ap.add_argument("--images", default="data/selected")
    ap.add_argument("--config", default="yolo:2x2:0.15", help="<model>:<cols>x<rows>[:<conf>]")
    ap.add_argument("--device", default="auto"); ap.add_argument("--yolo-weights", default="yolov8m.pt")
    ap.add_argument("--turf-mode", default="hybrid", choices=["band", "local", "hybrid"], help="turf removal for team colour")
    ap.add_argument("--frag-contain", type=float, default=0.5, help="fragment-box suppression (1.0 = off)")
    ap.add_argument("--thr", type=float, default=3.0)
    ap.add_argument("--team-feature", default="palette"); ap.add_argument("--team-algo", default="kmeans")
    ap.add_argument("--sideline-margin", type=float, default=2.0, help="drop detections whose foot is within this many yards of a sideline (0 = off)")
    ap.add_argument("--field-x-min", type=float, default=-60.0, help="minimum field-x bound in yards for length filter")
    ap.add_argument("--field-x-max", type=float, default=60.0, help="maximum field-x bound in yards for length filter")
    ap.add_argument("--field-x-margin", type=float, default=0.0, help="extra margin (yards) added to field-x bounds")
    ap.add_argument("--no-sanity", action="store_true", help="turn OFF the shape sanity filter (sliver / flat / edge-fragment boxes)")
    ap.add_argument("--use-filter", action="store_true", help="draw diagrams from filtered detections (filter is OFF by default: it removed real players)")
    ap.add_argument("--out", default="outputs/pipeline")
    ap.add_argument("--report-name", default="run_report.txt", help="text report file written under --out")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    parts = a.config.split(":"); name, t = parts[0], (parts[1] if len(parts) > 1 else "1x1")
    cols, rows_ = (int(v) for v in t.split("x"))
    det = YoloDetector(a.yolo_weights, device=a.device) if name == "yolo" else FastSamDetector(device=a.device)
    det.frag_contain = a.frag_contain
    det.sideline_margin = a.sideline_margin
    det.use_sanity_filter = not a.no_sanity
    det.field_x_min = a.field_x_min
    det.field_x_max = a.field_x_max
    det.field_x_margin = a.field_x_margin
    import src.teams as _teams; _teams.TURF_MODE = a.turf_mode
    if len(parts) > 2:
        det.conf = float(parts[2])

    results = {"no_filter": [], "filter": []}
    fps = {"no_filter": 0, "filter": 0}
    fp_img = {"no_filter": {}, "filter": {}}
    calib_fail, per_img = [], []
    skipped_no_players, missing_images = [], []
    report_lines = []

    def report(msg=""):
        report_lines.append(str(msg))

    for f in sorted(pathlib.Path(a.labels).glob("*.json")):
        L = json.loads(f.read_text())
        if not L.get("players"):
            skipped_no_players.append(f.name)
            continue
        img = cv2.imread(str(pathlib.Path(a.images) / L["image"]))
        if img is None:
            missing_images.append(L["image"])
            continue
        res = calibrate(img)
        if "H" not in res:
            calib_fail.append((L["image"], res["error"]))
            for k in results:
                results[k].append(pd.DataFrame([dict(image=L["image"], gt_idx=j, occluded=bool(p.get("occluded", False)), team=p["team"],
                                                     within_thr=False, team_ok=np.nan, success=False) for j, p in enumerate(L["players"])]))
            continue
        lm_px = np.array([l["px"] for l in L["landmarks"]]); lm_f = np.array([l["field"] for l in L["landmarks"]])
        off = float(np.median(lm_f[:, 0] - project(res["H"], lm_px)[:, 0]))
        dets = det.detect(img, tiles=(cols, rows_), H_field=res["H"])
        fstats = getattr(det, "last_filter_stats", {})
        side_dropped = int(fstats.get("sideline_dropped", 0))
        len_dropped = int(fstats.get("length_dropped", 0))
        sanity_dropped = int(fstats.get("sanity_dropped", 0))
        dets, len_post_dropped = drop_field_length_after_offset(dets, res["H"], off, a.field_x_min, a.field_x_max, a.field_x_margin)
        kept, dropped = filter_detections(img, dets, res["H"])
        for key, ds in (("no_filter", dets), ("filter", kept)):
            df, nfp, pf, labels = score_image(ds, img, res["H"], off, L, a.thr, a.team_feature, a.team_algo)
            results[key].append(df); fps[key] += nfp; fp_img[key][L["image"]] = nfp
            if key == "filter":
                pass
        # diagram of what the pipeline produced (filtered): clusters colored arbitrarily
        shown = kept if a.use_filter else dets
        pf = project(res["H"], [d.foot for d in shown]) + [off, 0] if shown else np.zeros((0, 2))
        labels, _ = cluster_teams(img, shown, feature=a.team_feature, algo=a.team_algo) if len(shown) >= 2 else (np.full(len(shown), -1), None)
        stem = pathlib.Path(L["image"]).stem
        draw_diagram([dict(field=q.tolist(), team="offense" if l == 0 else ("defense" if l == 1 else "other")) for q, l in zip(pf, labels) if l >= 0 or l == -2],
                     out / f"{stem}_pipeline.png", title=f"{stem}: pipeline output (team colors arbitrary)")
        dropped_reasons = pd.Series([r for _, r in dropped]).value_counts().to_dict() if dropped else {}
        per_img.append(dict(image=L["image"], dets=len(dets), kept=len(kept), sideline_dropped=side_dropped,
                        length_dropped=len_dropped, length_post_offset_dropped=len(len_post_dropped), sanity_dropped=sanity_dropped,
                        others=int((labels == -2).sum()), dropped=dropped_reasons))
        vis = img.copy()
        for d, l in zip(shown, labels):
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), {0: (0, 0, 220), 1: (230, 140, 0)}.get(int(l), (160, 160, 160)), 2)
        cv2.imwrite(str(out / f"{stem}_pipeline_overlay.jpg"), vis)

    if skipped_no_players:
        report(f"\nskipped {len(skipped_no_players)} labels with no players: {skipped_no_players}")
    if missing_images:
        report(f"missing {len(missing_images)} images: {missing_images}")

    report(f"\nAUTO CALIBRATION FAILED on {len(calib_fail)}/{len(calib_fail) + len(per_img)} images: {calib_fail}" if calib_fail else
           f"\nauto calibration succeeded on all {len(per_img)} images")
    for key in ("no_filter", "filter"):
        D = pd.concat(results[key], ignore_index=True)
        vis = D[~D["occluded"]]
        by_img = vis.groupby("image")["success"].all()
        n = len(D)
        report(f"\n=== {key} ===")
        report(f"players {n} | success (found within {a.thr:g} yd AND right team): {D['success'].mean():.3f}")
        report(f"VISIBLE-feet players {len(vis)} | success {vis['success'].mean():.3f} | within {a.thr:g} yd only {vis['within_thr'].mean():.3f}")
        report(f"images where ALL visible players are correct: {int(by_img.sum())}/{len(by_img)}")
        report(f"false positives total {fps[key]} | team accuracy of found offense/defense players: {D['team_ok'].dropna().mean():.3f}")
        report(f"error of found players (yd): mean {D['err_yd'].mean():.2f}")
        k, nv = int(vis["success"].sum()), len(vis)
        gi = vis.groupby("image", sort=False)["success"].agg(["sum", "count"])
        lo, hi = wilson(k, nv); blo, bhi = image_bootstrap(gi["sum"], gi["count"])
        report(f"visible success {k}/{nv} = {k / nv:.3f} | 95% CI Wilson [{lo:.3f}, {hi:.3f}] (players independent) | frame-bootstrap [{blo:.3f}, {bhi:.3f}] (use this one)")
    report("\nper-image breakdown (no filter): why a frame is not 'all visible correct'")
    report(per_image_table(pd.concat(results["no_filter"], ignore_index=True), fp_img["no_filter"]).to_string(index=False))
    report("\nper-image filter activity:")
    report(pd.DataFrame(per_img).to_string(index=False))
    D_filter = pd.concat(results["filter"], ignore_index=True)
    D_no_filter = pd.concat(results["no_filter"], ignore_index=True)
    D_filter.to_csv(out / "per_player_filter.csv", index=False)
    D_no_filter.to_csv(out / "per_player_no_filter.csv", index=False)

    run_summary = pd.DataFrame([
        build_run_summary(D_no_filter, fps["no_filter"], a.thr, "no_filter"),
        build_run_summary(D_filter, fps["filter"], a.thr, "filter"),
    ])
    run_summary.to_csv(out / "run_summary.csv", index=False)

    per_image_stats = pd.concat([
        build_per_image_stats(D_no_filter, fp_img["no_filter"], a.thr, "no_filter"),
        build_per_image_stats(D_filter, fp_img["filter"], a.thr, "filter"),
    ], ignore_index=True)
    per_image_filter = pd.DataFrame(per_img)
    if not per_image_filter.empty:
        per_image_stats = per_image_stats.merge(per_image_filter, on="image", how="left")
    per_image_stats.to_csv(out / "per_image_stats.csv", index=False)

    (out / a.report_name).write_text("\n".join(report_lines) + "\n")