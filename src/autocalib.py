"""M4 (prototype): automatic calibration from painted yard lines + hash-mark rows (sideline-style view).

Pipeline
  1. white-paint mask (top-hat on brightness so wide white jerseys/logo are suppressed, thin paint kept)
  2. yard lines: probabilistic Hough on the mask -> near-vertical long segments -> merged into lines
  3. hash rows: small vertical-tick blobs -> RANSAC lines through their centers -> the two best near-horizontal rows
  4. consecutive yard lines are assumed 5 yd apart (gaps from missed lines are repaired from perspective-spaced
     positions); intersections with the 2 hash rows give 2N image<->field correspondences -> RANSAC homography.
Field frame: x = yards, 0 at the LEFTMOST detected yard line (absolute position needs the yard numbers / one user click),
y = yards from the near sideline (hash rows at 23.58 / 29.75).
"""
import cv2
import numpy as np

from .field import HASH_NEAR, HASH_FAR


def paint_mask(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)            # bright features thinner than ~15 px
    m = ((th > 28) & (hsv[:, :, 1] < 90)).astype(np.uint8) * 255
    return m


def _line_from_segment(s):
    x1, y1, x2, y2 = s
    a, b = y1 - y2, x2 - x1
    n = np.hypot(a, b)
    a, b = a / n, b / n
    return np.array([a, b, -(a * x1 + b * y1)])


def x_at(line, y):
    """x where a near-vertical line a*x+b*y+c=0 crosses image row y."""
    return -(line[1] * y + line[2]) / line[0]


def find_yard_lines(mask, min_len=140, max_tilt_deg=55):
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=60, minLineLength=min_len, maxLineGap=25)
    if segs is None:
        return []
    H = mask.shape[0]
    cands = []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        ang = np.degrees(np.arctan2(abs(x2 - x1), abs(y2 - y1)))         # 0 = vertical
        if ang <= max_tilt_deg:
            cands.append((np.hypot(x2 - x1, y2 - y1), (x1, y1, x2, y2)))
    cands.sort(reverse=True)
    lines = []                        # greedy merge: segments whose x at 3 rows agree within tol
    rows = (0.25 * H, 0.5 * H, 0.75 * H)
    for length, s in cands:
        L = _line_from_segment(s)
        if abs(L[0]) < 1e-6:
            continue
        xs = np.array([x_at(L, r) for r in rows])
        for g in lines:
            if np.all(np.abs(xs - g["xs"]) < 14):
                g["len"] += length
                break
        else:
            lines.append(dict(L=L, xs=xs, len=length, seg=s))
    return [g for g in lines if g["len"] >= 1.5 * min_len]


def refine_line(mask, g, band=9, n_rows=24):
    """Refit a yard line from mask pixels near the hough estimate (sub-pixel-ish, robust to tilt)."""
    H = mask.shape[0]
    pts = []
    for y in np.linspace(0, H - 1, n_rows).astype(int):
        x0 = x_at(g["L"], y)
        lo, hi = int(max(0, x0 - band)), int(min(mask.shape[1], x0 + band + 1))
        if hi - lo < 3:
            continue
        xs = np.where(mask[y, lo:hi] > 0)[0]
        if len(xs):
            pts.append((lo + xs.mean(), y))
    if len(pts) < 6:
        return g["L"]
    pts = np.array(pts, np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    a, b = vy, -vx
    n = np.hypot(a, b); a, b = a / n, b / n
    return np.array([a, b, -(a * x0 + b * y0)])


def line_coverage(mask, L, band=3, step=4):
    """Fraction of image rows where paint sits within +-band px of the line (real yard lines ~0.6-1.0, occluded less)."""
    H, W = mask.shape
    hit = tot = 0
    for y in range(0, H, step):
        x0 = x_at(L, y)
        if not (0 <= x0 < W):
            continue
        tot += 1
        lo, hi = int(max(0, x0 - band)), int(min(W, x0 + band + 1))
        hit += bool(mask[y, lo:hi].any())
    return hit / tot if tot > 20 else 0.0


def _line_dir_at(lines, x, y):
    """Direction angle (radians from +x axis, in [0,pi)) of the yard line nearest to (x, y)."""
    best, bd = None, 1e9
    for g in lines:
        L = g["L"]
        d = abs(L[0] * x + L[1] * y + L[2])
        if d < bd:
            bd, best = d, np.arctan2(L[0], -L[1]) % np.pi          # direction vector is (b, -a) -> (-L1, L0)... normal is (a,b)
    return best


def tick_candidates(mask, lines, max_dim=48, min_axis_ratio=1.7, max_angle_deg=32):
    """Small elongated paint blobs lying ALONG the yard-line direction (hash marks are parallel to yard lines, so in a
    tilted/rotated view they are tilted strokes, not upright boxes). Returns array of (x, y) centers."""
    cnt, lab, stats, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    pts = []
    for i in range(1, cnt):
        x, y, w, h, a = stats[i]
        if not (5 <= a <= 260 and max(w, h) <= max_dim and max(w, h) >= 4):
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        if len(xs) < 5:
            continue
        C = np.cov(np.vstack([xs, ys]))
        ev, evec = np.linalg.eigh(C)
        if ev[0] <= 1e-6 or np.sqrt(ev[1] / ev[0]) < min_axis_ratio:
            continue
        major = evec[:, 1]
        ang = np.arctan2(major[1], major[0]) % np.pi
        ref = _line_dir_at(lines, cen[i][0], cen[i][1]) if lines else np.pi / 2
        d = abs(ang - ref); d = min(d, np.pi - d)
        if np.degrees(d) <= max_angle_deg:
            pts.append(cen[i])
    return np.array(pts)


def find_hash_rows(mask, lines=None, n_rows=4, max_slope=0.45, min_inliers=6):
    """RANSAC lines through tick centers -> up to n_rows candidate near-horizontal rows (hash rows, sideline ticks, ...)."""
    pts = tick_candidates(mask, lines or [])
    rows = []
    if len(pts) < min_inliers:
        return rows
    remaining = pts.copy()
    rng = np.random.default_rng(0)
    for _ in range(n_rows):
        if len(remaining) < min_inliers:
            break
        best_in = []
        for _ in range(800):
            i, j = rng.choice(len(remaining), 2, replace=False)
            p, q = remaining[i], remaining[j]
            if abs(q[0] - p[0]) < 60 or abs(q[1] - p[1]) > max_slope * abs(q[0] - p[0]):
                continue
            d = (q - p) / np.linalg.norm(q - p)
            nrm = np.array([-d[1], d[0]])
            inl = np.where(np.abs((remaining - p) @ nrm) < 3.5)[0]
            if len(inl) > len(best_in):
                best_in = inl
        if len(best_in) < min_inliers:
            break
        P = remaining[best_in].astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        rows.append(dict(p0=(x0, y0), d=(vx, vy), n=len(best_in), pts=P))
        remaining = np.delete(remaining, best_in, axis=0)
    return rows


def intersect(L1, L2):
    p = np.cross(L1, L2)
    return None if abs(p[2]) < 1e-9 else p[:2] / p[2]


def row_line(r):
    (x0, y0), (vx, vy) = r["p0"], r["d"]
    a, b = vy, -vx
    n = np.hypot(a, b); a, b = a / n, b / n
    return np.array([a, b, -(a * x0 + b * y0)])


def dedupe_lines(lines, H, min_gap_px=30):
    """Merge near-duplicate detections of one physical line (same x at mid-height, e.g. spurious lines through a
    player pile or logo). Without this the yard-line spacing estimate collapses and every hash-row pair is rejected.
    Keeps the best-covered line of each group."""
    mid = H // 2
    out = []
    for g in sorted(lines, key=lambda g: -g["cov"]):
        xm = x_at(g["L"], mid)
        if all(abs(xm - x_at(k["L"], mid)) >= min_gap_px for k in out):
            out.append(g)
    return sorted(out, key=lambda g: x_at(g["L"], mid))


def calibrate(img, debug=False):
    """Returns dict(H=img->field 3x3, lines, rows, inliers, info) or dict(error=...)."""
    mask = paint_mask(img)
    lines = find_yard_lines(mask)
    info = dict(n_lines_raw=len(lines))
    for g in lines:
        g["L"] = refine_line(mask, g)
        g["cov"] = line_coverage(mask, g["L"])
    lines = [g for g in lines if g["cov"] >= 0.55]
    lines = dedupe_lines(lines, mask.shape[0])
    info["n_lines_after_coverage"] = len(lines)
    if len(lines) < 2:
        return dict(error="no yard lines with enough paint coverage", info=info, mask=mask, lines=lines, rows=[])
    rows = find_hash_rows(mask, lines)
    info["n_rows"] = len(rows)
    info["row_inliers"] = [r["n"] for r in rows]
    if len(rows) < 2:
        return dict(error=f"need 2 hash rows (found {len(rows)} candidate rows, {len(lines)} yard lines)", info=info,
                    mask=mask, lines=lines, rows=rows)
    # unit = 5-yd yard-line spacing in px at mid-height (used to reject implausible row pairs)
    mid = mask.shape[0] // 2
    xs_mid = np.sort([x_at(g["L"], mid) for g in lines])
    unit_px = np.median(np.diff(xs_mid)) if len(xs_mid) > 1 else None
    # Try EVERY plausible pair of candidate rows (separation 0.25-1.0 yard-line spacings; sideline-tick rows are ~4x farther
    # from the far hash than the hash rows are from each other) and keep the fit whose correspondences agree best.
    best = None
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            sep = abs(rows[i]["p0"][1] - rows[j]["p0"][1])
            if unit_px is not None and not (0.25 * unit_px <= sep <= 1.0 * unit_px):
                continue
            near, far = sorted((rows[i], rows[j]), key=lambda r: -r["p0"][1])    # lower in image = nearer the camera
            fit = _fit_rows(lines, near, far)
            if fit is None:
                continue
            cs = cross_score(mask, lines, rows[i]) + cross_score(mask, lines, rows[j])
            key = (round(cs, 1), fit["inliers"].sum(), rows[i]["n"] + rows[j]["n"])   # '+' bars first: hash rows have them
            if best is None or key > best[0]:
                best = (key, fit)
    if best is None:
        return dict(error="no plausible hash-row pair gave a fit", info=info, mask=mask, lines=lines, rows=rows)
    fit = best[1]
    n_in, n_corr = int(fit["inliers"].sum()), len(fit["inliers"])
    info.update(cross_sum=best[0][0], n_lines_used=len(fit["items"]), gap_indices=fit["idx"], n_inliers=n_in, n_corr=n_corr)
    if n_in < 8 or n_in < 0.75 * n_corr:
        return dict(error=f"inconsistent geometry: only {n_in}/{n_corr} correspondences agree", info=info, mask=mask,
                    lines=lines, rows=rows)
    return dict(H=fit["H"], lines=lines, rows=rows, items=fit["items"], idx=fit["idx"], img_pts=fit["img_pts"],
                fld_pts=fit["fld_pts"], inliers=fit["inliers"], info=info, mask=mask)


def cross_score(mask, lines, row, off=(8, 13), search=5):
    """Fraction of yard-line crossings on this row that carry a '+' bar: paint on BOTH sides of the line along the row
    direction, beyond the line's own width, at some perpendicular offset within +-`search` px of the fitted row line (the
    fitted row is a few px off the bar). The hash rows have these bars; sideline-tick rows and plain dash rows do not, so
    this separates rows that every pair-fit otherwise treats as equally consistent."""
    Lr = row_line(row)
    d = np.asarray(row["d"], float); d = d / (np.linalg.norm(d) + 1e-9); nrm = np.array([-d[1], d[0]])
    H, W = mask.shape[:2]
    hit = tot = 0

    def side_frac(p, sgn, w):
        v = []
        for t in range(off[0], off[1] + 1):
            for dw in (-1, 0, 1):
                q = np.asarray(p, float) + sgn * t * d + (w + dw) * nrm
                xi, yi = int(round(q[0])), int(round(q[1]))
                if 0 <= xi < W and 0 <= yi < H:
                    v.append(mask[yi, xi] > 0)
        return np.mean(v) if len(v) >= 8 else 0.0

    for g in lines:
        p = intersect(g["L"], Lr)
        if p is None or not (0 <= p[0] < W and 0 <= p[1] < H):
            continue
        tot += 1
        best = max(min(side_frac(p, -1, w), side_frac(p, 1, w)) for w in range(-search, search + 1))
        hit += int(best >= 0.6)
    return hit / tot if tot else 0.0


def _fit_rows(lines, near, far):
    """Homography from yard-line x hash-row intersections for one candidate row pair. None if it cannot be built."""
    Ln, Lf = row_line(near), row_line(far)
    items = []
    for g in lines:
        pn, pf = intersect(g["L"], Ln), intersect(g["L"], Lf)
        if pn is None or pf is None:
            continue
        items.append((pn[0], pn, pf, g))
    items.sort(key=lambda t: t[0])
    if len(items) < 2:
        return None
    ded = [items[0]]
    for it in items[1:]:
        if it[0] - ded[-1][0] > 25:
            ded.append(it)
    items = ded
    if len(items) < 2:
        return None
    xs = np.array([t[0] for t in items])
    gaps = np.diff(xs)
    unit = np.median(gaps)
    idx, k = [0], 0
    for g_ in gaps:
        k += max(1, int(round(g_ / unit)))
        idx.append(k)
    img_pts, fld_pts = [], []
    for (x, pn, pf, g), kk in zip(items, idx):
        img_pts += [pn, pf]
        fld_pts += [(5.0 * kk, HASH_NEAR), (5.0 * kk, HASH_FAR)]
    img_pts, fld_pts = np.array(img_pts, np.float64), np.array(fld_pts, np.float64)
    if len(img_pts) < 4:
        return None
    H, inl = cv2.findHomography(img_pts, fld_pts, cv2.RANSAC, 0.6)
    if H is None:
        return None
    return dict(H=H, items=items, idx=idx, img_pts=img_pts, fld_pts=fld_pts, inliers=inl.ravel().astype(bool))


def draw_calibration(img, res, x_range=(-10, 120), step=5):
    vis = img.copy()
    if "H" not in res:
        cv2.putText(vis, res.get("error", "failed"), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return vis
    Hi = np.linalg.inv(res["H"])
    h, w = vis.shape[:2]

    def seg(a, b, col):
        q = cv2.perspectiveTransform(np.array([[a, b]], np.float64).reshape(-1, 1, 2), Hi).reshape(-1, 2)
        ok, p1, p2 = cv2.clipLine((0, 0, w, h), tuple(int(v) for v in np.clip(q[0], -1e5, 1e5)), tuple(int(v) for v in np.clip(q[1], -1e5, 1e5)))
        if ok:
            cv2.line(vis, p1, p2, col, 1, cv2.LINE_AA)
    for x in np.arange(x_range[0], x_range[1] + 1, step):
        seg((x, -5), (x, 60), (255, 255, 0))
    for y in (HASH_NEAR, HASH_FAR):
        seg((x_range[0], y), (x_range[1], y), (255, 0, 255))
    for p, ok in zip(res["img_pts"], res["inliers"]):
        cv2.circle(vis, tuple(int(v) for v in p), 5, (0, 255, 0) if ok else (0, 0, 255), -1)
    return vis