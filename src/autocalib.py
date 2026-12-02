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


def line_coverage(mask, L, band=3, step=4, valid=None):
    """Fraction of image rows where paint sits within +-band px of the line (real yard lines ~0.6-1.0, occluded less)."""
    H, W = mask.shape
    hit = tot = 0
    for y in range(0, H, step):
        x0 = x_at(L, y)
        if not (0 <= x0 < W):
            continue
        if valid is not None and not valid[y, int(x0)]:        # outside the (rotated) picture: not evidence either way
            continue
        tot += 1
        lo, hi = int(max(0, x0 - band)), int(min(W, x0 + band + 1))
        hit += bool(mask[y, lo:hi].any())
    return hit / tot if tot > 20 else 0.0


def turf_fraction(hsv, L, valid=None, off=9, step=4):
    """Fraction of sampled rows where the pixels `off` px left AND right of the line are grass-coloured. Real yard lines
    lie on turf (~0.95+); end-zone lettering, crowd edges and the sideline band do not."""
    H, W = hsv.shape[:2]
    v = []
    for y in range(0, H, step):
        x0 = x_at(L, y)
        if not (off <= x0 < W - off - 1):
            continue
        if valid is not None and not valid[y, int(x0)]:
            continue
        ok = [25 <= hsv[y, int(x0) + d, 0] <= 95 and hsv[y, int(x0) + d, 1] > 40 for d in (-off, off)]
        v.append(np.mean(ok))
    return float(np.mean(v)) if len(v) > 20 else 0.0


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


def _calibrate_core(img, max_slope=0.45, valid=None, min_turf=0.0):
    """Calibration assuming the yard lines are within 55 deg of vertical in `img`."""
    mask = paint_mask(img)
    lines = find_yard_lines(mask)
    info = dict(n_lines_raw=len(lines))
    for g in lines:
        g["L"] = refine_line(mask, g)
        g["cov"] = line_coverage(mask, g["L"], valid=valid)
    lines = [g for g in lines if g["cov"] >= 0.55]
    if min_turf > 0:                       # rotated pass: keep only lines that run over grass (drops end-zone art, crowd, sideline band)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for g in lines:
            g["turf"] = turf_fraction(hsv, g["L"], valid)
        lines = [g for g in lines if g["turf"] >= min_turf]
    lines = dedupe_lines(lines, mask.shape[0])
    info["n_lines_after_coverage"] = len(lines)
    if len(lines) < 2:
        return dict(error="no yard lines with enough paint coverage", info=info, mask=mask, lines=lines, rows=[])
    rows = find_hash_rows(mask, lines, max_slope=max_slope)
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
            fit = _fit_rows(lines, near, far, "median")
            if fit is None or not (fit["inliers"].sum() >= 8 and fit["inliers"].sum() >= 0.75 * len(fit["inliers"])):
                alt = _fit_rows(lines, near, far, "projective")          # spurious-line-robust numbering, only as a rescue
                if alt is not None:
                    fit = alt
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
    strict_ok = n_in >= 8 and n_in >= 0.75 * n_corr
    # 3-5 lines (6-7 correspondences) are accepted only if EVERY correspondence agrees, >=3 lines survived the spacing
    # check, and the row pair carries '+' bars at both rows' crossings (hash rows, not sideline ticks).
    relaxed_ok = n_in >= 6 and n_in == n_corr and len(fit["items"]) >= 3 and best[0][0] >= 1.0
    if not (strict_ok or relaxed_ok):
        return dict(error=f"inconsistent geometry: only {n_in}/{n_corr} correspondences agree", info=info, mask=mask,
                    lines=lines, rows=rows)
    info["relaxed_gate"] = bool(not strict_ok)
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


def _assign_indices(xs, tol=0.18):
    """Assign each line (sorted image x along a hash row) its 5-yd index, dropping spurious lines.
    Equally spaced yard lines map to image x through a 1-D projective function x = (a k + b) / (c k + 1) of the index k.
    Every triple of lines with hypothesised index gaps (g1, g2) in 1..3 determines it exactly; the hypothesis under which
    the MOST other lines land on integer indices wins (ties: smaller gaps). Lines that do not land on an integer
    (end-zone art, media, scoreboards, a line merged from two) get None instead of corrupting the spacing."""
    n = len(xs)
    if n < 3:
        return list(range(n)) if n == 2 else [None] * n
    best = None
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                for g1 in (1, 2, 3):
                    for g2 in (1, 2, 3):
                        ks = np.array([0.0, g1, g1 + g2])
                        px = xs[[i, j, k]]
                        A = np.stack([ks, np.ones(3), -ks * px], 1)
                        try:
                            a, b, c = np.linalg.solve(A, px)
                        except np.linalg.LinAlgError:
                            continue
                        den = a - c * xs
                        if np.any(np.abs(den) < 1e-9):
                            continue
                        kk = (xs - b) / den
                        r = np.round(kk)
                        res = np.abs(kk - r)
                        ok = res < tol
                        if len(set(r[ok].tolist())) < ok.sum() or not (ok[i] and ok[j] and ok[k]):
                            continue                     # two lines on one index, or the triple itself inconsistent
                        order = np.argsort(r[ok])
                        if np.any(np.diff(xs[ok][order]) <= 0):
                            continue                     # indices must increase with x
                        key = (int(ok.sum()), -(g1 + g2), -float(res[ok].sum()))
                        if best is None or key > best[0]:
                            best = (key, [int(r[m]) if ok[m] else None for m in range(n)])
    if best is None:
        return [None] * n
    return best[1]


def _median_gap_indices(xs):
    """Original index assignment: round each gap to a whole number of median-gap units (no spurious-line rejection)."""
    gaps = np.diff(xs)
    unit = np.median(gaps)
    idx, k = [0], 0
    for g_ in gaps:
        k += max(1, int(round(g_ / unit)))
        idx.append(k)
    return idx


def _fit_rows(lines, near, far, mode="median"):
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
    idx = _median_gap_indices(xs) if mode == "median" else _assign_indices(xs)
    keep = [i for i, k in enumerate(idx) if k is not None]
    if len(keep) < 2:
        return None
    items = [items[i] for i in keep]
    idx = [idx[i] for i in keep]
    k0 = min(idx)
    idx = [k - k0 for k in idx]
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


def _dominant_line_angles(img, n=3, min_len=140):
    """Candidate yard-line directions (deg from vertical, signed, + = top leans right) from long Hough segments,
    strongest first. Used for goal-line / corner-camera views where the yard lines are far from vertical."""
    mask = paint_mask(img)
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=60, minLineLength=min_len, maxLineGap=25)
    if segs is None:
        return []
    hist = {}
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        ang = np.degrees(np.arctan2(-(x2 - x1), (y2 - y1)))        # angle of the line's upward direction from vertical
        if abs(ang) < 20 or abs(ang) > 80:                         # near-vertical already handled; near-horizontal = sideline/rows
            continue
        b = int(round(ang / 4.0))
        hist[b] = hist.get(b, 0.0) + np.hypot(x2 - x1, y2 - y1)
    peaks = []
    for b, w in sorted(hist.items(), key=lambda t: -t[1]):
        if all(abs(b - p) > 2 for p, _ in peaks):
            peaks.append((b, w))
    return [4.0 * b for b, _ in peaks[:n]]


def _rotated(img, ang_deg):
    """Rotate img by ang_deg about its centre onto an enlarged canvas. Returns (img_rot, M3, valid_mask) with M3: original px -> rotated px."""
    h, w = img.shape[:2]
    c = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, ang_deg, 1.0)
    cs, sn = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sn + w * cs), int(h * cs + w * sn)
    M[0, 2] += nw / 2 - c[0]
    M[1, 2] += nh / 2 - c[1]
    out = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (nw, nh), flags=cv2.INTER_NEAREST) > 0
    return out, np.vstack([M, [0, 0, 1]]), valid


def plausible_view(H_img2fld, shape):
    """Label-free sanity check on a finished fit: a sideline camera looks at the field from just outside the near
    sideline, so the image centre must land inside the field's width and the bottom edge near the near sideline.
    A fit built on the wrong rows or wrong line indices lands tens of yards away."""
    h, w = shape[:2]
    p = cv2.perspectiveTransform(np.array([[[w / 2, h / 2], [w / 2, h - 1]]], np.float64), H_img2fld).reshape(-1, 2)
    return bool(-2 <= p[0, 1] <= 53.3 + 2 and -20 <= p[1, 1] <= 35), p[:, 1].round(1).tolist()


def calibrate(img, debug=False):
    """Returns dict(H=img->field 3x3, lines, rows, inliers, info) or dict(error=...).

    First tries the image as-is (sideline view). If that fails, the dominant yard-line direction is estimated and the
    image is rotated so the lines are near-vertical (goal-line / corner views), with the hash-row slope limit relaxed;
    the best fit over the candidate rotations is kept and H is composed back to ORIGINAL pixel coordinates."""
    res = _calibrate_core(img)
    if "H" in res:
        ok, ys = plausible_view(res["H"], img.shape)
        if ok:
            res["info"]["rot_deg"] = 0.0
            return res
        res = dict(error=f"implausible view (image centre / bottom edge map to y={ys} yd)", info=res["info"],
                   mask=res.get("mask"), lines=res["lines"], rows=res["rows"])
    best, best_key, fail, fail_lines = None, None, None, -1
    for ang in _dominant_line_angles(img):
        rot, M3, valid = _rotated(img, ang)
        r = _calibrate_core(rot, max_slope=3.0, valid=valid, min_turf=0.85)
        if "H" not in r:
            if r["info"].get("n_lines_after_coverage", 0) > fail_lines:      # keep the most informative failure message
                fail, fail_lines = r, r["info"]["n_lines_after_coverage"]
                fail["info"]["rot_deg"] = float(ang)
            continue
        key = (r["info"].get("cross_sum", 0), r["info"]["n_inliers"])
        if best is None or key > best_key:
            Minv = np.linalg.inv(M3)
            r["H"] = r["H"] @ M3                                     # original px -> field
            if not plausible_view(r["H"], img.shape)[0]:
                continue
            r["img_pts"] = cv2.perspectiveTransform(r["img_pts"].reshape(-1, 1, 2), Minv).reshape(-1, 2)
            r["info"]["rot_deg"] = float(ang)
            r.pop("mask", None)
            best, best_key = r, key
    return best if best is not None else (fail if fail is not None else res)