"""M3: team assignment by clustering jersey colors. Unsupervised, per image, so it adapts to any uniforms.

Variants (selected by name so evaluate_teams.py can compare them on your labels):
  feature: 'torso_lab'   median Lab of the upper-middle body (default)
           'torso_lab_chroma' same, but lightness down-weighted further (shadows/glare matter less)
           'torso_pants'  torso + lower-body (pants) median, 6-D (helps when jerseys look alike but pants differ)
           'torso_hsv'    median of a hue/sat/value embedding
  'palette'      (recommended) bag-of-colours: build a per-image palette of non-turf colours (Lab k-means, lightness
                 down-weighted to 0.3 so shadows/glare matter less), describe each box by its colour histogram over that
                 palette (Hellinger), then 2-means. Captures a team's colour MIXTURE (jersey+pants+helmet) instead of
                 one median patch, which is what failed on frames with white/dark mixes. 'palette_16' = 16-colour palette.
  algo:    'kmeans' | 'gmm'   (ignored by the palette features)
"""
import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

FEATURES = ("torso_lab", "torso_lab_chroma", "torso_pants", "torso_hsv", "palette", "palette_16", "palette_nopeel")
ALGOS = ("kmeans", "gmm")


def _region(img, box, top, bottom, side):
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = int(max(0, x1 + side * w)), int(min(w_img, x2 - side * w))
    cy1, cy2 = int(max(0, y1 + top * h)), int(min(h_img, y1 + bottom * h))
    if cx2 - cx1 < 3 or cy2 - cy1 < 3:
        return None
    return img[cy1:cy2, cx1:cx2]


def _median_color(crop, space="lab"):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    turf = (hsv[:, 0] >= 25) & (hsv[:, 0] <= 100) & (hsv[:, 1] >= 20) & (hsv[:, 2] >= 25)
    keep = ~turf if (~turf).sum() >= 8 else np.ones(len(hsv), bool)
    if space == "lab":
        arr = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
        return np.median(arr[keep], axis=0)
    h, s, v = np.median(hsv[keep].astype(float), axis=0)
    ang = h * 2 * np.pi / 180.0          # OpenCV hue is 0-179
    return np.array([s * np.cos(ang), s * np.sin(ang), v])   # hue as a circle so red wraps correctly


def torso_feature(img, box, top=0.2, bottom=0.6, side=0.2, kind="torso_lab"):
    """Feature vector for one box, or None if the crop is too small."""
    torso = _region(img, box, top, bottom, side)
    if torso is None:
        return None
    if kind in ("torso_lab", "torso_lab_chroma"):
        L, a, b = _median_color(torso)
        return np.array([(0.5 if kind == "torso_lab" else 0.3) * L, a, b])
    if kind == "torso_hsv":
        s, c, v = _median_color(torso, "hsv")
        return np.array([s, c, 0.5 * v])
    if kind == "torso_pants":
        legs = _region(img, box, 0.6, 0.9, side)
        if legs is None:
            return None
        L, a, b = _median_color(torso)
        L2, a2, b2 = _median_color(legs)
        return np.array([0.5 * L, a, b, 0.5 * L2, a2, b2])
    raise ValueError(kind)


TURF_MODE = "hybrid"   # "band" | "local" | "hybrid" (set from evaluate_pipeline --turf-mode)
HYBRID_MAX_H = 75     # hybrid: absolute green band ends here so teal (>=85) survives
HUE_TOL = 18.0   # OpenCV hue units (0-180) around the local turf hue


def box_pixels_lab(img, box, de=18.0, ring=8):
    """Lab pixels of a box with turf removed: green-hued pixels, and anything within `de` of the local turf colour
    (median of a ring just OUTSIDE the box; falls back to the box border if the box touches the image edge)."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = img[y1:y2, x1:x2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    X1, Y1, X2, Y2 = max(x1 - ring, 0), max(y1 - ring, 0), min(x2 + ring, W), min(y2 + ring, H)
    outer = img[Y1:Y2, X1:X2]
    mask = np.ones(outer.shape[:2], bool)
    mask[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    ref_px = outer[mask]
    if len(ref_px) < 30:
        b = max(2, min(crop.shape[:2]) // 8)
        ref_px = np.concatenate([crop[:b].reshape(-1, 3), crop[-b:].reshape(-1, 3), crop[:, :b].reshape(-1, 3), crop[:, -b:].reshape(-1, 3)])
    ref = np.median(cv2.cvtColor(ref_px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float), axis=0)
    # turf = hues close to the LOCAL turf hue (ring median). A fixed 25-100 band also erased teal/cyan jerseys (hue ~90-95).
    ref_hsv = cv2.cvtColor(ref_px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    ref_h = float(np.median(ref_hsv[:, 0]))
    dh = np.abs(hsv[:, 0].astype(float) - ref_h)
    dh = np.minimum(dh, 180 - dh)
    sat = hsv[:, 1] >= 15
    if TURF_MODE == "band":        # original: fixed 25-100 band (also erases teal jerseys, hue ~90-95)
        green = (hsv[:, 0] >= 25) & (hsv[:, 0] <= 100) & sat
    elif TURF_MODE == "local":     # only hues near the local turf hue
        green = (dh <= HUE_TOL) & sat
    else:                          # hybrid: fixed band capped below teal, plus anything near the local turf hue
        green = (((hsv[:, 0] >= 25) & (hsv[:, 0] <= HYBRID_MAX_H)) | (dh <= HUE_TOL)) & sat
    keep = ~green & (np.linalg.norm(lab - ref, axis=1) >= de)
    return lab[keep] if keep.sum() >= 20 else lab


def _palette_split(P, kp, w_l, k, seed):
    """Palette histogram + k-means on a list of Lab pixel arrays. Returns cluster ids (len(P))."""
    allp = np.concatenate(P)
    w = np.array([w_l, 1.0, 1.0])
    rng = np.random.default_rng(seed)
    sub = allp[rng.choice(len(allp), min(len(allp), 6000), replace=False)] * w
    kp = int(min(kp, max(2, len(sub) // 20)))
    km = KMeans(n_clusters=kp, n_init=5, random_state=seed).fit(sub)
    Hh = np.sqrt(np.stack([np.bincount(km.predict(p * w), minlength=kp) / len(p) for p in P]))
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Hh), Hh


OTHER = -2   # label for peeled outliers (referees, staff, odd boxes): not a team, but still a detected person


def palette_cluster(img, dets, kp=12, w_l=0.3, k=2, seed=0, peel=True, max_peel=2):
    """Bag-of-colours team clustering (see module docstring). Returns (labels, hist_features).
    labels: 0/1 team cluster, -1 = no colour feature, -2 (OTHER) = peeled outlier.
    Outlier peeling: a 2-team split should give two big groups (~11 each). If the smaller group has <= max(3, 15%) of the
    boxes it is not a team (typically 2-3 referees in striped shirts, or a stray box), so it is set aside as OTHER and the
    teams are re-split on the remaining boxes (up to `max_peel` rounds)."""
    pix = [box_pixels_lab(img, d.box) for d in dets]
    idx = [i for i, p in enumerate(pix) if p is not None]
    labels = np.full(len(dets), -1, int)
    feats = [None] * len(dets)
    if len(idx) < max(k, 2):
        return labels, feats
    active = list(idx)
    for _ in range(max_peel + 1):
        P = [pix[i] for i in active]
        cl, Hh = _palette_split(P, kp, w_l, k, seed)
        counts = np.bincount(cl, minlength=k)
        small = int(np.argmin(counts))
        if peel and len(active) >= 8 and counts[small] <= max(3, int(0.15 * len(active))) and len(active) - counts[small] >= 6:
            for i, c in zip(active, cl):
                if c == small:
                    labels[i] = OTHER
            active = [i for i, c in zip(active, cl) if c != small]
            continue
        for i, c, h in zip(active, cl, Hh):
            labels[i] = c; feats[i] = h
        break
    else:
        for i, c, h in zip(active, cl, Hh):
            labels[i] = c; feats[i] = h
    return labels, feats


def cluster_teams(img, dets, k=2, seed=0, feature="torso_lab", algo="kmeans"):
    """Returns (labels, feats): labels[i] in {0..k-1} or -1 when no feature could be computed."""
    if feature == "palette":
        return palette_cluster(img, dets, kp=12, k=k, seed=seed)
    if feature == "palette_16":
        return palette_cluster(img, dets, kp=16, k=k, seed=seed)
    if feature == "palette_nopeel":
        return palette_cluster(img, dets, kp=16, k=k, seed=seed, peel=False)
    feats = [torso_feature(img, d.box, kind=feature) for d in dets]
    idx = [i for i, f in enumerate(feats) if f is not None]
    labels = np.full(len(dets), -1, int)
    if len(idx) >= k:
        X = np.stack([feats[i] for i in idx])
        if algo == "gmm":
            labels[idx] = GaussianMixture(k, covariance_type="tied", n_init=5, random_state=seed).fit(X).predict(X)
        else:
            labels[idx] = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    return labels, feats


def team_accuracy(pred, truth_is_offense):
    """Permutation-invariant accuracy of a 2-way split (cluster ids are arbitrary). Returns (n_correct, n)."""
    pred, truth = np.asarray(pred), np.asarray(truth_is_offense, int)
    n = len(pred)
    c = int((pred == truth).sum())
    return max(c, n - c), n