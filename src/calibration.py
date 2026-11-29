"""Image <-> field homography. Used by the manual labeler now and automatic landmarks later."""
import cv2
import numpy as np


def check_geometry(field_pts):
    f = np.asarray(field_pts, float)
    if len(f) < 4:
        return "need at least 4 landmarks"
    if len(set(np.round(f[:, 0], 3))) < 2 or len(set(np.round(f[:, 1], 3))) < 2:
        return "landmarks need at least 2 different x values AND 2 different y rows"
    return None


def fit_homography(img_pts, field_pts):
    """Least-squares homography mapping image px -> field yards."""
    err = check_geometry(field_pts)
    if err:
        raise ValueError(err)
    H, _ = cv2.findHomography(np.asarray(img_pts, np.float64), np.asarray(field_pts, np.float64), 0)
    if H is None:
        raise ValueError("homography estimation failed (are the points collinear?)")
    return H


def project(H, pts):
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def reprojection_error(H, img_pts, field_pts):
    """Per-landmark Euclidean error in yards (in-sample)."""
    return np.linalg.norm(project(H, img_pts) - np.asarray(field_pts, float), axis=1)


def loo_error(img_pts, field_pts):
    """Leave-one-out error in yards: an honest estimate (needs >= 5 landmarks)."""
    img, fld = np.asarray(img_pts, float), np.asarray(field_pts, float)
    if len(img) < 5:
        return None
    errs = []
    for i in range(len(img)):
        keep = np.arange(len(img)) != i
        try:
            H = fit_homography(img[keep], fld[keep])
        except ValueError:
            return None
        errs.append(np.linalg.norm(project(H, img[i:i + 1])[0] - fld[i]))
    return np.array(errs)
