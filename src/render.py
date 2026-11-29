"""2D bird's-eye diagram in the style of the proposal's target image."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .field import FIELD_W, HASH_NEAR, HASH_FAR

COLORS = {"offense": "#aa0000", "defense": "#2e5e74", "other": "#e0c000"}


def draw_diagram(players, out_path, title=None):
    """players: list of {'field': [x, y], 'team': 'offense'|'defense'|'other'} (yards)."""
    xy = np.array([p["field"] for p in players]) if players else np.zeros((0, 2))
    lo, hi = (xy[:, 0].min() - 8, xy[:, 0].max() + 8) if len(xy) else (-30, 30)
    lo, hi = np.floor(lo / 5) * 5, np.ceil(hi / 5) * 5
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_facecolor("#3c8d2f")
    for x in np.arange(lo, hi + 1, 5):
        ax.axvline(x, color="white", lw=1.2 if x % 10 == 0 else 0.6, alpha=0.8)
    for y in (HASH_NEAR, HASH_FAR):
        ax.plot([lo, hi], [y, y], color="white", lw=1, ls=(0, (1, 4)))
    for p in players:
        x, y = p["field"]
        ax.scatter(x, y, s=260, color=COLORS.get(p["team"], "gray"), edgecolors="white", linewidths=1.2, zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(0, FIELD_W); ax.set_aspect("equal")
    ax.set_xlabel("yards from midfield (right = image right)"); ax.set_ylabel("yards from near sideline")
    if title:
        ax.set_title(title)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def draw_comparison(gt_players, det_field, matched_det_idx, out_path, title=None):
    """Hollow circles = hand-labeled players (colored by team). Black x = matched detections,
    red x = false positives, so you can see detector + calibration error on the field."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_facecolor("#3c8d2f")
    pts = [p["field"] for p in gt_players] + [list(q) for q in det_field]
    xs = [p[0] for p in pts] or [0]
    lo, hi = np.floor((min(xs) - 8) / 5) * 5, np.ceil((max(xs) + 8) / 5) * 5
    for x in np.arange(lo, hi + 1, 5):
        ax.axvline(x, color="white", lw=0.8, alpha=0.8)
    for y in (HASH_NEAR, HASH_FAR):
        ax.plot([lo, hi], [y, y], color="white", lw=1, ls=(0, (1, 4)))
    for p in gt_players:
        ax.scatter(*p["field"], s=300, facecolors="none", edgecolors=COLORS.get(p["team"], "gray"), linewidths=2.5, zorder=3)
    for i, q in enumerate(det_field):
        ax.scatter(q[0], q[1], s=60, marker="x", color="black" if i in matched_det_idx else "red", linewidths=2, zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(0, FIELD_W); ax.set_aspect("equal")
    ax.set_xlabel("yards from midfield"); ax.set_ylabel("yards from near sideline")
    ax.set_title(title or "hand labels (circles) vs detections (x; red = false positive)")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)
