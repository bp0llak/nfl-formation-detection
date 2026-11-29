"""Hand-label field landmarks + player feet on the selected frames (our ground truth).

  python scripts/label_tool.py --images data/selected --out data/labels [--scale 1.25]

Everything is typed INSIDE the image window (no terminal input, which froze the window on Windows).

PHASE 1 - LANDMARKS (starts here)
  Left-click a yard-line / hash-row intersection. A pink ring marks it; the top bar asks for its identity.
  Type it with the keyboard, then Enter (Backspace edits, Esc cancels):
      40R n   = 40-yard line, RIGHT half of the field (right of the 50 in the image), NEAR hash row
      50 f    = 50-yard line, FAR hash row          (ns / fs = near / far sideline, if visible)
  Spread 5-8 points around the field. After 4, a cyan grid of predicted yard lines / hash rows appears;
  if it doesn't line up with the paint, press u (undo) and re-do the point that looks wrong.
PHASE 2 - PLAYERS (press p)
  Press o / d / x to choose offense / defense / other(ref), then left-click each player's FEET.
  If a player's feet are hidden and you are GUESSING, press e first (feet=EST): those clicks are drawn as an X and
  scored separately. RIGHT-click an existing player to toggle seen/EST on it (to fix earlier labels).
KEYS  l landmarks | p players | o d x team | e est-feet mode | u undo | s save+next | k skip | q quit
Re-open saved images with --edit [--only 57584_000336] to fix or flag labels.
"""
import argparse, json, sys, pathlib, traceback
import cv2
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.field import FIELD_W, HASH_NEAR, HASH_FAR
from src.labeling import parse_landmark
from src.calibration import fit_homography, project, reprojection_error, loo_error
from src.render import draw_diagram

BGR = {"offense": (0, 0, 220), "defense": (230, 140, 0), "other": (0, 220, 220)}
TEAM_KEY = {ord("o"): "offense", ord("d"): "defense", ord("x"): "other"}


def try_fit(lm):
    if len(lm) < 4:
        return None
    try:
        H = fit_homography([l["px"] for l in lm], [l["field"] for l in lm])
    except (ValueError, cv2.error):
        return None
    if not np.all(np.isfinite(H)) or np.linalg.cond(H) > 1e9:   # degenerate fit
        return None
    return H


def handle_typing(st, k):
    """Process one keypress while a landmark identity is being typed. k = cv2.waitKey value (-1 = none)."""
    if k == -1:
        return
    k &= 0xFF
    if k == 27:                                   # Esc: cancel
        st["pending"], st["typing"] = None, ""
    elif k in (13, 10):                           # Enter: confirm
        fld = parse_landmark(st["typing"])
        if fld is not None:
            st["lm"].append(dict(px=st["pending"], text=st["typing"].strip(), field=list(fld)))
            st["pending"], st["typing"], st["msg"] = None, "", ""
        else:
            st["msg"] = "can't parse - use <0-50>[L|R] <n|f|ns|fs>, e.g. '40R n'"
    elif k in (8, 127):                           # Backspace
        st["typing"] = st["typing"][:-1]
    elif 32 <= k < 127:
        st["typing"] += chr(k)


def draw_overlay(img, lm, pl, team, phase, scale, H=None, pending=None, typing=None, msg="", occ=False):
    vis = cv2.resize(img, None, fx=scale, fy=scale) if scale != 1 else img.copy()
    h, w = vis.shape[:2]
    S = lambda p: (int(np.clip(round(p[0] * scale), -10**6, 10**6)), int(np.clip(round(p[1] * scale), -10**6, 10**6)))
    if H is not None:
        try:
            Hi = np.linalg.inv(H)
            def seg(a, b):
                q = project(Hi, [a, b])
                if np.all(np.isfinite(q)):
                    ok, p1, p2 = cv2.clipLine((0, 0, w, h), S(q[0]), S(q[1]))
                    if ok:
                        cv2.line(vis, p1, p2, (255, 255, 0), 1, cv2.LINE_AA)
            for x in range(-50, 51, 5):
                seg((x, 0), (x, FIELD_W))
            for y in (HASH_NEAR, HASH_FAR):
                seg((-50, y), (50, y))
        except (np.linalg.LinAlgError, cv2.error, ValueError):
            pass
    for l in lm:
        c = S(l["px"])
        cv2.circle(vis, c, 4, (0, 255, 0), -1)
        cv2.putText(vis, l["text"], (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    for p in pl:
        c = S(p["px"])
        if p.get("occluded"):
            cv2.drawMarker(vis, c, BGR[p["team"]], cv2.MARKER_TILTED_CROSS, 11, 2)
        else:
            cv2.circle(vis, c, 4, BGR[p["team"]], -1)
        cv2.circle(vis, c, 6, (255, 255, 255), 1)
    if pending is not None:
        cv2.circle(vis, S(pending), 8, (255, 0, 255), 2)
    cv2.rectangle(vis, (0, 0), (w, 22), (0, 0, 0), -1)
    if pending is not None:
        bar = f"Identity of pink point: {typing or ''}_   (Enter ok, Esc cancel)  {msg}"
    else:
        bar = f"{phase.upper()} | team={team} feet={'EST' if occ else 'seen'} | lm={len(lm)} pl={len(pl)} | l/p o/d/x e u s k q  {msg}"
    cv2.putText(vis, bar, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def on_click(st, ev, x, y, scale):
    """Mouse logic. Left: add landmark candidate / player. Right (players phase): toggle EST feet on nearest player."""
    if st["pending"] is not None:
        return
    px = [x / scale, y / scale]
    if ev == cv2.EVENT_LBUTTONDOWN:
        if st["phase"] == "landmarks":
            st["pending"], st["typing"], st["msg"] = px, "", ""
        else:
            st["pl"].append(dict(px=px, team=st["team"], occluded=st["occ"]))
    elif ev == cv2.EVENT_RBUTTONDOWN and st["phase"] == "players" and st["pl"]:
        d = [np.hypot(p["px"][0] - px[0], p["px"][1] - px[1]) for p in st["pl"]]
        i = int(np.argmin(d))
        if d[i] < 14 / scale:
            st["pl"][i]["occluded"] = not st["pl"][i].get("occluded", False)


def label_image(path, out_dir, scale, init=None):
    img = cv2.imread(str(path))
    if img is None:
        print(f"  cannot read {path}"); return "skip"
    st = dict(lm=[], pl=[], team="offense", phase="landmarks", pending=None, typing="", msg="", occ=False)
    if init:
        st["lm"] = [dict(l) for l in init.get("landmarks", [])]
        st["pl"] = [dict(px=p["px"], team=p["team"], occluded=bool(p.get("occluded", False))) for p in init.get("players", [])]
        if try_fit(st["lm"]) is not None and st["pl"]:
            st["phase"] = "players"

    def on_mouse(ev, x, y, *_):
        on_click(st, ev, x, y, scale)

    win = f"label: {path.name}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        H = try_fit(st["lm"])
        cv2.imshow(win, draw_overlay(img, st["lm"], st["pl"], st["team"], st["phase"], scale, H,
                                     st["pending"], st["typing"], st["msg"], st["occ"]))
        k = cv2.waitKey(20)
        if st["pending"] is not None:
            handle_typing(st, k)
            continue
        if k == -1:
            continue
        k &= 0xFF
        if k in TEAM_KEY:
            st["team"] = TEAM_KEY[k]
        elif k == ord("e"):
            st["occ"] = not st["occ"]
        elif k == ord("l"):
            st["phase"], st["msg"] = "landmarks", ""
        elif k == ord("p"):
            if H is None:
                st["msg"] = "need 4+ valid, well-spread landmarks first"
            else:
                st["phase"], st["msg"] = "players", ""
        elif k == ord("u"):
            lst = st["pl"] if st["phase"] == "players" else st["lm"]
            if lst:
                lst.pop()
        elif k == ord("k"):
            cv2.destroyWindow(win); return "skip"
        elif k == ord("q"):
            cv2.destroyWindow(win); return "quit"
        elif k == ord("s"):
            if H is None:
                st["msg"] = "cannot save: need 4+ valid landmarks"; continue
            lm_px, lm_f = [l["px"] for l in st["lm"]], [l["field"] for l in st["lm"]]
            ins = reprojection_error(H, lm_px, lm_f)
            loo = loo_error(lm_px, lm_f)
            print(f"  calibration error (yards): in-sample mean {ins.mean():.2f}, max {ins.max():.2f}"
                  + (f" | leave-one-out mean {loo.mean():.2f}, max {loo.max():.2f}" if loo is not None else " | (add a 5th landmark for leave-one-out)"))
            if st["pl"]:
                f = project(H, [p["px"] for p in st["pl"]])
                for p, q in zip(st["pl"], f):
                    p["field"] = [float(q[0]), float(q[1])]
            rec = dict(image=path.name, size=[img.shape[1], img.shape[0]], landmarks=st["lm"], players=st["pl"],
                       H_img_to_field=H.tolist(), calib_mean_err_yd=float(ins.mean()),
                       calib_loo_mean_err_yd=None if loo is None else float(loo.mean()))
            (out_dir / f"{path.stem}.json").write_text(json.dumps(rec, indent=2))
            draw_diagram(st["pl"], out_dir / f"{path.stem}_diagram.png", title=path.name)
            print(f"  saved {path.stem}.json + diagram ({len(st['pl'])} players)")
            cv2.destroyWindow(win); return "saved"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/selected")
    ap.add_argument("--out", default="data/labels")
    ap.add_argument("--scale", type=float, default=1.0, help="display zoom, e.g. 1.25-1.5 on a big screen")
    ap.add_argument("--redo", action="store_true", help="relabel images that already have labels from scratch")
    ap.add_argument("--edit", action="store_true", help="re-open already-labeled images with their labels loaded")
    ap.add_argument("--only", default="", help="only images whose filename contains this text")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in pathlib.Path(a.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    imgs = [p for p in imgs if a.only in p.name]
    todo = [p for p in imgs if a.redo or a.edit or not (out / f"{p.stem}.json").exists()]
    print(f"{len(todo)} images to label ({len(imgs) - len(todo)} already done)")
    try:
        for i, p in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {p.name}")
            jp = out / f"{p.stem}.json"
            init = json.loads(jp.read_text()) if (a.edit and not a.redo and jp.exists()) else None
            if label_image(p, out, a.scale, init) == "quit":
                break
    except Exception:
        traceback.print_exc()
        print("\nlabel_tool crashed - please paste the traceback above.")
    finally:
        cv2.destroyAllWindows()
