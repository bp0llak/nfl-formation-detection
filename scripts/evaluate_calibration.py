"""Experiment 3: automatic calibration vs your manual landmarks.

  python scripts/evaluate_calibration.py --save-overlays
Auto calibration only knows x RELATIVE to its leftmost yard line, so the constant x offset is removed using YOUR manual
landmarks (this is the part yard-number OCR / one user click would supply later). Reported error is what is left:
the yard error of auto-detected geometry. Also reports offset mod 5 (should be ~0: line indexing consistent with yours).
"""
import argparse, json, sys, pathlib
import cv2
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.autocalib import calibrate, draw_calibration
from src.calibration import project

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--images", default="data/selected")
    ap.add_argument("--out", default="outputs/calib")
    ap.add_argument("--save-overlays", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(pathlib.Path(a.labels).glob("*.json")):
        L = json.loads(f.read_text())
        img = cv2.imread(str(pathlib.Path(a.images) / L["image"]))
        res = calibrate(img)
        r = dict(image=L["image"], ok="H" in res, **{k: v for k, v in res["info"].items() if k in ("n_lines_after_coverage", "n_lines_used", "n_inliers", "n_corr")})
        if "H" not in res:
            r["error"] = res["error"]
        else:
            lm_px = np.array([l["px"] for l in L["landmarks"]]); lm_f = np.array([l["field"] for l in L["landmarks"]])
            auto = project(res["H"], lm_px)
            off = float(np.median(lm_f[:, 0] - auto[:, 0]))
            err = np.linalg.norm(auto + [off, 0] - lm_f, axis=1)
            pl = np.array([p["px"] for p in L["players"]]); pf = np.array([p["field"] for p in L["players"]])
            perr = np.linalg.norm(project(res["H"], pl) + [off, 0] - pf, axis=1) if len(pl) else np.array([np.nan])
            r.update(offset_yd=off, offset_mod5=min(off % 5, 5 - off % 5), lm_err_mean=err.mean(), lm_err_max=err.max(),
                     player_err_mean=np.nanmean(perr), player_err_max=np.nanmax(perr), n_lm=len(lm_f))
        rows.append(r)
        if a.save_overlays:
            cv2.imwrite(str(out / f"{pathlib.Path(L['image']).stem}_autocalib.jpg"), draw_calibration(img, res))
    R = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print(R.to_string(index=False))
    ok = R[R["ok"]]
    print(f"\ncalibrated {len(ok)}/{len(R)} images")
    if len(ok):
        print(f"landmark error  mean {ok['lm_err_mean'].mean():.2f} yd | worst image max {ok['lm_err_max'].max():.2f} yd")
        print(f"player-foot error (manual feet through auto vs manual H) mean {ok['player_err_mean'].mean():.2f} yd | worst {ok['player_err_max'].max():.2f}")
        print(f"offset mod 5 (should be ~0): mean {ok['offset_mod5'].mean():.2f} yd, worst {ok['offset_mod5'].max():.2f}")
    R.to_csv(out / "calibration.csv", index=False)
