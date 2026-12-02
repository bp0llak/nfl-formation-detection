# Pre-snap sideline image → 2D field diagram

Takes a single pre-snap **sideline** broadcast frame of an NFL play, finds every player, places each on a flat
bird's-eye diagram of the field (yards), and splits the players into the two teams.

```
frame ──► player detection ──► foot point ──► homography (image → field) ──► diagram (x, y in yards)
          (YOLOv8, tiled)      (bottom-centre   from yard lines + hash rows       + team colour clusters
                                of each box)    (automatic, see Limitations)
```

## Status (read this first)

- **Held-out result (final set): 0.80 of visible players found within 3 yd
  and on the correct team (95% frame-bootstrap CI 0.61–0.94; 150/187), `band` setting.** The proposal's target was 90%. With 10 frames the
  interval includes 0.90, so the target is neither confirmed nor ruled out.
- **Detection works and generalises:** 0.88–0.93 recall and 0.90–0.95 of players within 3 yd on frames it was not tuned on.
- **Team assignment is good when calibration is right** (0.97 of found players on the final set) but varies a lot between frames and games
  (0.82 on experiment 2).
- **The weak point is automatic calibration.** When it works, error is about 0.25 yd on landmarks. But on the final set
  **2 of 10 frames received a confident, wrong calibration** that the program does not detect, and those two frames cost 26 of the 37 lost players.
  Real calibration success was 8/10, not the 10/10 the program reports.
- Full write-up of the final run: **[`RESULTS.md`](RESULTS.md)**.

---

## 1. Contents
[Results](#2-results) · [Setup](#3-setup) · [Data](#4-data) · [Running it](#5-running-it) · [How it works](#6-how-it-works) ·
[Evaluation protocol](#7-evaluation-protocol) · [Limitations and next steps](#8-limitations-and-next-steps) ·
[Repository layout](#9-repository-layout)

---

## 2. Results

Success criteria: *all visible players detected and on the correct team*, and *90% of visible players within 3 yards*.
A player is a **success** if a detection is matched to them (Hungarian matching) **within 3 yd on the field and on the right team**.
"Visible" means the label says the player's feet can be seen (hidden feet are guessed by the labeller and reported separately).
Teams are scored up to a permutation (clusters are unnamed). Calibration failures count as misses (they stay in the totals).

### 2.1 End to end (`evaluate_pipeline.py`, no-filter run)

| Set | Role | Frames | Visible | **Visible success** | 95% CI (frame-bootstrap) | Notes |
|---|---|---|---|---|---|---|
| dev | tuned on | 10 | 171 | `band` 0.971 (166/171); `hybrid` 0.953 (163/171) | 0.946–0.994 (band) | optimistic |
| test | tuned on after a first look | 10 | 159 | `band` 0.874 (139/159) | 0.648–0.994 | optimistic |
| experiment 1 | blind run, then used to tune calibration | 10 | 185 | `band` 0.492 (91/185); `hybrid` 0.524 (97/185) | 0.243–0.758 (band) | numbers are from the code **before** the calibration changes; not re-run on the final code |
| experiment 2 | blind run, then used to tune calibration | 10 | 187 | `hybrid` 0.775 (145/187) **after** the changes | 0.655–0.889 | tuning data (calibration was changed after seeing its failures) |
| **final experiment** | **untouched, code frozen** | 10 | 187 | **`band` 0.802 (150/187)**; `hybrid` 0.775 (145/187) | **0.608–0.943** (band); 0.581–0.921 (hybrid) | **the held-out result** |

Only the **final experiment** row is a generalisation estimate. Dev, test, experiment 1 and experiment 2 were all used to tune something
and are shown for context; do not pool them with the final experiment. Per-frame tables are in `results/`.

### 2.2 Final set in detail

| | `band` | `hybrid` |
|---|---|---|
| Visible success | 0.802 (150/187) | 0.775 (145/187) |
| Within 3 yd only | 0.818 | 0.818 |
| Team accuracy of found players | 0.971 | 0.947 |
| Frames with all visible players correct | 2/10 | 3/10 |
| False positives (pipeline) | 28 | 28 |

Of the 37 visible players not scored correct (`band`): 34 missed, 3 wrong team. Calibration explains most of it:

| Frame | Calibration | Landmark error mean / max | Visible | Correct |
|---|---|---|---|---|
| 57993_000475 | **silent bad fit** | 14.81 / 41.69 yd | 17 | 1 |
| 57998_002181 | **silent bad fit** | 5.30 / 6.41 yd | 19 | 9 |
| other 8 frames | good | 0.22–0.29 / 0.28–0.33 yd | 151 | 140 |

On the 8 good frames, 140/151 = 0.927 (`band`). That is a **post-hoc subset**, shown only to locate the loss; it is not a result.
Details, caveats and the limitation write-up: `RESULTS.md`.

### 2.3 Calibration as its own experiment (`evaluate_calibration.py`)

Automatic yard-line + hash-row homography compared with the clicked landmarks (landmark error), and with manually clicked player feet
pushed through both homographies (player-foot error). Field x is *relative* (see Limitations).
**`ok = True` only means the program accepted a fit, not that it is right; check `lm_err_mean`** (good fits are about 0.25 yd).

| Set | Calibration accepted | Actually correct | Landmark error, good fits | Notes |
|---|---|---|---|---|
| dev | 10/10 | 10/10 | 0.25 yd (worst 0.42) | re-checked on the final code |
| test | 9/10 | 9/10 | 0.24 yd (worst 0.40) | earlier code; goal-line frame `57700` failed (not re-run after the goal-line fix) |
| experiment 1 | 7/10 (one of them silently wrong) | 6/10 | about 0.25 yd | earlier code; `57790_002792` was accepted with a 30 yd error |
| experiment 2 | 10/10 | 10/10 | 0.26 yd (worst 0.39) | final code; two goal-line frames (`57992_*`) now calibrate |
| **final experiment** | **10/10** | **8/10** | 0.22–0.29 yd on the good frames | 2 silent bad fits (above) |

Calibration changes made after experiments 1 and 2 (all in `src/autocalib.py`, see section 6): rotation fallback for goal-line / corner
views, a 6-correspondence gate for 3-line frames, a rescue numbering rule, and a coarse plausibility check.

### 2.4 Detection only (no calibration needed; `evaluate_detection.py`, uses the labels' own homography)

| Set | Config (YOLOv8m) | Precision | Recall | Success within 3 yd | Recall isolated / clustered | Recall visible / hidden feet |
|---|---|---|---|---|---|---|
| test | 2x2, conf 0.15 | 0.79 | 0.90 | 0.94 | 0.98 / 0.78 | 0.97 / 0.72 |
| experiment 1 | 2x2, conf 0.15 | 0.74 | 0.93 | 0.95 | 0.99 / 0.83 | 0.99 / 0.66 |
| experiment 2 | 2x2, conf 0.15 | 0.60 | 0.90 | 0.92 | 0.95 / 0.84 | 0.96 / 0.68 |
| **final experiment** | 1x1, conf 0.25 | 0.78 | 0.80 | 0.80 | 0.96 / 0.57 | 0.91 / 0.33 |
| **final experiment** | **2x2, conf 0.15 (used)** | 0.64 | **0.88** | **0.90** | 0.96 / 0.77 | 0.94 / 0.62 |

Tiling (2x2) trades precision for recall. In the full pipeline most of the extra false positives (sideline staff, shadows, fragments)
are removed by the sideline, sanity and fragment filters (28 remain over 10 final frames, 27 of them on the two badly calibrated ones).
Hidden-feet players (mostly linemen in the pile) are found less often and are not part of the headline metric.

### 2.5 Choices that were tested
| Change | Effect |
|---|---|
| YOLOv8s → YOLOv8m | dev visible success 0.953 → 0.971; recovers most of a dense offensive-line pile |
| 2x2 tiling, 25% overlap | recall 0.85 → 0.88–0.93 on frames not tuned on |
| Palette bag-of-colours team features | replaced a patch-median colour feature; 192/192 matched players on the correct team on dev |
| Appearance filter (`--use-filter`) | slightly worse on dev (removed real players), so **off** |
| Turf removal: fixed hue band vs local hue vs hybrid | band best on dev; local worse everywhere; hybrid better on teal teams. Headline stayed `band` (frozen before the blind runs); `hybrid` is the pre-declared comparison |
| Calibration: '+'-bar row scoring | stopped hash rows being confused with sideline-tick rows |
| Calibration: rotation fallback | goal-line / corner frames with yard lines far from vertical now calibrate (Broncos goal-line frame; two experiment 2 frames) |
| Calibration: projective line numbering | tried as the primary rule; it broke two previously good frames, so it is now only a rescue when the original rule fails |

---

## 3. Setup

1. Install PyTorch for your hardware (CUDA build for an NVIDIA GPU, else CPU): https://pytorch.org/get-started/locally/
2. `pip install -r requirements.txt`
3. `python scripts/check_device.py` prints whether it will use `cuda` or `cpu`.

Every model script takes `--device auto|cuda|cuda:0|cpu` (`auto` = CUDA if available, else CPU). YOLO weights download
automatically on first use. No GPU is required; YOLOv8m with 2x2 tiles on a CPU takes on the order of several seconds per frame.
Developed on Python 3.13, run on Windows (PowerShell); the commands below use forward slashes, which also work in PowerShell.

---

## 4. Data

**Source.** Sideline frames from the Kaggle dataset *NFL-ID: Extracted Frames From Train Videos* (frames extracted from the NFL
impact-detection competition videos). Only the extracted frames were available, with **no tracking data and no metadata**, so all ground
truth was **hand-labelled** with `scripts/label_tool.py`.

**Licence / redistribution.** The frames are broadcast-video stills released through a Kaggle competition. I could not confirm that they may
be redistributed, so **the frames are not committed** (unless your course repo says otherwise). Download them from the dataset page and place them as
below. `data/manifest.csv` lists the exact frames used (set, filename).

**Frames used.** One pre-snap frame per play, named `{game}_{play}_Sideline_001.png`, 50 plays in five sets (dev, test, experiment 1,
experiment 2, final experiment). All were picked by hand, not drawn at random (`select_frames.py --sample` exists but was not used).

**Labels (committed).** For every frame, a file with the clicked field landmarks (yard line + hash row, with the landmark's identity typed
in), which define that frame's reference homography, and the clicked player feet with team and whether the feet are visible or estimated.
Reference positions are *projected clicked feet*: they share the flat-field assumption with the pipeline. Treat them as a reference, not
independent survey truth.

**Expected local layout** (names as used in the commands below):
```
data/
  used_frames/frames/ (or selected/)  dev frames          data/labels/              dev labels
  used_frames/test_frames/            test frames         data/test_labels/         test labels
  experiment_frames/                  experiment 1        data/experiment_labels/   experiment 1 labels
  experiment2_frames/                 experiment 2        data/experiment2_labels/  experiment 2 labels
  final_frames/                       final experiment    data/final_labels/        final experiment labels
```

---

## 5. Running it

### 5.1 Quick look at one image (no labels needed)
```
python scripts/run_detection.py --image data/final_frames/57995_000109_Sideline_001.png --tiles 2 2 --device auto
```
Draws detections on the frame. Works on any broadcast frame.

### 5.2 Label your own frames
```
python scripts/label_tool.py --images data/<frames> --out data/<labels> [--scale 1.25] [--edit] [--only <text>]
```
Click landmarks, type each landmark's identity in the window, then click each player's feet. Press `e` before clicking (or right-click an
existing player) to flag a guessed, hidden-feet position.

### 5.3 Reproduce the final result (final experiment)
Run from the repository root.
```
# calibration experiment
python scripts/evaluate_calibration.py --labels data/final_labels --images data/final_frames --save-overlays --out outputs/final/calibration

# detection only
python scripts/evaluate_detection.py --labels data/final_labels --images data/final_frames --configs yolo:1x1:0.25 yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --out outputs/final/detection

# end to end (headline: --turf-mode band; pre-declared comparison: --turf-mode hybrid)
python scripts/evaluate_pipeline.py --labels data/final_labels --images data/final_frames --config yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --turf-mode band --out outputs/final/band
python scripts/evaluate_pipeline.py --labels data/final_labels --images data/final_frames --config yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --turf-mode hybrid --out outputs/final/hybrid
```
For the other sets, swap the folders (section 4). **Pass `--turf-mode` explicitly:** the code default is `hybrid`, while the frozen headline used `band`.
`evaluate_teams.py` is an optional diagnostic that scores matched detections only, so it is optimistic; the pipeline script gives the honest team number.

Outputs (git-ignored, written under `outputs/`): console tables, `summary.csv`, per-player CSVs, per-image overlays (green = matched,
red = false positive, orange = missed) and `*_pipeline.png` bird's-eye diagrams. In the calibration overlays, cyan lines are the fitted
yard lines, magenta the hash rows, green dots accepted correspondences, red dots rejected ones. Expect a few minutes per set on a CPU.

---

## 6. How it works

**Detection (`src/detection.py`).** YOLOv8 person detector on the field region, run on 2x2 overlapping tiles (25%) because players are
small, merged with NMS (IoU 0.5, containment 0.8). A fragment rule drops a box that is at most 0.6x the area of a neighbour and at least 50%
inside it, and a weak-duplicate rule drops a low-score box inside a much more confident one (shadows). FastSAM was tried and rejected
(precision 0.36). The **foot point** is the bottom-centre of the box.

**Calibration (`src/autocalib.py`, `src/calibration.py`, `src/field.py`).** The sideline is not visible in these frames, so the landmarks
are the 5-yard lines crossed with the two hash-mark rows. Field coordinates are in yards (hash rows at y = 23.58 and 29.75, width 53.33).
1. Top-hat paint mask, probabilistic Hough yard-line segments, coverage filter (≥0.55), merge near-duplicate lines.
2. Tick blobs along each line's direction, RANSAC rows of ticks.
3. Try every plausible pair of rows. Any two rows give a self-consistent fit, so pairs are ranked first by **"+" bar evidence** (the real
   hash rows carry a perpendicular bar at each yard-line crossing; sideline-tick rows do not), then by inliers.
4. Lines are numbered in 5-yd steps from their gaps. Accept with at least 8 correspondences and 75% inliers, **or** 6–7 correspondences if all
   agree, at least 3 lines are used and the '+' bar score is high. Otherwise fail loudly. If the first numbering fails the test, a rescue
   numbering that rejects spurious lines (a projective model of the line spacing) is tried.
5. **Rotation fallback.** If the normal path fails, the dominant yard-line direction is estimated and the image is rotated so the lines are
   near-vertical (goal-line / corner views); only lines running over grass are kept, the hash-row slope limit is relaxed, and the fit is mapped back
   to the original pixels.
6. A coarse plausibility check rejects fits that put the image centre or bottom edge far outside the field. It does **not** catch errors of a few
   to tens of yards (see Limitations).
7. The **x offset** is taken from the manually clicked landmarks, standing in for yard-number reading.

**Filters (`src/filters.py`).** Sideline filter (foot within 2 yd of a sideline) and a shape sanity filter (aspect ratio, edge fragments).
An appearance filter exists but is off by default.

**Teams (`src/teams.py`).** Each box's pixels become a bag of colours in Lab (per-image k-means palette, lightness down-weighted). Turf is
removed (hue test plus local turf ring), histograms are compared with a Hellinger distance, and 2-means splits the players. Small outlier
groups (referees) are peeled off as "other". Clusters are unnamed (offense vs defense is not decided).

**Evaluation (`src/evaluate.py`).** Hungarian matching two ways: pixel-gated for precision/recall, and yard-gated (3 yd) for the success
metric, with frame-level bootstrap and Wilson confidence intervals.

---

## 7. Evaluation protocol

| Set | Folders | Role |
|---|---|---|
| dev | `data/used_frames/…`, `data/labels` | used while building; optimistic |
| test | `data/test_frames`, `data/test_labels` | started as held out, then tuned on |
| experiment 1 | `data/used_frames/experiment_frames`, `data/used_labels/experiment_labels` | blind run with the then-frozen code; afterwards used to tune calibration |
| experiment 2 | `data/used_frames/experiment2_frames`, `data/used_labels/experiment2_labels` | blind replication; afterwards used to tune calibration |
| **experiment 3 (final)** | `data/final_frames`, `data/final_labels` | **run once with the final frozen code** |

Rules for the final set: code frozen and committed before the run; each command run once; no thresholds or scripts changed afterwards;
calibration failures (including wrong fits found with labels) are reported, not dropped; the headline setting (`band`) was declared before the run.
Limitations of the protocol: frames were hand-picked, not randomly drawn; ten frames give wide intervals (about ±0.15–0.2); several plays can come from one
game. Any further code change needs a new untouched set before a new headline number is claimed. `data/manifest.csv` lists every frame and its set.

---

## 8. Limitations and next steps

In order of impact:
1. **Calibration robustness.** 2 of 10 final frames got a confident wrong fit (14.8 and 5.3 yd mean landmark error) that nothing flags without
   labels; earlier sets showed the same (a 30 yd error on experiment 1). These frames are the largest cause of lost players. Next: a label-free
   check that detects wrong fits (for example, where detections and field edges land) and a diagnosis of the two failures, which was not done
   because the code was frozen.
2. **Absolute x is not automatic.** Field x is relative to the leftmost detected yard line; the offset comes from the clicked landmarks.
   Reading the yard numbers would remove that dependency.
3. **Teams.** `band` turf removal erases teal/cyan jerseys; `hybrid` is better on those but slightly worse on dev. Team accuracy ranged from
   0.82 (experiment 2) to 0.97 (final set). A referee inside the field is given a team colour. Offense vs defense is not named.
4. **Hidden feet in the pile.** Linemen with hidden feet are found less often (recall about 0.6–0.7); they are not in the headline metric.
5. **Flat-field assumption and the box foot.** Position error stays around 0.4–0.6 yd even with a good calibration.
6. **Small samples.** Ten frames per set; all hand-picked.
7. **Scope.** Sideline view only; end-zone and other angles (the proposal's stretch goal) are untested, apart from goal-line frames that still show
   sideline yard lines.

---

## 9. Repository layout
```
README.md          this file                    RESULTS.md      final held-out results
requirements.txt   dependencies                 .gitignore
src/               library code
  device.py        cuda/cpu selection           data_loader.py  frame/CSV parsing
  detection.py     YOLO/FastSAM, tiling, NMS, fragment rules
  field.py         field geometry               labeling.py     landmark parsing for the label tool
  calibration.py   homography fit/project/error autocalib.py    automatic calibration (with rotation fallback)
  teams.py         colour features and clustering
  filters.py       sideline/sanity/appearance filters
  evaluate.py      matching and metrics         render.py       bird's-eye diagrams
scripts/           command-line tools (section 5)
results/           committed result tables (CSV): summary, calibration, per-image, final_* files
data/manifest.csv  list of the frames used;  data/*labels/  hand labels (committed)
docs/DEVLOG.md     development notes: why each rule exists
```