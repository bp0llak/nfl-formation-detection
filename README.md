# Pre-snap sideline image → 2D field diagram

Takes a single pre-snap **sideline** broadcast frame of an NFL play, finds every player, places each on a flat
bird's-eye diagram of the field (yards), and splits the players into the two teams.

```
frame ──► player detection ──► foot point ──► homography (image → field) ──► diagram (x, y in yards)
```

## Status

- **Final set result: 0.80 of visible players found within 3 yd
  and on the correct team (95% frame-bootstrap CI 0.61–0.94; 150/187), `band` setting.** The proposal's target was 90%. With 10 frames the
  interval includes 0.90, so the target is neither confirmed nor ruled out.
- **Detection works and generalises:** 0.88–0.93 recall and 0.90–0.95 of players within 3 yd on frames it was not tuned on.
- **Team assignment is good when calibration is right** (0.97 of found players on the final set) but varies a lot between frames and games
  (0.82 on experiment 2).
- **Automatic calibration weakpoint:** When it works, error is about 0.25 yd on landmarks. But on the final set
  2 of 10 frames received a confident, wrong calibration that the program does not detect, and those two frames account for 26 of the 37 lost players.
- Full write-up of the final run: **[`RESULTS.md`](RESULTS.md)**.

---

## Setup

1. Install PyTorch for your hardware (CUDA build for an NVIDIA GPU, else CPU): https://pytorch.org/get-started/locally/
2. `pip install -r requirements.txt`
3. `python scripts/check_device.py` prints whether it will use `cuda` or `cpu`.

Every model script takes `--device auto|cuda|cuda:0|cpu` (`auto` = CUDA if available, else CPU). YOLO weights download
automatically on first use. No GPU is required; YOLOv8m with 2x2 tiles on a CPU takes on the order of several seconds per frame.
Developed on Python 3.13, run on Windows (PowerShell)

---

## Data

**Source** Sideline frames from the Kaggle dataset *NFL-ID: Extracted Frames From Train Videos* (frames extracted from the NFL
impact-detection competition videos). Only the extracted frames were available, with no tracking data and no metadata, so all ground
truth was hand-labelled with `scripts/label_tool.py`.

**Labels** For every frame, a file with the clicked field landmarks (yard line + hash row, with the landmark's identity typed
in), which define that frame's reference homography, and the clicked player feet with team and whether the feet are visible or estimated.
Reference positions are projected clicked feet: they share the flat-field assumption with the pipeline to be treated as a local team reference.

---

## Running it

### Quick look at one image
```
python scripts/run_detection.py --image data/final_frames/57995_000109_Sideline_001.png --tiles 2 2 --device auto
```

### Frame labelling
```
python scripts/label_tool.py --images data/<frames> --out data/<labels> [--scale 1.25] [--edit] [--only <text>]
```
Click landmarks, type each landmark's identity in the window, then click each player's feet. Press `e` before clicking (or right-click an
existing player) to flag a guessed, hidden-feet position.

### Reproduce the final result
Run from the repository root:
```
# calibration experiment
python scripts/evaluate_calibration.py --labels data/final_labels --images data/final_frames --save-overlays --out outputs/final/calibration

# detection only
python scripts/evaluate_detection.py --labels data/final_labels --images data/final_frames --configs yolo:1x1:0.25 yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --out outputs/final/detection

# end to end (headline: --turf-mode band; pre-declared comparison: --turf-mode hybrid)
python scripts/evaluate_pipeline.py --labels data/final_labels --images data/final_frames --config yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --turf-mode band --out outputs/final/band
python scripts/evaluate_pipeline.py --labels data/final_labels --images data/final_frames --config yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --turf-mode hybrid --out outputs/final/hybrid
```

Outputs: console tables, `summary.csv`, per-player CSVs, per-image overlays (green = matched,
red = false positive, orange = missed) and `*_pipeline.png` bird's-eye diagrams. In the calibration overlays, cyan lines are the fitted
yard lines, magenta the hash rows, green dots accepted correspondences, red dots rejected ones.

---

## How it works

**Detection (`src/detection.py`).** YOLOv8 person detector on the field region, run on 2x2 overlapping tiles (25%) because players are
small, merged with NMS (IoU 0.5, containment 0.8). A fragment rule drops a box that is at most 0.6x the area of a neighbour and at least 50%
inside it, and a weak-duplicate rule drops a low-score box inside a much more confident one (shadows). FastSAM was tried and rejected due to its low precision (0.36). The foot point is the bottom-centre of the box.

**Calibration (`src/autocalib.py`, `src/calibration.py`, `src/field.py`).** The sideline is largely not visible in many frames, so the landmarks
are the 5-yard lines crossed with the two hash-mark rows.
1. Top-hat paint mask, probabilistic Hough yard-line segments, coverage filter (≥0.55), merge near-duplicate lines.
2. Tick blobs along each line's direction, RANSAC rows of ticks.
3. Try every plausible pair of rows. Any two rows give a self-consistent fit, so pairs are ranked first by **"+" bar evidence** (the real
   hash rows carry a perpendicular bar at each yard-line crossing; sideline-tick rows do not), then by inliers.
4. Lines are numbered in 5-yd steps from their gaps. Accept with at least 8 correspondences and 75% inliers, **or** 6–7 correspondences if all
   agree, at least 3 lines are used and the '+' bar score is high. If the first numbering fails the test, a rescue
   numbering that rejects spurious lines (a projective model of the line spacing) is tried.
5. **Rotation fallback.** If the normal path fails, the dominant yard-line direction is estimated and the image is rotated so the lines are
   near-vertical (goal-line / corner views); only lines running over grass are kept, the hash-row slope limit is relaxed, and the fit is mapped back
   to the original pixels.
6. A coarse plausibility check rejects fits that put the image centre or bottom edge far outside the field.
7. The x offset is taken from the manually clicked landmarks, standing in for yard-number reading. This is an identified limitation of the current implementation

**Filters (`src/filters.py`).** Sideline filter (foot within 2 yd of a sideline) and a shape sanity filter (aspect ratio, edge fragments).

**Teams (`src/teams.py`).** Each box's pixels become a bag of colors in Lab (per-image k-means palette, lightness down-weighted). Turf is removed, histograms are compared with a Hellinger distance, and 2-means splits the players. Small outlier groups (referees) are peeled off as "other".

**Evaluation (`src/evaluate.py`).** Hungarian matching two ways: pixel-gated for precision/recall, and yard-gated (3 yd) for the success metric, with frame-level bootstrap and Wilson confidence intervals.

---

## Results

Success criteria: *all visible players detected and on the correct team*, and *90% of visible players within 3 yards*.
A player is a **success** if a detection is matched to them **within 3 yd on the field and on the right team**.
"Visible" means the label says the player's feet can be seen (hidden feet are guessed by the labeller and reported separately).

### End to end (`evaluate_pipeline.py`, no-filter run)

| Set | Role | Frames | Visible | **Visible success** | 95% CI (frame-bootstrap) |
|---|---|---|---|---|---|
| dev | tuned on | 10 | 171 | `band` 0.971 (166/171); `hybrid` 0.953 (163/171) | 0.946–0.994 (band) |
| test | tuned on after a first look | 10 | 159 | `band` 0.874 (139/159) | 0.648–0.994 |
| experiment 1 | blind run, then used to tune calibration | 10 | 185 | `band` 0.492 (91/185); `hybrid` 0.524 (97/185) | 0.243–0.758 (band) |
| experiment 2 | blind run, then used to tune calibration | 10 | 187 | `hybrid` 0.775 (145/187) **after** the changes | 0.655–0.889 |
| **final experiment** | blind run | 10 | 187 | **`band` 0.802 (150/187)**; `hybrid` 0.775 (145/187) | **0.608–0.943** (band); 0.581–0.921 (hybrid) |


### Final set in detail

| | `band` | `hybrid` |
|---|---|---|
| Visible success | 0.802 (150/187) | 0.775 (145/187) |
| Within 3 yd only | 0.818 | 0.818 |
| Team accuracy of found players | 0.971 | 0.947 |
| Frames with all visible players correct | 2/10 | 3/10 |
| False positives (pipeline) | 28 | 28 |

Of the 37 visible players not scored correct (`band`): 34 missed, 3 wrong team. Calibration accounts for a majority of misses:

| Frame | Calibration | Landmark error mean / max | Visible | Correct |
|---|---|---|---|---|
| 57993_000475 | bad fit | 14.81 / 41.69 yd | 17 | 1 |
| 57998_002181 | bad fit | 5.30 / 6.41 yd | 19 | 9 |
| other 8 frames | good | 0.22–0.29 / 0.28–0.33 yd | 151 | 140 |


### Calibration as its own experiment (`evaluate_calibration.py`)

Automatic yard-line + hash-row homography compared with the clicked landmarks (landmark error), and with manually clicked player feet
pushed through both homographies (player-foot error)

| Set | Calibration accepted | Actually correct | Landmark error, good fits |
|---|---|---|---|
| dev | 10/10 | 10/10 | 0.25 yd (worst 0.42) |
| test | 9/10 | 9/10 | 0.24 yd (worst 0.40) |
| experiment 1 | 7/10 (one of them silently wrong) | 6/10 | about 0.25 yd |
| experiment 2 | 10/10 | 10/10 | 0.26 yd (worst 0.39) |
| **final experiment** | **10/10** | **8/10** | 0.22–0.29 yd on the good frames |

Calibration changes made after experiments 1 and 2 (all in `src/autocalib.py`): rotation fallback for goal-line / corner
views, a 6-correspondence gate for 3-line frames, a rescue numbering rule, and a coarse plausibility check.

### Detection only (no calibration needed; `evaluate_detection.py`)

| Set | Config (YOLOv8m) | Precision | Recall | Success within 3 yd | Recall isolated / clustered | Recall visible / hidden feet |
|---|---|---|---|---|---|---|
| test | 2x2, conf 0.15 | 0.79 | 0.90 | 0.94 | 0.98 / 0.78 | 0.97 / 0.72 |
| experiment 1 | 2x2, conf 0.15 | 0.74 | 0.93 | 0.95 | 0.99 / 0.83 | 0.99 / 0.66 |
| experiment 2 | 2x2, conf 0.15 | 0.60 | 0.90 | 0.92 | 0.95 / 0.84 | 0.96 / 0.68 |
| **final experiment** | **2x2, conf 0.15** | 0.64 | **0.88** | **0.90** | 0.96 / 0.77 | 0.94 / 0.62 |


### Choices that were tested
| Change | Effect |
|---|---|
| YOLOv8s → YOLOv8m | dev visible success 0.953 → 0.971; recovers most of a dense offensive-line pile |
| 2x2 tiling, 25% overlap | recall 0.85 → 0.88–0.93 on frames not tuned on |
| Palette bag-of-colors team features | replaced a patch-median color feature; 192/192 matched players on the correct team on dev |
| Appearance filter (`--use-filter`) | slightly worse on dev (removed real players), so **off** |
| Turf removal: fixed hue band vs local hue vs hybrid | band best on dev; local worse everywhere; hybrid better on teal teams. Headline stayed `band`; `hybrid` is the pre-declared comparison |
| Calibration: '+'-bar row scoring | stopped hash rows being confused with sideline-tick rows |
| Calibration: rotation fallback | goal-line / corner frames with yard lines far from vertical now calibrate (Broncos goal-line frame; two experiment 2 frames) |
| Calibration: projective line numbering | tried as the primary rule; it broke two previously good frames, so it is now only a rescue when the original rule fails |

---

## Limitations and next steps

In order of impact:
1. **Calibration robustness.** 2 of 10 final frames got a confident wrong fit (14.8 and 5.3 yd mean landmark error) that nothing flags without labels, and these frames are the largest cause of lost players.
2. **Absolute x is not automatic.** Field x is relative to the leftmost detected yard line combined with the offset from the clicked landmarks. Introducing an image detector to read the yard numbers would remove that dependency.
3. **Teams.** `band` turf removal erases teal/cyan jerseys; `hybrid` is better on those but slightly worse on dev. Team accuracy ranged from 0.82 (experiment 2) to 0.97 (final set). Sometimes, referees inside the field are also given a team color and team assignment.
4. **Hidden feet in the pile.** Linemen with hidden feet are found less often (recall about 0.6–0.7) and need adjustment to be fully accounted for
5. **Small samples.** Only ten frames were used per set, so larger sample sizes would provide a more realistic adaptation estimate.