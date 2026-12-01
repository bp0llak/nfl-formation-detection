# Pre-snap sideline image → 2D field diagram

Takes a single pre-snap **sideline** broadcast frame of an NFL play, finds every player, places each on a flat
bird's-eye diagram of the field (yards), and splits the players into the two teams.

```
frame ──► player detection ──► foot point ──► homography (image → field) ──► diagram (x, y in yards)
          (YOLOv8, tiled)      (bottom-centre   from yard lines + hash rows       + team colour clusters
                                of each box)    (automatic, see Limitations)
```

**Status** Detection works well and generalises (0.95 of players within 3 yd on frames it was not tuned
on). Team assignment is good on most frames. **Automatic calibration does not yet generalise**: on a fresh set it failed or
was wrong on 4 of 10 frames, which caps the end-to-end score at **0.49** visible-player success (95% frame-bootstrap CI
0.24–0.76) against the proposal's 90% target. The numbers, how they were produced, and what is wrong are all below; nothing
reported as "fresh" was tuned on.

---

## 1. Contents
[Results](#2-results) · [Setup](#3-setup) · [Data](#4-data) · [Running it](#5-running-it) · [How it works](#6-how-it-works) ·
[Evaluation protocol](#7-evaluation-protocol) · [Limitations and next steps](#8-limitations-and-next-steps) ·
[Repository layout](#9-repository-layout)

---

## 2. Results

Success criteria: *all visible players detected and on the correct team*, and *90% of visible players within
3 yards*. A player counts as a **success** if a detection is matched to them (Hungarian matching) **within 3 yd on the field
and on the right team**. "Visible" means the label says the player's feet can be seen (hidden feet are guessed by the labeller
and reported separately). Teams are scored up to a permutation (the clusters are unnamed).

### 2.1 End to end (`evaluate_pipeline.py`, no-filter run, `--turf-mode band`)

| Set | Role | Frames | Visible players | **Visible success** | 95% CI (frame-bootstrap) | Within 3 yd only | Frames with *all* visible correct | False positives | Team accuracy |
|---|---|---|---|---|---|---|---|---|---|
| dev | tuned on | 10 | 171 | 0.971 (166/171) | 0.946–0.994 | 0.982 | 6/10 | 4 | 0.986 |
| test | tuned on after a first look | 10 | 159 | 0.874 (139/159) | 0.648–0.994 | 0.893 | 7/10 | 2 | 0.962 |
| **fresh** | **blind run** | 10 | 185 | **0.492 (91/185)** | **0.243–0.758** | 0.568 | **1/10** | 4 | 0.878 |

`--turf-mode hybrid` on the fresh set (pre-declared comparison): **0.524 (97/185)**, CI 0.258–0.807, team accuracy 0.935.
Dev and test numbers are optimistic because the code was fitted to those frames. **The fresh row is the generalisation result.**
All 30 frames pooled (band) give 396/515 = 0.769, but pooling mixes tuned and untuned data, so quote the fresh row.

Per-frame tables: `results/per_image_*.csv`. Summary: `results/summary.csv`.

### 2.2 Where the fresh-set failures come from (185 visible players, 94 not counted as successes)

| Cause | Players | Share of all visible players |
|---|---|---|
| Calibration failed or wrong (4 of 10 frames) | 77 | 42% |
| Wrong team (`band`; `hybrid`: 8) | 14 | 8% |
| Missed in detection | 3 | 2% |

On the 6 frames that did calibrate properly, `band` scores 91/108 = 0.843 and `hybrid` 97/108 = 0.898. This is a
**post-hoc subset**, shown only to locate the loss. It is not a result: dropping the failed frames is selecting after the fact.

### 2.3 Calibration as its own experiment (`evaluate_calibration.py`)

Automatic yard-line + hash-row homography compared with the clicked landmarks (landmark error), and by pushing the manually
clicked player feet through both homographies (player-foot error). Field x is *relative* (see Limitations).

| Set | Auto-calibrated | Landmark error, mean (worst frame max) | Player-foot error, mean (worst) | Notes |
|---|---|---|---|---|
| dev | 10/10 | 0.25 yd (0.42) | 0.41 yd (1.61) | |
| test | 9/10 | 0.24 yd (0.40) | 0.39 yd (2.42) | `57700`: goal line + end zone, only 2 yard lines, fails by design |
| fresh | 7/10 | 4.56 yd (30.88) | 4.68 yd (31.13) | 3 fail loudly; `57790_002792` is accepted with a **30 yd error** (silent). The 6 good fits average about 0.25 yd |

When calibration works, the error is about a quarter-yard on landmarks and about 0.4 yd on players, well inside 3 yd.
The problem is how often it works and that a bad fit is not always detected. Table: `results/calibration.csv`.
The three loud failures: `57784` (no hash-row pair fits), `57786` (only 3 yard lines = 6 correspondences, below the minimum
of 8, although all 6 agree), `57787` (5 of 16 correspondences agree).

### 2.4 Detection only (no calibration needed; `evaluate_detection.py`, using the labels' own homography)

| Set | Config (YOLOv8m) | Precision | Recall | Success within 3 yd | Recall isolated / clustered | Recall visible / hidden feet | FPs |
|---|---|---|---|---|---|---|---|
| test | 1x1, conf 0.25 | 0.87 | 0.85 | 0.87 | 0.99 / 0.66 | 0.97 / 0.57 | 28 |
| test | 2x2, conf 0.15 | 0.79 | 0.90 | 0.94 | 0.98 / 0.78 | 0.97 / 0.72 | 54 |
| fresh | 1x1, conf 0.25 | 0.83 | 0.87 | 0.88 | 0.96 / 0.71 | 0.96 / 0.46 | 40 |
| fresh | 2x2, conf 0.15 | 0.74 | 0.93 | **0.95** | 0.99 / 0.83 | 0.99 / 0.66 | 74 |

Tiling (2x2) trades precision for recall. In the full pipeline most of its extra false positives (sideline staff, shadows,
fragments) are removed by the sideline, sanity and fragment filters, leaving 2–4 false positives per set. Hidden-feet players
(mostly linemen in the pile) are found less often (recall 0.66) and are not part of the headline metric.
Table: `results/detection_only.csv`.

### 2.5 Choices that were tested
| Change | Effect |
|---|---|
| YOLOv8s → YOLOv8m | dev visible success 0.953 → 0.971; recovers most of a dense offensive-line pile that `s` missed. `x` adds one more box and is about 2.5x slower |
| 2x2 tiling, 25% overlap | recall 0.85 → 0.90–0.93 on frames not tuned on |
| Palette bag-of-colours team features | replaced a patch-median colour feature; 192/192 matched players on the correct team on dev |
| Appearance filter (`--use-filter`) | slightly worse on dev (removed real players), so **off** |
| Turf removal: fixed hue band vs local hue vs hybrid | band best on dev; local worse everywhere; hybrid (band capped below teal) better on teal teams (team accuracy 0.935 vs 0.878 on fresh). The headline stayed `band` because it was frozen before the fresh run |

---

## 3. Setup

1. Install PyTorch for your hardware (CUDA build for an NVIDIA GPU, else CPU): https://pytorch.org/get-started/locally/
2. `pip install -r requirements.txt`
3. `python scripts/check_device.py` prints whether it will use `cuda` or `cpu`.

Every model script takes `--device auto|cuda|cuda:0|cpu` (`auto` = CUDA if available, else CPU). YOLO weights download
automatically on first use. No GPU is required; YOLOv8m with 2x2 tiles on a CPU takes on the order of several seconds per
frame. Developed on Python 3.13.

---

## 4. Data

**Source.** Sideline frames from the Kaggle dataset *NFL-ID: Extracted Frames From Train Videos* (frames extracted from the NFL
impact-detection competition videos). Only the extracted frames were available, with **no tracking data and no metadata**, so
all ground truth was **hand-labelled** with `scripts/label_tool.py`.

**Licence / redistribution.** The frames are broadcast-video stills released through a Kaggle competition. I could not confirm
that they may be redistributed, so **the frames are not committed**. Download them from the dataset page and place them as
below. `data/manifest.csv` lists the exact 30 frames used (set, filename).

**Frames used.** One pre-snap frame per play, named `{game}_{play}_Sideline_001.png`, 30 plays in three sets (dev / test /
fresh). They were picked by hand (first frame of plays not used in an earlier set), not by a random draw.

**Labels (committed).** For every frame, a file with the clicked field landmarks (yard line + hash row, with the landmark's
identity typed in), which define that frame's reference homography, and the clicked player feet with team and whether the feet are
visible or estimated. Reference positions are *projected clicked feet*: they share the flat-field assumption with the pipeline,
and the tool reports its own calibration error when saving. Treat them as a reference, not independent survey truth.

**Expected local layout** (names as used in the commands below):
```
data/
  used_frames/selected/            dev frames          data/labels/             dev labels
  used_frames/test_frames/         test frames         data/test_labels/        test labels
  experiment_frames/               fresh frames        data/experiment_labels/  fresh labels
```

---

## 5. Running it

### 5.1 Quick look at one image (no labels needed)
```
python scripts/run_detection.py --image data/used_frames/selected/57584_000336_Sideline_001.png --tiles 2 2 --device auto
```
Draws detections on the frame. Works on any broadcast frame.

### 5.2 Label your own frames
```
python scripts/label_tool.py --images data/<frames> --out data/<labels> [--scale 1.25] [--edit] [--only <text>]
```
Click landmarks, type each landmark's identity in the window, then click each player's feet. Press `e` before clicking (or
right-click an existing player) to flag a guessed, hidden-feet position.

### 5.3 Reproduce the reported results (frozen settings)
Run from the repository root; use one of the three frame/label pairs from section 4.
```
# calibration experiment
python scripts/evaluate_calibration.py --labels data/experiment_labels --images data/experiment_frames --save-overlays --out outputs/experiment_calibration

# detection only
python scripts/evaluate_detection.py --labels data/experiment_labels --images data/experiment_frames --configs yolo:1x1:0.25 yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --out outputs/experiment_detection

# end to end (headline: --turf-mode band; pre-declared comparison: --turf-mode hybrid)
python scripts/evaluate_pipeline.py --labels data/experiment_labels --images data/experiment_frames --config yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --turf-mode band --out outputs/experiment_band
python scripts/evaluate_pipeline.py --labels data/experiment_labels --images data/experiment_frames --config yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto --turf-mode hybrid --out outputs/experiment_hybrid
```
**Pass `--turf-mode` explicitly:** the code default is `hybrid`, while the frozen headline used `band`.
For dev use `data/selected` + `data/labels`, for test use `data/test_frames` + `data/test_labels`.
`evaluate_teams.py` is an optional diagnostic that scores matched detections only, so it is optimistic; the pipeline script
gives the honest team number.

Outputs (git-ignored, written under `outputs/`): console tables, `summary.csv`, per-player CSVs, per-image overlays (green =
matched, red = false positive, orange = missed) and `*_pipeline.png` bird's-eye diagrams.

---

## 6. How it works

**Detection (`src/detection.py`).** YOLOv8 person detector on the field region, run on 2x2 overlapping tiles (25%) because
players are small, merged with NMS (IoU 0.5, containment 0.8). A fragment rule then drops a box that is at most 0.6x the area of a
neighbour and at least 50% inside it, and a weak-duplicate rule drops a low-score box inside a much more confident one (shadows).
FastSAM was tried and rejected (precision 0.36). The **foot point** is the bottom-centre of the box.

**Calibration (`src/autocalib.py`, `src/calibration.py`, `src/field.py`).** The sideline is not visible in these frames, so the
landmarks are the 5-yard lines (near-vertical) crossed with the two hash-mark rows (near-horizontal). Field coordinates are in
yards (hash rows at y = 23.58 and 29.75, field width 53.33).
1. Top-hat paint mask, probabilistic Hough yard-line segments, coverage filter (≥0.55), merge near-duplicate lines.
2. Tick blobs along each line's direction, RANSAC rows of ticks.
3. Try every plausible pair of rows. Any two rows give a self-consistent fit, so pairs are ranked first by **"+" bar evidence**
   (the real hash rows carry a perpendicular bar at each yard-line crossing; sideline-tick rows do not), then by inliers.
4. Accept only with at least 8 correspondences and at least 75% inliers; otherwise fail loudly.
5. The **x offset** is taken from the manually clicked landmarks, standing in for yard-number reading (see Limitations).

**Filters (`src/filters.py`).** Sideline filter (foot within 2 yd of a sideline) and a shape sanity filter (aspect ratio, edge
fragments). An appearance filter exists but is off by default.

**Teams (`src/teams.py`).** Each box's pixels become a bag of colours in Lab (per-image k-means palette, lightness down-weighted).
Turf is removed (hue test plus local turf ring), histograms are compared with a Hellinger distance, and 2-means splits the
players. Small outlier groups (referees) are peeled off as "other". Clusters are unnamed (offense vs defense is not decided).

**Evaluation (`src/evaluate.py`).** Hungarian matching two ways: pixel-gated for precision/recall, and yard-gated (3 yd) for the
success metric, with frame-level bootstrap and Wilson confidence intervals.

---

## 7. Evaluation protocol

The first 10 frames were used while building, so they overstate quality. A second 10 started as a held-out test, but fixes were
then made after looking at its failures, so it became a second tuning set. The third set was run **once** with the code frozen
(see `FROZEN.md`) and is the generalisation number. Calibration failures count as misses. The frames were hand-picked, not
randomly drawn, and ten frames give wide intervals (0.24–0.76), so the fresh result is indicative, not precise. Any further
change needs a new untouched set before a new headline number is claimed.

---

## 8. Limitations and next steps

In order of impact on the score:
1. **Calibration robustness** (42% of fresh-set players lost). Failures come from too few yard lines in view (goal line, end
   zone, 3-line frames), ambiguous tick rows, and one **silent** wrong fit (30 yd error) that nothing flags without labels. Next:
   a label-free plausibility check (for example, most detections landing outside the field means the fit is wrong), accepting
   the 3-line case when all correspondences agree, and a better acceptance rule.
2. **Absolute x is not automatic.** Field x is relative to the leftmost detected yard line; the offset comes from the clicked
   landmarks. Reading the yard numbers would remove that dependency.
3. **Teams.** `band` turf removal erases teal/cyan jerseys; `hybrid` is better on those but was slightly worse on dev. A referee
   standing inside the field is given a team colour (neither colour distance nor field position separates him from players
   without also removing real players). Offense vs defense is not named.
4. **Hidden feet in the pile.** Linemen with hidden feet are found less often (recall about 0.66) and their foot positions are
   estimates; they are not in the headline metric.
5. **Flat-field assumption and the box foot.** The position error stays around 0.4–0.6 yd even with a good calibration.
6. **Scope.** Sideline view only; end-zone and other angles (the proposal's stretch goal) are untested.

---

## 9. Repository layout
```
README.md          this file                    FROZEN.md       frozen settings and protocol
requirements.txt   dependencies                 .gitignore
src/               library code
  device.py        cuda/cpu selection           data_loader.py  frame/CSV parsing
  detection.py     YOLO/FastSAM, tiling, NMS, fragment rules
  field.py         field geometry               labeling.py     landmark parsing for the label tool
  calibration.py   homography fit/project/error autocalib.py    automatic yard-line + hash-row calibration
  teams.py         colour features and clustering
  filters.py       sideline/sanity/appearance filters
  evaluate.py      matching and metrics         render.py       bird's-eye diagrams
scripts/           command-line tools (section 5)
results/           committed result tables (CSV)
data/manifest.csv  list of the 30 frames used;  data/*labels/  hand labels (committed)
docs/DEVLOG.md    development notes: why each rule exists
```
