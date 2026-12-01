# Development log

Chronological notes kept while building and fixing the pipeline (moved out of the README). The README describes the final state; this file explains why each rule exists.


## Setup
1. Install PyTorch for your hardware (CUDA build for an NVIDIA GPU, else CPU): https://pytorch.org/get-started/locally/
2. `pip install -r requirements.txt`
3. `python scripts/check_device.py`   # confirms cuda vs cpu
4. Put the Kaggle data in `data/` (train/*.mp4, train_labels.csv, train_player_tracking.csv, train_baseline_video_metadata.csv)
5. `python scripts/inspect_dataset.py --data data`   # verify columns (is there a team column?)

## Device
Every script takes `--device auto|cuda|cuda:0|cpu`. `auto` uses CUDA if present, else CPU.

## M1 quick test (works on any image, e.g. your sample frame)
`python scripts/run_detection.py --image sample.png --device auto`
Model weights (yolov8s.pt, FastSAM-s.pt) download automatically on first run.
On a fast GPU try yolov8x.pt / FastSAM-x.pt by editing the defaults in src/detection.py.

## Dataset notes: sideline frames (NFL-ID extracted frames)
- Frames are named `{game}_{play}_{Sideline|Endzone}_{frame}.png`; put them in `data/frames/`.
- Ground-truth CSVs are optional. Without them detection still runs; end-to-end scoring then needs
  hand-labeled field positions (see calibration plan below).
- Small players: try `--tiles 2 2` and compare against `--tiles 1 1`.
- FastSAM also segments yard numbers/logo on this view: compare against YOLO and try `--text-prompt "a football player"`.

## Calibration plan for this camera view (M2/M4)
Sidelines are NOT visible, so landmarks are: 5-yard lines (near-vertical in the image) x the two hash-mark rows
(near-horizontal), plus yard numbers to anchor absolute yardage. Field coords in yards: x 0-120 (end zones
included), y 0-53.33; hash rows at y = 23.58 and 29.75.

## Workflow with images only (no tracking/metadata)
1. `python scripts/select_frames.py --root data/frames --out data/selected --view Sideline`  (one frame per play; `--frame 1` default)
2. `python scripts/inspect_dataset.py --frames data/frames`   (sanity check; CSV sections will say "not found", that's fine)
3. `python scripts/label_tool.py --images data/selected --out data/labels`  (hand-label landmarks + player feet; see the docstring)
4. `python scripts/run_detection.py --image data/selected/<file>.png --tiles 2 2`

Hand-label ground truth = clicked player feet projected through the clicked-landmark homography. It is a reference, not
independent truth: it shares the flat-field assumption, and its own error is reported at save time (calibration error, yards).
Local coordinates: x = yards from midfield (right positive), y = yards from the near sideline.

## Scoring detection (oracle calibration)
`python scripts/evaluate_detection.py --configs yolo:1x1 yolo:2x2 fastsam:2x2 --device auto`
- Matches detected foot points to your labeled feet (Hungarian, gated by box height), projects detections through YOUR
  manual homography, and reports precision/recall, yard error, recall for isolated vs clustered players, and
  recall/error for visible vs ESTIMATED (hidden) feet. `--configs oracle` is a harness self-test (should be perfect).
- Flag hidden-feet guesses in the labeler: press `e` before clicking, or right-click an existing player; reopen a frame with
  `python scripts/label_tool.py --edit --only 57584_000336`.
- Outputs in `outputs/eval/`: summary.csv, per_player.csv, per-image overlays (green = matched, red = false positive,
  orange = missed) and field diagrams comparing detections with your labels.

## M3/M4/M5 (team variants, automatic calibration, end-to-end)
Run in this order (all take --device auto|cuda|cpu where models are involved):
1. `python scripts/evaluate_calibration.py --save-overlays`   auto yard-line/hash-row calibration vs your manual landmarks
   (overlays in outputs/calib/: cyan = predicted yard lines, magenta = hash rows, green dots = inlier correspondences).
2. `python scripts/evaluate_teams.py --config yolo:2x2:0.15 --dump-crops`   compares team-color variants on the SAME detections.
   NOTE: this scores only detections matched to a labeled player (optimistic). The pipeline script below is the honest number.
3. `python scripts/evaluate_pipeline.py --config yolo:2x2:0.15 --device auto`   full pipeline, with and without the
   false-positive filter (src/filters.py: off_field / tick / number rules), proposal criteria reported.
Auto calibration is RELATIVE in x (origin = leftmost detected yard line); the x offset is taken from your manual landmarks.
Team clusters are unnamed (offense vs defense is not decided automatically yet).

## Pile detection fix (O-line / QB missed, duplicate boxes)
- Default detector weights are now `yolov8m.pt` (recovers most of a dense offensive-line pile that `yolov8s` missed; ~2.5x slower than `s` on CPU, ~2.5x faster than `x`).
- New fragment suppression (`--frag-contain 0.5`, `1.0` = off): a box much smaller (<=0.6x area) than a neighbour and >=50% inside it is dropped.
- Re-run: `python scripts/evaluate_pipeline.py --config yolo:2x2:0.15 --yolo-weights yolov8m.pt --device auto`

## Calibration fix after the held-out test (3/10 failed)
- `dedupe_lines`: near-duplicate detections of one yard line (same x at mid-height, <30 px) are merged. Spurious extra lines
  through a player pile had collapsed the yard-line spacing estimate and made every hash-row pair look implausible (Lions frame).
- `find_yard_lines` accepts lines up to 55 deg from vertical (was 40) for steep camera angles (Steelers frame).
- Frames with <3 usable yard lines (goal line + end zone, Cowboys frame) still fail on purpose; they count as misses.
- Because these fixes came from looking at the test frames, that test set is now a second dev set. Report the final
  number on a fresh sample (`select_frames.py --sample 10 --seed 2 --exclude-from` both earlier folders).

## Team colour fix (teal jerseys) + shadow duplicate
- `teams.box_pixels_lab`: turf is now "hue within 18 (OpenCV units) of the LOCAL turf hue" instead of a fixed 25-100 band, which
  also erased teal/cyan jerseys (Panthers, Dolphins, Jaguars...). Isolated players with long shadows were being grouped with the teal team.
- `detection.suppress_fragments`: also drops a weak duplicate (<=0.7x area, >=55% inside, score <=0.6x) of a much more confident box (shadows).

## Hash-row selection by '+' bars (Steelers frame)
- With 4 candidate tick rows, any two rows give a self-consistent homography, so inlier counts could not tell the real hash rows
  from a dashed sideline-tick row (57682: 1.4 yd landmark error, 6 missed + 6 false positives).
- `autocalib.cross_score`: the real hash rows carry a '+' bar at each yard-line crossing (paint on both sides of the line along the
  row). Row pairs are now ranked by the summed cross score first, then inliers, then tick count (`info["cross_sum"]`).
- Known limitation: a referee standing inside the field (e.g. Falcons/Cardinals frame) gets a team colour; neither colour distance
  nor field position separates him from real players without also removing real ones. Counted as a false positive.
