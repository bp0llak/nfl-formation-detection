# Pre-snap image -> 2D field diagram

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
3. `python scripts/label_tool.py --images data/selected --out data/labels`  (hand-label landmarks + player feet;
  o/d/x = offense/defense/neither side
  e = visible/estimation foot position toggle
  s = save
  u = undo)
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
