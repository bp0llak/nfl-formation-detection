# Final held-out results

This file reports the **final evaluation set** (10 frames, `data/final_frames`, labels in `data/final_labels`).
The code was only edited before this set was run, and no threshold or script was changed after seeing the numbers. Calibration "successes" that are actually wrong are reported as failures below.

## 1. Headline

| Setting | Visible-player success (found within 3 yd AND right team) | 95% CI (frame bootstrap) | Within 3 yd only | Team accuracy of found players |
|---|---|---|---|---|
| **`--turf-mode band` (pre-declared headline)** | **0.802 (150/187)** | **0.608 – 0.943** | 0.818 | 0.971 |
| `--turf-mode hybrid` (pre-declared comparison) | 0.775 (145/187) | 0.581 – 0.921 | 0.818 | 0.947 |

Visible-player success was identified as **0.80 (95% CI about 0.61–0.94)**. The proposal's target was 90% of visible players within 3 yd and on the correct team, so the measured value is below it but is likely to change with larger datasets introduced for experimentation.

## 2. Origin of Loss

Of the 37 visible players not scored correct (band): **34 were missed, 3 had the wrong team.** Calibration alone explains most of the misses:

| Frame | Calibration | Landmark error (mean / max) | Visible players | Correct (band) |
|---|---|---|---|---|
| 57993_000475 | **silent bad fit** | **14.81 / 41.69 yd** | 17 | 1 |
| 57998_002181 | **silent bad fit** | **5.30 / 6.41 yd** | 19 | 9 |
| the other 8 frames | good | 0.22–0.29 / 0.28–0.33 yd | 151 | 140 |

- The automatic calibration reported success on all 10 frames and the pipeline printed "auto calibration succeeded on all 10 images", but when compared against the hand-labelled landmarks, 2 of 10 fits were wrong (calibration check: `results/final_calibration.csv`). Real calibration success is therefore 8/10, not 10/10.
- Those two frames cost 26 of the 37 lost players (16 + 10 missed because the field grid is in the wrong place; 17 + 10 false positives also appear due to out-of-bounds false positives). The remaining losses are 11 missed and 3 wrong-team players spread over the other 8 frames.
- On the 8 correctly calibrated frames the same numbers are 140/151 = 0.927 (band) and 135/151 = 0.894 (hybrid). This points to the calibration being the largest part of our loss in these image tests.
- The cause of the two bad fits is most likely due to the inability of the program to determine enough yard-markings near either endzone . The lines are numbered consistently but placed wrongly and often exceed the dimensions of the field itself.

## 3. Detection

| Config | Recall | Within 3 yd | Precision | Recall (visible feet) | Recall (clustered) | Mean error |
|---|---|---|---|---|---|---|
| 1x1, conf 0.25 | 0.80 | 0.80 | 0.78 | 0.91 | 0.57 | 0.55 yd |
| **2x2, conf 0.15** | **0.88** | **0.90** | 0.64 | **0.94** | 0.77 | 0.53 yd |

Detection-only precision is low (0.64; 116 false positives) because the low confidence also picks up sideline people. In the full pipeline the sideline filter removes most of them: 28 false positives remain over 10 frames, 27 of which are on the two poorly calibrated frames. Detection recall and within-3-yd (0.88, 0.90) are in line with the earlier sets (test 0.90–0.93).

## 4. Team assignment

Team accuracy of the players that were found: **0.971 (band)** and **0.947 (hybrid)**. This is higher than on the earlier experiment2 set (about 0.82), so team accuracy varies a lot between frames and games (jersey colors, turf color), but has the current capability of identifying high percentages of players on the field.

## 6. Limitations

1. **Calibration robustness.** 2 of 10 held-out frames received a confident but wrong calibration, and the system did not fail. Earlier sets showed the same kind of silent error in their own results (57790_002792 at 30 yd on fresh 1; 57787 on fresh 1). This is the largest cause of lost players, so a label-free check that detects wrong fits (for example comparing the fitted field against where detected players and field edges fall) is future work.
2. **Absolute field position** still needs the clicked yard-number landmarks as an anchor; only relative positions are automatic.
3. **Small sample.** 10 frames per set, so intervals are wide (about ±0.15–0.2).
4. **Hidden-feet linemen** are detected less well (recall on estimated feet 0.62).

## 7. Files

| File | Contents |
|---|---|
| `results/final_calibration.csv` | per-frame calibration table (with the two bad fits flagged) |
| `results/final_per_image.csv` | per-frame visible / missed / wrong-team / false-positive counts, band and hybrid |
| `outputs/final/*` | raw outputs: summary.csv, per_player.csv, false_positives.csv, overlays |