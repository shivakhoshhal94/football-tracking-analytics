# E07 — ByteTrack vs. BoT-SORT

We tested whether the BoT-SORT motion model improves player identity continuity and whether camera motion compensation adds a further benefit. All runs used the saved E06-A YOLO11s detections at 960, detector confidence 0.10 and NMS IoU 0.50. E07-A compares tracking implementations with GMC off. E07-B enables only sparse optical-flow GMC relative to E07-A.

## What changed

Ultralytics 8.4.227 ships BoT-SORT with match threshold 0.80, sparseOptFlow and ReID disabled. Both controlled BoT-SORT runs use match threshold 0.90. E07-A uses `gmc_method=none` and E07-B keeps the stock sparseOptFlow. The high/low/new thresholds are 0.25/0.10/0.25, the lost-track buffer is 30 frame updates and score fusion is enabled for all three configurations.

ByteTrack uses an XYAH Kalman state with center, aspect ratio, height and their velocities. BoT-SORT derives from ByteTrack and uses XYWH with width and height as separate states, so motion and uncertainty differ. Lost BoT-SORT tracks zero width and height velocities during prediction. ByteTrack zeros height velocity. With ReID disabled, both use IoU and confidence fusion for first-stage and unconfirmed association. Their inherited low-confidence association uses IoU alone at cost threshold 0.50. The unconfirmed assignment limit stays at 0.70. The proximity and appearance settings only gate the disabled appearance branch.

GMC estimates a partial affine transform from consecutive 1280×720 BGR frames. It finds grayscale corners at half resolution, tracks them with pyramidal Lucas–Kanade and fits the transform with RANSAC. The sparse flow implementation uses no detection mask. It rescales translation and applies the warp to predicted and unconfirmed track states before matching. The first frame uses the identity transform. The warp captures image motion and can be affected by foreground motion or cuts.

## Replay and scoring

We used the existing direct tracker replay, the same native `update(boxes, frame)` call used by E06, and fresh trackers per clip and trial. The cache preserves all 16,989 float32 detector rows across both clips, including people, sports balls and detections without IDs. Detection order and classes are retained. The MOT export uses detection coordinates and assigned person IDs. TrackEval scores only assigned people against player-only GT and aggregates with COMBINED_SEQ. Raw detector metrics are fixed by design. CLEAR precision and recall below describe assigned predictions.

All 1,010 frames decoded from the E06 staged videos matched the timestamp order and pixels of the original sequence frames. Both streams are 1280×720 at 25 FPS. Tracking uses original-image coordinates; the existing exporter applies the same one-based convention as E06. The ByteTrack gate matched assigned and blank IDs, matched MOT files byte for byte and reproduced every saved metric before either BoT-SORT variant ran. Repeated runs reproduced the first trial's predictions for all three trackers.

## Combined results

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps | IDs with gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E06-A | 70.44% | 86.31% | 89.73% | 76.71% | 78.89% | 63.02% | 92.20% | 94.72% | 13571 | 1148 | 756 | 57 | 108 | 88 | 8 | 27 | 16 |
| E07-A | 71.52% | 86.18% | 89.75% | 78.19% | 78.75% | 65.06% | 92.15% | 94.62% | 13556 | 1155 | 771 | 54 | 104 | 84 | 5 | 28 | 18 |
| E07-B | 73.37% | 87.30% | 89.64% | 79.56% | 79.56% | 67.76% | 91.83% | 96.12% | 13771 | 1225 | 556 | 38 | 103 | 81 | 4 | 24 | 15 |

Short IDs are present on at most five observed frames. A gap is an internal interruption between two observations of the same ID. IDs and gaps are counted separately by sequence before summing.

BoT-SORT without GMC gained 1.08 points HOTA, 1.48 points IDF1 and 2.04 points AssA over ByteTrack, with three fewer ID switches. Adding GMC gained another 1.85 points HOTA, 1.36 points IDF1 and 2.70 points AssA, with 16 fewer switches. Both steps improved these metrics on both clips. GMC increased update latency by about 19 ms per frame.

Without GMC, the first clip gained 0.55 points HOTA and the second gained 1.71. GMC added another 0.79 and 3.07 points, respectively. Relative to E07-A, GMC reduced CLEAR false negatives by 215 and added 70 false positives. Track gaps changed from 27 to 28 to 24 and short-lived IDs from eight to five to four. The ID-switch count fell on both clips at each step.

![E07 tracking scores and update latency](assets/sportsmot/e07_tracker_comparison.png)

## Per-sequence results

### v_ITo3sCnpw_k_c010

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps | IDs with gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E06-A | 71.19% | 86.68% | 88.86% | 78.45% | 78.35% | 64.80% | 92.17% | 95.06% | 7324 | 622 | 381 | 23 | 51 | 45 | 4 | 9 | 6 |
| E07-A | 71.74% | 86.50% | 88.88% | 79.47% | 78.17% | 65.94% | 92.12% | 94.89% | 7311 | 625 | 394 | 21 | 49 | 42 | 1 | 8 | 5 |
| E07-B | 72.53% | 87.40% | 88.78% | 80.55% | 78.78% | 66.87% | 92.02% | 95.96% | 7394 | 641 | 311 | 19 | 50 | 40 | 1 | 12 | 7 |

### v_2QhNRucNC7E_c017

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps | IDs with gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E06-A | 69.50% | 85.88% | 90.76% | 74.68% | 79.58% | 60.78% | 92.23% | 94.34% | 6247 | 526 | 375 | 34 | 57 | 43 | 4 | 18 | 10 |
| E07-A | 71.21% | 85.80% | 90.76% | 76.70% | 79.50% | 63.86% | 92.18% | 94.31% | 6245 | 530 | 377 | 33 | 55 | 42 | 4 | 20 | 13 |
| E07-B | 74.28% | 87.19% | 90.64% | 78.41% | 80.52% | 68.59% | 91.61% | 96.30% | 6377 | 584 | 245 | 19 | 53 | 41 | 3 | 12 | 8 |

## Ground-truth case review

We matched predictions independently at IoU ≥ 0.50 and compared the IDs assigned to the same annotated player at two frames. These are local identity checks. TrackEval's sequence-level identity and CLEAR scores use their own matching rules.

- During a player crossing on `v_2QhNRucNC7E_c017`, frames 234–236, GT player 5 passed in front of another player and both trackers missed a match at frame 235. E07-A kept ID 89 across the gap, while ByteTrack changed from 91 to 19. For the other player in the overlap, GT 18 across frames 233–235, E07-A changed from 19 to 89 while ByteTrack kept ID 19.
- During the fast pan on the same clip, frames 379–380, E07-B kept GT player 2 on ID 103 while E07-A changed from 86 to 206. The estimated frame translation was 43.7 px. Nearby, across frames 382–384, E07-B changed GT player 0 from ID 215 to 220 while E07-A kept ID 191. Both variants lacked a match at frame 383.

| Case | Sequence | Frames | GT ID | Predicted IDs | GMC translation px | Other GT IoU |
|---|---:|---:|---:|---:|---:|---:|
| E07-A_recovery | v_ITo3sCnpw_k_c010 | 36–37 | 8 | E06-A 6→10, E07-A 6→6 | 16.1 | 0.00 |
| E07-A_failure_gap | v_2QhNRucNC7E_c017 | 233–235 | 18 | E06-A 19→19, E07-A 19→89 | 2.7 | 0.47 |
| E07-A_recovery_gap | v_2QhNRucNC7E_c017 | 234–236 | 5 | E06-A 91→19, E07-A 89→89 | 2.4 | 0.43 |
| E07-B_recovery | v_2QhNRucNC7E_c017 | 379–380 | 2 | E07-A 86→206, E07-B 103→103 | 43.7 | 0.04 |
| E07-B_failure_gap | v_2QhNRucNC7E_c017 | 382–384 | 0 | E07-A 191→191, E07-B 215→220 | 42.0 | 0.00 |

Private overlays are in `outputs/sportsmot/e07_tracker/scored/`. The case selection looks for changes in identity continuity across adjacent observations or brief gaps. Large translation and GT-box overlap help find examples for review. They do not establish the cause of an identity error.

## CPU timing

Each tracker processed both clips twice, with the configuration order reversed on the second pass. Timing covers native tracker update, including GMC when enabled. Frame decoding, cache construction, export and scoring are outside the timed interval. The light GMC warp capture is inside the update call. Tracker-only throughput divides frames by summed update time and has a different scope from the earlier end-to-end inference measurements.

| Scope | Run | Trial | Median ms | P95 ms | Mean ms | Tracker-only FPS |
|---|---:|---:|---:|---:|---:|---:|
| combined | E06-A | 1 | 4.27 | 5.75 | 4.35 | 229.79 |
| combined | E06-A | 2 | 4.37 | 5.91 | 4.48 | 223.21 |
| combined | E07-A | 1 | 4.35 | 6.14 | 4.51 | 221.94 |
| combined | E07-A | 2 | 4.38 | 5.94 | 4.48 | 222.98 |
| combined | E07-B | 1 | 23.69 | 27.85 | 24.06 | 41.56 |
| combined | E07-B | 2 | 22.98 | 28.14 | 23.49 | 42.58 |
| v_ITo3sCnpw_k_c010 | E06-A | 1 | 4.22 | 5.60 | 4.26 | 234.58 |
| v_ITo3sCnpw_k_c010 | E06-A | 2 | 4.21 | 5.38 | 4.24 | 235.81 |
| v_ITo3sCnpw_k_c010 | E07-A | 1 | 4.20 | 5.77 | 4.27 | 233.93 |
| v_ITo3sCnpw_k_c010 | E07-A | 2 | 4.25 | 5.69 | 4.33 | 230.81 |
| v_ITo3sCnpw_k_c010 | E07-B | 1 | 23.33 | 27.03 | 23.70 | 42.19 |
| v_ITo3sCnpw_k_c010 | E07-B | 2 | 22.71 | 28.39 | 23.34 | 42.85 |
| v_2QhNRucNC7E_c017 | E06-A | 1 | 4.35 | 5.79 | 4.46 | 224.10 |
| v_2QhNRucNC7E_c017 | E06-A | 2 | 4.67 | 6.61 | 4.78 | 209.30 |
| v_2QhNRucNC7E_c017 | E07-A | 1 | 4.57 | 7.17 | 4.79 | 208.64 |
| v_2QhNRucNC7E_c017 | E07-A | 2 | 4.51 | 6.27 | 4.67 | 213.95 |
| v_2QhNRucNC7E_c017 | E07-B | 1 | 24.06 | 28.74 | 24.50 | 40.81 |
| v_2QhNRucNC7E_c017 | E07-B | 2 | 23.31 | 27.79 | 23.67 | 42.24 |

The mean update cost for E07-B exceeded E07-A by 19.55 and 19.00 ms per frame in the two trials. These differences estimate the incremental cost of enabling GMC, including the resulting changes in tracker state.

Carry E07-B forward for accuracy-oriented offline development. E07-A keeps the lower tracker cost and still improves identity scores on both clips.

Both clips are development data. The player-only protocol offers no ball-tracking accuracy measure. These experiments isolate the installed implementation and fixed matcher settings on this detector cache.

## Reproduce

Run from the project directory with the existing E06-A caches and staged videos, the source frames, Ultralytics 8.4.227 and TrackEval 1.3.0. The commands use the two existing Windows temporary environments. Both supplied OpenCV 5.1.0 and NumPy 2.5.5 for the measured runs. OpenCV reported one thread. Use an unused output path.

```powershell
$baseline = Join-Path $env:TEMP 'soccer-baseline-review-venv\Scripts\python.exe'
$trackeval = Join-Path $env:TEMP 'soccer-trackeval-1-3\Scripts\python.exe'
$work = 'outputs/sportsmot/e07_tracker_repeat'
$env:PYTHONPATH = Join-Path (Split-Path (Split-Path $trackeval)) 'Lib\site-packages'
$env:YOLO_AUTOINSTALL = 'false'
& $baseline tracker_comparison.py $work
if ($LASTEXITCODE -eq 0) { & $trackeval review_tracker_comparison.py $work }
```

[Machine-readable results](assets/sportsmot/e07_tracker_comparison.json) include the complete resolved tracker configs, case coordinates by sequence and frame, and the two timing trials.
