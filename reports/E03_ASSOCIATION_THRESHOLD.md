# E03 — Association threshold optimization

## Hypothesis and controls

A higher first-stage cost limit can keep tracks linked when overlap or detector confidence drops. It can also admit incorrect matches. We compared 0.60, 0.70 and 0.90 with the E01 limit of 0.80. All runs used the two existing SportsMOT football validation sequences and the same E01 YOLO11n detections. Image size was 640, detector confidence 0.10, NMS IoU 0.50, track high/low thresholds 0.25/0.10, new-track threshold 0.25, track buffer 30, and score fusion enabled. Each run started with a fresh tracker.

## What the setting changes

In the installed Ultralytics 8.4.227 horizontal-box path, IoU distance is `1 - IoU`. With score fusion enabled, ByteTrack converts this to `1 - IoU × detection_confidence`. First-stage LAPJV receives `match_thresh` as its cost limit and permits unmatched rows and columns. The limit applies to the global assignment, so a candidate below the limit is eligible and may lose to another pairing. A larger limit is more permissive. For example, at confidence 0.50, the pairwise limit 0.80 corresponds to IoU 0.40, while 0.90 corresponds to IoU 0.20.

The second stage still uses IoU-only cost with its fixed 0.50 limit. Unconfirmed-track matching still uses fused cost with its fixed 0.70 limit. Changing the first stage can change which tracks and detections reach those stages. The limit does not directly set either of their thresholds or the threshold for starting new tracks.

Both replayed E01 runs reproduced every assigned and blank ID, the MOT predictions byte for byte, and the saved TrackEval metrics. No detector inference was needed. Scoring used the existing player-only TrackEval 1.3.0 adapter. Combined metrics come from `COMBINED_SEQ`.

## Results

Scores through recall are percentages. Counts and tracker measurements use their own units. Short IDs appear on at most five observed frames. An internal gap is at least one missing frame between observations of the same ID. Combined track counts sum the per-sequence counts.

| Run | Cost limit | HOTA | MOTA | IDF1 | MOTP | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | Person IDs | Short IDs | Internal gaps | Tracker seconds | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | 0.80 | 53.58 | 76.37 | 56.12 | 85.01 | 66.82 | 43.23 | 92.44 | 84.48 | 990 | 2223 | 173 | 237 | 182 | 31 | 86 | 3.988 | 253.2 |
| E03-A | 0.60 | 34.74 | 54.67 | 30.48 | 86.21 | 57.02 | 21.39 | 92.65 | 69.81 | 794 | 4325 | 1375 | 1351 | 1387 | 1135 | 225 | 5.693 | 177.4 |
| E03-B | 0.70 | 45.84 | 68.66 | 44.51 | 85.70 | 62.76 | 33.71 | 92.60 | 78.10 | 894 | 3138 | 458 | 535 | 479 | 297 | 152 | 4.491 | 224.9 |
| E03-C | 0.90 | 57.76 | 79.08 | 64.40 | 84.67 | 68.54 | 48.93 | 91.93 | 87.53 | 1101 | 1787 | 109 | 195 | 108 | 7 | 66 | 3.882 | 260.2 |

Tracker time sums uninstrumented `BYTETracker.update` calls. It excludes detector inference, decoding, box construction, logging and evaluation. Tracker FPS is frames divided by tracker time. The separate cost-trace replays verify MOT output but do not enter these timings. These single measurements are separate from E01's original end-to-end inference measurements.

E03-C at 0.90 improved HOTA, IDF1 and AssA and reduced ID switches on both clips. Combined recall rose 3.04 percentage points, with 436 fewer false negatives and 111 more false positives. Both stricter thresholds reduced the primary identity scores and raised switches and fragmentation on both clips. Carry 0.90 forward for development and keep 0.80 as the reference.

![E03 scores and ID switches by association threshold and sequence](../assets/sportsmot/e03_association_threshold.png)

## Per-sequence results

### v_ITo3sCnpw_k_c010

| Run | Cost limit | HOTA | MOTA | IDF1 | MOTP | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | Person IDs | Short IDs | Internal gaps | Tracker seconds | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | 0.80 | 55.59 | 76.98 | 58.55 | 84.41 | 66.39 | 46.88 | 92.67 | 84.80 | 517 | 1171 | 86 | 113 | 93 | 17 | 35 | 2.100 | 266.7 |
| E03-A | 0.60 | 30.32 | 52.43 | 24.28 | 85.71 | 55.42 | 16.82 | 92.52 | 68.42 | 426 | 2433 | 806 | 781 | 786 | 653 | 138 | 3.045 | 183.9 |
| E03-B | 0.70 | 45.86 | 68.19 | 44.18 | 85.16 | 61.79 | 34.33 | 92.64 | 77.60 | 475 | 1726 | 250 | 291 | 258 | 167 | 77 | 2.395 | 233.8 |
| E03-C | 0.90 | 57.67 | 80.05 | 63.41 | 84.19 | 68.29 | 49.04 | 92.47 | 87.87 | 551 | 935 | 51 | 85 | 54 | 1 | 25 | 2.092 | 267.7 |

### v_2QhNRucNC7E_c017

| Run | Cost limit | HOTA | MOTA | IDF1 | MOTP | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | Person IDs | Short IDs | Internal gaps | Tracker seconds | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | 0.80 | 51.12 | 75.66 | 53.28 | 85.71 | 67.33 | 39.02 | 92.17 | 84.11 | 473 | 1052 | 87 | 124 | 89 | 14 | 51 | 1.888 | 238.3 |
| E03-A | 0.60 | 39.29 | 57.28 | 37.58 | 86.77 | 58.90 | 26.39 | 92.78 | 71.43 | 368 | 1892 | 569 | 570 | 601 | 482 | 87 | 2.648 | 170.0 |
| E03-B | 0.70 | 45.80 | 69.21 | 44.89 | 86.33 | 63.91 | 33.00 | 92.56 | 78.68 | 419 | 1412 | 208 | 244 | 221 | 130 | 75 | 2.096 | 214.7 |
| E03-C | 0.90 | 57.86 | 77.95 | 65.54 | 85.23 | 68.84 | 48.81 | 91.30 | 87.13 | 550 | 852 | 58 | 110 | 54 | 6 | 41 | 1.790 | 251.4 |

## Ground-truth case checks

The examples use independent one-to-one ground-truth matches at IoU 0.50 on consecutive frames where both runs matched the same player. They illustrate local identity continuity. Official ID switch counts use TrackEval's temporal logic. Each quoted cost comes from the native first-stage matrix for the prior track and the current detector box. The diagnostic replay preserved the MOT outputs byte for byte. Blue boxes are predictions and green boxes are ground truth in the local crops.

- **Stricter limit, switch added.** On the first clip at MOT frame 22, E01 kept track 5 on GT player 1. E03-A changed that player from track 5 to 41. The same detector box had confidence 0.648. The native cost from the previous ID was 0.551 in E01 and 0.564 in E03-A. Both costs were below the respective limits. LAPJV assigned the box to track 41 in E03-A and left track 5 unmatched, illustrating that an eligible pair can lose in the joint assignment.
- **More permissive limit, switch avoided.** At frame 27 of the same clip, E01 changed GT player 8 from track 8 to 21, while E03-C kept track 8. The same box had confidence 0.474, and the native cost from track 8 was 0.720 in both runs. LAPJV chose track 21 at 0.80 and track 8 at 0.90. The original pair was eligible in both runs, so a simple pairwise cutoff cannot explain the difference.

## Reproduce

Use the existing baseline and TrackEval environments, saved E01 detector CSVs and local SportsMOT inputs. Use an unused work path.

```powershell
$work = 'outputs/sportsmot/e03_association_repeat'
.\.venv\inference\Scripts\python.exe -m experiments.association_threshold_experiment replay $work
.\.venv\trackeval\Scripts\python.exe -m experiments.association_threshold_experiment score $work
.\.venv\trackeval\Scripts\python.exe -m evaluation.review_association_threshold select $work
.\.venv\inference\Scripts\python.exe -m evaluation.review_association_threshold trace $work
```

The [machine-readable results](../assets/sportsmot/e03_association_threshold.json) include the per-sequence results and reviewed costs. Full TrackEval outputs and private case images stay under the ignored work directory.

## Limitations

Both clips are development data. They cannot establish generalization or the best threshold beyond the tested values. A higher limit can accept poorer-overlap matches, and precision and MOTP fell at 0.90. Player-only scoring can count unmatched tracks on non-players as false positives. The frame checks illustrate individual outcomes and cannot attribute every ID switch to a single cost decision.
