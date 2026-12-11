# E05 — Image resolution optimization

## Setup and preprocessing

We tested whether a larger input helps YOLO11n see small players and localize them more accurately. E03-C used 640, E05-A used 960 and E05-B used 1280. Each configuration performed fresh CPU inference on both pixel-verified SportsMOT sequences with a fresh ByteTrack instance. Detector confidence stayed at 0.10, NMS IoU at 0.50, and tracker high/low/new thresholds at 0.25/0.10/0.25. Buffer 30, match threshold 0.90 and score fusion were held fixed. The default CLI image size remains 640.

Ultralytics 8.4.227 enables rectangular letterboxing for this PyTorch model with same-shaped batch-1 inputs. Letterbox preserves aspect ratio, scales 1280×720 to 640×360, 960×540 or 1280×720, then centers the minimum padding needed for stride 32. The forward hook measured the tensors below. The predictor uses scale_boxes to remove padding, reverse scaling and clip xyxy boxes to the source image before writing detections.

| Size | NCHW tensor | Detector precision | Detector recall | Small recall | HOTA | IDF1 | AssA | CPU FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 1×3×384×640 | 86.15% | 93.71% | 92.01% | 57.76% | 64.40% | 48.93% | 7.741 |
| 960 | 1×3×544×960 | 83.58% | 95.83% | 94.78% | 65.13% | 72.11% | 57.41% | 4.380 |
| 1280 | 1×3×736×1280 | 70.53% | 96.72% | 95.88% | 65.85% | 72.70% | 58.47% | 2.841 |

The six saved inference runs were complete when work resumed. Both fresh 640 runs matched the original E03-C post-NMS boxes and IDs exactly, MOT predictions byte for byte, and TrackEval scores. Re-scoring E04 from the saved inputs in a temporary directory reproduced its complete score JSON. Prior reports and outputs were preserved.

## Detector-only results

All person detector boxes were included, whether or not they received a track ID. The E04 player-only protocol uses per-frame one-to-one assignment at IoU ≥ 0.50, maximizing match count and then total IoU. A duplicate FP overlaps an already matched GT player at IoU ≥ 0.50. Crowded recall uses GT players whose box overlaps another GT box by IoU ≥ 0.10. Raw post-NMS boxes and assigned MOT predictions are saved separately.

| Size | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 15584 | 86.15% | 93.71% | 13426 | 2158 | 901 | 114 | 75.64% | 84.10% |
| 960 | 16428 | 83.58% | 95.83% | 13730 | 2698 | 597 | 52 | 83.61% | 87.13% |
| 1280 | 19648 | 70.53% | 96.72% | 13857 | 5791 | 470 | 50 | 88.10% | 88.30% |

### Player-size breakdown

Original-image GT box area was fixed before inference. Small is below 4,096 px², medium is 4,096 to below 9,216 px² and large is 9,216 px² or above. The sample unit is a player box on one frame. Matched IoU is conditional on a successful match. Predictions without a GT match have no GT size category.

| Size | GT bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| 640 | small | 10883 | 10013 | 870 | 92.01% | 82.78% |
| 640 | medium | 3244 | 3217 | 27 | 99.17% | 88.12% |
| 640 | large | 200 | 196 | 4 | 98.00% | 85.68% |
| 960 | small | 10883 | 10315 | 568 | 94.78% | 86.01% |
| 960 | medium | 3244 | 3217 | 27 | 99.17% | 90.56% |
| 960 | large | 200 | 198 | 2 | 99.00% | 89.42% |
| 1280 | small | 10883 | 10435 | 448 | 95.88% | 87.36% |
| 1280 | medium | 3244 | 3223 | 21 | 99.35% | 91.28% |
| 1280 | large | 200 | 199 | 1 | 99.50% | 89.04% |

## Combined tracking and CPU cost

TrackEval's COMBINED_SEQ aggregates the assigned person predictions. Short IDs appear on at most five observed frames. Internal gaps count missing stretches between observations of the same ID.

| Size | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 57.76% | 79.08% | 84.67% | 64.40% | 68.54% | 48.93% | 91.93% | 87.53% | 12540 | 1101 | 1787 | 109 | 195 | 108 | 7 | 66 |
| 960 | 65.13% | 83.09% | 87.46% | 72.11% | 74.08% | 57.41% | 91.69% | 91.97% | 13177 | 1194 | 1150 | 78 | 141 | 102 | 8 | 42 |
| 1280 | 65.85% | 81.53% | 88.51% | 72.70% | 74.30% | 58.47% | 88.60% | 94.05% | 13474 | 1733 | 853 | 60 | 132 | 108 | 5 | 56 |

| Size | Seconds | CPU FPS | Mean model ms | Median model ms | P95 model ms | Peak RAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 640 | 130.476 | 7.741 | 101.4 | 108.2 | 151.7 | 422.5 |
| 960 | 230.608 | 4.380 | 190.5 | 181.8 | 238.3 | 455.4 |
| 1280 | 355.527 | 2.841 | 310.3 | 308.4 | 369.1 | 482.5 |

End-to-end timing includes decoding, detector inference, tracking, overlays and CSV/video output, and excludes staging, model startup, screenshot extraction and scoring. Combined FPS divides 1,010 frames by total run time. Model latency is Ultralytics' per-frame inference profiler, pooled across 1,010 frames per size. It excludes preprocessing and postprocessing. Peak RAM is the maximum Windows process peak working set across the two runs, including startup and output handling. These are one full pass per setting per clip. The per-frame latency distribution describes observations within those passes. No full timing repeats were run, and the 640 FPS varied between clips.

Carry 960 forward as the development setting. Compared with 640 it gained 7.37 pp HOTA, 7.71 pp IDF1 and 2.77 pp small-player recall, with higher HOTA, IDF1 and AssA on both clips. 1280 added only 0.72 pp combined HOTA over 960, lost HOTA on the first clip, added 3,093 detector false positives and ran at 2.841 instead of 4.380 FPS.

![Player-size recall, tracking, latency and speed trade-off](../assets/sportsmot/e05_image_resolution.png)

## Per-sequence results

### v_ITo3sCnpw_k_c010

| Size | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 8228 | 87.72% | 93.68% | 7218 | 1010 | 487 | 25 | 73.60% | 83.69% |
| 960 | 8754 | 84.24% | 95.70% | 7374 | 1380 | 331 | 14 | 83.03% | 86.53% |
| 1280 | 10809 | 68.83% | 96.56% | 7440 | 3369 | 265 | 23 | 88.65% | 87.37% |

| Size | GT bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| 640 | small | 5535 | 5063 | 472 | 91.47% | 81.99% |
| 640 | medium | 2021 | 2008 | 13 | 99.36% | 87.76% |
| 640 | large | 149 | 147 | 2 | 98.66% | 86.43% |
| 960 | small | 5535 | 5216 | 319 | 94.24% | 85.13% |
| 960 | medium | 2021 | 2010 | 11 | 99.46% | 89.92% |
| 960 | large | 149 | 148 | 1 | 99.33% | 89.74% |
| 1280 | small | 5535 | 5282 | 253 | 95.43% | 86.16% |
| 1280 | medium | 2021 | 2010 | 11 | 99.46% | 90.36% |
| 1280 | large | 149 | 148 | 1 | 99.33% | 89.61% |

| Size | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 57.67% | 80.05% | 84.19% | 63.41% | 68.29% | 49.04% | 92.47% | 87.87% | 6770 | 551 | 935 | 51 | 85 | 54 | 1 | 25 |
| 960 | 66.73% | 83.50% | 86.76% | 74.29% | 73.76% | 60.59% | 91.61% | 92.37% | 7117 | 652 | 588 | 31 | 70 | 49 | 2 | 18 |
| 1280 | 66.22% | 80.25% | 87.47% | 73.85% | 72.59% | 60.54% | 86.96% | 94.83% | 7307 | 1096 | 398 | 28 | 64 | 63 | 3 | 28 |

| Size | Seconds | CPU FPS | Mean model ms | Median model ms | P95 model ms | Peak RAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 640 | 83.648 | 6.695 | 118.7 | 110.5 | 165.2 | 422.5 |
| 960 | 124.953 | 4.482 | 186.1 | 179.6 | 226.8 | 453.6 |
| 1280 | 202.756 | 2.762 | 321.0 | 319.5 | 381.4 | 482.5 |

### v_2QhNRucNC7E_c017

| Size | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 7356 | 84.39% | 93.75% | 6208 | 1148 | 414 | 89 | 77.62% | 84.57% |
| 960 | 7674 | 82.83% | 95.98% | 6356 | 1318 | 266 | 38 | 84.17% | 87.82% |
| 1280 | 8839 | 72.60% | 96.90% | 6417 | 2422 | 205 | 27 | 87.55% | 89.38% |

| Size | GT bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| 640 | small | 5348 | 4950 | 398 | 92.56% | 83.58% |
| 640 | medium | 1223 | 1209 | 14 | 98.86% | 88.71% |
| 640 | large | 51 | 49 | 2 | 96.08% | 83.41% |
| 960 | small | 5348 | 5099 | 249 | 95.34% | 86.91% |
| 960 | medium | 1223 | 1207 | 16 | 98.69% | 91.62% |
| 960 | large | 51 | 50 | 1 | 98.04% | 88.46% |
| 1280 | small | 5348 | 5153 | 195 | 96.35% | 88.59% |
| 1280 | medium | 1223 | 1213 | 10 | 99.18% | 92.81% |
| 1280 | large | 51 | 51 | 0 | 100.00% | 87.41% |

| Size | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 57.86% | 77.95% | 85.23% | 65.54% | 68.84% | 48.81% | 91.30% | 87.13% | 5770 | 550 | 852 | 58 | 110 | 54 | 6 | 41 |
| 960 | 63.18% | 82.62% | 88.29% | 69.56% | 74.50% | 53.68% | 91.79% | 91.51% | 6060 | 542 | 562 | 47 | 71 | 53 | 6 | 24 |
| 1280 | 65.33% | 83.03% | 89.74% | 71.32% | 76.46% | 55.90% | 90.64% | 93.13% | 6167 | 637 | 455 | 32 | 68 | 45 | 2 | 28 |

| Size | Seconds | CPU FPS | Mean model ms | Median model ms | P95 model ms | Peak RAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 640 | 46.828 | 9.610 | 79.8 | 60.7 | 123.9 | 421.2 |
| 960 | 105.655 | 4.259 | 195.9 | 186.4 | 248.6 | 455.4 |
| 1280 | 152.771 | 2.946 | 297.1 | 296.7 | 337.7 | 467.7 |

## Ground-truth frame checks

- On the second clip at MOT frame 380, 1280 matched 6 of 11 small players versus 1 of 11 at 640. Total matches rose from 7 to 11, with three extra false positives.
- On the second clip at frame 334, both sizes matched all 14 GT players. False positives increased from 3 to 20 at 1280. In the reviewed image, many extra boxes were over the crowd. Neither run had a duplicate FP by the scoring rule in this frame.

Source frames, annotations and reviewed images remain under ignored local paths. The two clips are development data. The large bin contains only 200 annotated boxes, and observations from the same track are correlated. Player-only ground truth cannot establish ball-tracking accuracy. Results cannot establish generalization or a production throughput guarantee.

## Reproduce

Use the existing baseline and TrackEval environments, pixel-verified staged videos and the two local sequences. Choose an unused work path.

```powershell
$work = 'outputs/sportsmot/e05_resolution_repeat'
.\.venv\inference\Scripts\python.exe -m experiments.image_resolution_experiment infer $work
.\.venv\trackeval\Scripts\python.exe -m experiments.image_resolution_experiment score $work
.\.venv\trackeval\Scripts\python.exe -m experiments.image_resolution_experiment review $work --variant E05-B
```

See the [machine-readable results](../assets/sportsmot/e05_image_resolution.json) for exact rates and case counts.
