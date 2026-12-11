# E06 — Model capacity optimization

## Setup and checkpoint verification

The hypothesis was that YOLO11s would improve small-player detection, localization and tracking enough to justify its CPU cost. We ran YOLO11s at 640 and 960 on the two existing SportsMOT clips and reused the saved YOLO11n controls at both sizes. All other settings were fixed: confidence 0.10, NMS IoU 0.50, ByteTrack high/low/new thresholds 0.25/0.10/0.25, track buffer 30, match threshold 0.90 and score fusion enabled. Each run used the same staged frames, a fresh tracker and the same CPU backend.

| Checkpoint | Parameters | File bytes | Architecture | SHA-256 |
|---|---:|---:|---:|---:|
| yolo11n.pt | 2,624,080 | 5,613,764 | yolo11n.yaml | 0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1 |
| yolo11s.pt | 9,458,752 | 19,313,732 | yolo11s.yaml | 85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5 |

Both checkpoints are Ultralytics detection models with the full verified 80-class COCO mapping, strides 8/16/32, and COCO training data identified in their checkpoint metadata. Their checkpoint metadata reports Ultralytics 8.2.100 and dates on 2024-09-25. Inference used installed Ultralytics 8.4.227. Parameter counts are from the loaded checkpoints before inference-time fusion. We used the local pretrained files without training or fine-tuning.

The prior file deletion was workspace staging cleanup. The D: scorer retains the E04/E05 inference, detector matching, tracking aggregation and case rendering paths. Both YOLO11n controls reproduced their saved per-sequence and combined summaries through the shared scorer. The original CLI still defaults to the local YOLO11n checkpoint. Rectangular padding remains enabled, and both models have maximum stride 32.

| Run / Model / Size | NCHW | Detector precision | Detector recall | Small recall | HOTA | IDF1 | AssA | IDSW | CPU FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C / yolo11n / 640 | 1×3×384×640 | 86.15% | 93.71% | 92.01% | 57.76% | 64.40% | 48.93% | 109 | 7.741 |
| E05-A / yolo11n / 960 | 1×3×544×960 | 83.58% | 95.83% | 94.78% | 65.13% | 72.11% | 57.41% | 78 | 4.380 |
| E06-A / yolo11s / 960 | 1×3×544×960 | 85.91% | 97.05% | 96.26% | 70.44% | 76.71% | 63.02% | 57 | 2.103 |
| E06-B / yolo11s / 640 | 1×3×384×640 | 87.98% | 96.21% | 95.20% | 65.10% | 71.26% | 56.39% | 81 | 3.349 |

## Combined detector-only results

All post-NMS person boxes are evaluated, including boxes without a track ID. As in E05, one-to-one matching at IoU ≥ 0.50 maximizes match count then total IoU. Duplicate FPs overlap an already matched GT player at IoU ≥ 0.50. Crowded recall uses GT boxes overlapping another player box at IoU ≥ 0.10. Matched IoU is conditional on a successful match.

| Run / Model / Size | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C / yolo11n / 640 | 15584 | 86.15% | 93.71% | 13426 | 2158 | 901 | 114 | 75.64% | 84.10% |
| E05-A / yolo11n / 960 | 16428 | 83.58% | 95.83% | 13730 | 2698 | 597 | 52 | 83.61% | 87.13% |
| E06-A / yolo11s / 960 | 16186 | 85.91% | 97.05% | 13905 | 2281 | 422 | 23 | 88.54% | 89.55% |
| E06-B / yolo11s / 640 | 15667 | 87.98% | 96.21% | 13784 | 1883 | 543 | 53 | 85.33% | 87.45% |

### Player-size breakdown

The fixed E05 bins use original-image GT area. Small is below 4,096 px², medium is 4,096 to below 9,216 px² and large is 9,216 px² or above. The sample unit is one annotated player box per frame.

| Run | GT bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| E03-C | small | 10883 | 10013 | 870 | 92.01% | 82.78% |
| E03-C | medium | 3244 | 3217 | 27 | 99.17% | 88.12% |
| E03-C | large | 200 | 196 | 4 | 98.00% | 85.68% |
| E05-A | small | 10883 | 10315 | 568 | 94.78% | 86.01% |
| E05-A | medium | 3244 | 3217 | 27 | 99.17% | 90.56% |
| E05-A | large | 200 | 198 | 2 | 99.00% | 89.42% |
| E06-A | small | 10883 | 10476 | 407 | 96.26% | 88.53% |
| E06-A | medium | 3244 | 3229 | 15 | 99.54% | 92.75% |
| E06-A | large | 200 | 200 | 0 | 100.00% | 91.30% |
| E06-B | small | 10883 | 10361 | 522 | 95.20% | 86.19% |
| E06-B | medium | 3244 | 3225 | 19 | 99.41% | 91.42% |
| E06-B | large | 200 | 198 | 2 | 99.00% | 88.17% |

## Combined TrackEval results and CPU cost

TrackEval COMBINED_SEQ aggregates the assigned person predictions. Short IDs appear on at most five observed frames, and an internal gap is a missing stretch between successive observations of the same ID.

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 57.76% | 79.08% | 84.67% | 64.40% | 68.54% | 48.93% | 91.93% | 87.53% | 12540 | 1101 | 1787 | 109 | 195 | 108 | 7 | 66 |
| E05-A | 65.13% | 83.09% | 87.46% | 72.11% | 74.08% | 57.41% | 91.69% | 91.97% | 13177 | 1194 | 1150 | 78 | 141 | 102 | 8 | 42 |
| E06-A | 70.44% | 86.31% | 89.73% | 76.71% | 78.89% | 63.02% | 92.20% | 94.72% | 13571 | 1148 | 756 | 57 | 108 | 88 | 8 | 27 |
| E06-B | 65.10% | 84.43% | 87.83% | 71.26% | 75.43% | 56.39% | 92.50% | 92.50% | 13253 | 1075 | 1074 | 81 | 134 | 95 | 8 | 42 |

| Run | Seconds | CPU FPS | Mean model ms | Median model ms | P95 model ms | Peak RAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| E03-C | 130.476 | 7.741 | 101.4 | 108.2 | 151.7 | 422.5 |
| E05-A | 230.608 | 4.380 | 190.5 | 181.8 | 238.3 | 455.4 |
| E06-A | 480.328 | 2.103 | 432.7 | 435.3 | 482.7 | 556.1 |
| E06-B | 301.598 | 3.349 | 260.6 | 261.5 | 300.9 | 499.1 |

Full-run measurements are one pass per setting per clip. End-to-end timing covers decode, detection, tracking, overlays and CSV/video output, and excludes staging, model startup, screenshot extraction and scoring. FPS is total frames divided by total processing time. Model latency is Ultralytics' inference-only profiler. Peak RAM is the larger process peak working set across the two clips. The YOLO11n controls retain their original E05 timing measurements. Tracker-only replay FPS is outside this comparison.

The separate paired check repeated model inference on the same 20 source frames per trial with four warm-up calls and reversed configuration order. It did not repeat end-to-end tracking.

| Run | Trial 1 median (ms) | Trial 2 median (ms) |
|---|---:|---:|
| E03-C | 144.4 | 112.8 |
| E05-A | 208.6 | 194.4 |
| E06-A | 421.8 | 406.3 |
| E06-B | 248.3 | 271.5 |

At 960, YOLO11s gained 5.32 points HOTA, 4.60 points IDF1 and 5.61 points AssA, with fewer ID switches on both clips. Small-player recall and mean matched IoU increased, detector false positives fell by 417, and end-to-end throughput fell from 4.380 to 2.103 CPU FPS.

At 640, switching to YOLO11s gained 7.34 percentage points HOTA and 3.20 points small-player recall. At 960, the gains were 5.32 and 1.48 points. Raising resolution improved both models, but the HOTA gain was smaller for YOLO11s (+5.34 points versus +7.37 for YOLO11n). YOLO11s at 640 landed about 0.02 points below of YOLO11n at 960 on combined HOTA, with higher detector precision and small-player recall but slightly lower IDF1 and AssA, three more ID switches and lower throughput. Its HOTA was lower on the first clip and higher on the second. YOLO11s at 960 improved HOTA over YOLO11n at 960 by 4.46 points on the first clip and 6.33 on the second, with fewer ID switches on both (31 to 23 and 47 to 34). Internal gaps fell from 42 to 27 and short-lived track count stayed at eight.

The 960 model latency increased from 181.8 to 435.3 ms and peak RAM rose from 455.4 to 556.1 MiB. The paired checks also put YOLO11s 960 at about twice the model inference latency of YOLO11n 960. The full-pass timings were collected in separate experiments.

![Capacity, resolution and CPU throughput](../assets/sportsmot/e06_model_capacity.png)

## Per-sequence results

### v_ITo3sCnpw_k_c010

| Run / Model / Size | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C / yolo11n / 640 | 8228 | 87.72% | 93.68% | 7218 | 1010 | 487 | 25 | 73.60% | 83.69% |
| E05-A / yolo11n / 960 | 8754 | 84.24% | 95.70% | 7374 | 1380 | 331 | 14 | 83.03% | 86.53% |
| E06-A / yolo11s / 960 | 8834 | 84.32% | 96.68% | 7449 | 1385 | 256 | 6 | 88.65% | 88.73% |
| E06-B / yolo11s / 640 | 8391 | 88.11% | 95.95% | 7393 | 998 | 312 | 18 | 84.83% | 86.87% |

| Run | GT bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| E03-C | small | 5535 | 5063 | 472 | 91.47% | 81.99% |
| E03-C | medium | 2021 | 2008 | 13 | 99.36% | 87.76% |
| E03-C | large | 149 | 147 | 2 | 98.66% | 86.43% |
| E05-A | small | 5535 | 5216 | 319 | 94.24% | 85.13% |
| E05-A | medium | 2021 | 2010 | 11 | 99.46% | 89.92% |
| E05-A | large | 149 | 148 | 1 | 99.33% | 89.74% |
| E06-A | small | 5535 | 5286 | 249 | 95.50% | 87.41% |
| E06-A | medium | 2021 | 2014 | 7 | 99.65% | 92.00% |
| E06-A | large | 149 | 149 | 0 | 100.00% | 91.33% |
| E06-B | small | 5535 | 5230 | 305 | 94.49% | 85.21% |
| E06-B | medium | 2021 | 2016 | 5 | 99.75% | 90.94% |
| E06-B | large | 149 | 147 | 2 | 98.66% | 90.40% |

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 57.67% | 80.05% | 84.19% | 63.41% | 68.29% | 49.04% | 92.47% | 87.87% | 6770 | 551 | 935 | 51 | 85 | 54 | 1 | 25 |
| E05-A | 66.73% | 83.50% | 86.76% | 74.29% | 73.76% | 60.59% | 91.61% | 92.37% | 7117 | 652 | 588 | 31 | 70 | 49 | 2 | 18 |
| E06-A | 71.19% | 86.68% | 88.86% | 78.45% | 78.35% | 64.80% | 92.17% | 95.06% | 7324 | 622 | 381 | 23 | 51 | 45 | 4 | 9 |
| E06-B | 65.08% | 84.74% | 87.20% | 71.25% | 75.09% | 56.68% | 92.48% | 92.74% | 7146 | 581 | 559 | 36 | 64 | 49 | 3 | 16 |

| Run | Seconds | CPU FPS | Mean model ms | Median model ms | P95 model ms | Peak RAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| E03-C | 83.648 | 6.695 | 118.7 | 110.5 | 165.2 | 422.5 |
| E05-A | 124.953 | 4.482 | 186.1 | 179.6 | 226.8 | 453.6 |
| E06-A | 262.439 | 2.134 | 428.3 | 432.5 | 475.7 | 536.3 |
| E06-B | 165.557 | 3.383 | 259.0 | 258.6 | 300.8 | 497.0 |

### v_2QhNRucNC7E_c017

| Run / Model / Size | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C / yolo11n / 640 | 7356 | 84.39% | 93.75% | 6208 | 1148 | 414 | 89 | 77.62% | 84.57% |
| E05-A / yolo11n / 960 | 7674 | 82.83% | 95.98% | 6356 | 1318 | 266 | 38 | 84.17% | 87.82% |
| E06-A / yolo11s / 960 | 7352 | 87.81% | 97.49% | 6456 | 896 | 166 | 17 | 88.43% | 90.49% |
| E06-B / yolo11s / 640 | 7276 | 87.84% | 96.51% | 6391 | 885 | 231 | 35 | 85.81% | 88.11% |

| Run | GT bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| E03-C | small | 5348 | 4950 | 398 | 92.56% | 83.58% |
| E03-C | medium | 1223 | 1209 | 14 | 98.86% | 88.71% |
| E03-C | large | 51 | 49 | 2 | 96.08% | 83.41% |
| E05-A | small | 5348 | 5099 | 249 | 95.34% | 86.91% |
| E05-A | medium | 1223 | 1207 | 16 | 98.69% | 91.62% |
| E05-A | large | 51 | 50 | 1 | 98.04% | 88.46% |
| E06-A | small | 5348 | 5190 | 158 | 97.05% | 89.66% |
| E06-A | medium | 1223 | 1215 | 8 | 99.35% | 93.99% |
| E06-A | large | 51 | 51 | 0 | 100.00% | 91.21% |
| E06-B | small | 5348 | 5131 | 217 | 95.94% | 87.20% |
| E06-B | medium | 1223 | 1209 | 14 | 98.86% | 92.23% |
| E06-B | large | 51 | 51 | 0 | 100.00% | 81.76% |

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 57.86% | 77.95% | 85.23% | 65.54% | 68.84% | 48.81% | 91.30% | 87.13% | 5770 | 550 | 852 | 58 | 110 | 54 | 6 | 41 |
| E05-A | 63.18% | 82.62% | 88.29% | 69.56% | 74.50% | 53.68% | 91.79% | 91.51% | 6060 | 542 | 562 | 47 | 71 | 53 | 6 | 24 |
| E06-A | 69.50% | 85.88% | 90.76% | 74.68% | 79.58% | 60.78% | 92.23% | 94.34% | 6247 | 526 | 375 | 34 | 57 | 43 | 4 | 18 |
| E06-B | 65.13% | 84.08% | 88.57% | 71.27% | 75.85% | 56.05% | 92.52% | 92.22% | 6107 | 494 | 515 | 45 | 70 | 46 | 5 | 26 |

| Run | Seconds | CPU FPS | Mean model ms | Median model ms | P95 model ms | Peak RAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| E03-C | 46.828 | 9.610 | 79.8 | 60.7 | 123.9 | 421.2 |
| E05-A | 105.655 | 4.259 | 195.9 | 186.4 | 248.6 | 455.4 |
| E06-A | 217.889 | 2.065 | 438.1 | 439.4 | 485.3 | 556.1 |
| E06-B | 136.041 | 3.308 | 262.6 | 264.3 | 300.7 | 499.1 |

## Ground-truth case checks

The reviewed clips compare YOLO11n and YOLO11s at 960. Identity examples use independent one-to-one GT matches on consecutive frames at IoU 0.50. They illustrate local continuity. Official identity scores use TrackEval.

- On `v_2QhNRucNC7E_c017` frame 379, YOLO11s matched 7 of 11 small GT boxes versus 0 for YOLO11n. Total matches rose from 5 to 12 and false positives fell from 3 to 2. The overlays show several recovered players in the upper half of the frame.
- On `v_ITo3sCnpw_k_c010` frame 303, both matched 13 of 15 players. YOLO11s produced 11 false positives versus 6, including extra partial boxes near players. These did not qualify as duplicate false positives at IoU 0.50. Both models also detected an unannotated referee.
- On `v_ITo3sCnpw_k_c010`, YOLO11s kept GT player 8 on predicted ID 10 across frames 163–164 while YOLO11n changed from 94 to 100. Across frames 36–37, YOLO11n kept that GT player on ID 8 while YOLO11s changed from 6 to 10. The overlays confirm the compared matches for these frame pairs.

The two clips are development data. The large-player bin contains only 200 annotated boxes, and observations from the same track are correlated. Player-only ground truth cannot establish ball-tracking accuracy. Results cannot establish generalization or production throughput.

Carry YOLO11s at 960 forward as the offline development reference. Its tracking gains held on both clips and justify the extra processing time for offline evaluation. Keep YOLO11n at 960 as the faster CPU option.

## Reproduce

Use the baseline and [TrackEval environments](TRACKING_EVALUATION.md#run-locally), local checkpoints, staged videos and the saved E05 controls. Choose an unused work path. This run used the existing temporary environments named soccer-baseline-review-venv and soccer-trackeval-1-3 under the Windows TEMP directory. The commands below use the project-local environment paths from the README.

```powershell
$work = 'outputs/sportsmot/e06_capacity_repeat'
.\.venv\inference\Scripts\python.exe -m experiments.model_capacity_experiment infer $work
.\.venv\trackeval\Scripts\python.exe -m experiments.model_capacity_experiment score $work
.\.venv\trackeval\Scripts\python.exe -m evaluation.review_model_capacity review $work
.\.venv\inference\Scripts\python.exe -m evaluation.review_model_capacity repeat-latency $work
```

[Machine-readable results](../assets/sportsmot/e06_model_capacity.json) include checkpoint metadata, all measures, timing repetitions and reviewed case counts. Raw detector boxes, assigned predictions and private media remain in ignored output directories.
