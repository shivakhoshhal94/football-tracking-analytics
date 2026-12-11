# Football tracking baseline

This project measures what a general-purpose detector and a standard tracker produce on a short football clip. The baseline uses the local YOLO11n checkpoint for lightweight detection, Ultralytics ByteTrack for frame-to-frame association, and OpenCV for video and screenshots.

## Run locally

From the project directory, create a Python 3.12 environment. The saved CPU run used Python 3.12.10, PyTorch 2.8.0+cpu, OpenCV 5.1.0, and NumPy 1.26.4. The original temporary install skipped dependency resolution. The release pins NumPy 2.5.5 because OpenCV 5.1 requires NumPy 2 on Python 3.12. For CUDA, install the matching PyTorch 2.8.0 and torchvision 0.23.0 builds for your system before installing the remaining requirements. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe evaluate.py
```

Evaluation reads the existing `outputs/baseline/tracks.csv` and `outputs/baseline/run_summary.json`. To regenerate those files locally, place `yolo11n.pt` and `input/match_20s.mp4` in the project and run `.\.venv\Scripts\python.exe baseline_tracking.py`. That command overwrites the baseline outputs.

The run used the default `bytetrack.yaml`, inference image size 640, and confidence threshold 0.25. It selected COCO `person` (0) and `sports ball` (32) by name. The 20-second input was 1590 × 676 at 30 FPS. The CPU run processed all 600 frames in 156.197 s at 3.841 FPS, including annotation, CSV writing, and encoding.

A release check with NumPy 2.5.5 reproduced the saved tracking CSV byte for byte.

## Saved run

| Metric | Person | Ball |
|---|---:|---:|
| Detections | 9,471 | 136 |
| Median detection confidence | 0.683 | 0.457 |
| Assigned ID | 96.28% | 50.00% |
| Unique assigned IDs | 109 | 15 |
| Median observed frames per track | 47 | 4 |
| Median first-to-last elapsed time | 1.667 s | 0.100 s |
| Short-lived tracks | 28 | 12 |

People averaged 15.79 detections per frame (range 1–21). Ball detections appeared in 132 of 600 frames (22%). Across both classes, 95.63% of detections had an assigned ID and 4.37% had a blank ID.

A track is one class and assigned ID pair. Observed frames are the distinct frames containing that pair. Elapsed time is the last frame minus the first frame, divided by the input FPS. It includes gaps and is zero for a single observation. A short-lived track has at most five observed frames. The [evaluation summary](assets/evaluation/evaluation_summary.json), [per-frame counts](assets/evaluation/frame_counts.csv), and [per-track lengths](assets/evaluation/track_lengths.csv) contain the underlying numbers.

![Person and ball confidence, person counts per frame, and the ball detection timeline](assets/evaluation/detections.png)

![Person and ball track lengths, ID assignment percentages, and short-lived track counts](assets/evaluation/tracks.png)

The local run writes annotated previews under `outputs/baseline/screenshots/`. These frames are excluded from release because the clip’s redistribution rights are unverified. New renders use smaller labels. Some labels still overlap when detections cluster.

Ball detections were intermittent, and 12 of 15 ball tracks appeared in five frames or fewer. The person class includes officials. The clip has no ground-truth annotations, so these figures describe detector and tracker output.

## Tracking Evaluation

Detector counts include every saved box, including boxes with no track ID. Tracking diagnostics use assigned IDs and describe what ByteTrack recorded across the 600 frames.

| Diagnostic | Person | Ball |
|---|---:|---:|
| Detector rows without an ID | 352 | 68 |
| Assigned observations | 9,119 | 68 |
| Mean active IDs per frame | 15.20 | 0.11 |
| Tracks with internal gaps | 32 of 109 | 1 of 15 |
| Short-lived tracks (at most five observed frames) | 28 | 12 |

There were no duplicate IDs within a frame or invalid boxes. The gaps and short tracks show fragmentation in the saved output. Identity consistency across those gaps requires ground truth.

![Track lengths, active IDs per frame and first appearances](assets/tracking_diagnostics/track_activity.png)

![Observed frames for each person and ball ID](assets/tracking_diagnostics/track_timeline.png)

Run `python tracking_diagnostics.py` from the project directory to regenerate the plots from the saved CSV. The original clip has no ground truth and remains a diagnostic run. See the [tracking evaluation report](TRACKING_EVALUATION.md) for the frozen configuration, full diagnostics, MOT conversion and CVAT workflow.

### SportsMOT football validation

The frozen YOLO11n + ByteTrack baseline was scored on `v_ITo3sCnpw_k_c010`, a single football clip in the official validation split. The clip has 560 frames at 25 FPS and 1280 × 720 pixels, with 7,705 annotated player boxes across 20 GT IDs. Data came from the authors’ [SportsMOT release](https://huggingface.co/datasets/MCG-NJU/SportsMOT). Dataset citation is [Cui et al., *SportsMOT*, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.pdf).

| Metric | Result | Metric | Result |
|---|---:|---|---:|
| HOTA | 55.57% | MOTA | 76.24% |
| DetA | 65.77% | MOTP (mean matched IoU) | 84.52% |
| AssA | 47.27% | IDF1 | 58.68% |
| CLEAR precision | 92.89% | CLEAR recall | 83.75% |
| False positives | 494 | False negatives | 1,252 |
| ID switches | 85 | Fragmentations | 128 |
| Processing FPS (CPU) | 4.987 | Assigned person predictions | 6,947 |

![SportsMOT HOTA across IoU thresholds and CLEAR error counts](assets/sportsmot/metrics.png)

The stock baseline ran on all frames in order with the original model and tracker settings. Decoded pixels were verified against the source JPEGs after lossless staging. Predictions use one-based frames, with width and height computed from the detector corners. The same one-pixel origin translation was applied to predictions and GT, which preserves IoU. The archived GT and sequence metadata matched the [official evaluation kit](https://github.com/MCG-NJU/SportsMOT/tree/main/codes/evaluation/TrackEval).

TrackEval 1.3.0 used the SportsMOT validation settings for HOTA, CLEAR and Identity. Only assigned person tracks entered scoring. SportsMOT labels players, so an unmatched prediction on a referee, spectator or coach can count as a false positive. This baseline does not classify roles. The run used no GT-assisted filtering, SportsMOT fine-tuning, or interpolation. CLEAR precision and recall describe the scored tracking boxes at IoU 0.50. Processing FPS includes the baseline’s decode, tracking, annotation and output writes. It excludes data staging and scoring. One validation clip cannot establish full-dataset or test-set performance. See the [numerical summary](assets/sportsmot/summary.json).

From the project directory, use the baseline environment and the [separate TrackEval environment](TRACKING_EVALUATION.md#run-locally). The first command extracts one clip via byte ranges from the official uncompressed validation TAR. If range access is unavailable, obtain the validation archive via the authors’ [download instructions](https://github.com/MCG-NJU/SportsMOT#download) and extract only `val/v_ITo3sCnpw_k_c010` to the input location below.

```powershell
$seq = 'input/sportsmot/v_ITo3sCnpw_k_c010'
$work = 'outputs/sportsmot/v_ITo3sCnpw_k_c010'
.\.venv\Scripts\python.exe fetch_sportsmot_clip.py $seq --start-mib 392
.\.venv\Scripts\python.exe sportsmot_benchmark.py infer $seq $work
.\.venv\trackeval\Scripts\python.exe sportsmot_benchmark.py score $seq $work
```

Use fresh destinations for a repeat. The dataset, predictions, and annotated MP4 and screenshots stay under the ignored `input/` and `outputs/` directories.

#### Confidence Threshold Experiment

E01 tests whether lowering YOLO confidence from 0.25 to 0.10 lets ByteTrack recover tracks with weaker observations. The model, image size, NMS, tracker settings, CPU, frame order and player-only TrackEval protocol were held fixed on `v_ITo3sCnpw_k_c010`.

| Metric | E00 | E01 | Change |
|---|---:|---:|---:|
| HOTA | 55.57% | 55.59% | +0.02 pp |
| DetA | 65.77% | 66.39% | +0.62 pp |
| AssA | 47.27% | 46.88% | -0.39 pp |
| MOTA | 76.24% | 76.98% | +0.74 pp |
| IDF1 | 58.68% | 58.55% | -0.13 pp |
| precision | 92.89% | 92.67% | -0.22 pp |
| recall | 83.75% | 84.80% | +1.05 pp |
| FP | 494 | 517 | +23 (+4.66%) |
| FN | 1,252 | 1,171 | -81 (-6.47%) |
| IDSW | 85 | 86 | +1 (+1.18%) |
| Frag | 128 | 113 | -15 (-11.72%) |
| CPU FPS | 4.987 | 5.256 | +0.269 |

E01 traded fewer misses for more false positives. Recall rose 1.05 pp and fragmentations fell by 15. AssA and IDF1 declined slightly, and HOTA rose only 0.02 pp, so the results do not establish an overall tracking improvement. This is one development sequence. The FPS measurements use the same timing boundaries and describe one CPU run per setting.

![E01 versus E00 tracking scores and error counts](assets/sportsmot/e01_comparison.png)

With the SportsMOT clip and E00 outputs already local, run:

```powershell
$seq = 'input/sportsmot/v_ITo3sCnpw_k_c010'
$e00 = 'outputs/sportsmot/v_ITo3sCnpw_k_c010'
$e01 = 'outputs/sportsmot/e01_conf010'
$comparison = 'outputs/sportsmot/e01_comparison'
.\.venv\Scripts\python.exe sportsmot_benchmark.py infer $seq $e01 --confidence 0.10
.\.venv\trackeval\Scripts\python.exe sportsmot_benchmark.py score $seq $e01
.\.venv\trackeval\Scripts\python.exe compare_confidence.py $e00 $e01 $comparison
```

Use unused output directories for a repeat. See the [E01 report](E01_CONFIDENCE.md) for all metrics, confidence-band counts and frame checks.


##### Cross-sequence replication

We preselected `v_2QhNRucNC7E_c017` by official validation-list order, requiring football, a different source video, and matching resolution and FPS. The replication contains 450 frames. The combined column uses TrackEval's sequence aggregation over both clips.

| Metric | Replication E00 → E01 | Combined E00 → E01 |
|---|---:|---:|
| HOTA | 50.82 → 51.12 (+0.30 pp) | 53.44 → 53.58 (+0.14 pp) |
| IDF1 | 52.70 → 53.28 (+0.58 pp) | 55.92 → 56.12 (+0.20 pp) |
| AssA | 38.92 → 39.02 (+0.10 pp) | 43.39 → 43.23 (-0.16 pp) |
| Recall | 83.01 → 84.11 (+1.10 pp) | 83.41 → 84.48 (+1.07 pp) |
| Fragmentations | 133 → 124 (-9, -6.77%) | 261 → 237 (-24, -9.20%) |

Recall rose and fragmentation fell on both clips. Precision fell on both. The identity trade-off did not repeat: IDF1 and AssA fell on the first clip but rose on the replication clip. ID switches also moved in opposite directions. HOTA rose slightly on both clips. Carry 0.10 into the next development experiment because the recall and fragmentation gains repeated. Keep 0.25 as the control, since the identity results are mixed and both clips were used for development. Both clips are development data.

![Confidence-threshold changes on both validation sequences](assets/sportsmot/confidence_replication.png)

See the [replication report](CONFIDENCE_REPLICATION.md) for all scores, tracker input counts, limitations and commands.


#### Track Buffer Optimization

E02 tests whether longer lost-track retention helps ByteTrack keep player identities. On the same two SportsMOT development clips, we held all other settings fixed and compared buffers of 30, 60 and 90 frames at confidence 0.10 and 0.25. Cached replay matched all four controls before the sweep.

Combined TrackEval scores are percentages. IDSW and Frag are counts.

| Run | Confidence | Buffer | HOTA | IDF1 | AssA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| E00 | 0.25 | 30 | 53.44 | 55.92 | 43.39 | 180 | 261 |
| E01 | 0.10 | 30 | 53.58 | 56.12 | 43.23 | 173 | 237 |
| E02-A | 0.10 | 60 | 53.59 | 56.13 | 43.25 | 176 | 237 |
| E02-B | 0.10 | 90 | 53.33 | 55.74 | 42.82 | 178 | 237 |
| E02-C | 0.25 | 60 | 53.45 | 55.93 | 43.41 | 183 | 261 |
| E02-D | 0.25 | 90 | 53.25 | 55.53 | 43.07 | 187 | 263 |

![Combined HOTA, IDF1, AssA and ID switches across buffers](assets/sportsmot/e02_track_buffer.png)

A 60-frame buffer recovered a player across a 56-frame gap but added combined switches at both thresholds. At 90 frames, HOTA, IDF1 and AssA fell below their respective controls. The 90-frame run also showed a retained ID attaching to a different player. Keep confidence 0.10 and buffer 30 for the next experiment. These two development clips cannot establish generalization. Tracker-only speed is reported separately from inference FPS.

Reproduce the sweep from the saved runs using fresh output paths:

```powershell
$work = 'outputs/sportsmot/e02_track_buffer_repeat'
.\.venv\Scripts\python.exe track_buffer_experiment.py replay $work --track-buffers 60 90
.\.venv\trackeval\Scripts\python.exe track_buffer_experiment.py score $work
.\.venv\trackeval\Scripts\python.exe plot_track_buffer.py $work
```

See the [E02 report](E02_TRACK_BUFFER.md) for per-sequence results, timing, configuration and ground-truth case checks.


#### Association Threshold Optimization

E03 tests whether a more permissive first-stage cost limit preserves player identities. We replayed the same E01 detections with limits 0.60, 0.70, 0.80 and 0.90 on the two SportsMOT development clips. Confidence stayed at 0.10 and the buffer stayed at 30. Both E01 controls reproduced the saved predictions and scores.

Combined TrackEval scores are percentages. IDSW and Frag are counts.

| Run | Cost limit | HOTA | IDF1 | AssA | DetA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | 0.80 | 53.58 | 56.12 | 43.23 | 66.82 | 173 | 237 |
| E03-A | 0.60 | 34.74 | 30.48 | 21.39 | 57.02 | 1375 | 1351 |
| E03-B | 0.70 | 45.84 | 44.51 | 33.71 | 62.76 | 458 | 535 |
| E03-C | 0.90 | 57.76 | 64.40 | 48.93 | 68.54 | 109 | 195 |

E03-C at 0.90 improved HOTA, IDF1 and AssA and reduced ID switches on both clips. Combined recall rose 3.04 percentage points, with 436 fewer false negatives and 111 more false positives. Both stricter thresholds reduced the primary identity scores and raised switches and fragmentation on both clips. Carry 0.90 forward for development and keep 0.80 as the reference. These two development clips cannot establish generalization. Tracker-only speed is reported separately from inference FPS.

![E03 association threshold comparison](assets/sportsmot/e03_association_threshold.png)

With the saved E01 runs and SportsMOT inputs already local:

```powershell
$work = 'outputs/sportsmot/e03_association_repeat'
.\.venv\Scripts\python.exe association_threshold_experiment.py replay $work
.\.venv\trackeval\Scripts\python.exe association_threshold_experiment.py score $work
.\.venv\trackeval\Scripts\python.exe review_association_threshold.py select $work
.\.venv\Scripts\python.exe review_association_threshold.py trace $work
```

See the [E03 report](E03_ASSOCIATION_THRESHOLD.md) for per-sequence metrics, timing and ground-truth cases with native costs.


#### NMS IoU Optimization

E04 tests whether more permissive NMS preserves boxes on overlapping players. We ran fresh YOLO11n inference at 0.40, 0.50, 0.60 and 0.70 on both development clips. Detector confidence stayed at 0.10, ByteTrack's match threshold at 0.90 and its buffer at 30. Fresh 0.50 reference predictions reproduced E03-C.

**Detector only, all post-NMS person boxes at evaluation IoU 0.50**

| Run | NMS IoU | Person boxes | Precision | Recall | FP | FN | Duplicate FP | Crowded recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 0.50 | 15,584 | 86.15% | 93.71% | 2,158 | 901 | 114 | 75.64% |
| E04-A | 0.40 | 15,209 | 87.77% | 93.17% | 1,860 | 978 | 15 | 72.65% |
| E04-B | 0.60 | 16,297 | 82.98% | 94.40% | 2,773 | 803 | 507 | 79.13% |
| E04-C | 0.70 | 17,448 | 77.88% | 94.85% | 3,859 | 738 | 1,397 | 81.34% |

**Tracking, combined TrackEval scores on assigned person boxes**

| Run | HOTA | IDF1 | AssA | IDSW | Frag | FPS |
|---|---:|---:|---:|---:|---:|---:|
| E03-C | 57.76% | 64.40% | 48.93% | 109 | 195 | 6.135 |
| E04-A | 56.75% | 62.43% | 47.36% | 99 | 196 | 6.909 |
| E04-B | 57.39% | 64.37% | 48.29% | 113 | 192 | 6.706 |
| E04-C | 54.73% | 59.92% | 44.31% | 154 | 181 | 6.641 |

At 0.40, fewer duplicate boxes and higher detector precision came with lower crowded recall, and the two clips disagreed on whether tracking improved. At 0.60, crowded recall rose 3.49 pp and detector false negatives fell by 98, but duplicate false positives rose by 393. Combined HOTA fell 0.37 pp and AssA fell 0.64 pp, with four more ID switches. At 0.70, crowded recall was highest, but duplicate false positives rose to 1,397 and HOTA, IDF1 and AssA fell on both clips. Fewer fragmentations at 0.70 came alongside 45 more ID switches. Keep E03-C for the next development experiment: NMS IoU 0.50, detector confidence 0.10, and ByteTrack match threshold 0.90. It had the best combined HOTA, IDF1 and AssA. The 0.40 and 0.60 settings improved some scores on the first clip and lost ground on the second. Both clips are development data. FPS uses a single end-to-end CPU run per setting and clip.

![NMS IoU changes in detection and tracking](assets/sportsmot/e04_nms_iou.png)

With the staged videos and SportsMOT inputs already local:

```powershell
$work = 'outputs/sportsmot/e04_nms_repeat'
.\.venv\Scripts\python.exe nms_iou_experiment.py infer $work
.\.venv\trackeval\Scripts\python.exe nms_iou_experiment.py score $work
.\.venv\trackeval\Scripts\python.exe nms_iou_experiment.py review $work --variant E04-C
```

See the [E04 report](E04_NMS_IOU.md) for per-sequence results, matching rules and crowded-frame checks.


#### Image Resolution Optimization

E05 tested whether larger inputs improve small-player detection and tracking with YOLO11n and ByteTrack. We ran 640, 960 and 1280 on both development clips with detector and tracker settings held fixed. The fresh 640 run reproduced E03-C on both clips.

| Size | NCHW tensor | Detector precision | Detector recall | Small recall | HOTA | IDF1 | AssA | CPU FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 1×3×384×640 | 86.15% | 93.71% | 92.01% | 57.76% | 64.40% | 48.93% | 7.741 |
| 960 | 1×3×544×960 | 83.58% | 95.83% | 94.78% | 65.13% | 72.11% | 57.41% | 4.380 |
| 1280 | 1×3×736×1280 | 70.53% | 96.72% | 95.88% | 65.85% | 72.70% | 58.47% | 2.841 |

Size bins used original GT area and were fixed before inference. Combined recall at 640 → 960 → 1280 was **92.01% → 94.78% → 95.88%** for small boxes (10,883), **99.17% → 99.17% → 99.35%** for medium boxes (3,244), and **98.00% → 99.00% → 99.50%** for large boxes (200).

Carry 960 forward as the development setting. Compared with 640 it gained 7.37 pp HOTA, 7.71 pp IDF1 and 2.77 pp small-player recall, with higher HOTA, IDF1 and AssA on both clips. 1280 added only 0.72 pp combined HOTA over 960, lost HOTA on the first clip, added 3,093 detector false positives and ran at 2.841 instead of 4.380 FPS. These are two development clips, with one full timing pass per setting and clip. The ground truth covers players only.

![E05 recall, tracking and CPU cost](assets/sportsmot/e05_image_resolution.png)

```powershell
$work = 'outputs/sportsmot/e05_resolution_repeat'
.\.venv\Scripts\python.exe image_resolution_experiment.py infer $work
.\.venv\trackeval\Scripts\python.exe image_resolution_experiment.py score $work
.\.venv\trackeval\Scripts\python.exe image_resolution_experiment.py review $work --variant E05-B
```

See the [E05 report](E05_IMAGE_RESOLUTION.md) for all detector and tracking counts, localization, per-sequence results, timing, RAM and private frame checks.


#### Model Capacity Optimization

E06 compared the local COCO-pretrained YOLO11n and YOLO11s checkpoints at 640 and 960 to see whether more detector capacity improves small-player detection and tracking enough to justify the CPU cost. YOLO11n has 2.62M parameters and a 5.61 MB checkpoint. YOLO11s has 9.46M parameters and a 19.31 MB checkpoint.

| Run / Model / Size | NCHW | Detector precision | Detector recall | Small recall | HOTA | IDF1 | AssA | IDSW | CPU FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C / yolo11n / 640 | 1×3×384×640 | 86.15% | 93.71% | 92.01% | 57.76% | 64.40% | 48.93% | 109 | 7.741 |
| E05-A / yolo11n / 960 | 1×3×544×960 | 83.58% | 95.83% | 94.78% | 65.13% | 72.11% | 57.41% | 78 | 4.380 |
| E06-A / yolo11s / 960 | 1×3×544×960 | 85.91% | 97.05% | 96.26% | 70.44% | 76.71% | 63.02% | 57 | 2.103 |
| E06-B / yolo11s / 640 | 1×3×384×640 | 87.98% | 96.21% | 95.20% | 65.10% | 71.26% | 56.39% | 81 | 3.349 |

Small-player recall uses the same fixed E05 size bins. At 960, YOLO11s gained 5.32 points HOTA, 4.60 points IDF1 and 5.61 points AssA, with fewer ID switches on both clips. Small-player recall and mean matched IoU increased, detector false positives fell by 417, and end-to-end throughput fell from 4.380 to 2.103 CPU FPS. Carry YOLO11s at 960 forward as the offline development reference. Its tracking gains held on both clips and justify the extra processing time for offline evaluation. Keep YOLO11n at 960 as the faster CPU option.

![E06 model capacity and CPU cost](assets/sportsmot/e06_model_capacity.png)

The full-run FPS figures are single passes per clip. The [E06 report](E06_MODEL_CAPACITY.md) includes the separate repeated model-latency check, RAM, all detector and tracking results, and GT frame checks. Both clips are development data.

```powershell
$work = 'outputs/sportsmot/e06_capacity_repeat'
.\.venv\Scripts\python.exe model_capacity_experiment.py infer $work
.\.venv\trackeval\Scripts\python.exe model_capacity_experiment.py score $work
.\.venv\trackeval\Scripts\python.exe review_model_capacity.py review $work
.\.venv\Scripts\python.exe review_model_capacity.py repeat-latency $work
```


#### ByteTrack vs. BoT-SORT

E07 replayed the same YOLO11s detections from E06-A through ByteTrack and BoT-SORT. BoT-SORT uses a width-and-height motion model where ByteTrack models aspect ratio and height. We compared the trackers with camera compensation off, then enabled sparse optical-flow compensation for E07-B. All variants used match threshold 0.90 and the same shared tracker settings. ReID stayed off.

| Run | Tracker / GMC | HOTA | IDF1 | DetA | AssA | IDSW | Frag | Median update ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E06-A | ByteTrack / off | 70.44% | 76.71% | 78.89% | 63.02% | 57 | 108 | 4.27 |
| E07-A | BoT-SORT / off | 71.52% | 78.19% | 78.75% | 65.06% | 54 | 104 | 4.35 |
| E07-B | BoT-SORT / sparseOptFlow | 73.37% | 79.56% | 79.56% | 67.76% | 38 | 103 | 23.69 |

BoT-SORT without GMC gained 1.08 points HOTA, 1.48 points IDF1 and 2.04 points AssA over ByteTrack, with three fewer ID switches. Adding GMC gained another 1.85 points HOTA, 1.36 points IDF1 and 2.70 points AssA, with 16 fewer switches. Both steps improved these metrics on both clips. GMC increased update latency by about 19 ms per frame. Carry E07-B forward for accuracy-oriented offline development. E07-A keeps the lower tracker cost and still improves identity scores on both clips.

![E07 tracking scores and update latency](assets/sportsmot/e07_tracker_comparison.png)

The latency column measures tracker updates only. Both clips are development data. The [E07 report](E07_TRACKER_COMPARISON.md) includes the replay parity check, per-clip scores, repeated timings and player identity cases verified against ground truth.

```powershell
$baseline = Join-Path $env:TEMP 'soccer-baseline-review-venv\Scripts\python.exe'
$trackeval = Join-Path $env:TEMP 'soccer-trackeval-1-3\Scripts\python.exe'
$work = 'outputs/sportsmot/e07_tracker_repeat'
$env:PYTHONPATH = Join-Path (Split-Path (Split-Path $trackeval)) 'Lib\site-packages'
$env:YOLO_AUTOINSTALL = 'false'
& $baseline tracker_comparison.py $work
if ($LASTEXITCODE -eq 0) { & $trackeval review_tracker_comparison.py $work }
```


#### Appearance-based Re-Identification

E08 tested whether appearance helps BoT-SORT beyond sparse optical-flow GMC. The native variant uses the detector's NMS-aligned feature vectors. The crop variant uses YOLO11n-cls on detection crops. Both used the installed appearance and proximity defaults. The refreshed detections and both control replays passed parity checks before ReID scoring.

| Run | Appearance input | HOTA | IDF1 | DetA | AssA | IDSW | Frag | Update ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E07-B | GMC only | 73.37% | 79.56% | 79.56% | 67.76% | 38 | 103 | 23.22 |
| E08-A | Native features | 73.28% | 79.39% | 79.47% | 67.68% | 38 | 107 | 24.38 |
| E08-B | YOLO11n-cls crops | 73.25% | 79.34% | 79.42% | 67.66% | 38 | 108 | 225.34 |

Both appearance variants slightly lowered HOTA, IDF1 and AssA on each clip. Combined ID switches remained at 38. Fragmentations rose from 103 to 107 with native features and to 108 with the crop encoder. Both variants reduced missed assignments, but added more false positives and short-lived tracks. Retain E07-B for offline development. Appearance changed association costs and produced some correct matches, but neither variant delivered a net identity gain that justified its extra CPU cost.

![E08 scores and update latency](assets/sportsmot/e08_reid.png)

Update latency includes crop encoding for E08-B. Native feature extraction is measured separately. In a reviewed crossing, a match with 0.981 cosine similarity changed GT identity. The [E08 report](E08_REID.md) includes the case, correct recoveries, resolved settings, per-clip scores and timing details. Results cover the two development clips.

```powershell
$baseline = Join-Path $env:TEMP 'soccer-baseline-review-venv\Scripts\python.exe'
$trackeval = Join-Path $env:TEMP 'soccer-trackeval-1-3\Scripts\python.exe'
$work = 'outputs/sportsmot/e08_reid_repeat'
$env:YOLO_AUTOINSTALL = 'false'
& $baseline reid_experiment.py extract $work
if ($LASTEXITCODE -ne 0) { throw 'E08 extraction failed' }
$env:PYTHONPATH = Join-Path (Split-Path (Split-Path $trackeval)) 'Lib\site-packages'
& $baseline run_reid_comparison.py $work yolo11n-cls.pt
if ($LASTEXITCODE -ne 0) { throw 'E08 comparison failed' }
& $trackeval review_reid.py $work
```


### Frozen held-out benchmark

| Stage | Decision |
|---|---|
| E00 | Frozen original control with YOLO11n at 640 and ByteTrack. |
| E01 | Accepted detector confidence 0.10 after replication. It improved recall and fragmentation, with small identity trade-offs. |
| E02 | Retained the 30-frame buffer. Longer buffers produced mixed identity results. |
| E03 | Accepted the 0.90 first-stage match threshold. It improved identity scores on both clips. |
| E04 | Retained NMS IoU 0.50. The alternatives gave less consistent tracking. |
| E05 | Accepted 960 as the speed and accuracy trade-off. The 1280 setting cost more CPU and lost HOTA on one clip. |
| E06 | Accepted YOLO11s at 960 for offline accuracy. YOLO11n at 960 remains the faster development option. |
| E07 | Accepted BoT-SORT with sparse optical-flow GMC. HOTA, IDF1 and AssA improved on both clips. |
| E08 | Kept ReID disabled. Both appearance variants added CPU cost and slightly lowered identity scores. |

| Setting | E00 | E07-B |
|---|---|---|
| Checkpoint, image size | YOLO11n, 640 | YOLO11s, 960 |
| Detector confidence, NMS IoU | 0.25, 0.50 | 0.10, 0.50 |
| Tracker | ByteTrack | BoT-SORT |
| First-stage match threshold | 0.80 | 0.90 |
| GMC | Off | sparseOptFlow |
| ReID | Off | Off |

Both use high/low/new thresholds of 0.25/0.10/0.25, a 30-frame buffer and score fusion. Inference uses CPU, rectangle padding, and the COCO person and sports ball classes.

#### Development — two clips

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 53.44% | 55.92% | 66.19% | 43.39% | 75.53% | 85.15% | 92.64% | 83.41% | 11950 | 949 | 2377 | 180 | 261 |
| E07-B | 73.37% | 79.56% | 79.56% | 67.76% | 87.30% | 89.64% | 91.83% | 96.12% | 13771 | 1225 | 556 | 38 | 103 |

#### Held-out SportsMOT validation subset — five clips from three matches

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 46.39% | 46.87% | 61.29% | 35.24% | 67.81% | 85.01% | 86.89% | 81.23% | 32816 | 4952 | 7582 | 469 | 831 |
| E07-B | 62.03% | 64.62% | 65.06% | 59.18% | 65.02% | 88.74% | 76.18% | 95.11% | 38424 | 12017 | 1974 | 140 | 372 |

E07-B improved HOTA and reduced ID switches on all five clips. Combined HOTA gained 15.64 percentage points, IDF1 gained 17.75 and AssA gained 23.94. ID switches fell from 469 to 140 and fragmentations from 831 to 372. Combined MOTA fell by 2.79 points and tracking precision fell from 86.89% to 76.18%. False positives rose from 4,952 to 12,017 despite fewer misses. The two Bayern–Dortmund clips accounted for 8,729 of the optimized false positives, and MOTA fell on both. Small-player detector recall rose from 87.59% to 95.96%. Throughput fell from 6.482 to 1.610 end-to-end CPU FPS. E07-B remains the offline choice when identity continuity matters more than throughput and false-positive load.

![Held-out accuracy and CPU throughput](assets/sportsmot/final_benchmark.png)

#### Original project clip

| Statistic | E00 | E07-B |
|---|---:|---:|
| Unique person IDs | 109 | 70 |
| Unique ball IDs | 15 | 41 |
| Mean active tracks per frame | 15.31 | 17.53 |
| Overall assignment rate | 95.63% | 92.01% |
| Short-lived person tracks | 28 | 11 |
| Median person track observations | 47 | 122 |
| Person internal gaps | 56 | 23 |
| Ball detection coverage | 22.00% | 92.67% |
| End-to-end CPU FPS | 3.841 | 2.449 |

On the unannotated project clip, unique person IDs fell from 109 to 70 while mean active person tracks rose from 15.20 to 16.86. Median person-track observations rose from 47 to 122 and internal gaps fell from 56 to 23. Ball detections covered more frames, with more assigned ball IDs and a median of one observation per ball track. These are output diagnostics. Fewer IDs and higher coverage do not establish identity accuracy, and the higher ball coverage can include false positives.

The held-out clips are from the SportsMOT validation split, with both development sources and matches excluded. Player-only ground truth cannot establish ball-tracking accuracy. The [final report](FINAL_BENCHMARK.md) includes the selection rule, costs, size-stratified results, and GT case checks. The [frozen configurations](assets/sportsmot/final_e00.json) and [optimized configuration](assets/sportsmot/final_e07_b.json) record the exact settings.

```powershell
$baseline = Join-Path $env:TEMP 'soccer-baseline-review-venv\Scripts\python.exe'
$trackeval = Join-Path $env:TEMP 'soccer-trackeval-1-3\Scripts\python.exe'
$work = 'outputs/final_benchmark_repeat'
$env:YOLO_AUTOINSTALL = 'false'
& $baseline verify_final_freeze.py assets/sportsmot/final_integrity.json
$clips = (Get-Content assets/sportsmot/final_sequences.json -Raw | ConvertFrom-Json -AsHashtable).sequences
foreach ($clip in $clips.GetEnumerator()) {
    $target = "input/sportsmot/$($clip.Key)"
    if (!(Test-Path -LiteralPath $target)) {
        & $baseline fetch_sportsmot_clip.py $target --sequence $clip.Key --start-mib $clip.Value.start_mib
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $($clip.Key)" }
    }
}
& $baseline final_benchmark.py infer $work
if ($LASTEXITCODE -ne 0) { throw 'Held-out inference failed' }
& $trackeval score_final_benchmark.py score $work
if ($LASTEXITCODE -ne 0) { throw 'Held-out scoring failed' }
& $trackeval score_final_benchmark.py review $work
& $baseline final_benchmark.py run "$work/original/E07-B" --label E07-B
if ($LASTEXITCODE -ne 0) { throw 'Original clip inference failed' }
& $trackeval score_final_benchmark.py original $work
```

[SportsMOT paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.pdf) · [Official dataset and evaluation kit](https://github.com/MCG-NJU/SportsMOT) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)
