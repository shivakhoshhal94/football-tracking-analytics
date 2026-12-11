# E01 — Detector confidence

## Hypothesis and controls

Lowering YOLO confidence from 0.25 to 0.10 lets ByteTrack use weaker detections to extend active tracks. E01 changes only this threshold. Both runs use the same YOLO11n checkpoint, image size 640, class-aware NMS IoU 0.50, COCO person and sports ball classes, Ultralytics 8.4.227, and CPU. Both processed the same 560 SportsMOT validation frames at 1280 × 720 and 25 FPS, in the same order. TrackEval 1.3.0 scored assigned person tracks using the same MOT conversion, player-only GT and evaluator settings.

The [resolved ByteTrack YAML](../configs/bytetrack.resolved.yaml) has `track_high_thresh=0.25`, `track_low_thresh=0.10`, `new_track_thresh=0.25`, `track_buffer=30`, `match_thresh=0.80`, and `fuse_score=True`. The installed detector applies a strict confidence cutoff before handing NMS output to ByteTrack. The installed tracker validates positive box size, then uses scores at or above 0.25 in the high band and scores strictly between 0.10 and 0.25 in the low band. E00 leaves the low band empty. The second stage matches low-band boxes against unmatched active tracks with IoU-only cost and a 0.50 cost threshold. Low-band boxes cannot start tracks on their own.

## Tracker input

The counts come from all post-NMS detector rows recorded immediately after each tracker call. A low-band row with an ID is an emitted second-stage association.

| Run | Class | High band | Low band | Low band with ID | Outside either band |
|---|---|---:|---:|---:|---:|
| E00 | all | 7,578 | 0 | 0 | 0 |
| E00 | person | 7,488 | 0 | 0 | 0 |
| E00 | sports ball | 90 | 0 | 0 | 0 |
| E01 | all | 7,578 | 812 | 94 | 0 |
| E01 | person | 7,488 | 740 | 94 | 0 |
| E01 | sports ball | 90 | 72 | 0 | 0 |

## Scored results

| Metric | E00 | E01 | Change |
|---|---:|---:|---:|
| HOTA | 55.57% | 55.59% | +0.02 pp |
| DetA | 65.77% | 66.39% | +0.62 pp |
| AssA | 47.27% | 46.88% | -0.39 pp |
| MOTA | 76.24% | 76.98% | +0.74 pp |
| MOTP | 84.52% | 84.41% | -0.11 pp |
| IDF1 | 58.68% | 58.55% | -0.13 pp |
| precision | 92.89% | 92.67% | -0.22 pp |
| recall | 83.75% | 84.80% | +1.05 pp |
| TP | 6,453 | 6,534 | +81 (+1.26%) |
| FP | 494 | 517 | +23 (+4.66%) |
| FN | 1,252 | 1,171 | -81 (-6.47%) |
| IDSW | 85 | 86 | +1 (+1.18%) |
| Frag | 128 | 113 | -15 (-11.72%) |
| CPU FPS | 4.987 | 5.256 | +0.269 |

E00 took 112.301 s and E01 took 106.553 s. Both timings cover decode, inference, association, annotation, CSV and MP4 writing, and release calls. They exclude input staging, checkpoint startup, screenshot extraction and TrackEval.

E01 traded fewer misses for more false positives. Recall rose 1.05 pp and fragmentations fell by 15. AssA and IDF1 declined slightly, and HOTA rose only 0.02 pp, so the results do not establish an overall tracking improvement.

![E01 changes in scores and error counts](../assets/sportsmot/e01_comparison.png)

## Frame review

Assigned person predictions were matched independently within each frame at IoU 0.50, maximizing the number of matches and then total IoU. This diagnostic omits CLEAR's temporal matching rules and is used only to select examples. There were 74 frames with fewer FP + FN, 462 unchanged and 24 with more.

| MOT frame | E00 TP / FP / FN | E01 TP / FP / FN | Change in FP + FN |
|---:|---:|---:|---:|
| 7 | 7 / 1 / 5 | 10 / 2 / 2 | -2 |
| 453 | 14 / 1 / 3 | 14 / 3 / 3 | +2 |

At MOT frame 7, E01 recovered three player matches with one extra false positive. At frame 453, E01 added two false positives while the matched and missed player counts stayed the same. Both patterns were visible in the annotated previews.

The side-by-side previews and per-frame checks stay in the local comparison directory. The [comparison summary](../assets/sportsmot/e01_summary.json) records the figures above. Full TrackEval outputs remain under each run's `evaluation/results` directory.

## Reproduce

Use the existing baseline and separate TrackEval environments. Reuse the local clip and saved E00 run. Choose unused E01 and comparison paths when repeating.

```powershell
$seq = 'input/sportsmot/v_ITo3sCnpw_k_c010'
$e00 = 'outputs/sportsmot/v_ITo3sCnpw_k_c010'
$e01 = 'outputs/sportsmot/e01_conf010'
$comparison = 'outputs/sportsmot/e01_comparison'
.\.venv\inference\Scripts\python.exe -m src.sportsmot_benchmark infer $seq $e01 --confidence 0.10
.\.venv\trackeval\Scripts\python.exe -m src.sportsmot_benchmark score $seq $e01
.\.venv\trackeval\Scripts\python.exe -m evaluation.compare_confidence $e00 $e01 $comparison
```

## Limitations and next experiment

This sequence is development data, and there is one CPU timing per setting. SportsMOT labels players, so unmatched tracks on referees and other non-players can count as false positives. Track IDs are local to each run. Single-frame matches do not establish identity consistency.

Keep 0.25 as the reference threshold. Repeat the same 0.25 versus 0.10 comparison on a second preselected SportsMOT football validation clip before deciding whether the recall trade-off generalizes.
