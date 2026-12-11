# E04 — NMS IoU optimization

## Hypothesis and controls

A higher NMS IoU limit may retain boxes for overlapping players, at the cost of retaining extra boxes on the same player. We compared NMS IoU 0.40, 0.60 and 0.70 with the E03-C reference at 0.50 on the same two SportsMOT football development clips. Each run performed fresh CPU inference on the pixel-verified staged video and started with a fresh tracker. The checkpoint, image size 640, detector confidence 0.10, class filter, track high/low thresholds 0.25/0.10, new-track threshold 0.25, track buffer 30, match threshold 0.90 and score fusion were fixed. Existing scripts still use their original defaults when no overrides are supplied.

The installed Ultralytics 8.4.227 detector filters scores strictly above 0.10, keeps each box's best class, and filters to COCO person and sports ball. Class-aware NMS offsets boxes by class before score-ordered suppression. Lower-scoring boxes with IoU above the configured limit can be removed. The installed horizontal-box path caps candidates at 30,000 before suppression and outputs at 300 per image. A separate untimed frame resolved the backend to torchvision.ops.nms. E04 changes the detector's NMS IoU only. The evaluation IoU stays at 0.50.

## Reproducibility and scoring

The post-refactor replay check reproduced 18 saved E00–E03 MOT prediction files byte for byte. Fresh E04 reference runs reproduced the saved E03-C detector rows and assignments, MOT predictions, and per-sequence TrackEval scores on both clips. Prior outputs were preserved.

Raw post-NMS boxes are saved separately as `post_nms_detections.csv` before scoring. Detector-only scoring uses every person box, including boxes with no track ID. We match boxes to player ground truth independently within each frame at IoU ≥ 0.50. Assignment maximizes the number of eligible matches, then total IoU, without using track history or detector confidence. Every unmatched prediction is an FP and every unmatched GT player is an FN. A duplicate is an unmatched prediction with IoU ≥ 0.50 to a ground-truth player already matched in that frame. Duplicate counts are a subset of FP. Crowded recall is recall for GT boxes that overlap another GT box by IoU ≥ 0.10 in the same frame.

TrackEval scores only assigned person tracks. Combined TrackEval results use `COMBINED_SEQ`. Combined detector rates use pooled detection counts. Short IDs appear on at most five observed frames. An internal gap is one or more missing frames between successive observations of the same ID. IDs and gaps are summed per sequence.

## Combined detector-only results

| Run | NMS IoU | Person boxes | Precision | Recall | FP | FN | Duplicate FP | Crowded recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 0.50 | 15,584 | 86.15% | 93.71% | 2,158 | 901 | 114 | 75.64% |
| E04-A | 0.40 | 15,209 | 87.77% | 93.17% | 1,860 | 978 | 15 | 72.65% |
| E04-B | 0.60 | 16,297 | 82.98% | 94.40% | 2,773 | 803 | 507 | 79.13% |
| E04-C | 0.70 | 17,448 | 77.88% | 94.85% | 3,859 | 738 | 1,397 | 81.34% |

## Combined tracking results

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | IDs | Short IDs | Internal gaps | Seconds | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 57.76% | 79.08% | 84.67% | 64.40% | 68.54% | 48.93% | 91.93% | 87.53% | 1,101 | 1,787 | 109 | 195 | 108 | 7 | 66 | 164.636 | 6.135 |
| E04-A | 56.75% | 78.97% | 84.73% | 62.43% | 68.35% | 47.36% | 92.06% | 87.19% | 1,078 | 1,836 | 99 | 196 | 108 | 5 | 58 | 146.191 | 6.909 |
| E04-B | 57.39% | 79.19% | 84.62% | 64.37% | 68.53% | 48.29% | 91.68% | 87.97% | 1,144 | 1,724 | 113 | 192 | 113 | 11 | 79 | 150.621 | 6.706 |
| E04-C | 54.73% | 77.75% | 84.62% | 59.92% | 67.99% | 44.31% | 90.35% | 88.25% | 1,351 | 1,683 | 154 | 181 | 135 | 25 | 118 | 152.087 | 6.641 |

End-to-end CPU FPS includes video decoding, detector inference, association, annotation, CSV and MP4 writing, and release calls. It excludes staging, model startup, screenshot extraction, detector-only scoring and TrackEval. Combined FPS is total frames divided by total measured time. The single measurements are separate from tracker-only replay speed.

At 0.40, fewer duplicate boxes and higher detector precision came with lower crowded recall, and the two clips disagreed on whether tracking improved. At 0.60, crowded recall rose 3.49 pp and detector false negatives fell by 98, but duplicate false positives rose by 393. Combined HOTA fell 0.37 pp and AssA fell 0.64 pp, with four more ID switches. At 0.70, crowded recall was highest, but duplicate false positives rose to 1,397 and HOTA, IDF1 and AssA fell on both clips. Fewer fragmentations at 0.70 came alongside 45 more ID switches.

![NMS IoU effects on detector and tracking results](../assets/sportsmot/e04_nms_iou.png)

## Per-sequence results

### v_ITo3sCnpw_k_c010

| Run | NMS IoU | Person boxes | Precision | Recall | FP | FN | Duplicate FP | Crowded recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 0.50 | 8,228 | 87.72% | 93.68% | 1,010 | 487 | 25 | 73.60% |
| E04-A | 0.40 | 8,106 | 88.61% | 93.23% | 923 | 522 | 5 | 71.57% |
| E04-B | 0.60 | 8,521 | 85.20% | 94.22% | 1,261 | 445 | 190 | 76.63% |
| E04-C | 0.70 | 8,988 | 81.17% | 94.69% | 1,692 | 409 | 567 | 79.55% |

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | IDs | Short IDs | Internal gaps | Seconds | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 57.67% | 80.05% | 84.19% | 63.41% | 68.29% | 49.04% | 92.47% | 87.87% | 551 | 935 | 51 | 85 | 54 | 1 | 25 | 83.150 | 6.735 |
| E04-A | 58.44% | 80.04% | 84.22% | 64.28% | 68.30% | 50.32% | 92.51% | 87.70% | 547 | 948 | 43 | 87 | 54 | 0 | 18 | 80.425 | 6.963 |
| E04-B | 57.95% | 80.26% | 84.15% | 64.40% | 68.33% | 49.43% | 92.28% | 88.33% | 569 | 899 | 53 | 84 | 55 | 1 | 30 | 85.816 | 6.526 |
| E04-C | 52.82% | 79.39% | 84.11% | 55.65% | 68.15% | 41.27% | 91.35% | 88.68% | 647 | 872 | 69 | 76 | 64 | 8 | 44 | 82.131 | 6.818 |

### v_2QhNRucNC7E_c017

| Run | NMS IoU | Person boxes | Precision | Recall | FP | FN | Duplicate FP | Crowded recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 0.50 | 7,356 | 84.39% | 93.75% | 1,148 | 414 | 89 | 77.62% |
| E04-A | 0.40 | 7,103 | 86.81% | 93.11% | 937 | 456 | 10 | 73.69% |
| E04-B | 0.60 | 7,776 | 80.56% | 94.59% | 1,512 | 358 | 317 | 81.55% |
| E04-C | 0.70 | 8,460 | 74.39% | 95.03% | 2,167 | 329 | 830 | 83.08% |

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | IDs | Short IDs | Internal gaps | Seconds | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E03-C | 57.86% | 77.95% | 85.23% | 65.54% | 68.84% | 48.81% | 91.30% | 87.13% | 550 | 852 | 58 | 110 | 54 | 6 | 41 | 81.486 | 5.522 |
| E04-A | 54.71% | 77.73% | 85.32% | 60.28% | 68.43% | 43.93% | 91.52% | 86.59% | 531 | 888 | 56 | 109 | 54 | 5 | 40 | 65.766 | 6.842 |
| E04-B | 56.73% | 77.95% | 85.17% | 64.34% | 68.78% | 46.97% | 90.98% | 87.54% | 575 | 825 | 60 | 108 | 58 | 10 | 49 | 64.805 | 6.944 |
| E04-C | 56.85% | 75.84% | 85.22% | 64.85% | 67.83% | 47.81% | 89.19% | 87.75% | 704 | 811 | 85 | 105 | 71 | 17 | 74 | 69.956 | 6.433 |

## Crowded-frame review

The private side-by-side previews compare E03-C with E04-C. We selected frames containing overlapping GT players, prioritized changes in crowded-player matches, and used total FP + FN to identify gains and losses. Blue boxes are matched predictions, green boxes are matched GT, red boxes are missed GT, purple boxes are duplicate predictions, and orange boxes are other false positives.

- **Recovered players.** In the first clip at MOT frame 473, 0.70 matched both previously missed overlapping players. Crowded matches went from 2 of 4 to 4 of 4, with one additional duplicate FP.
- **More boxes, fewer matches.** In the second clip at frame 242, 0.70 produced seven more boxes, including five duplicate FPs. It matched one fewer player and raised total FP from 6 to 14. The extra boxes visibly cluster around already detected players.

The clips contain player-only annotations. Unmatched predictions on referees and other non-players count as false positives. A local box match does not establish identity accuracy. These two development clips and single timings cannot establish generalization or a speed difference.

Keep E03-C for the next development experiment: NMS IoU 0.50, detector confidence 0.10, and ByteTrack match threshold 0.90. It had the best combined HOTA, IDF1 and AssA. The 0.40 and 0.60 settings improved some scores on the first clip and lost ground on the second.

## Reproduce

Use the existing baseline and TrackEval environments, pixel-verified E01 staged videos and local SportsMOT frames and GT. Choose a fresh work path.

```powershell
$work = 'outputs/sportsmot/e04_nms_repeat'
.\.venv\inference\Scripts\python.exe -m experiments.nms_iou_experiment infer $work
.\.venv\trackeval\Scripts\python.exe -m experiments.nms_iou_experiment score $work
.\.venv\trackeval\Scripts\python.exe -m experiments.nms_iou_experiment review $work --variant E04-C
```

The [machine-readable results](../assets/sportsmot/e04_nms_iou.json) include detector-only and tracking metrics and the reviewed frame counts. Raw boxes, full TrackEval results, and private media remain in ignored output directories.
