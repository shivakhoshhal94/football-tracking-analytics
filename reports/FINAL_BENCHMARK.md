# Frozen held-out benchmark

The final offline configuration is E07-B. This comparison freezes the entire E00 and E07-B pipelines and measures their combined effect. It does not isolate a single change.

## Development experiments and freeze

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

[E00 configuration](../configs/final_e00.json) · [E07-B configuration](../configs/final_e07_b.json) · [Checkpoint, runtime and archive verification](../assets/sportsmot/final_integrity.json)

The freeze check verified both checkpoint hashes, reconciled the original baseline CSV and run summary, matched all E00–E08 aggregate score/count summaries to local archives, and compared the tracker settings against their saved resolved configurations. The early E00 run summary omits several arguments. Its companion run and historical pipeline document confidence 0.25 and size 640. NMS IoU 0.50 resolves from the installed prediction defaults. The original code and artifacts were hashed before the held-out runs.

### Development results — two clips

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 53.44% | 55.92% | 66.19% | 43.39% | 75.53% | 85.15% | 92.64% | 83.41% | 11950 | 949 | 2377 | 180 | 261 |
| E07-B | 73.37% | 79.56% | 79.56% | 67.76% | 87.30% | 89.64% | 91.83% | 96.12% | 13771 | 1225 | 556 | 38 | 103 |

## Held-out validation subset

We intersected the official SportsMOT validation and football lists, excluded the two development sources in full, then selected in official list order round-robin across sources. Three eligible sources remained, so the five clips include two matches twice. We froze the manifest and inspected scoreboards to confirm fixture disjointness before inference. The five clips form a held-out validation subset with 3,043 frames and 40,398 annotated player boxes. We extracted the five selected clips from bounded ranges of the authors' archive.

| Clip | Sequence | Fixture | Frames |
|---|---|---|---:|
| 1 | v_dw7LOz17Omg_c053 | Bayern Munich vs Borussia Dortmund | 550 |
| 2 | v_G-vNjfx1GGc_c004 | Norwich City vs Ipswich Town | 675 |
| 3 | v_i2_L4qquVg0_c006 | Liverpool vs Manchester United | 888 |
| 4 | v_dw7LOz17Omg_c067 | Bayern Munich vs Borussia Dortmund | 450 |
| 5 | v_G-vNjfx1GGc_c008 | Norwich City vs Ipswich Town | 480 |

[Selection manifest](../configs/final_selection.json) · [Sequence metadata and archive offsets](../configs/final_sequences.json)

### Combined tracking

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 46.39% | 46.87% | 61.29% | 35.24% | 67.81% | 85.01% | 86.89% | 81.23% | 32816 | 4952 | 7582 | 469 | 831 |
| E07-B | 62.03% | 64.62% | 65.06% | 59.18% | 65.02% | 88.74% | 76.18% | 95.11% | 38424 | 12017 | 1974 | 140 | 372 |

E07-B improved HOTA and reduced ID switches on all five clips. Combined HOTA gained 15.64 percentage points, IDF1 gained 17.75 and AssA gained 23.94. ID switches fell from 469 to 140 and fragmentations from 831 to 372. Combined MOTA fell by 2.79 points and tracking precision fell from 86.89% to 76.18%. False positives rose from 4,952 to 12,017 despite fewer misses. The two Bayern–Dortmund clips accounted for 8,729 of the optimized false positives, and MOTA fell on both. Small-player detector recall rose from 87.59% to 95.96%. Throughput fell from 6.482 to 1.610 end-to-end CPU FPS. E07-B remains the offline choice when identity continuity matters more than throughput and false-positive load.

![Held-out accuracy and CPU throughput](../assets/sportsmot/final_benchmark.png)

### Combined detector-only evaluation

| Run | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 43968 | 81.33% | 88.52% | 35760 | 8208 | 4638 | 55 | 55.13% | 84.47% |
| E07-B | 58720 | 66.23% | 96.27% | 38892 | 19828 | 1506 | 135 | 80.69% | 88.62% |

| Run | Size bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---|---:|---:|---:|---:|---:|
| E00 | small | 36272 | 31771 | 4501 | 87.59% | 84.07% |
| E00 | medium | 4078 | 3944 | 134 | 96.71% | 87.66% |
| E00 | large | 48 | 45 | 3 | 93.75% | 90.35% |
| E07-B | small | 36272 | 34808 | 1464 | 95.96% | 88.24% |
| E07-B | medium | 4078 | 4036 | 42 | 98.97% | 91.82% |
| E07-B | large | 48 | 48 | 0 | 100.00% | 93.94% |

Detection scoring considers all post-NMS person boxes and uses maximum-cardinality one-to-one matching followed by IoU maximization at IoU ≥ 0.50. Duplicate FPs overlap an already matched player at IoU ≥ 0.50. Crowded recall uses GT boxes with overlap ≥ 0.10 with another GT box. GT size bins use original pixel area below 4,096, 4,096 to below 9,216, and ≥ 9,216 px². Tracking scores use assigned person boxes and TrackEval 1.3.0's COMBINED_SEQ, with equal coordinate-origin translation on predictions and annotations. Unmatched referees and other non-players may contribute false positives. SportsMOT scores players only.

![Held-out clips and recall by player size](../assets/sportsmot/final_benchmark_sizes.png)

### CPU cost and diagnostics

| Run | CPU FPS | Median model ms | P95 model ms | Median tracker ms | P95 tracker ms | Peak RAM MiB | Person IDs | Short IDs | Internal gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 6.482 | 117.8 | 185.1 | 3.63 | 6.37 | 453.1 | 609 | 161 | 488 |
| E07-B | 1.610 | 517.9 | 889.5 | 25.57 | 36.65 | 590.9 | 330 | 8 | 143 |

End-to-end FPS includes video decoding, detector prediction, tracker updates, overlays and CSV/video writes. It excludes model load, staging, screenshot extraction and scoring. Timings use one completed sequential CPU pass per configuration and clip with alternating order across clips. A host interruption stopped one E07-B run. We retained its partial files separately, reran that configuration from frame one, and used only the completed pass. Timing spans two sessions, so CPU conditions may contribute to the spread across clips. Median and P95 component times use pooled frame measurements. Peak RAM is the largest process working-set peak measured across clips. Short-lived tracks have at most five observations. Internal gaps count interruptions in a track's frame observations.

## Per-sequence results

### Clip 1 — v_dw7LOz17Omg_c053

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 36.71% | 38.31% | 49.86% | 27.10% | 51.13% | 83.70% | 80.02% | 70.20% | 6198 | 1548 | 2631 | 136 | 247 |
| E07-B | 50.65% | 52.09% | 51.81% | 49.54% | 34.57% | 87.33% | 61.46% | 93.96% | 8296 | 5202 | 533 | 42 | 139 |

| Run | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 10521 | 69.19% | 82.46% | 7280 | 3241 | 1549 | 14 | 50.87% | 82.80% |
| E07-B | 16092 | 52.39% | 95.49% | 8431 | 7661 | 398 | 49 | 82.08% | 87.17% |

| Run | Size bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---|---:|---:|---:|---:|---:|
| E00 | small | 8593 | 7080 | 1513 | 82.39% | 82.88% |
| E00 | medium | 236 | 200 | 36 | 84.75% | 80.07% |
| E00 | large | 0 | 0 | 0 | — | — |
| E07-B | small | 8593 | 8211 | 382 | 95.55% | 87.19% |
| E07-B | medium | 236 | 220 | 16 | 93.22% | 86.71% |
| E07-B | large | 0 | 0 | 0 | — | — |

| Run | CPU FPS | Median model ms | P95 model ms | Median tracker ms | P95 tracker ms | Peak RAM MiB | Person IDs | Short IDs | Internal gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 6.498 | 111.3 | 152.1 | 4.97 | 6.64 | 453.1 | 184 | 58 | 172 |
| E07-B | 2.076 | 421.0 | 469.7 | 26.41 | 31.23 | 590.9 | 99 | 0 | 41 |

### Clip 2 — v_G-vNjfx1GGc_c004

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 50.60% | 50.10% | 67.52% | 37.98% | 75.69% | 86.45% | 90.59% | 85.50% | 6957 | 723 | 1180 | 75 | 130 |
| E07-B | 64.93% | 65.57% | 75.87% | 55.58% | 81.07% | 90.49% | 87.09% | 95.60% | 7779 | 1153 | 358 | 29 | 57 |

| Run | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 8325 | 89.21% | 91.27% | 7427 | 898 | 710 | 9 | 71.30% | 86.01% |
| E07-B | 10880 | 72.63% | 97.11% | 7902 | 2978 | 235 | 14 | 87.36% | 90.29% |

| Run | Size bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---|---:|---:|---:|---:|---:|
| E00 | small | 6975 | 6297 | 678 | 90.28% | 85.58% |
| E00 | medium | 1153 | 1122 | 31 | 97.31% | 88.36% |
| E00 | large | 9 | 8 | 1 | 88.89% | 94.10% |
| E07-B | small | 6975 | 6758 | 217 | 96.89% | 89.98% |
| E07-B | medium | 1153 | 1135 | 18 | 98.44% | 92.15% |
| E07-B | large | 9 | 9 | 0 | 100.00% | 91.08% |

| Run | CPU FPS | Median model ms | P95 model ms | Median tracker ms | P95 tracker ms | Peak RAM MiB | Person IDs | Short IDs | Internal gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 6.936 | 110.5 | 138.5 | 3.51 | 4.43 | 452.9 | 88 | 14 | 67 |
| E07-B | 2.326 | 427.3 | 479.0 | 23.58 | 29.34 | 577.4 | 57 | 1 | 20 |

### Clip 3 — v_i2_L4qquVg0_c006

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 43.73% | 43.45% | 62.55% | 30.81% | 72.24% | 83.53% | 91.51% | 80.97% | 9636 | 894 | 2264 | 145 | 243 |
| E07-B | 62.48% | 66.46% | 72.31% | 54.15% | 81.41% | 87.05% | 89.15% | 93.17% | 11087 | 1350 | 813 | 49 | 92 |

| Run | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 11367 | 90.82% | 86.76% | 10324 | 1043 | 1576 | 21 | 48.60% | 83.19% |
| E07-B | 13141 | 85.24% | 94.13% | 11201 | 1940 | 699 | 39 | 71.24% | 87.01% |

| Run | Size bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---|---:|---:|---:|---:|---:|
| E00 | small | 10827 | 9267 | 1560 | 85.59% | 82.70% |
| E00 | medium | 1071 | 1055 | 16 | 98.51% | 87.59% |
| E00 | large | 2 | 2 | 0 | 100.00% | 63.67% |
| E07-B | small | 10827 | 10130 | 697 | 93.56% | 86.59% |
| E07-B | medium | 1071 | 1069 | 2 | 99.81% | 91.02% |
| E07-B | large | 2 | 2 | 0 | 100.00% | 74.80% |

| Run | CPU FPS | Median model ms | P95 model ms | Median tracker ms | P95 tracker ms | Peak RAM MiB | Person IDs | Short IDs | Internal gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 8.162 | 81.7 | 185.1 | 2.01 | 6.24 | 451.5 | 147 | 48 | 106 |
| E07-B | 1.338 | 638.6 | 1043.6 | 25.76 | 37.97 | 585.7 | 64 | 4 | 39 |

### Clip 4 — v_dw7LOz17Omg_c067

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 48.67% | 51.44% | 60.62% | 39.16% | 64.03% | 85.00% | 80.69% | 85.67% | 5962 | 1427 | 997 | 79 | 159 |
| E07-B | 63.71% | 67.52% | 57.90% | 70.11% | 46.39% | 89.06% | 65.73% | 97.23% | 6766 | 3527 | 193 | 11 | 66 |

| Run | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 8870 | 71.74% | 91.44% | 6363 | 2507 | 596 | 9 | 56.35% | 84.44% |
| E07-B | 12787 | 53.41% | 98.13% | 6829 | 5958 | 130 | 29 | 88.86% | 88.92% |

| Run | Size bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---|---:|---:|---:|---:|---:|
| E00 | small | 6613 | 6030 | 583 | 91.18% | 84.33% |
| E00 | medium | 346 | 333 | 13 | 96.24% | 86.46% |
| E00 | large | 0 | 0 | 0 | — | — |
| E07-B | small | 6613 | 6484 | 129 | 98.05% | 88.77% |
| E07-B | medium | 346 | 345 | 1 | 99.71% | 91.81% |
| E07-B | large | 0 | 0 | 0 | — | — |

| Run | CPU FPS | Median model ms | P95 model ms | Median tracker ms | P95 tracker ms | Peak RAM MiB | Person IDs | Short IDs | Internal gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 5.027 | 135.5 | 257.3 | 4.60 | 6.86 | 448.1 | 125 | 28 | 117 |
| E07-B | 1.291 | 640.0 | 998.0 | 28.09 | 39.90 | 574.2 | 73 | 1 | 36 |

### Clip 5 — v_G-vNjfx1GGc_c008

| Run | HOTA | IDF1 | DetA | AssA | MOTA | MOTP | precision | recall | TP | FP | FN | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 58.09% | 58.18% | 72.37% | 46.67% | 80.23% | 88.03% | 91.86% | 88.85% | 4063 | 360 | 510 | 34 | 52 |
| E07-B | 77.46% | 81.73% | 77.72% | 77.21% | 80.95% | 92.03% | 85.14% | 98.32% | 4496 | 785 | 77 | 9 | 18 |

| Run | Person boxes | Precision | Recall | TP | FP | FN | Duplicate FP | Crowded recall | Matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 4885 | 89.38% | 95.47% | 4366 | 519 | 207 | 2 | 86.46% | 87.70% |
| E07-B | 5820 | 77.82% | 99.04% | 4529 | 1291 | 44 | 4 | 95.31% | 91.93% |

| Run | Size bin | GT boxes | TP | FN | Recall | Matched IoU |
|---|---|---:|---:|---:|---:|---:|
| E00 | small | 3264 | 3097 | 167 | 94.88% | 87.30% |
| E00 | medium | 1272 | 1234 | 38 | 97.01% | 88.62% |
| E00 | large | 37 | 35 | 2 | 94.59% | 91.01% |
| E07-B | small | 3264 | 3225 | 39 | 98.81% | 91.43% |
| E07-B | medium | 1272 | 1267 | 5 | 99.61% | 93.08% |
| E07-B | large | 37 | 37 | 0 | 100.00% | 95.67% |

| Run | CPU FPS | Median model ms | P95 model ms | Median tracker ms | P95 tracker ms | Peak RAM MiB | Person IDs | Short IDs | Internal gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 5.382 | 133.7 | 246.8 | 2.85 | 4.46 | 447.3 | 65 | 13 | 26 |
| E07-B | 1.486 | 605.5 | 796.4 | 23.86 | 32.46 | 569.7 | 37 | 2 | 7 |

## Ground-truth case review

- At frames 291–294 of `v_dw7LOz17Omg_c053`, GT player 13 was partly overlapped by another player. E07-B kept ID 310 across the matched endpoints. E00 changed from ID 1485 to 885. The predicted boxes align with the same annotated player at both endpoints.
- At frames 269–270 of `v_dw7LOz17Omg_c067`, two players overlapped at a GT IoU of about 0.75. E00 kept GT player 11 on track 436 while E07-B changed from ID 14 to 12. The first optimized box is shifted toward the overlapping player, which makes the local assignment ambiguous even with the annotation.

Cases compare matched endpoints using independent IoU ≥ 0.50 frame assignment. The private images remain under `outputs/final_benchmark/scored`. Different IDs in these examples describe local continuity and may differ from the official CLEAR matching decision.

## Original 20-second clip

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

| Class | Run | Unique IDs | Mean active/frame | Assigned | Short IDs | Median observations | Internal gaps | Detection coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| person | E00 | 109 | 15.20 | 96.28% | 28 | 47.0 | 56 | 100.00% |
| sports ball | E00 | 15 | 0.11 | 50.00% | 12 | 4.0 | 1 | 22.00% |
| person | E07-B | 70 | 16.86 | 94.45% | 11 | 122.0 | 23 | 100.00% |
| sports ball | E07-B | 41 | 0.67 | 55.63% | 28 | 1.0 | 6 | 92.67% |

On the unannotated project clip, unique person IDs fell from 109 to 70 while mean active person tracks rose from 15.20 to 16.86. Median person-track observations rose from 47 to 122 and internal gaps fell from 56 to 23. Ball detections covered more frames, with more assigned ball IDs and a median of one observation per ball track. These are output diagnostics. Fewer IDs and higher coverage do not establish identity accuracy, and the higher ball coverage can include false positives.

The original FPS is from the archived run. The new FPS uses the same measured pipeline boundaries in a fresh run. The paired annotated video and four screenshots are private local outputs in `outputs/final_benchmark/original`. There is no verified GT for this clip, so no HOTA, IDSW or IDF1 is reported.

## Limitations and reproduction

The five clips represent three fixtures, so performance across clips is correlated. The findings do not establish full SportsMOT performance or ball-tracking accuracy. The whole configuration was frozen before held-out evaluation and held-out results were not used for parameter selection.

Run from the project directory with the two existing environments and an unused output path. The [inference requirements](../requirements.txt), [TrackEval requirements](../requirements-trackeval.txt) and frozen runtime snapshot identify the tools used. The manifest generator is `final_selection.py`. The two official lists and their original SHA-256 hashes are in the manifest.

```powershell
$baseline = '.\.venv\inference\Scripts\python.exe'
$trackeval = '.\.venv\trackeval\Scripts\python.exe'
$work = 'outputs/final_benchmark_repeat'
$env:YOLO_AUTOINSTALL = 'false'
& $baseline verify_final_freeze.py assets/sportsmot/final_integrity.json
$clips = (Get-Content configs/final_sequences.json -Raw | ConvertFrom-Json -AsHashtable).sequences
foreach ($clip in $clips.GetEnumerator()) {
    $target = "input/sportsmot/$($clip.Key)"
    if (!(Test-Path -LiteralPath $target)) {
        & $baseline -m experiments.fetch_sportsmot_clip $target --sequence $clip.Key --start-mib $clip.Value.start_mib
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $($clip.Key)" }
    }
}
& $baseline -m experiments.final_benchmark infer $work
if ($LASTEXITCODE -ne 0) { throw 'Held-out inference failed' }
& $trackeval -m evaluation.score_final_benchmark score $work
if ($LASTEXITCODE -ne 0) { throw 'Held-out scoring failed' }
& $trackeval -m evaluation.score_final_benchmark review $work
& $baseline -m experiments.final_benchmark run "$work/original/E07-B" --label E07-B
if ($LASTEXITCODE -ne 0) { throw 'Original clip inference failed' }
& $trackeval -m evaluation.score_final_benchmark original $work
```

[Machine-readable results](../assets/sportsmot/final_benchmark.json)

[SportsMOT paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.pdf) · [Official dataset and evaluation kit](https://github.com/MCG-NJU/SportsMOT) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)
