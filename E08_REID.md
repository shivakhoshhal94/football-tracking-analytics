# E08 — Appearance-based Re-Identification

We tested whether appearance helps BoT-SORT preserve player identity after global motion compensation. E07-B is the ReID-off control. E08-A uses native YOLO11s detection features. E08-B uses the supported crop encoder with a preselected ImageNet-pretrained YOLO11n-cls checkpoint.

## Features and association

E07's cache contained detector boxes, classes and scores. We reran YOLO11s with its Detect pre-hook and used the installed Ultralytics detection predictor to reduce and concatenate the three feature-map levels and gather the retained NMS anchor rows. The inference path remained `predict()`, followed by direct tracker `update(boxes, frame, feats=...)` during replay. Calling the tracker with `model=auto` but without those features leaves native appearance inactive. Every refreshed detection matched the cached float32 coordinates, score, class and order exactly. Both ByteTrack and GMC-only BoT-SORT reproduced their archived MOT predictions and TrackEval scores before either ReID variant ran.

E08-B uses the official [YOLO11n-cls checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-cls.pt), preselected for lightweight CPU compatibility with Ultralytics' built-in ReID encoder. The provider lists AGPL-3.0 and Enterprise licenses. The file is 5,790,624 bytes with SHA-256 `c62d41bf9625777760018bf914d2e6cd472420ccd01706d97a61cb6c82502bd7`. The encoder uses the classification checkpoint's layer 9 at 224×224. It crops padded boxes in original-image coordinates, resizes and center-crops, converts BGR to RGB tensor input, and applies the predictor's normalization. The exact transforms and embedding dimensions are in the JSON. ImageNet supervision supplies generic appearance features.
[Official model and license documentation](https://docs.ultralytics.com/models/yolo11/)

All runs used YOLO11s at 960, confidence 0.10, NMS IoU 0.50 and BoT-SORT with sparseOptFlow. The high/low/new thresholds stayed at 0.25/0.10/0.25, the buffer at 30, the match threshold at 0.90 and score fusion on. All state was fresh for each run. Both ReID variants used the installed proximity threshold of 0.50 and appearance threshold of 0.80.

BoT-SORT L2-normalizes each embedding, updates an appearance EMA with weight 0.90 for the old feature, and renormalizes the result. For first-stage and unconfirmed association, it considers appearance where raw IoU is at least 0.50 and half cosine distance is at most 0.20, equivalent to cosine similarity at least 0.60. It takes the elementwise minimum of gated appearance cost and score-fused IoU cost, `1 − IoU × score`. The gates restrict appearance's ability to reduce a cost. Motion-based matching remains available for those pairs. The low-confidence association stage still uses IoU alone at threshold 0.50.

## Combined results

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps | IDs with gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E07-B | 73.37% | 87.30% | 89.64% | 79.56% | 79.56% | 67.76% | 91.83% | 96.12% | 13771 | 1225 | 556 | 38 | 103 | 81 | 4 | 24 | 15 |
| E08-A | 73.28% | 87.16% | 89.62% | 79.39% | 79.47% | 67.68% | 91.58% | 96.28% | 13794 | 1269 | 533 | 38 | 107 | 87 | 7 | 27 | 15 |
| E08-B | 73.25% | 87.11% | 89.62% | 79.34% | 79.42% | 67.66% | 91.49% | 96.33% | 13801 | 1283 | 526 | 38 | 108 | 90 | 11 | 32 | 16 |

Combined tracking metrics use TrackEval's COMBINED_SEQ against SportsMOT player-only ground truth. The cached detector inputs are common. Precision and recall above describe assigned CLEAR predictions. Short tracks have at most five observations and gaps count internal interruptions.

Both appearance variants slightly lowered HOTA, IDF1 and AssA on each clip. Combined ID switches remained at 38. Fragmentations rose from 103 to 107 with native features and to 108 with the crop encoder. Both variants reduced missed assignments, but added more false positives and short-lived tracks.

![E08 scores and update latency](assets/sportsmot/e08_reid.png)

## Per-sequence results

### v_ITo3sCnpw_k_c010

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps | IDs with gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E07-B | 72.53% | 87.40% | 88.78% | 80.55% | 78.78% | 66.87% | 92.02% | 95.96% | 7394 | 641 | 311 | 19 | 50 | 40 | 1 | 12 | 7 |
| E08-A | 72.39% | 87.06% | 88.78% | 80.32% | 78.56% | 66.79% | 91.60% | 96.13% | 7407 | 679 | 298 | 20 | 51 | 46 | 4 | 12 | 7 |
| E08-B | 72.34% | 87.03% | 88.77% | 80.23% | 78.53% | 66.74% | 91.49% | 96.24% | 7415 | 690 | 290 | 19 | 51 | 48 | 6 | 15 | 8 |

### v_2QhNRucNC7E_c017

| Run | HOTA | MOTA | MOTP | IDF1 | DetA | AssA | precision | recall | TP | FP | FN | IDSW | Frag | IDs | Short IDs | Gaps | IDs with gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E07-B | 74.28% | 87.19% | 90.64% | 78.41% | 80.52% | 68.59% | 91.61% | 96.30% | 6377 | 584 | 245 | 19 | 53 | 41 | 3 | 12 | 8 |
| E08-A | 74.26% | 87.27% | 90.61% | 78.31% | 80.58% | 68.51% | 91.54% | 96.45% | 6387 | 590 | 235 | 18 | 56 | 41 | 3 | 15 | 8 |
| E08-B | 74.24% | 87.19% | 90.61% | 78.30% | 80.52% | 68.53% | 91.50% | 96.44% | 6386 | 593 | 236 | 19 | 57 | 42 | 5 | 17 | 8 |

## Identity cases and cost checks

- Correct recovery amid overlapping red shirts on `v_ITo3sCnpw_k_c010`. Both ReID variants reactivated track 12 for GT player 7 across frames 43–58. E07-B also kept track 12 at those endpoints, so the case establishes correct recovery with ReID but no incremental gain.
- Correct appearance-supported match on the same clip at frame 375. Native ReID kept track 176 on GT player 4. Cosine similarity 0.841 reduced the motion-and-score cost from 0.731 to 0.079. This verifies that native features influenced the actual matching cost.
- Incorrect appearance-supported match in the crossing on `v_2QhNRucNC7E_c017`. At frames 235–236, E08-B track 122 moved from GT 18 to GT 5 even though the cosine similarity was 0.981 and the cost fell from 0.420 to 0.009. The boxes cover overlapping players, so high crop similarity alone cannot confirm identity.
- During the fast pan on the same clip, frames 387–388, E08-B changed GT player 0 from ID 213 to 208 while E07-B retained ID 220. The estimated GMC translation at the second endpoint was 33.8 px.

| Case | Sequence | Frames | GT ID | Predicted IDs | GMC translation px | Other GT IoU |
|---|---|---|---|---|---:|---:|
| E08-B_failure | v_2QhNRucNC7E_c017 | 387–388 | 0 | E07-B 220→220, E08-B 213→208 | 33.8 | 0.00 |

The overlays use independent frame-level GT matches at IoU ≥ 0.50. Identity continuity across these local examples can differ from TrackEval's matching. The audit samples crossing and fast-pan windows and every 50th frame. It checks where appearance reduced candidate costs and where those candidates were returned with the corresponding ID. The same/different GT columns compare with the track's last independently matched GT observation. Cost changes are pair-level diagnostics, and quite similar crops can still correspond to different players.

| Run | Sequence | Vectors | Dimensions | Missing | Sampled costs reduced | Returned same GT | Returned different GT | Returned unverified |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E08-A | v_ITo3sCnpw_k_c010 | 9295 | 128 | 0 | 352 | 302 | 0 | 50 |
| E08-A | v_2QhNRucNC7E_c017 | 7694 | 128 | 0 | 201 | 186 | 0 | 15 |
| E08-B | v_ITo3sCnpw_k_c010 | 9295 | 256 | 0 | 601 | 540 | 0 | 61 |
| E08-B | v_2QhNRucNC7E_c017 | 7694 | 256 | 0 | 478 | 413 | 2 | 56 |

The JSON includes representative cosine similarities and fused costs. Video frames and player crops remain in ignored local outputs.

## CPU cost

| Run | Scope | Median update ms | P95 update ms | Tracker-only FPS |
|---|---|---:|---:|---:|
| E07-B | v_ITo3sCnpw_k_c010 | 22.99 | 25.74 | 42.7 |
| E07-B | v_2QhNRucNC7E_c017 | 23.54 | 26.46 | 41.7 |
| E07-B | combined | 23.22 | 25.90 | 42.3 |
| E08-A | v_ITo3sCnpw_k_c010 | 24.24 | 27.44 | 40.9 |
| E08-A | v_2QhNRucNC7E_c017 | 24.52 | 28.23 | 40.3 |
| E08-A | combined | 24.38 | 27.95 | 40.7 |
| E08-B | v_ITo3sCnpw_k_c010 | 232.56 | 316.81 | 4.3 |
| E08-B | v_2QhNRucNC7E_c017 | 219.93 | 290.60 | 4.5 |
| E08-B | combined | 225.34 | 308.59 | 4.4 |

| Component | Sequence | Median ms | P95 ms |
|---|---|---:|---:|
| Native feature gather | v_ITo3sCnpw_k_c010 | 9.036 | 14.141 |
| Postprocess with feature gather | v_ITo3sCnpw_k_c010 | 11.857 | 17.602 |
| Native feature gather | v_2QhNRucNC7E_c017 | 9.070 | 14.581 |
| Postprocess with feature gather | v_2QhNRucNC7E_c017 | 11.858 | 17.817 |
| E08-A encoder | v_ITo3sCnpw_k_c010 | 0.021 | 0.031 |
| E08-A encoder | v_2QhNRucNC7E_c017 | 0.020 | 0.029 |
| E08-B encoder | v_ITo3sCnpw_k_c010 | 205.884 | 287.534 |
| E08-B encoder | v_2QhNRucNC7E_c017 | 191.863 | 261.439 |

![Per-clip HOTA change and feature extraction latency](assets/sportsmot/e08_reid_components.png)

The update timer includes GMC, association, and crop preprocessing and encoder inference for E08-B. It also includes validation and sampled audit work. E08-A's update timer uses cached features. Its native feature gather is measured separately during inference and includes map reduction and feature selection. Feature-enabled postprocessing also includes NMS and box construction, so this run does not isolate a paired incremental NMS-index overhead. Timings are one pass per clip and configuration. Tracker-only throughput excludes detector inference, frame decoding and file writes.

The float32 native feature matrices total 8.3 MiB before offsets. The refresh detector process peaked at 636.9 MiB across both clips. The replay and scoring process had a cumulative peak of 661.6 MiB. Those are process high-water marks and do not isolate incremental model RAM.

Retain E07-B for offline development. Appearance changed association costs and produced some correct matches, but neither variant delivered a net identity gain that justified its extra CPU cost.

Both clips are development data. The case review cannot estimate how reliably the features distinguish visually similar teammates, and the player-only annotations cannot establish ball-tracking accuracy.

## Reproduce

Run from the project directory with the existing E06/E07 caches, SportsMOT source footage, and the preselected crop checkpoint beside the detector weights. Choose a new output directory. Commands use the existing Windows temporary environments.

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

[Machine-readable results](assets/sportsmot/e08_reid.json)
