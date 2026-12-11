# Confidence threshold replication

## Selection and controls

Before inference, we intersected the official SportsMOT validation and football lists, excluded the source video used in the first experiment, and selected the first listed entry with accessible frames and ground truth at 1280 × 720 and 25 FPS. This selected `v_2QhNRucNC7E_c017`, with 450 frames, 6,622 annotated player boxes and 21 GT IDs. The authors’ TAR was read in byte ranges. Extraction transferred 128 MiB and saved only the selected sequence. The extracted annotations and metadata matched the official evaluation kit. [SportsMOT release](https://huggingface.co/datasets/MCG-NJU/SportsMOT) · [Evaluation kit](https://github.com/MCG-NJU/SportsMOT/tree/main/codes/evaluation/TrackEval)

The two thresholds were run sequentially on CPU. E00 used 0.25 and E01 used 0.10. The checkpoint, image size, NMS settings, tracker configuration, frames and player-only TrackEval protocol were held fixed. The first-clip runs and reports were reused.

## Results

| Metric | First clip E00 → E01 | Replication E00 → E01 | Combined E00 → E01 |
|---|---:|---:|---:|
| HOTA | 55.57 → 55.59 (+0.02 pp) | 50.82 → 51.12 (+0.30 pp) | 53.44 → 53.58 (+0.14 pp) |
| MOTA | 76.24 → 76.98 (+0.74 pp) | 74.71 → 75.66 (+0.95 pp) | 75.53 → 76.37 (+0.84 pp) |
| IDF1 | 58.68 → 58.55 (-0.13 pp) | 52.70 → 53.28 (+0.58 pp) | 55.92 → 56.12 (+0.20 pp) |
| MOTP | 84.52 → 84.41 (-0.11 pp) | 85.89 → 85.71 (-0.18 pp) | 85.15 → 85.01 (-0.14 pp) |
| DetA | 65.77 → 66.39 (+0.62 pp) | 66.70 → 67.33 (+0.63 pp) | 66.19 → 66.82 (+0.63 pp) |
| AssA | 47.27 → 46.88 (-0.39 pp) | 38.92 → 39.02 (+0.10 pp) | 43.39 → 43.23 (-0.16 pp) |
| Precision | 92.89 → 92.67 (-0.22 pp) | 92.36 → 92.17 (-0.18 pp) | 92.64 → 92.44 (-0.20 pp) |
| Recall | 83.75 → 84.80 (+1.05 pp) | 83.01 → 84.11 (+1.10 pp) | 83.41 → 84.48 (+1.07 pp) |
| FP | 494 → 517 (+23, +4.66%) | 455 → 473 (+18, +3.96%) | 949 → 990 (+41, +4.32%) |
| FN | 1,252 → 1,171 (-81, -6.47%) | 1,125 → 1,052 (-73, -6.49%) | 2,377 → 2,223 (-154, -6.48%) |
| ID switches | 85 → 86 (+1, +1.18%) | 95 → 87 (-8, -8.42%) | 180 → 173 (-7, -3.89%) |
| Fragmentations | 128 → 113 (-15, -11.72%) | 133 → 124 (-9, -6.77%) | 261 → 237 (-24, -9.20%) |
| CPU FPS | 4.987 → 5.256 (+0.269) | 4.853 → 5.280 (+0.427) | 4.926 → 5.266 (+0.340) |

Combined tracking metrics are TrackEval 1.3.0's `COMBINED_SEQ` scores over both sequences. We submitted both saved prediction files per setting in a single evaluation. The evaluator reproduced the individual scores. Combined FPS is total frames divided by the sum of the two measured run times for that setting, with the original processing boundaries.

Recall rose and fragmentation fell on both clips. Precision fell on both. The identity trade-off did not repeat: IDF1 and AssA fell on the first clip but rose on the replication clip. ID switches also moved in opposite directions. HOTA rose slightly on both clips.

![Cross-sequence changes in confidence experiment metrics](../assets/sportsmot/confidence_replication.png)

## Tracker input

High means confidence at least 0.25. Low means strictly between 0.10 and 0.25. An emitted ID on a low-band row records a second-stage association. Ball observations are counted here and omitted from player-only scoring.

| Scope | Class | High E00 → E01 | Low E00 → E01 | Low with ID E00 → E01 |
|---|---|---:|---:|---:|
| First clip | all | 7,578 → 7,578 | 0 → 812 | 0 → 94 |
| First clip | person | 7,488 → 7,488 | 0 → 740 | 0 → 94 |
| First clip | sports ball | 90 → 90 | 0 → 72 | 0 → 0 |
| Replication clip | all | 6,593 → 6,593 | 0 → 867 | 0 → 68 |
| Replication clip | person | 6,562 → 6,562 | 0 → 794 | 0 → 68 |
| Replication clip | sports ball | 31 → 31 | 0 → 73 | 0 → 0 |
| Combined | all | 14,171 → 14,171 | 0 → 1,679 | 0 → 162 |
| Combined | person | 14,050 → 14,050 | 0 → 1,534 | 0 → 162 |
| Combined | sports ball | 121 → 121 | 0 → 145 | 0 → 0 |

The [machine-readable results](../assets/sportsmot/confidence_replication.json) include per-sequence and aggregate scores. Full TrackEval outputs and private benchmark artifacts stay in the local output directories.

## Reproduce

Use the existing baseline and TrackEval environments. Reuse the saved first-clip runs. Skip the download if the replication clip is already local, and choose a new output root for repeat runs.

```powershell
$seq = 'input/sportsmot/v_2QhNRucNC7E_c017'
$root = 'outputs/sportsmot/confidence_replication'
$py = '.\.venv\inference\Scripts\python.exe'
$eval = '.\.venv\trackeval\Scripts\python.exe'
& $py -m experiments.fetch_sportsmot_clip $seq --sequence v_2QhNRucNC7E_c017 --start-mib 848
& $py -m src.sportsmot_benchmark infer $seq "$root/e00" --confidence 0.25
& $eval -m src.sportsmot_benchmark score $seq "$root/e00"
& $py -m src.sportsmot_benchmark infer $seq "$root/e01" --confidence 0.10
& $eval -m src.sportsmot_benchmark score $seq "$root/e01"
& $eval -m evaluation.compare_confidence "$root/e00" "$root/e01" "$root/comparison"
& $eval -m evaluation.aggregate_confidence "$root/combined" --pair outputs/sportsmot/v_ITo3sCnpw_k_c010 outputs/sportsmot/e01_conf010 outputs/sportsmot/e01_comparison --pair "$root/e00" "$root/e01" "$root/comparison"
```

## Limitations

Both clips are development data. They cannot establish generalization or a test-set result. The generic person detector can track unannotated officials and other non-players, which can add false positives. FPS is based on one run per setting per clip.

Carry 0.10 into the next development experiment because the recall and fragmentation gains repeated. Keep 0.25 as the control, since the identity results are mixed and both clips were used for development.
