# Football video tracking

This project tracks people and sports balls in football footage with YOLO11 and Ultralytics trackers. SportsMOT evaluation covers players. The original E00 baseline is preserved alongside E07-B, the accuracy-oriented offline configuration.

## Install

Use Python 3.12.10 on Windows. The commands below run from the project root.

```powershell
py -3.12 -m venv .venv/inference
py -3.12 -m venv .venv/trackeval
$infer = '.\.venv\inference\Scripts\python.exe'
$eval = '.\.venv\trackeval\Scripts\python.exe'
& $infer -m pip install -r requirements.txt
& $eval -m pip install -r requirements-trackeval.txt
& $infer -m pip check
& $eval -m pip check
```

Place the official `yolo11n.pt` and `yolo11s.pt` checkpoints at the root. The frozen runner verifies both hashes. E08-B also uses `yolo11n-cls.pt`. The [E08 report](reports/E08_REID.md) records its source and hash.

## Run a custom video

Choose a clip at least 16 seconds long to cover the last screenshot sample around 15 seconds. Each run requires a new output directory.

```powershell
& $infer -m experiments.final_benchmark run outputs/scratch/custom-e00 --label E00 --video 'input/custom.mp4'
& $infer -m experiments.final_benchmark run outputs/scratch/custom-e07b --label E07-B --video 'input/custom.mp4'
```

[E00](configs/final_e00.json) uses YOLO11n at 640, confidence 0.25 and ByteTrack. [E07-B](configs/final_e07_b.json) uses YOLO11s at 960, confidence 0.10 and BoT-SORT with sparse optical-flow GMC and ReID disabled. The historical `baseline_tracking.py` retains its original behavior of writing to `outputs/baseline/`. Use the frozen runner for new videos.

For diagnostics, copy a run's `tracks.csv` and `run_summary.json` into `outputs/baseline/` inside a scratch working directory. Call `evaluation/evaluate.py` and `evaluation/tracking_diagnostics.py` by absolute script path with that scratch directory as the working directory. Both write statistical assets under the working directory.

With verified MOT ground truth for a 600-frame clip, use:

```powershell
& $eval -m evaluation.mot_predictions outputs/scratch/custom-e07b/tracks.csv outputs/scratch/custom-e07b-mot.txt --frames 600
& $eval -m evaluation.run_trackeval input/gt.txt outputs/scratch/custom-e07b-mot.txt outputs/scratch/custom-e07b-scored --gt-origin 0
```

Pass `--gt-origin 1` for one-based GT box coordinates. GT frame numbers are one-based in either case. The evaluation CLI currently assumes 600 frames. For other lengths, the existing Python `evaluate()` function accepts `frame_count`. See the [GT protocol](reports/TRACKING_EVALUATION.md).

## Results

| SportsMOT split used here | Metric | E00 | E07-B |
|---|---|---:|---:|
| Development, 2 clips | HOTA | 53.44% | 73.37% |
| Development, 2 clips | IDF1 | 55.92% | 79.56% |
| Held-out validation subset, 5 clips | HOTA | 46.39% | 62.03% |
| Held-out validation subset, 5 clips | IDF1 | 46.87% | 64.62% |
| Held-out validation subset, 5 clips | AssA | 35.24% | 59.18% |
| Held-out validation subset, 5 clips | MOTA | 67.81% | 65.02% |
| Held-out validation subset, 5 clips | ID switches | 469 | 140 |
| Held-out validation subset, 5 clips | False positives | 4,952 | 12,017 |
| Held-out validation subset, 5 clips | CPU FPS | 6.482 | 1.610 |

![Held-out accuracy and CPU throughput](assets/sportsmot/final_benchmark.png)

The held-out clips span three matches from the SportsMOT validation split. E07-B improved player identity continuity, with more false positives and lower CPU throughput. On the original unannotated clip, person IDs fell from 109 to 70. This clip supports diagnostics only, and the player-only SportsMOT protocol cannot establish ball-tracking accuracy.

## Reproduce the experiments

- [Confidence and replication](reports/E01_CONFIDENCE.md) · [Second development clip](reports/CONFIDENCE_REPLICATION.md)
- [Track buffer](reports/E02_TRACK_BUFFER.md) · [Association threshold](reports/E03_ASSOCIATION_THRESHOLD.md) · [NMS IoU](reports/E04_NMS_IOU.md)
- [Image resolution](reports/E05_IMAGE_RESOLUTION.md) · [Model capacity](reports/E06_MODEL_CAPACITY.md) · [Tracker comparison](reports/E07_TRACKER_COMPARISON.md) · [Appearance features](reports/E08_REID.md)
- [Held-out benchmark](reports/FINAL_BENCHMARK.md) · [Numerical results](assets/sportsmot/final_benchmark.json) · [Migration record](reports/REPOSITORY_MIGRATION.md)

The reports identify required local archives, checkpoints and source sequences. Use fresh scratch paths and keep historical outputs in place. The held-out report covers data acquisition, frozen inference and rescoring.

```powershell
& $eval -B -m unittest discover -s tests -v
& $infer -B verify_final_freeze.py assets/sportsmot/final_integrity.json
```

The freeze check requires the private baseline and development archives. Consult the upstream terms before redistributing models or data. [SportsMOT](https://github.com/MCG-NJU/SportsMOT) · [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

## Licensing and dataset attribution

The project source is licensed under the [GNU Affero General Public License, version 3](LICENSE). Ultralytics YOLO11, ByteTrack and BoT-SORT are used through Ultralytics and retain their upstream notices and terms. TrackEval is an MIT-licensed dependency. Package dependencies are installed separately. [Ultralytics terms](https://www.ultralytics.com/license) · [TrackEval license](https://github.com/JonathonLuiten/TrackEval/blob/master/LICENSE)

The benchmark uses SportsMOT by Cui et al. (ICCV 2023). The authors list the dataset under CC BY-NC 4.0. Obtain the data from the authors and check their terms before reuse. This repository distributes source code, statistical plots and benchmark summaries. SportsMOT data and annotations, broadcast footage and derived screenshots, private videos and model checkpoints are excluded. [SportsMOT paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.pdf) · [Official dataset release](https://huggingface.co/datasets/MCG-NJU/SportsMOT)
