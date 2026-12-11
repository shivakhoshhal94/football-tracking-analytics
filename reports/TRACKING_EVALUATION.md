# Baseline tracking diagnostics

This report uses the saved 600-frame CPU run of `input/match_20s.mp4` (1590 × 676, 30 FPS). The baseline scripts, inputs and outputs were preserved. These checks read the detector and tracker output without running inference.

## Configuration

Ultralytics 8.4.227 was confirmed by import. The local YOLO11n checkpoint is a non-end-to-end COCO detector. The script calls `predict` once per decoded frame with `imgsz=640`, `conf=0.25`, and the verified COCO IDs 0 (person) and 32 (sports ball). It chooses CUDA when available and otherwise CPU. The saved run used CPU FP32. The resolved prediction defaults include NMS IoU 0.50, class-aware NMS, a 300-detection cap, batch size 1, rectangular padding, and no augmentation, compilation or tiling. See the [configuration snapshot](../assets/tracking_diagnostics/configuration.json).

The script calls one `BYTETracker.update` for both classes on every decoded frame. It resolves the installed package's [ByteTrack YAML](../configs/bytetrack.resolved.yaml), rather than using the unused predictor `tracker` default. The YAML sets `track_high_thresh=0.25`, `track_low_thresh=0.1`, `new_track_thresh=0.25`, `track_buffer=30`, `match_thresh=0.8`, and `fuse_score=True`. The detector supplies no below-0.25 detections to the tracker, so the low-score threshold cannot recover those boxes. The CSV associates IDs with detector boxes and retains rows with blank IDs.

## Measured output

Checked all 9,607 rows. There were **zero** duplicate (frame, assigned ID) groups, IDs used across both classes, invalid boxes, or out-of-range frame rows. Box validation required finite coordinates, positive area, and bounds within the source image, allowing the right or bottom edge at the image boundary.

| Diagnostic | Person | Sports ball |
|---|---:|---:|
| Detector rows | 9,471 | 136 |
| Rows without an ID | 352 (3.72%) | 68 (50.00%) |
| Assigned observations | 9,119 | 68 |
| Distinct IDs | 109 | 15 |
| Observed frames per ID, min / median / max | 1 / 47 / 351 | 1 / 4 / 18 |
| Median time from first to last observation | 1.667 s | 0.100 s |
| Short-lived IDs / single-frame IDs | 28 / 15 | 12 / 7 |
| IDs with internal gaps / gap events | 32 / 56 | 1 / 1 |
| Unobserved frames summed across ID spans | 148 | 1 |
| Longest internal gap | 17 frames | 1 frame |
| Active IDs per frame, mean / median / max | 15.20 / 16 / 21 | 0.113 / 0 / 1 |
| Frames with zero active IDs | 2 | 532 |
| Frames with first appearances | 68 | 15 |
| First appearances in the opening frame | 21 | 0 |

An active ID is present in the CSV in that frame. A birth is the first recorded observation of an ID in this clip, including IDs already present in the opening frame. A gap is one or more missing frames between successive observations of the same ID. Short-lived means at most five distinct observed frames. The timeline plots observations only, with each row representing one ID ordered by first appearance.

![Track lengths, active IDs and first appearances](../assets/tracking_diagnostics/track_activity.png)

![Observed frames for each person and ball ID](../assets/tracking_diagnostics/track_timeline.png)

The person trajectories show interrupted observations and many short IDs. The ball trajectories are generally shorter, and half of ball detections have no associated ID. These patterns indicate fragmentation in the logged output. The CSV alone cannot establish that two IDs belong to one person, that a returning ID belongs to the same person, or why a gap occurred.

See the [numerical summary](../assets/tracking_diagnostics/summary.json), [per-frame activity](../assets/tracking_diagnostics/per_frame.csv), and [per-ID observations](../assets/tracking_diagnostics/per_track.csv).

## Ground-truth protocol

Detection diagnostics use all detector rows, including unassigned rows and ball detections. A future detector evaluation needs independent class-labeled boxes and uses those rows without requiring IDs. This tracking evaluation scores assigned person predictions only. TrackEval calls that class `pedestrian`, but the annotation definition covers all identifiable people in view, including players, officials and any identifiable spectators. The ball is outside the tracking evaluation.

Use the full image and no ignored regions on either side. TrackEval's MOT distractor preprocessing is disabled, and the runner rejects ignored GT rows or other class IDs. If any portion of the image cannot be annotated consistently, agree on a shared ignore policy and apply it to both GT and predictions before scoring. Silently omitting visible people would distort the false-positive counts.

1. In CVAT, start a private video task with the original `input/match_20s.mp4` at full resolution and no frame step. Confirm the task covers frames 0 through 599. Add a single `person` label and draw rectangle tracks. Keep a consistent ID through occlusion or re-entry when identity can be established. Mark a person outside when no box should be scored, and review interpolation at occlusions, entrances, exits and cuts.
2. Export **MOT 1.1** without media, extract `gt/gt.txt`, and confirm `person` is class 1 using the export labels if present. Spot-check first/last visible annotated frames and a box against CVAT. MOT frames are one-based. CVAT's Datumaro exporter passes its `x,y` coordinates through, so use `--gt-origin 0` for an export confirmed to use zero-based box origins. Use `--gt-origin 1` for GT already normalized to MOTChallenge. Keep export files local. [CVAT MOT export](https://docs.cvat.ai/docs/manual/advanced/formats/format-mot/) · [Datumaro exporter](https://cvat-ai.github.io/datumaro/api/_modules/datumaro/plugins/mot_format.html)
3. Before scoring, review the export for missing tracks, spurious interpolation, invalid boxes, duplicate IDs and reversed or offset frames. The runner checks basic row validity, but file structure cannot establish annotation completeness.

## Run locally

Use the baseline Python environment for diagnostics and conversion. The converter keeps the original assigned person IDs, adds one to the zero-based frame and box origins, and computes width and height as `x2 - x1` and `y2 - y1`. Its three world-coordinate fields are `-1`. It refuses to overwrite a prediction file. Choose a new file name if repeating an export. [MOTChallenge format](https://motchallenge.net/instructions/)

```powershell
python -m evaluation.tracking_diagnostics
python -m evaluation.mot_predictions outputs/baseline/tracks.csv outputs/tracking_eval/predictions/match_20s.txt
```

TrackEval 1.3.0 needs a newer Matplotlib than the baseline, so use a separate environment. With TrackEval's MOTChallenge adapter, the explicit sequence map has 600 frames, including empty frames. The runner writes HOTA, CLEAR and Identity results under a new output directory. With no valid GT, IDSW, MOTA, IDF1, HOTA, DetA and AssA are **not yet evaluated**. The tests use synthetic annotations only. [TrackEval](https://github.com/JonathonLuiten/TrackEval)

```powershell
python -m venv .venv/trackeval
.\.venv\trackeval\Scripts\python.exe -m pip install -r requirements-trackeval.txt
.\.venv\trackeval\Scripts\python.exe -m unittest discover -s tests -v
# After annotation and review
.\.venv\trackeval\Scripts\python.exe -m evaluation.run_trackeval outputs/tracking_eval/cvat/gt/gt.txt outputs/tracking_eval/predictions/match_20s.txt outputs/tracking_eval/scored --gt-origin 0
```
