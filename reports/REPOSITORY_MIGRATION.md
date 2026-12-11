# Repository migration

The historical baseline script, all three local checkpoints, and the original
input, output and historical integrity paths remain in place. The storage
cleanup inventory describes the pre-migration paths and retains its original
hashes. The frozen verifier still checks the same historical records.

The following paths moved. Package imports, subprocess module invocation,
config lookups, environment commands and documentation links were updated.
Tracker updates and scoring logic were preserved.

| Before | After |
|---|---|
| `CONFIDENCE_REPLICATION.md` | `reports/CONFIDENCE_REPLICATION.md` |
| `E01_CONFIDENCE.md` | `reports/E01_CONFIDENCE.md` |
| `E02_TRACK_BUFFER.md` | `reports/E02_TRACK_BUFFER.md` |
| `E03_ASSOCIATION_THRESHOLD.md` | `reports/E03_ASSOCIATION_THRESHOLD.md` |
| `E04_NMS_IOU.md` | `reports/E04_NMS_IOU.md` |
| `E05_IMAGE_RESOLUTION.md` | `reports/E05_IMAGE_RESOLUTION.md` |
| `E06_MODEL_CAPACITY.md` | `reports/E06_MODEL_CAPACITY.md` |
| `E07_TRACKER_COMPARISON.md` | `reports/E07_TRACKER_COMPARISON.md` |
| `E08_REID.md` | `reports/E08_REID.md` |
| `FINAL_BENCHMARK.md` | `reports/FINAL_BENCHMARK.md` |
| `TRACKING_EVALUATION.md` | `reports/TRACKING_EVALUATION.md` |
| `aggregate_confidence.py` | `evaluation/aggregate_confidence.py` |
| `assets/sportsmot/final_e00.json` | `configs/final_e00.json` |
| `assets/sportsmot/final_e07_b.json` | `configs/final_e07_b.json` |
| `assets/sportsmot/final_selection.json` | `configs/final_selection.json` |
| `assets/sportsmot/final_sequences.json` | `configs/final_sequences.json` |
| `assets/tracking_diagnostics/bytetrack.resolved.yaml` | `configs/bytetrack.resolved.yaml` |
| `association_threshold_experiment.py` | `experiments/association_threshold_experiment.py` |
| `compare_confidence.py` | `evaluation/compare_confidence.py` |
| `evaluate.py` | `evaluation/evaluate.py` |
| `fetch_sportsmot_clip.py` | `experiments/fetch_sportsmot_clip.py` |
| `final_benchmark.py` | `experiments/final_benchmark.py` |
| `final_selection.py` | `experiments/final_selection.py` |
| `frozen_tracking.py` | `src/frozen_tracking.py` |
| `image_resolution_experiment.py` | `experiments/image_resolution_experiment.py` |
| `model_capacity_experiment.py` | `experiments/model_capacity_experiment.py` |
| `mot_predictions.py` | `evaluation/mot_predictions.py` |
| `nms_iou_experiment.py` | `experiments/nms_iou_experiment.py` |
| `plot_track_buffer.py` | `evaluation/plot_track_buffer.py` |
| `reid_experiment.py` | `experiments/reid_experiment.py` |
| `review_association_threshold.py` | `evaluation/review_association_threshold.py` |
| `review_model_capacity.py` | `evaluation/review_model_capacity.py` |
| `review_reid.py` | `evaluation/review_reid.py` |
| `review_tracker_comparison.py` | `evaluation/review_tracker_comparison.py` |
| `run_reid_comparison.py` | `experiments/run_reid_comparison.py` |
| `run_trackeval.py` | `evaluation/run_trackeval.py` |
| `score_final_benchmark.py` | `evaluation/score_final_benchmark.py` |
| `sportsmot_benchmark.py` | `src/sportsmot_benchmark.py` |
| `test_tracking_eval.py` | `tests/test_tracking_eval.py` |
| `track_buffer_experiment.py` | `experiments/track_buffer_experiment.py` |
| `tracker_comparison.py` | `experiments/tracker_comparison.py` |
| `tracking_diagnostics.py` | `evaluation/tracking_diagnostics.py` |
