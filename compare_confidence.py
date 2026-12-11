"""Compare saved E00 and E01 summaries and select local frame diagnostics."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from trackeval.datasets import MotChallenge2DBox

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def load_run(work, low, high):
    baseline = work / "outputs/baseline"
    run = json.loads((baseline / "run_summary.json").read_text())
    metrics = json.loads((work / "evaluation/summary.json").read_text())
    rows = pd.read_csv(baseline / "tracks.csv", dtype={"track_id": "Int64", "confidence": "float32"})
    valid = rows.x2.gt(rows.x1) & rows.y2.gt(rows.y1)
    high_mask = valid & rows.confidence.ge(high)
    low_mask = valid & rows.confidence.gt(low) & rows.confidence.lt(high)
    bands = {}
    for label, selection in [("all", rows.class_name.notna()), ("person", rows.class_name.eq("person")),
                             ("sports ball", rows.class_name.eq("sports ball"))]:
        bands[label] = {
            "high": int((selection & high_mask).sum()),
            "low": int((selection & low_mask).sum()),
            "low_with_id": int((selection & low_mask & rows.track_id.notna()).sum()),
            "other": int((selection & ~(high_mask | low_mask)).sum()),
        }
    return run, metrics, bands


def frame_matches(gt, pred, frames):
    gt_frames = {frame: rows for frame, rows in gt.groupby(0)}
    pred_frames = {frame: rows for frame, rows in pred.groupby(0)}
    counts = []
    for frame in range(1, frames + 1):
        labels = gt_frames[frame]
        tracks = pred_frames.get(frame, pred.iloc[:0])
        iou = MotChallenge2DBox._calculate_box_ious(
            labels.iloc[:, 2:6].to_numpy(), tracks.iloc[:, 2:6].to_numpy(), box_format="xywh"
        )
        # Prioritize the number of eligible matches, then IoU, without using track history.
        eligible = iou >= 0.5
        left, right = linear_sum_assignment(eligible * (min(iou.shape) + 1 + iou), maximize=True)
        matches = int(eligible[left, right].sum())
        counts.append((frame, matches, len(tracks) - matches, len(labels) - matches))
    return pd.DataFrame(counts, columns=["frame", "TP", "FP", "FN"]).set_index("frame")


def annotate_frame(work, frame, label):
    video = work / "outputs/baseline/tracked_video.mp4"
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
        ok, image = capture.read()
        if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != frame:
            raise RuntimeError(f"Could not decode MOT frame {frame} from {video}")
    finally:
        capture.release()
    cv2.rectangle(image, (8, 8), (380, 40), (15, 15, 15), -1)
    cv2.putText(image, label, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    return image


def main(e00, e01, output, tracker_config):
    # Read the recorded package thresholds, keeping the E00 and E01 mask policy identical.
    import re

    snapshot = tracker_config.read_text(encoding="utf-8")
    low, high = (float(re.search(rf"^{key}:\s*([\d.]+)", snapshot, re.M)[1])
                 for key in ["track_low_thresh", "track_high_thresh"])
    run0, m0, bands0 = load_run(e00, low, high)
    run1, m1, bands1 = load_run(e01, low, high)
    for key in ["sequence", "split", "frame_count", "source_fps", "width", "height", "gt_boxes", "gt_ids", "device"]:
        if m0[key] != m1[key]:
            raise ValueError(f"Benchmark mismatch: {key}")
    name = m0["sequence"]
    gt_path = Path("input/sportsmot") / name / "gt/gt.txt"
    gt = pd.read_csv(gt_path, header=None)
    gt[[2, 3]] += 1
    before, after = [frame_matches(gt, pd.read_csv(work / "predictions.txt", header=None), m0["frame_count"])
                     for work in (e00, e01)]
    frames = before.add_suffix("_e00").join(after.add_suffix("_e01"))
    frames["error_delta"] = after[["FP", "FN"]].sum(axis=1) - before[["FP", "FN"]].sum(axis=1)
    selection = {
        "fewer_errors": int(frames.error_delta.idxmin()),
        "more_errors": int(frames.error_delta.idxmax()),
    }

    output.mkdir(parents=True, exist_ok=False)
    frames.to_csv(output / "frame_checks.csv")
    examples = {}
    for key, frame in selection.items():
        delta = int(frames.at[frame, "error_delta"])
        if (key == "fewer_errors" and delta >= 0) or (key == "more_errors" and delta <= 0):
            continue
        values = {k: int(v) for k, v in frames.loc[frame].to_dict().items()}
        examples[key] = {"frame": frame, **values}
        images = [annotate_frame(work, frame, f"{label} | MOT frame {frame} | FP {values['FP_'+label.lower()]} / FN {values['FN_'+label.lower()]}")
                  for label, work in [("E00", e00), ("E01", e01)]]
        if not cv2.imwrite(str(output / f"{key}.png"), np.hstack(images)):
            raise RuntimeError("Could not save frame comparison")

    rates = {k: {"e00_percent": 100 * v, "e01_percent": 100 * m1["scores_fraction"][k],
                 "delta_pp": 100 * (m1["scores_fraction"][k] - v)}
             for k, v in m0["scores_fraction"].items()}
    counts = {k: {"e00": v, "e01": m1["counts"][k], "difference": m1["counts"][k] - v,
                  "relative_change_pct": 100 * (m1["counts"][k] - v) / v if v else None}
              for k, v in m0["counts"].items()}
    fps0, fps1 = run0["average_processing_fps"], run1["average_processing_fps"]
    summary = {
        "sequence": name,
        "confidence": {"e00": run0.get("detector_confidence", 0.25), "e01": run1["detector_confidence"]},
        "score_bands": {"e00": bands0, "e01": bands1},
        "rates": rates, "counts": counts,
        "fps": {"e00": fps0, "e01": fps1, "difference": round(fps1 - fps0, 3)},
        "seconds": {"e00": run0["processing_time_seconds"], "e01": run1["processing_time_seconds"]},
        "frame_examples": examples,
        "frame_error_delta_counts": {
            "fewer_errors": int(frames.error_delta.lt(0).sum()),
            "same_errors": int(frames.error_delta.eq(0).sum()),
            "more_errors": int(frames.error_delta.gt(0).sum()),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, labels, values, units in [
        (axes[0], list(rates), [v["delta_pp"] for v in rates.values()], "Percentage-point change"),
        (axes[1], ["FP", "FN", "IDSW", "Frag"],
         [counts[k]["relative_change_pct"] for k in ["FP", "FN", "IDSW", "Frag"]], "Relative change (%)"),
    ]:
        bars = ax.barh(labels, values, color="#2563a6")
        ax.bar_label(bars, fmt="%+.2f" if ax is axes[0] else "%+.1f", padding=3)
        ax.axvline(0, color="grey", linewidth=1)
        ax.margins(x=.25)
        ax.set_xlabel(units)
        ax.invert_yaxis()
    fig.suptitle("E01 minus E00 | SportsMOT football validation")
    fig.savefig(output / "comparison.png", dpi=150)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e00", type=Path)
    parser.add_argument("e01", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tracker-config", type=Path,
                        default=Path("assets/tracking_diagnostics/bytetrack.resolved.yaml"))
    args = parser.parse_args()
    main(args.e00, args.e01, args.output, args.tracker_config)
