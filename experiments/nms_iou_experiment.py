"""Score the four fresh E04 detector runs and render local crowded-frame checks."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.sportsmot_benchmark import evaluate_tracks, infer, metric_values
from experiments.track_buffer_experiment import ROOT, SOURCES, frozen_tracker_settings, person_track_counts

CONFIGS = {"E03-C": .50, "E04-A": .40, "E04-B": .60, "E04-C": .70}
EVAL_IOU = .50
CROWD_IOU = .10
SIZE_BINS = {"small": (0, 4096), "medium": (4096, 9216), "large": (9216, np.inf)}


def run_inference(output):
    settings = frozen_tracker_settings()
    if settings["track_buffer"] != 30 or not settings["fuse_score"]:
        raise ValueError("Frozen ByteTrack configuration differs")
    output.mkdir(parents=True, exist_ok=False)
    for label, threshold in CONFIGS.items():
        for name, source in SOURCES["E01"].items():
            target = output / label / name
            infer(Path("input/sportsmot") / name, target, confidence=.10, nms_iou=threshold,
                  match_thresh=.90, staged_video=(source / "input/match_20s.mp4").resolve())
            if label == "E03-C":
                reference = ROOT / "e03_association/E03-C" / name / "predictions.txt"
                if (target / "predictions.txt").read_bytes() != reference.read_bytes():
                    raise ValueError(f"Fresh reference predictions differ: {name}")


def detection_frames(gt, detections, length, *, stratify=False):
    from scipy.optimize import linear_sum_assignment
    from trackeval.datasets import MotChallenge2DBox

    gt_frames = {frame: rows for frame, rows in gt.groupby(0)}
    people = detections.loc[detections.class_name.eq("person")].copy()
    people["w"] = people.x2 - people.x1
    people["h"] = people.y2 - people.y1
    people[["x1", "y1"]] += 1
    boxes = people[["frame_id", "x1", "y1", "w", "h"]]
    prediction_frames = {frame: rows.iloc[:, 1:].to_numpy()
                         for frame, rows in boxes.groupby("frame_id")}
    for frame in range(1, length + 1):
        labels = gt_frames.get(frame, gt.iloc[:0]).iloc[:, 2:6].to_numpy()
        predictions = prediction_frames.get(frame - 1, np.empty((0, 4)))
        iou = MotChallenge2DBox._calculate_box_ious(labels, predictions, box_format="xywh")
        eligible = iou >= EVAL_IOU
        a, b = linear_sum_assignment(eligible * (min(iou.shape) + 1 + iou), maximize=True)
        accepted = eligible[a, b]
        matched_gt = np.zeros(len(labels), dtype=bool)
        matched_pred = np.zeros(len(predictions), dtype=bool)
        matched_gt[a[accepted]] = True
        matched_pred[b[accepted]] = True
        duplicate = ~matched_pred & eligible[matched_gt].any(axis=0)
        gt_overlap = MotChallenge2DBox._calculate_box_ious(labels, labels, box_format="xywh")
        np.fill_diagonal(gt_overlap, 0)
        crowded = (gt_overlap >= CROWD_IOU).any(axis=1)
        counts = {
            "TP": int(matched_gt.sum()), "FP": int((~matched_pred).sum()), "FN": int((~matched_gt).sum()),
            "duplicates": int(duplicate.sum()), "crowded_gt": int(crowded.sum()),
            "crowded_matched": int((matched_gt & crowded).sum()), "detections": len(predictions),
        }
        if stratify:
            area = labels[:, 2] * labels[:, 3]
            matched_iou = np.zeros(len(labels))
            matched_iou[a[accepted]] = iou[a[accepted], b[accepted]]
            counts["matched_iou_sum"] = float(matched_iou.sum())
            for name, (lower, upper) in SIZE_BINS.items():
                in_bin = (area >= lower) & (area < upper)
                counts[f"{name}_gt"] = int(in_bin.sum())
                counts[f"{name}_matched"] = int((in_bin & matched_gt).sum())
                counts[f"{name}_iou_sum"] = float(matched_iou[in_bin].sum())
        yield frame, counts, (labels, predictions, matched_gt, matched_pred, duplicate)


def detection_metrics(counts):
    rates = {**counts, "precision": counts["TP"] / max(1, counts["TP"] + counts["FP"]),
             "recall": counts["TP"] / max(1, counts["TP"] + counts["FN"]),
             "crowded_recall": counts["crowded_matched"] / max(1, counts["crowded_gt"])}
    if "matched_iou_sum" in counts:
        rates["mean_matched_iou"] = counts["matched_iou_sum"] / max(1, counts["TP"])
        rates["sizes"] = {}
        for name in SIZE_BINS:
            gt = counts[f"{name}_gt"]
            matched = counts[f"{name}_matched"]
            rates["sizes"][name] = {
                "gt": gt, "tp": matched, "fn": gt - matched,
                "recall": matched / gt if gt else None,
                "mean_matched_iou": counts[f"{name}_iou_sum"] / matched if matched else None,
            }
    return rates


def score(output, configs=CONFIGS, parameter="nms_iou", *, stratify=False, models=None):
    scored = output / "scored"
    scored.mkdir(exist_ok=False)
    sequences = {}
    details = {label: {} for label in configs}
    latency = {label: [] for label in configs}
    old = json.loads((ROOT / "e03_association/scored/summary.json").read_text())
    for name, source in SOURCES["E01"].items():
        original_gt = source / "evaluation/gt" / name / "gt/gt.txt"
        gt_path = scored / "gt" / name / "gt/gt.txt"
        gt_path.parent.mkdir(parents=True)
        shutil.copyfile(original_gt, gt_path)
        gt = pd.read_csv(gt_path, header=None)
        length = old["frames"][name]
        sequences[name] = length
        for label, value in configs.items():
            run = output / label / name
            baseline = run / "outputs/baseline"
            info = json.loads((baseline / "run_summary.json").read_text())
            expected = (length, 25, .10, value if parameter == "nms_iou" else .50, .90, "cpu")
            keys = ("processed_frames", "input_fps", "detector_confidence", "nms_iou", "match_thresh", "device")
            if tuple(info[k] for k in keys) != expected:
                raise ValueError(f"Run metadata mismatch: {run}")
            if parameter == "imgsz" and (info["imgsz"] != value or not info["input_shapes_nchw"]):
                raise ValueError(f"Image size or measured tensor dimensions differ: {run}")
            if models is not None and info["model"] != models[label]:
                raise ValueError(f"Unexpected checkpoint: {run}")
            tracks = pd.read_csv(baseline / "tracks.csv", dtype={"track_id": "Int64"}, float_precision="round_trip")
            raw = tracks.drop(columns="track_id")
            raw.to_csv(run / "post_nms_detections.csv", index=False)
            if label == "E03-C":
                reference = ROOT / "e03_association/E03-C" / name
                previous = pd.read_csv(reference / "tracks.csv", dtype={"track_id": "Int64"}, float_precision="round_trip")
                pd.testing.assert_frame_equal(tracks, previous, check_exact=True)
                if (run / "predictions.txt").read_bytes() != (reference / "predictions.txt").read_bytes():
                    raise ValueError(f"Fresh reference predictions differ: {name}")
            table = pd.DataFrame([{"frame": n, **values} for n, values, _ in
                                  detection_frames(gt, raw, length, stratify=stratify)])
            table.to_csv(run / "detector_frames.csv", index=False)
            count = {key: float(value) if key.endswith("_iou_sum") else int(value)
                     for key, value in table.drop(columns="frame").sum().items()}
            if count["detections"] != info["person_detections"] or count["TP"] + count["FN"] != len(gt):
                raise ValueError(f"Detector counts do not reconcile: {run}")
            target = scored / "trackers" / label / "data" / f"{name}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run / "predictions.txt", target)
            details[label][name] = {
                "frames": length, "seconds": info["processing_time_seconds"],
                "fps": info["average_processing_fps"], "detector": detection_metrics(count),
                **person_track_counts(tracks),
            }
            if parameter == "imgsz":
                samples = info["model_inference_ms"]
                if len(samples) != length or not np.isfinite(samples).all() or min(samples) <= 0:
                    raise ValueError(f"Invalid model latency samples: {run}")
                latency[label].extend(samples)
                details[label][name].update(
                    input_shapes_nchw=info["input_shapes_nchw"], model_stride=info["model_stride"],
                    rect=info["rect"], peak_working_set_bytes=info["peak_working_set_bytes"],
                    inference_latency_ms=latency_stats(samples),
                )
    results, _ = evaluate_tracks(scored, sequences, tuple(configs))
    combined = {}
    for label, runs in details.items():
        for name, row in runs.items():
            rates, counts = metric_values(results[label][name]["pedestrian"])
            if label == "E03-C":
                saved = old["per_sequence"]["E03-C"][name]
                if counts != saved["counts"] or not all(
                    np.isclose(value, saved["scores_fraction"][key], rtol=0, atol=1e-12)
                    for key, value in rates.items()
                ):
                    raise ValueError(f"Fresh reference TrackEval results differ: {name}")
            row.update(scores_fraction=rates, counts=counts)
        rates, counts = metric_values(results[label]["COMBINED_SEQ"]["pedestrian"])
        if any(value != sum(row["counts"][key] for row in runs.values()) for key, value in counts.items()):
            raise ValueError(f"Aggregated counts do not reconcile: {label}")
        items = ("TP", "FP", "FN", "duplicates", "crowded_gt", "crowded_matched", "detections")
        if stratify:
            items += ("matched_iou_sum",) + tuple(f"{name}_{key}" for name in SIZE_BINS
                                                    for key in ("gt", "matched", "iou_sum"))
        detector = detection_metrics({k: sum(row["detector"][k] for row in runs.values()) for k in items})
        seconds = sum(row["seconds"] for row in runs.values())
        combined[label] = {"scores_fraction": rates, "counts": counts, "detector": detector,
                           "seconds": seconds, "fps": sum(sequences.values()) / seconds,
                           **{key: sum(row[key] for row in runs.values())
                              for key in ("person_ids", "short_lived", "gaps", "ids_with_gaps")}}
        if latency[label]:
            combined[label]["inference_latency_ms"] = latency_stats(latency[label])
            peaks = [row["peak_working_set_bytes"] for row in runs.values() if row["peak_working_set_bytes"] is not None]
            combined[label]["peak_working_set_bytes"] = max(peaks) if peaks else None
    data = {parameter: configs, "eval_iou": EVAL_IOU, "crowd_iou": CROWD_IOU,
            "detector": {"ultralytics": "8.4.227", "model": models if models is not None else "yolo11n.pt",
                         "imgsz": 640 if parameter == "nms_iou" else configs,
                         "conf": .10, "classes": [0, 32], "agnostic_nms": False,
                         "multi_label": False, "max_nms": 30000, "max_det": 300},
            "tracker": {"track_high_thresh": .25, "track_low_thresh": .10, "new_track_thresh": .25,
                        "track_buffer": 30, "match_thresh": .90, "fuse_score": True},
            "frames": sequences, "per_sequence": details, "combined": combined}
    if stratify:
        data["size_bins_px2"] = {name: [lower, None if not np.isfinite(upper) else upper]
                                 for name, (lower, upper) in SIZE_BINS.items()}
    (scored / "summary.json").write_text(json.dumps(data, indent=2) + "\n")


def latency_stats(samples):
    return {"frames": len(samples), "mean": float(np.mean(samples)),
            "median": float(np.median(samples)), "p95": float(np.percentile(samples, 95))}


def review(output, variant):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    scored = output / "scored"
    summary = json.loads((scored / "summary.json").read_text())
    combined = summary["combined"]
    labels = sorted(CONFIGS, key=CONFIGS.get)
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 6))
    for ax, title, series in [
        (axes[0, 0], "Detector-only scores at IoU 0.50", {k: [100 * combined[c]["detector"][k] for c in labels]
                                                         for k in ("precision", "recall", "crowded_recall")}),
        (axes[0, 1], "Detector-only errors", {k: [combined[c]["detector"][k] for c in labels]
                                            for k in ("FP", "FN", "duplicates")}),
        (axes[1, 0], "Combined tracking scores", {k: [100 * combined[c]["scores_fraction"][k] for c in labels]
                                                 for k in ("HOTA", "IDF1", "AssA")}),
        (axes[1, 1], "Combined identity errors", {k: [combined[c]["counts"][k] for c in labels]
                                                 for k in ("IDSW", "Frag")}),
    ]:
        for name, values in series.items():
            ax.plot([CONFIGS[k] for k in labels], values, "o-", label=name.replace("_", " "))
        ax.axvline(.50, linestyle=":", color="grey", linewidth=1)
        ax.set(title=title, xlabel="Detector NMS IoU", xticks=sorted(CONFIGS.values()),
               ylabel="Score (%)" if "scores" in title else "Count")
        ax.legend()
    fig.savefig(scored / "comparison.png", dpi=150)

    selected = {}
    for name, length in summary["frames"].items():
        frames = {label: pd.read_csv(output / label / name / "detector_frames.csv").set_index("frame")
                  for label in ("E03-C", variant)}
        left, right = frames["E03-C"], frames[variant]
        changes = pd.DataFrame({
            "errors": right.FP + right.FN - left.FP - left.FN,
            "crowded_matches": right.crowded_matched - left.crowded_matched,
        }).loc[left.crowded_gt.gt(0)]
        for outcome, direction in (("improved", 1), ("deteriorated", -1)):
            candidates = changes.loc[(changes.errors * direction).lt(0)]
            if candidates.empty:
                continue
            frame = candidates.sort_values(["crowded_matches", "errors"], ascending=[direction < 0, direction > 0]).index[0]
            change = int(changes.at[frame, "errors"])
            rank = (direction * int(changes.at[frame, "crowded_matches"]), -direction * change)
            if rank > tuple(selected.get(outcome, {}).get("rank", (-np.inf, -np.inf))):
                selected[outcome] = {"sequence": name, "frame": int(frame), "delta": change,
                                     "rank": rank,
                                     "counts": {label: {k: int(v) for k, v in rows.loc[frame].items()}
                                                for label, rows in frames.items()}}
    render_detector_cases(output, variant, selected)


def render_detector_cases(output, variant, selected, report_name="crowded_cases.json", reference="E03-C"):
    import cv2

    scored = output / "scored"
    for outcome, case in selected.items():
        name, frame = case["sequence"], case["frame"]
        gt = pd.read_csv(scored / "gt" / name / "gt/gt.txt", header=None)
        original = cv2.imread(str(Path("input/sportsmot") / name / "img1" / f"{frame:06d}.jpg"))
        images = []
        for label in (reference, variant):
            detections = pd.read_csv(output / label / name / "post_nms_detections.csv")
            _, counts, (truth, pred, matched_gt, matched_pred, duplicates) = next(
                item for item in detection_frames(gt, detections, frame) if item[0] == frame)
            image = original.copy()
            for boxes, colors in [
                (truth, [(30, 230, 60) if ok else (10, 40, 240) for ok in matched_gt]),
                (pred, [(245, 160, 10) if ok else (225, 50, 225) if dup else (0, 160, 245)
                        for ok, dup in zip(matched_pred, duplicates)]),
            ]:
                for (x, y, w, h), color in zip(boxes, colors):
                    cv2.rectangle(image, (round(x-1), round(y-1)), (round(x+w-1), round(y+h-1)), color, 2)
            cv2.rectangle(image, (8, 8), (560, 40), (15, 15, 15), -1)
            banner = f"{label} | frame {frame} | TP {counts['TP']} FP {counts['FP']} FN {counts['FN']} dup {counts['duplicates']}"
            cv2.putText(image, banner, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            images.append(image)
        if not cv2.imwrite(str(scored / f"{outcome}.png"), np.hstack(images)):
            raise RuntimeError(f"Unable to save private case: {outcome}")
    (scored / report_name).write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "score", "review"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=tuple(CONFIGS)[1:], default="E04-C")
    args = parser.parse_args()
    if args.stage == "infer":
        run_inference(args.output.resolve())
    elif args.stage == "score":
        score(args.output)
    else:
        review(args.output, args.variant)
