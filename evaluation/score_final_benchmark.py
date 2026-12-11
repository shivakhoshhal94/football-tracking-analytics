"""Score the frozen validation runs and compare original-video diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.final_benchmark import configurations, LABELS, selection
from evaluation.mot_predictions import convert
from experiments.nms_iou_experiment import detection_frames, detection_metrics, latency_stats
from src.sportsmot_benchmark import evaluate_tracks, metric_values, sequence_info
from experiments.track_buffer_experiment import gt_matches, person_track_counts


def score(output):
    configs = configurations()
    scored = output / "scored"
    scored.mkdir(exist_ok=False)
    sequences = {}
    summary = {label: {} for label in LABELS}
    components = {label: {"model": [], "tracker": []} for label in LABELS}
    detector_counts = {label: [] for label in LABELS}
    for name in selection():
        src = Path("input/sportsmot") / name
        info = sequence_info(src)
        length = sequences[name] = info.getint("seqLength")
        dimensions = {name: info.getint(key) for name, key in (("width", "imWidth"), ("height", "imHeight"))}
        gt = pd.read_csv(src / "gt/gt.txt", header=None, usecols=range(9))
        if (not np.isfinite(gt.to_numpy()).all() or set(gt[0]) != set(range(1, length + 1))
                or gt.duplicated([0, 1]).any() or not gt[[6, 7]].eq(1).all().all()
                or not gt[1].ge(0).all() or not gt[2].between(0, dimensions["width"], inclusive="left").all()
                or not gt[3].between(0, dimensions["height"], inclusive="left").all()
                or not gt[[4, 5]].gt(0).all().all() or not gt[8].between(0, 1).all()):
            raise ValueError(f"Unexpected SportsMOT GT: {name}")
        gt[[2, 3]] += 1
        gt_path = scored / "gt" / name / "gt/gt.txt"
        gt_path.parent.mkdir(parents=True)
        gt.to_csv(gt_path, index=False, header=False)
        for label in LABELS:
            run = output / "held_out" / label / name
            recorded = json.loads((run / "run_summary.json").read_text())
            if (recorded["frozen_configuration"] != configs[label] or recorded["processed_frames"] != length
                    or recorded["input_fps"] != info.getint("frameRate") or recorded["input_resolution"] != dimensions):
                raise ValueError(f"Frozen run metadata differs: {run}")
            tracks = pd.read_csv(run / "tracks.csv", dtype={"track_id": "Int64"}, float_precision="round_trip")
            raw = tracks.drop(columns="track_id")
            raw.to_csv(run / "post_nms_detections.csv", index=False)
            samples = pd.DataFrame([{"frame": n, **values} for n, values, _ in
                                    detection_frames(gt, raw, length, stratify=True)])
            samples.to_csv(run / "detector_frames.csv", index=False)
            counts = {key: float(value) if key.endswith("_iou_sum") else int(value)
                      for key, value in samples.drop(columns="frame").sum().items()}
            if counts["detections"] != recorded["person_detections"] or counts["TP"] + counts["FN"] != len(gt):
                raise ValueError(f"Run counts do not reconcile: {run}")
            detector_counts[label].append(counts)
            prediction = scored / "trackers" / label / "data" / f"{name}.txt"
            prediction.parent.mkdir(parents=True, exist_ok=True)
            prediction_rows = convert(run / "tracks.csv", prediction, length)
            model, tracker = recorded["model_inference_ms"], recorded["tracker_update_ms"]
            if len(model) != length or len(tracker) != length:
                raise ValueError(f"Incomplete timing: {run}")
            components[label]["model"].extend(model)
            components[label]["tracker"].extend(tracker)
            summary[label][name] = {
                "frames": length, "seconds": recorded["processing_time_seconds"],
                "fps": recorded["average_processing_fps"], "detector": detection_metrics(counts),
                "prediction_rows": prediction_rows, "peak_working_set_bytes": recorded["peak_working_set_bytes"],
                "input_shapes_nchw": recorded["input_shapes_nchw"], "model": latency_stats(model),
                "tracker": latency_stats(tracker), **person_track_counts(tracks),
            }
    results, _ = evaluate_tracks(scored, sequences, tuple(LABELS))
    combined = {}
    for label, rows in summary.items():
        for name, row in rows.items():
            rates, counts = metric_values(results[label][name]["pedestrian"])
            if counts["TP"] + counts["FP"] != row["prediction_rows"]:
                raise ValueError(f"TrackEval dropped predictions: {label} {name}")
            row.update(scores_fraction=rates, counts=counts)
        rates, counts = metric_values(results[label]["COMBINED_SEQ"]["pedestrian"])
        if any(value != sum(row["counts"][key] for row in rows.values()) for key, value in counts.items()):
            raise ValueError(f"Combined counts do not reconcile: {label}")
        seconds = sum(row["seconds"] for row in rows.values())
        combined[label] = {
            "scores_fraction": rates, "counts": counts, "seconds": seconds,
            "fps": sum(sequences.values()) / seconds,
            "detector": detection_metrics({key: sum(row[key] for row in detector_counts[label])
                                           for key in detector_counts[label][0]}),
            "peak_working_set_bytes": max(row["peak_working_set_bytes"] for row in rows.values()),
            **{name: latency_stats(samples) for name, samples in components[label].items()},
            **{key: sum(row[key] for row in rows.values())
               for key in ("person_ids", "short_lived", "gaps", "ids_with_gaps")},
        }
    result = {"frames": sequences, "per_sequence": summary, "combined": combined, "configs": configs}
    (scored / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def original(output):
    import cv2

    root = output / "original"
    runs = {"E00": Path("outputs/baseline"), "E07-B": root / "E07-B"}
    info = {}
    for label, run in runs.items():
        meta = json.loads((run / "run_summary.json").read_text())
        rows = pd.read_csv(run / "tracks.csv", dtype={"track_id": "Int64"})
        frames = meta["processed_frames"]
        details = {}
        for name, detections in rows.groupby("class_name"):
            tracks = detections.dropna(subset="track_id")
            observations = tracks.groupby("track_id").frame_id.nunique()
            observations_sorted = tracks.drop_duplicates(["frame_id", "track_id"]).sort_values(["track_id", "frame_id"])
            details[name] = {
                "unique_ids": len(observations), "mean_active_tracks": float(observations.sum() / frames),
                "assignment_rate": len(tracks) / len(detections), "short_tracks": int(observations.le(5).sum()),
                "median_track_observations": float(observations.median()) if len(observations) else None,
                "internal_gaps": int(observations_sorted.groupby("track_id").frame_id.diff().gt(1).sum()),
                "detection_coverage": detections.frame_id.nunique() / frames,
            }
        info[label] = {
            "frames": frames, "fps": meta["input_fps"], "dimensions": meta["input_resolution"],
            "cpu_fps": meta["average_processing_fps"], "assignment_rate": float(rows.track_id.notna().mean()),
            "mean_active_tracks": sum(row["mean_active_tracks"] for row in details.values()), "classes": details,
        }
    before, after = info.values()
    if any(before[key] != after[key] for key in ("frames", "fps", "dimensions")):
        raise ValueError("Original and optimized videos must align")
    (root / "diagnostics.json").write_text(json.dumps(info, indent=2) + "\n")
    shots = root / "screenshots"
    shots.mkdir(exist_ok=False)
    width, height = (before["dimensions"][key] for key in ("width", "height"))
    captures = [cv2.VideoCapture(str(run / "tracked_video.mp4")) for run in runs.values()]
    video = cv2.VideoWriter(str(root / "side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            before["fps"], (width * 2, height + 40))
    try:
        if not video.isOpened() or not all(capture.isOpened() for capture in captures):
            raise ValueError("Could not open original comparison videos")
        for frame in range(before["frames"]):
            panels = []
            for label, cap in zip(runs, captures):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (height, width):
                    raise ValueError(f"Bad annotated video frame {frame}: {label}")
                image = cv2.copyMakeBorder(image, 40, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(image, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
                panels.append(image)
            image = np.hstack(panels)
            video.write(image)
            if frame in {round(before["fps"] * second) for second in (2, 5, 10, 15)}:
                if not cv2.imwrite(str(shots / f"frame_{frame:04d}.png"), image):
                    raise OSError("Could not save an original comparison screenshot")
    finally:
        video.release()
        for cap in captures:
            cap.release()


def review(output):
    import cv2
    from evaluation.plot_track_buffer import endpoint, plt
    from trackeval.datasets import MotChallenge2DBox

    scored = output / "scored"
    summary = json.loads((scored / "summary.json").read_text())
    combined = summary["combined"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for ax, metric in zip(axes.flat, ("HOTA", "IDF1", "AssA", "IDSW", "Frag", "FPS")):
        values = [100 * row["scores_fraction"][metric] if metric in row["scores_fraction"] else
                  row["fps"] if metric == "FPS" else row["counts"][metric] for row in combined.values()]
        bars = ax.bar(tuple(LABELS), values, color=["#32638c", "#347e67"])
        ax.bar_label(bars, fmt="%.2f" if metric == "FPS" or metric in combined["E00"]["scores_fraction"] else "%d",
                     padding=3)
        ax.set(title=metric, ylim=(0, max(values) * 1.18))
        ax.grid(axis="y", alpha=.2)
    fig.savefig(scored / "comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    names = list(summary["frames"])
    positions = np.arange(len(names))
    for label, offset, color in zip(LABELS, (-.17, .17), ("#32638c", "#347e67")):
        axes[0].bar(positions + offset, [100 * summary["per_sequence"][label][name]["scores_fraction"]["HOTA"]
                                        for name in names], width=.34, color=color, label=label)
        axes[1].bar(np.arange(3) + offset,
                    [100 * row["recall"] for row in combined[label]["detector"]["sizes"].values()],
                    width=.34, color=color, label=label)
    axes[0].set(title="HOTA by held-out clip", ylabel="HOTA (%)", xticks=positions,
                xticklabels=[f"Clip {n + 1}" for n in positions])
    axes[1].set(title="Detector recall by GT area", ylabel="Recall (%)", xticks=range(3),
                xticklabels=list(combined["E00"]["detector"]["sizes"]))
    for ax in axes:
        ax.legend()
        ax.grid(axis="y", alpha=.2)
    fig.savefig(scored / "sequence_and_size.png", dpi=150)
    plt.close(fig)

    cases = {}
    for name in summary["frames"]:
        truth = pd.read_csv(scored / "gt" / name / "gt/gt.txt", header=None)
        predictions = {label: pd.read_csv(scored / "trackers" / label / "data" / f"{name}.txt", header=None)
                       for label in LABELS}
        matched = {label: {(frame, gt): identity for (frame, identity), gt
                           in gt_matches(truth, prediction).items()}
                   for label, prediction in predictions.items()}
        crowd = {}
        for frame, rows in truth.groupby(0):
            boxes = rows.iloc[:, 2:6].to_numpy()
            iou = MotChallenge2DBox._calculate_box_ious(boxes, boxes, box_format="xywh")
            np.fill_diagonal(iou, 0)
            crowd.update({(frame, gt): float(overlap) for gt, overlap in zip(rows[1], iou.max(axis=1))})
        common = set(matched["E00"]) & set(matched["E07-B"])
        for end, gt in sorted(common):
            for gap in (1, 2, 3, 4, 5, 6):
                start = end - gap
                if (start, gt) not in common or any((f, gt) in common for f in range(start + 1, end)):
                    continue
                pairs = {label: [ids[(f, gt)] for f in (start, end)] for label, ids in matched.items()}
                e00, optimized = (a == b for a, b in pairs.values())
                if e00 == optimized:
                    continue
                kind = "continuity_preserved" if optimized else "continuity_lost"
                overlap = max(crowd[(f, gt)] for f in (start, end))
                if overlap >= .85:
                    continue
                if kind in cases and overlap <= cases[kind]["other_gt_iou"]:
                    continue
                panels = []
                img_dir = Path("input/sportsmot") / name / "img1"
                for label, pair in pairs.items():
                    images = [endpoint(f, identity, gt, truth, predictions[label], img_dir)
                              for f, identity in zip((start, end), pair)]
                    image = cv2.copyMakeBorder(np.hstack(images), 30, 0, 0, 0, cv2.BORDER_CONSTANT)
                    cv2.putText(image, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
                    panels.append(image)
                if not cv2.imwrite(str(scored / f"{kind}.png"), np.vstack(panels)):
                    raise OSError("Could not save private held-out review panel")
                cases[kind] = {"sequence": name, "frames": [start, end], "gt_id": gt,
                               "prediction_ids": pairs, "other_gt_iou": overlap}
    summary["identity_cases"] = cases
    (scored / "review.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "original", "review"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"score": score, "original": original, "review": review}[args.stage](args.output.resolve())
