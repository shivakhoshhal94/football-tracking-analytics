"""Replay the frozen baseline on one SportsMOT clip, then score it with TrackEval."""

import argparse
import configparser
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from evaluation.mot_predictions import convert


def sequence_info(sequence):
    parser = configparser.ConfigParser()
    parser.read(sequence / "seqinfo.ini", encoding="utf-8-sig")
    info = parser["Sequence"]
    if info["name"] != sequence.name:
        raise ValueError("Sequence directory and seqinfo name differ")
    return info


def infer(sequence, work, confidence=0.25, *, nms_iou=None, match_thresh=None, staged_video=None, imgsz=640, weights=None):
    info = sequence_info(sequence)
    length = info.getint("seqLength")
    fps = info.getint("frameRate")
    dimensions = info.getint("imWidth"), info.getint("imHeight")
    frames = sequence / info["imDir"]
    expected = [frames / f"{index:06d}{info['imExt']}" for index in range(1, length + 1)]
    if set(expected) != set(frames.glob(f"*{info['imExt']}")):
        raise ValueError("Frame names must cover exactly 1 through seqLength")
    (work / "input").mkdir(parents=True, exist_ok=False)
    if staged_video is None:
        stage_video(work, expected, fps, dimensions)
    else:
        # Reuse the previously pixel-verified video, never a detection cache.
        (work / "input/match_20s.mp4").hardlink_to(staged_video)
    run_baseline(work, length, fps, confidence, nms_iou, match_thresh, imgsz=imgsz, weights=weights)


def stage_video(work, expected, fps, dimensions):
    import cv2

    length = len(expected)
    video = work / "input/lossless.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), fps, dimensions)
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open the lossless FFV1 writer")
    pixels = hashlib.sha256()
    try:
        for path in expected:
            frame = cv2.imread(str(path))
            if frame is None or frame.shape[:2] != dimensions[::-1]:
                raise ValueError(f"Bad frame or dimensions: {path}")
            pixels.update(frame.tobytes())
            writer.write(frame)
    finally:
        writer.release()

    # Keep the frozen script's expected filename. OpenCV detects the AVI container.
    baseline_input = video.rename(work / "input/match_20s.mp4")
    capture = cv2.VideoCapture(str(baseline_input))
    decoded_pixels = hashlib.sha256()
    decoded_count = 0
    try:
        if capture.get(cv2.CAP_PROP_FPS) != fps:
            raise ValueError("Staged video frame rate differs from seqinfo")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            decoded_pixels.update(frame.tobytes())
            decoded_count += 1
    finally:
        capture.release()
    if decoded_count != length or decoded_pixels.digest() != pixels.digest():
        raise ValueError("Staged frames differ from the original decoded JPEGs")
    print(f"Verified {length} staged frames, pixel for pixel in order, at {fps} FPS", flush=True)



def run_baseline(work, length, fps, confidence, nms_iou, match_thresh, imgsz=640, weights=None):
    project = Path(__file__).resolve().parents[1]
    weights = project / "yolo11n.pt" if weights is None else Path(weights).resolve()
    shutil.copyfile(weights, work / weights.name)
    command = [sys.executable, "-u", str(project / "baseline_tracking.py"), "--confidence", str(confidence)]
    for option, value in [("--nms-iou", nms_iou), ("--match-thresh", match_thresh)]:
        if value is not None:
            command.extend([option, str(value)])
    command.extend(["--imgsz", str(imgsz), "--weights", weights.name])
    subprocess.run(command, cwd=work, check=True)
    baseline = work / "outputs/baseline"
    run = json.loads((baseline / "run_summary.json").read_text())
    if run["processed_frames"] != length or run["input_fps"] != fps:
        raise ValueError("Baseline failed to process the complete sequence at the source frame rate")
    print(f"Exported {convert(baseline / 'tracks.csv', work / 'predictions.txt', length)} person observations")


def evaluate_tracks(evaluation, sequence_lengths, tracker_names=("baseline",)):
    import trackeval

    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(evaluation / "gt"),
        "TRACKERS_FOLDER": str(evaluation / "trackers"),
        "OUTPUT_FOLDER": str(evaluation / "results"),
        "BENCHMARK": "sportsmot",
        "SPLIT_TO_EVAL": "val",
        "SKIP_SPLIT_FOL": True,
        "SEQ_INFO": sequence_lengths,
        "TRACKERS_TO_EVAL": list(tracker_names),
        "CLASSES_TO_EVAL": ["pedestrian"],
        "DO_PREPROC": True,
        "PRINT_CONFIG": False,
    })
    hota = trackeval.metrics.HOTA()
    metrics = [hota, trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    evaluator = trackeval.Evaluator({"PRINT_CONFIG": False, "PLOT_CURVES": False, "LOG_ON_ERROR": None})
    results, _ = evaluator.evaluate([dataset], metrics)
    return results[dataset.get_name()], hota.array_labels


def metric_values(result):
    import numpy as np

    clear = result["CLEAR"]
    rates = {key: float(np.mean(result["HOTA"][key])) for key in ["HOTA", "DetA", "AssA"]}
    rates.update(MOTA=float(clear["MOTA"]), MOTP=float(clear["MOTP"]), IDF1=float(result["Identity"]["IDF1"]),
                 precision=float(clear["CLR_Pr"]), recall=float(clear["CLR_Re"]))
    counts = {key: int(clear[field]) for key, field in {
        "TP": "CLR_TP", "FP": "CLR_FP", "FN": "CLR_FN", "IDSW": "IDSW", "Frag": "Frag"
    }.items()}
    return rates, counts


def score(sequence, work):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    info = sequence_info(sequence)
    name = info["name"]
    length = info.getint("seqLength")
    fps = info.getint("frameRate")
    width, height = info.getint("imWidth"), info.getint("imHeight")
    baseline = work / "outputs/baseline"
    run = json.loads((baseline / "run_summary.json").read_text())
    if run["processed_frames"] != length or run["input_fps"] != fps:
        raise ValueError("Baseline metadata and SportsMOT seqinfo do not align")
    annotations = []
    seen = set()
    with (sequence / "gt/gt.txt").open(newline="", encoding="utf-8-sig") as file:
        for line, row in enumerate(csv.reader(file), 1):
            frame, identity = map(int, row[:2])
            x, y, w, h, marked, category, visibility = map(float, row[2:9])
            if (not 1 <= frame <= length or identity < 0 or (frame, identity) in seen
                    or (marked, category) != (1, 1)
                    or not np.isfinite([x, y, w, h, visibility]).all()
                    or not (0 <= x < width and 0 <= y < height and w > 0 and h > 0)
                    or not (0 <= visibility <= 1)):
                raise ValueError(f"Invalid SportsMOT player row {line}")
            seen.add((frame, identity))
            # The existing converter shifts prediction origins by +1. Translate GT equally.
            annotations.append((frame, identity, x + 1, y + 1, w, h, 1, 1, visibility))
    if {frame for frame, _ in seen} != set(range(1, length + 1)):
        raise ValueError("Unexpected GT frame coverage for this sequence")

    evaluation = work / "evaluation"
    evaluation.mkdir(exist_ok=False)
    gt = evaluation / "gt" / name / "gt"
    gt.mkdir(parents=True)
    with (gt / "gt.txt").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file, lineterminator="\n").writerows(annotations)
    trackers = evaluation / "trackers"
    predictions = trackers / "baseline/data"
    predictions.mkdir(parents=True)
    shutil.copyfile(work / "predictions.txt", predictions / f"{name}.txt")
    results, thresholds = evaluate_tracks(evaluation, {name: length})
    result = results["baseline"][name]["pedestrian"]
    rates, counts = metric_values(result)
    if counts["TP"] + counts["FN"] != len(annotations):
        raise ValueError("TrackEval did not score all annotated players")
    with (work / "predictions.txt").open() as file:
        prediction_rows = sum(1 for _ in file)
    if counts["TP"] + counts["FP"] != prediction_rows:
        raise ValueError("TrackEval unexpectedly removed predictions")
    summary = {
        "sequence": name, "split": "val", "frame_count": length, "source_fps": fps,
        "width": width, "height": height, "gt_boxes": len(annotations),
        "gt_ids": len({identity for _, identity in seen}), "prediction_rows": prediction_rows,
        "gt_boxes_extending_outside_image": sum(x - 1 + w > width or y - 1 + h > height
                                                 for _, _, x, y, w, h, *_ in annotations),
        "processing_fps": run["average_processing_fps"], "device": run["device"],
        "scores_fraction": rates, "counts": counts,
    }
    (evaluation / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key in ("HOTA", "DetA", "AssA"):
        axes[0].plot(thresholds, result["HOTA"][key] * 100, label=key)
    axes[0].set(xlabel="Matching IoU threshold", ylabel="Score (%)", title="HOTA across thresholds", ylim=(0, 100))
    axes[0].legend()
    bars = axes[1].bar(list(counts)[1:], list(counts.values())[1:], color=["#a14c16", "#a14c16", "#2563a6", "#2563a6"])
    axes[1].bar_label(bars, padding=3)
    axes[1].set(title="CLEAR errors at IoU 0.50", ylabel="Count", ylim=(0, max(1, max(counts[k] for k in ("FP", "FN", "IDSW", "Frag")) * 1.18)))
    fig.savefig(evaluation / "metrics.png", dpi=150)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "score"))
    parser.add_argument("sequence", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--confidence", type=float, help="Detector threshold for inference (default: 0.25)")
    parser.add_argument("--nms-iou", type=float)
    parser.add_argument("--match-thresh", type=float)
    parser.add_argument("--staged-video", type=Path, help="Previously pixel-verified video for this sequence")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--weights", type=Path, help="Existing local checkpoint; defaults to yolo11n.pt")
    args = parser.parse_args()
    if args.stage == "infer":
        confidence = 0.25 if args.confidence is None else args.confidence
        if not 0 < confidence <= 1:
            parser.error("--confidence must be in (0, 1]")
        infer(args.sequence.resolve(), args.work.resolve(), confidence, nms_iou=args.nms_iou,
              match_thresh=args.match_thresh, staged_video=args.staged_video.resolve() if args.staged_video else None,
              imgsz=640 if args.imgsz is None else args.imgsz, weights=args.weights)
    else:
        if any(value is not None for value in (args.confidence, args.nms_iou, args.match_thresh, args.staged_video, args.imgsz, args.weights)):
            parser.error("inference options only apply to the infer stage")
        score(args.sequence.resolve(), args.work.resolve())
