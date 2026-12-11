import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import psutil
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.plotting import Annotator, colors


def main(confidence=0.25, *, nms_iou=None, match_thresh=None, imgsz=640, weights=Path("yolo11n.pt")):
    video = Path("input/match_20s.mp4")
    output = Path("outputs/baseline")
    for path in (weights, video):
        if not path.is_file():
            raise FileNotFoundError(path)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    input_shapes = set()
    inference_ms = []
    shape_hook = model.model.register_forward_pre_hook(
        lambda _module, args: input_shapes.add(tuple(args[0].shape))
    )
    class_ids = {
        name: class_id
        for class_id, name in model.names.items()
        if name in {"person", "sports ball"}
    }
    if class_ids.keys() != {"person", "sports ball"}:
        raise ValueError(f"Expected person and sports ball in model names: {model.names}")
    print(f"Model classes: {len(model.names)}, selected: {class_ids}, device: {device}")

    # Track mode can discard unassigned detections. Use ByteTrack's source
    # detection indices to attach IDs while retaining every detector row.
    tracker_args = YAML.load(check_yaml("bytetrack.yaml"))
    if match_thresh is not None:
        tracker_args["match_thresh"] = match_thresh
    tracker = BYTETracker(IterableSimpleNamespace(**tracker_args))
    nms_override = {} if nms_iou is None else {"iou": nms_iou}
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open input video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"Invalid video metadata: {video}")

    screenshots = output / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    annotated_video = output / "tracked_video.mp4"
    writer = cv2.VideoWriter(str(annotated_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open output video: {annotated_video}")

    detection_counts = dict.fromkeys(class_ids, 0)
    track_ids = {name: set() for name in class_ids}
    frames_with_ball = 0
    frame_id = 0
    started = perf_counter()
    try:
        with (output / "tracks.csv").open("w", newline="", encoding="utf-8") as file:
            rows = csv.writer(file)
            rows.writerow(["frame_id", "timestamp", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"])
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = model.predict(
                    frame, imgsz=imgsz, conf=confidence, classes=list(class_ids.values()),
                    device=device, verbose=False, **nms_override,
                )[0]
                inference_ms.append(result.speed["inference"])
                boxes = result.boxes.cpu().numpy()
                ids = {int(track[-1]): int(track[4]) for track in tracker.update(boxes, frame)}
                annotator = Annotator(frame, line_width=2)
                has_ball = False
                for index, (coords, score, class_id) in enumerate(zip(boxes.xyxy, boxes.conf, boxes.cls)):
                    name = model.names[int(class_id)]
                    track_id = ids.get(index)
                    detection_counts[name] += 1
                    has_ball |= name == "sports ball"
                    label = f"{name} {score:.2f}"
                    if track_id is not None:
                        track_ids[name].add(track_id)
                        label += f" ID {track_id}"
                    annotator.box_label(coords.tolist(), label, color=colors(int(class_id), bgr=True))
                    rows.writerow([frame_id, f"{frame_id / fps:.6f}", track_id, name, float(score), *coords.tolist()])
                writer.write(annotator.result())
                frames_with_ball += has_ball
                frame_id += 1
    finally:
        capture.release()
        writer.release()
        shape_hook.remove()

    elapsed = perf_counter() - started
    if not frame_id:
        raise RuntimeError(f"No frames decoded from {video}")

    targets = {round(seconds * fps): seconds for seconds in (2, 5, 10, 15)}
    with_screenshots = cv2.VideoCapture(str(annotated_video))
    try:
        for index in range(max(targets) + 1):
            ok, frame = with_screenshots.read()
            if not ok:
                raise RuntimeError(f"Cannot decode output frame {index} for screenshots")
            if index in targets:
                path = screenshots / f"frame_{targets[index]:02d}s.png"
                if not cv2.imwrite(str(path), frame):
                    raise RuntimeError(f"Cannot write screenshot: {path}")
    finally:
        with_screenshots.release()

    summary = {
        "detector_confidence": confidence,
        "nms_iou": model.predictor.args.iou,
        "imgsz": imgsz,
        "input_shapes_nchw": sorted(input_shapes),
        "model_stride": int(model.model.stride.max()),
        "rect": model.predictor.args.rect,
        "model_inference_ms": inference_ms,
        "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
        "match_thresh": tracker_args["match_thresh"],
        "model": weights.name,
        "tracker": "ByteTrack",
        "device": device,
        "input_resolution": {"width": width, "height": height},
        "input_fps": fps,
        "processed_frames": frame_id,
        "processing_time_seconds": round(elapsed, 3),
        "average_processing_fps": round(frame_id / elapsed, 3),
        "person_detections": detection_counts["person"],
        "ball_detections": detection_counts["sports ball"],
        "unique_person_track_ids": len(track_ids["person"]),
        "unique_ball_track_ids": len(track_ids["sports ball"]),
        "frames_with_ball_detections": frames_with_ball,
    }
    summary_text = json.dumps(summary, indent=2)
    (output / "run_summary.json").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the YOLO11n + ByteTrack baseline")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float)
    parser.add_argument("--match-thresh", type=float)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--weights", type=Path, default=Path("yolo11n.pt"))
    args = parser.parse_args()
    if args.imgsz < 1:
        parser.error("--imgsz must be positive")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be in (0, 1]")
    for option in ("nms_iou", "match_thresh"):
        value = getattr(args, option)
        if value is not None and not 0 <= value <= 1:
            parser.error(f"--{option.replace(chr(95), chr(45))} must be in [0, 1]")
    main(args.confidence, nms_iou=args.nms_iou, match_thresh=args.match_thresh, imgsz=args.imgsz, weights=args.weights)
