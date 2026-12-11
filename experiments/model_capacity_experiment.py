"""Compare YOLO11n and YOLO11s with the frozen SportsMOT scoring pipeline."""

import argparse
import hashlib
import json
from pathlib import Path

from experiments.nms_iou_experiment import score
from src.sportsmot_benchmark import infer
from experiments.track_buffer_experiment import ROOT, SOURCES, frozen_tracker_settings

SIZES = {"E03-C": 640, "E05-A": 960, "E06-A": 960, "E06-B": 640}
MODELS = {label: "yolo11s.pt" if label.startswith("E06") else "yolo11n.pt" for label in SIZES}


def inspect_checkpoints(output):
    from ultralytics import YOLO, __version__
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    coco = YAML.load(check_yaml("coco.yaml"))["names"]
    models = {}
    for checkpoint in dict.fromkeys(MODELS.values()):
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(path)
        model = YOLO(checkpoint)
        if model.names != coco or model.task != "detect":
            raise ValueError(f"Unexpected COCO mapping or task: {checkpoint}")
        source = model.ckpt
        models[checkpoint] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            "parameters": sum(p.numel() for p in model.model.parameters()), "names": model.names,
            "task": model.task, "stride": model.model.stride.tolist(),
            "architecture": model.model.yaml.get("yaml_file"),
            "training_data": source["train_args"]["data"],
            "checkpoint_ultralytics": source.get("version"), "checkpoint_date": source.get("date"),
            "epoch": source.get("epoch"), "inference_ultralytics": __version__,
        }
    (output / "checkpoints.json").write_text(json.dumps(models, indent=2) + "\n")


def run_inference(output):
    frozen_tracker_settings()
    output.mkdir(parents=True, exist_ok=False)
    inspect_checkpoints(output)
    for label in ("E06-A", "E06-B"):
        for name, source in SOURCES["E01"].items():
            infer(Path("input/sportsmot") / name, output / label / name, confidence=.10, nms_iou=.50,
                  match_thresh=.90, imgsz=SIZES[label], weights=Path(MODELS[label]),
                  staged_video=(source / "input/match_20s.mp4").resolve())


def run_score(output):
    e05 = ROOT / "e05_resolution"
    saved = json.loads((e05 / "scored/summary.json").read_text())
    for label in ("E03-C", "E05-A"):
        for name in SOURCES["E01"]:
            source, destination = e05 / label / name, output / label / name
            for file in ("outputs/baseline/run_summary.json", "outputs/baseline/tracks.csv", "predictions.txt"):
                item = destination / file
                item.parent.mkdir(parents=True, exist_ok=True)
                item.hardlink_to((source / file).resolve())
    score(output, SIZES, "imgsz", stratify=True, models=MODELS)
    new = json.loads((output / "scored/summary.json").read_text())
    for label in ("E03-C", "E05-A"):
        for scope in ("per_sequence", "combined"):
            if new[scope][label] != saved[scope][label]:
                raise ValueError(f"Reused E05 control did not reproduce exactly: {label} {scope}")
    print("Both reused YOLO11n controls reproduced every saved detector, tracking and timing summary.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "score"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (run_inference if args.stage == "infer" else run_score)(args.output.resolve())
