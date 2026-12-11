"""Verify archived summaries and snapshot the artifacts used to freeze the final pair."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import pandas as pd

from experiments.final_benchmark import configurations

ARCHIVES = {
    "E00/E01": ("confidence_replication", "confidence_replication/combined"),
    "E02": ("e02_track_buffer", "e02_track_buffer/scored"),
    "E03": ("e03_association_threshold", "e03_association/scored"),
    "E04": ("e04_nms_iou", "e04_nms/scored"),
    "E05": ("e05_image_resolution", "e05_resolution/scored"),
    "E06": ("e06_model_capacity", "e06_capacity/scored"),
    "E07": ("e07_tracker_comparison", "e07_tracker/scored"),
    "E08": ("e08_reid", "e08_reid/scored"),
}
ASSETS = Path("assets/sportsmot")
BASELINE = Path("outputs/baseline")
ARTIFACTS = (Path("baseline_tracking.py"), Path("input/match_20s.mp4"), BASELINE / "tracks.csv",
             BASELINE / "tracked_video.mp4", BASELINE / "run_summary.json")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def archive(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main(output):
    import cv2
    import torch
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import YAML

    configs = configurations()
    files = {path.as_posix(): digest(path) for path in ARTIFACTS}
    old = archive(BASELINE / "run_summary.json")
    rows = pd.read_csv(BASELINE / "tracks.csv")
    for label, alias in [("person", "person"), ("sports ball", "ball")]:
        cls = rows[rows.class_name.eq(label)]
        if len(cls) != old[f"{alias}_detections"] or cls.track_id.nunique() != old[f"unique_{alias}_track_ids"]:
            raise ValueError(f"Original baseline rows disagree with run summary: {label}")
    if rows.frame_id.nunique() != old["processed_frames"]:
        raise ValueError("Original baseline frame count changed")
    checked = {}
    for experiment, (public, directory) in ARCHIVES.items():
        published = ASSETS / f"{public}.json"
        local = Path("outputs/sportsmot") / directory / "summary.json"
        a, b = archive(published)["combined"], archive(local)["combined"]
        for label in a:
            if any(a[label][key] != b[label][key] for key in ("scores_fraction", "counts")):
                raise ValueError(f"Archived metric mismatch: {experiment} {label}")
        checked[experiment] = {"asset_sha256": digest(published), "run_sha256": digest(local), "runs": list(a)}
    original_tracker = YAML.load("configs/bytetrack.resolved.yaml")
    e07 = archive(Path("outputs/sportsmot/e07_tracker/configs.json"))["resolved"]["E07-B"]
    if configs["E00"]["tracker"] != original_tracker or configs["E07-B"]["tracker"] != e07:
        raise ValueError("Frozen tracker parameters differ from archive")
    default_iou = DetectionPredictor(overrides={"mode": "predict"}).args.iou
    if default_iou != configs["E00"]["nms_iou"]:
        raise ValueError(f"Installed default prediction IoU differs: {default_iou}")
    e06 = archive(ASSETS / "e06_model_capacity.json")
    for label in ("E00", "E07-B"):
        config = configs[label]
        if e06["checkpoints"][config["weights"]]["sha256"] != config["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint differs from archived metadata: {label}")
    for run in e06["per_sequence"]["E06-A"].values():
        if run["model_stride"] != 32 or not run["rect"]:
            raise ValueError("Unexpected E06-A preprocessing metadata")
    for key, value in (("imgsz", e06["imgsz"]["E06-A"]), ("confidence", e06["detector"]["conf"])):
        if configs["E07-B"][key] != value:
            raise ValueError(f"Optimized detector differs from E06-A: {key}")
    if e06["detector"]["classes"] != configs["E07-B"]["classes"]:
        raise ValueError("Optimized class filter differs")
    data = {"original_sha256": files, "development_archives": checked,
            "runtime": {"python": platform.python_version(), "system": platform.platform(),
                        "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
                        "opencv_threads": cv2.getNumThreads(),
                        "packages": {name: importlib.metadata.version(name) for name in
                                     ("ultralytics", "opencv-python", "torch", "torchvision", "numpy",
                                      "pandas", "psutil", "lap")}}}
    if output.is_file():
        before = archive(output)
        if before["original_sha256"] != files or before["development_archives"] != checked:
            raise ValueError("A frozen artifact changed")
    else:
        output.write_text(json.dumps(data, indent=2) + "\n")
    print("Baseline contents, both tracker settings, checkpoint hashes and all development metric archives verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
