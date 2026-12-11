"""Run the frozen pair on the preselected SportsMOT validation clips."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from src.sportsmot_benchmark import sequence_info, stage_video

CONFIGS = Path("configs")
LABELS = {"E00": "final_e00.json", "E07-B": "final_e07_b.json"}


def configurations():
    configs = {label: json.loads((CONFIGS / file).read_text()) for label, file in LABELS.items()}
    for config in configs.values():
        if hashlib.sha256(Path(config["weights"]).read_bytes()).hexdigest() != config["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {config['weights']}")
    return configs


def selection():
    return json.loads((CONFIGS / "final_selection.json").read_text())["selected"]


def metadata(folder):
    info = sequence_info(folder)
    frames = folder / info["imDir"]
    length = info.getint("seqLength")
    named = [frames / f"{n:06d}{info['imExt']}" for n in range(1, length + 1)]
    if set(named) != set(frames.glob(f"*{info['imExt']}")):
        raise ValueError(f"Incomplete or misaligned clip: {folder}")
    return info, named


def infer(output):
    configurations()
    names = selection()
    sources = {name: metadata(Path("input/sportsmot") / name) for name in names}
    descriptions = {
        name: {key: info[key] for key in ("name", "seqLength", "frameRate", "imWidth", "imHeight", "imExt")}
        for name, (info, _) in sources.items()
    }
    recorded = output / "sequence_metadata.json"
    output.mkdir(parents=True, exist_ok=True)
    if recorded.exists():
        if json.loads(recorded.read_text()) != descriptions:
            raise ValueError("Frozen dataset metadata changed")
    else:
        recorded.write_text(json.dumps(descriptions, indent=2) + "\n")
    for index, (name, (info, frames)) in enumerate(sources.items()):
        destination = output / "staged" / name / "input"
        video = destination / "match_20s.mp4"
        if not video.is_file():
            destination.mkdir(parents=True, exist_ok=False)
            stage_video(destination.parent, frames, info.getint("frameRate"),
                        (info.getint("imWidth"), info.getint("imHeight")))
        labels = tuple(LABELS) if index % 2 == 0 else tuple(reversed(LABELS))
        for label in labels:
            target = output / "held_out" / label / name
            if (target / "run_summary.json").is_file():
                continue
            subprocess.run([sys.executable, "-u", "-m", "experiments.final_benchmark", "run", str(target), "--label", label,
                            "--video", str(video)], check=True)


def run(output, label, video):
    from src.frozen_tracking import main
    import ultralytics
    import cv2

    if ultralytics.__version__ != "8.4.227" or cv2.__version__ != "5.1.0":
        raise ValueError("Frozen benchmark requires Ultralytics 8.4.227 and OpenCV 5.1.0")
    config = configurations()[label]
    output.mkdir(parents=True, exist_ok=False)
    main(config["confidence"], nms_iou=config["nms_iou"], imgsz=config["imgsz"], weights=Path(config["weights"]),
         video=video, output=output, frozen=config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "run"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", choices=LABELS)
    parser.add_argument("--video", type=Path, default=Path("input/match_20s.mp4"))
    args = parser.parse_args()
    if args.stage == "infer":
        infer(args.output)
    elif args.label:
        run(args.output, args.label, args.video)
    else:
        parser.error("run requires --label")
