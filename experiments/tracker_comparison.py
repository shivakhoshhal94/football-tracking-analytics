"""Replay E06-A detections through ByteTrack and BoT-SORT."""

import argparse
import json
from pathlib import Path

from src.sportsmot_benchmark import sequence_info
from experiments.track_buffer_experiment import ROOT, SOURCES, frozen_tracker_settings, replay, score_in_environment

LABELS = ("E06-A", "E07-A", "E07-B")
E06 = ROOT / "e06_capacity"
SEQUENCES = tuple(SOURCES["E01"])


def aligned_frames(name, verify_pixels=False):
    import cv2
    import numpy as np

    sequence = Path("input/sportsmot") / name
    info = sequence_info(sequence)
    source = E06 / "E06-A" / name
    baseline = json.loads((source / "outputs/baseline/run_summary.json").read_text())
    length = info.getint("seqLength")
    shape = info.getint("imHeight"), info.getint("imWidth")
    fps = info.getfloat("frameRate")
    if (length, shape, fps) != (baseline["processed_frames"],
                              tuple(baseline["input_resolution"][k] for k in ("height", "width")),
                              baseline["input_fps"]):
        raise ValueError(f"Dataset and cached detector metadata differ: {name}")
    video = cv2.VideoCapture(str(source / "input/match_20s.mp4"))
    try:
        if not video.isOpened() or video.get(cv2.CAP_PROP_FPS) != fps:
            raise ValueError(f"Invalid staged video or FPS: {name}")
        for index in range(1, length + 1):
            ok, frame = video.read()
            if not ok or frame.shape[:2] != shape:
                raise ValueError(f"Invalid staged frame {index}: {name}")
            if verify_pixels:
                original = cv2.imread(str(sequence / info["imDir"] / f"{index:06d}{info['imExt']}"))
                if not np.array_equal(frame, original):
                    raise ValueError(f"Staged video differs from original frame {index}: {name}")
            yield frame
        if video.read()[0]:
            raise ValueError(f"Extra staged frames: {name}")
    finally:
        video.release()


def verify_scores(output):
    saved = json.loads((E06 / "scored/summary.json").read_text())
    replayed = json.loads((output / "scored/summary.json").read_text())
    pairs = [(saved["combined"]["E06-A"], replayed["combined"]["E06-A"])]
    pairs += [(saved["per_sequence"]["E06-A"][name], replayed["per_sequence"]["E06-A"][name])
              for name in SEQUENCES]
    for before, after in pairs:
        for key in ("scores_fraction", "counts", "person_ids", "short_lived", "gaps", "ids_with_gaps"):
            if before[key] != after[key]:
                raise ValueError(f"ByteTrack did not reproduce E06-A: {key}")


def main(output, eval_python):
    import cv2
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    byte = dict(frozen_tracker_settings(), match_thresh=.90)
    default_bot = YAML.load(check_yaml("botsort.yaml"))
    shared = {key: value for key, value in byte.items() if key != "tracker_type"}
    bot = dict(default_bot, **shared)
    settings = dict(zip(LABELS, (byte, dict(bot, gmc_method="none", with_reid=False),
                                dict(bot, gmc_method="sparseOptFlow", with_reid=False))))
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs.json").write_text(json.dumps({
        "ultralytics": "8.4.227", "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
        "installed_botsort_defaults": default_bot, "resolved": settings,
    }, indent=2) + "\n")
    for name in SEQUENCES:
        for _ in aligned_frames(name, verify_pixels=True):
            pass
        print(f"Verified staged frames pixel-for-pixel: {name}", flush=True)
        replay(E06 / "E06-A" / name, output / "E06-A" / name, byte,
               verify=True, images=aligned_frames(name), profile=True)
    gate = output / "control_gate"
    gate.mkdir()
    (gate / "E06-A").mkdir()
    for name in SEQUENCES:
        (gate / "E06-A" / name).mkdir()
        for file in ("replay.json", "predictions.txt", "reactivations.json"):
            (gate / "E06-A" / name / file).hardlink_to(output / "E06-A" / name / file)
    score_in_environment(eval_python, gate, ("E06-A",))
    verify_scores(gate)
    print("Both ByteTrack predictions and all saved TrackEval metrics reproduced exactly.", flush=True)

    for label in LABELS[1:]:
        for name in SEQUENCES:
            replay(E06 / "E06-A" / name, output / label / name, settings[label],
                   images=aligned_frames(name), profile=True)
    for label in reversed(LABELS):
        for name in SEQUENCES:
            repeat = output / "repeat" / label / name
            replay(E06 / "E06-A" / name, repeat, settings[label], verify=label == "E06-A",
                   images=aligned_frames(name), profile=True)
            if (repeat / "predictions.txt").read_bytes() != (output / label / name / "predictions.txt").read_bytes():
                raise ValueError(f"Repeat predictions differed: {label} {name}")
    score_in_environment(eval_python, output, LABELS)
    verify_scores(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--eval-python", required=True, type=Path)
    args = parser.parse_args()
    main(args.output.resolve(), args.eval_python.resolve())
