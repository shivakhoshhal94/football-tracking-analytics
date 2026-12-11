"""Replay E01 and score E03 using the existing SportsMOT evaluation pipeline."""

import argparse
from pathlib import Path

from experiments.track_buffer_experiment import SOURCES, frozen_tracker_settings, replay, run_score

THRESHOLDS = {"E01": 0.80, "E03-A": 0.60, "E03-B": 0.70, "E03-C": 0.90}


def run_replay(output):
    settings = frozen_tracker_settings()
    if settings["match_thresh"] != THRESHOLDS["E01"]:
        raise ValueError("Unexpected E01 match threshold")
    output.mkdir(parents=True, exist_ok=False)
    for label, threshold in THRESHOLDS.items():
        for name, source in SOURCES["E01"].items():
            replay(source, output / label / name, settings,
                   match_thresh=threshold, verify=label == "E01")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "score"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "replay":
        run_replay(args.output)
    else:
        run_score(args.output, tuple(THRESHOLDS))
