import argparse
import csv
import math
import shutil
from pathlib import Path


def ground_truth_rows(source, frame_count, origin):
    seen = set()
    with source.open(newline="", encoding="utf-8-sig") as file:
        for line, row in enumerate(csv.reader(file), 1):
            if len(row) not in (9, 10):
                raise ValueError(f"GT line {line}: expected MOT ground truth columns")
            frame, identity = map(int, row[:2])
            x, y, width, height, marked, category, visibility = map(float, row[2:9])
            if not (1 <= frame <= frame_count and identity > 0) or (frame, identity) in seen:
                raise ValueError(f"GT line {line}: invalid frame/ID or duplicate observation")
            if marked != 1 or category != 1:
                raise ValueError(f"GT line {line}: this protocol requires marked person class 1 and no ignores")
            if (not all(map(math.isfinite, (x, y, width, height, visibility)))
                or min(x, y) < origin or min(width, height) <= 0 or not 0 <= visibility <= 1):
                raise ValueError(f"GT line {line}: invalid box or visibility")
            seen.add((frame, identity))
            yield (frame, identity, x + 1 - origin, y + 1 - origin, width, height, 1, 1, visibility)


def evaluate(gt, predictions, destination, frame_count=600, *, gt_origin):
    import trackeval

    sequence = "match_20s"
    annotations = list(ground_truth_rows(gt, frame_count, gt_origin))
    if not annotations:
        raise ValueError("Provide nonempty ground truth before running TrackEval")
    if not predictions.is_file():
        raise FileNotFoundError(predictions)
    destination.mkdir(parents=True, exist_ok=False)
    gt_dir = destination / "gt" / sequence / "gt"
    prediction_dir = destination / "trackers" / "baseline" / "data"
    gt_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)
    with (gt_dir / "gt.txt").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file, lineterminator="\n").writerows(annotations)
    shutil.copyfile(predictions, prediction_dir / f"{sequence}.txt")

    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(destination / "gt"),
        "TRACKERS_FOLDER": str(destination / "trackers"),
        "OUTPUT_FOLDER": str(destination / "results"),
        "BENCHMARK": "MOT17",
        "SKIP_SPLIT_FOL": True,
        "SEQ_INFO": {sequence: frame_count},
        "TRACKERS_TO_EVAL": ["baseline"],
        "CLASSES_TO_EVAL": ["pedestrian"],
        "DO_PREPROC": False,
        "PRINT_CONFIG": False,
    })
    evaluator = trackeval.Evaluator({"PRINT_CONFIG": False, "PLOT_CURVES": False, "LOG_ON_ERROR": None})
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    results, _ = evaluator.evaluate([dataset], metrics)
    return results[dataset.get_name()]["baseline"][sequence]["pedestrian"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate assigned person tracks with real MOT ground truth")
    parser.add_argument("gt", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--gt-origin", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    evaluate(args.gt, args.predictions, args.destination, gt_origin=args.gt_origin)
