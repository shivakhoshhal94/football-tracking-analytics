"""Replay the frozen detector rows and score the E02 ByteTrack buffer sweep."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from evaluation.mot_predictions import convert
from src.sportsmot_benchmark import evaluate_tracks, metric_values

ROOT = Path("outputs/sportsmot")
FIRST = "v_ITo3sCnpw_k_c010"
SECOND = "v_2QhNRucNC7E_c017"
SOURCES = {
    "E00": {FIRST: ROOT / FIRST, SECOND: ROOT / "confidence_replication/e00"},
    "E01": {FIRST: ROOT / "e01_conf010", SECOND: ROOT / "confidence_replication/e01"},
}
PARENT = {"E02-A": "E01", "E02-B": "E01", "E02-C": "E00", "E02-D": "E00"}
CLASSES = {"person": 0, "sports ball": 32}


def person_track_counts(rows):
    rows = pd.DataFrame(rows)
    people = rows.loc[rows.class_name.eq("person") & rows.track_id.notna() & rows.track_id.ne(""),
                      ["frame_id", "track_id"]].copy()
    people["frame_id"] = people.frame_id.astype(int)
    people = people.drop_duplicates().sort_values(["track_id", "frame_id"])
    sizes = people.groupby("track_id").size()
    gaps = people.groupby("track_id").frame_id.diff().sub(1).gt(0)
    return {"person_ids": len(sizes), "short_lived": int(sizes.le(5).sum()),
            "gaps": int(gaps.sum()), "ids_with_gaps": int(people.loc[gaps, "track_id"].nunique())}


def replay(source, target, settings, track_buffer=None, verify=False, *, match_thresh=None, trace_frames=(),
           images=None, profile=False, features=None, inspect_tracker=None):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    baseline = source / "outputs/baseline"
    info = json.loads((baseline / "run_summary.json").read_text())
    frame_count = info["processed_frames"]
    shape = tuple(info["input_resolution"][key] for key in ("height", "width"))
    csv_path = baseline / "tracks.csv"
    with csv_path.open(newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        rows = list(reader)
    frame_ids = [int(row["frame_id"]) for row in rows]
    if frame_ids != sorted(frame_ids) or any(not 0 <= f < frame_count for f in frame_ids):
        raise ValueError(f"CSV frame order or range is invalid: {source}")
    grouped = [[] for _ in range(frame_count)]
    for frame, row in zip(frame_ids, rows):
        grouped[frame].append(row)

    args = dict(settings)
    if track_buffer is not None:
        if track_buffer < 1:
            raise ValueError("track_buffer must be positive")
        args["track_buffer"] = track_buffer
    if match_thresh is not None:
        if not 0 < match_thresh <= 1:
            raise ValueError("match_thresh must be in (0, 1]")
        args["match_thresh"] = match_thresh
    tracker_type = BYTETracker
    if args["tracker_type"] == "botsort":
        from ultralytics.trackers.bot_sort import BOTSORT

        tracker_type = BOTSORT
    tracker = tracker_type(IterableSimpleNamespace(**args))
    if inspect_tracker is not None:
        inspect_tracker(tracker)
    warps = []
    if profile and getattr(getattr(tracker, "gmc", None), "method", None):
        apply_gmc = tracker.gmc.apply

        def capture_warp(*inputs):
            warp = apply_gmc(*inputs)
            warps.append(warp)
            return warp

        tracker.gmc.apply = capture_warp
    detections = [
        Boxes(np.asarray([
            [float(row[k]) for k in ("x1", "y1", "x2", "y2", "confidence")] + [CLASSES[row["class_name"]]]
            for row in group
        ], dtype=np.float32).reshape(-1, 6), orig_shape=shape)
        for group in grouped
    ]
    events = []
    elapsed = 0.0
    update_ms = []
    mismatches = 0
    traces = {}
    for frame, (group, boxes) in enumerate(zip(grouped, detections), 1):
        previously_lost = {track.track_id: track.end_frame for track in tracker.lost_stracks}
        if frame in trace_frames:
            native_distances = tracker.get_dists

            def trace_distances(tracks, candidates):
                costs = native_distances(tracks, candidates)
                if frame not in traces:
                    traces[frame] = {"track_ids": [int(t.track_id) for t in tracks],
                                     "detection_indices": [int(d.idx) for d in candidates],
                                     "costs": costs.tolist()}
                return costs

            tracker.get_dists = trace_distances
        image = None if images is None else next(images)
        if image is not None and image.shape[:2] != shape:
            raise ValueError(f"Unexpected image shape at frame {frame}: {source}")
        frame_features = None if features is None else next(features)
        if frame_features is not None and len(frame_features) != len(boxes):
            raise ValueError(f"Feature count differs from detector rows at frame {frame}: {source}")
        start = perf_counter()
        tracked = tracker.update(boxes, image, feats=frame_features)
        duration = perf_counter() - start
        elapsed += duration
        if profile:
            update_ms.append(duration * 1000)
        if frame in trace_frames:
            del tracker.get_dists
        ids = {int(track[-1]): int(track[4]) for track in tracked}
        for index, row in enumerate(group):
            assigned = str(ids[index]) if index in ids else ""
            if verify:
                mismatches += assigned != row["track_id"]
            row["track_id"] = assigned
            if row["class_name"] == "person" and ids.get(index) in previously_lost:
                identity = ids[index]
                last = previously_lost[identity]
                events.append({"track_id": identity, "last_frame": last, "frame": frame,
                               "missing_frames": frame - last - 1})
    if images is not None and next(images, None) is not None:
        raise ValueError(f"Extra replay images: {source}")
    if features is not None and next(features, None) is not None:
        raise ValueError(f"Extra replay feature frames: {source}")
    if mismatches:
        raise ValueError(f"Replay differs on {mismatches} assigned or blank IDs: {source}")
    target.mkdir(parents=True, exist_ok=False)
    with (target / "tracks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)
    prediction_count = convert(target / "tracks.csv", target / "predictions.txt", frame_count)
    if verify and (target / "predictions.txt").read_bytes() != (source / "predictions.txt").read_bytes():
        raise ValueError(f"MOT predictions differ: {source}")

    summary = {
        "track_buffer": args["track_buffer"], "match_thresh": args["match_thresh"],
        "frames": frame_count, "fps": info["input_fps"],
        "tracker_seconds": elapsed, "tracker_fps": frame_count / elapsed,
        "control_ids_and_mot_verified": verify, "detector_rows": len(rows),
        "prediction_rows": prediction_count, **person_track_counts(rows),
        "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    (target / "replay.json").write_text(json.dumps(summary, indent=2) + "\n")
    if profile:
        (target / "profile.json").write_text(json.dumps(
            {"update_ms": update_ms, "gmc_warps": np.asarray(warps).tolist()}) + "\n")
    (target / "reactivations.json").write_text(json.dumps(events, indent=2) + "\n")
    if traces:
        (target / "association_costs.json").write_text(json.dumps(traces, indent=2) + "\n")
    print(target.name, target.parent.name, summary, flush=True)


def frozen_tracker_settings():
    import ultralytics
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    frozen = Path("configs/bytetrack.resolved.yaml")
    resolved = Path(check_yaml("bytetrack.yaml"))
    if ultralytics.__version__ != "8.4.227" or frozen.read_bytes() != resolved.read_bytes():
        raise ValueError("The installed tracker version or its resolved YAML differs from the frozen baseline")
    return YAML.load(resolved)


def run_replay(output, buffers):
    settings = frozen_tracker_settings()
    output.mkdir(parents=True, exist_ok=False)
    for label, sources in SOURCES.items():
        for name, source in sources.items():
            replay(source, output / label / name, settings, verify=True)
    print("All four 30-frame controls reproduced every ID and the MOT prediction files.", flush=True)
    for (label, parent), buffer in zip(PARENT.items(), (*buffers, *buffers)):
        for name, source in SOURCES[parent].items():
            replay(source, output / label / name, settings, track_buffer=buffer)


def gt_matches(gt, prediction):
    from scipy.optimize import linear_sum_assignment
    from trackeval.datasets import MotChallenge2DBox

    labels = {frame: rows for frame, rows in gt.groupby(0)}
    matched = {}
    for frame, candidates in prediction.groupby(0):
        if frame not in labels:
            continue
        truth = labels[frame]
        iou = MotChallenge2DBox._calculate_box_ious(
            truth.iloc[:, 2:6].to_numpy(), candidates.iloc[:, 2:6].to_numpy(), box_format="xywh"
        )
        eligible = iou >= .5
        a, b = linear_sum_assignment(eligible * (min(iou.shape) + 1 + iou), maximize=True)
        matched.update({(int(frame), int(candidates.iloc[j, 1])): int(truth.iloc[i, 1])
                        for i, j in zip(a, b) if eligible[i, j]})
    return matched


def run_score(output, labels=(*SOURCES, *PARENT)):
    scored = output / "scored"
    scored.mkdir(exist_ok=False)
    frame_counts, ground_truth = {}, {}
    details = {label: {} for label in labels}
    for name, source in SOURCES["E00"].items():
        original_gt = source / "evaluation/gt" / name / "gt/gt.txt"
        counterpart = SOURCES["E01"][name] / "evaluation/gt" / name / "gt/gt.txt"
        if original_gt.read_bytes() != counterpart.read_bytes():
            raise ValueError(f"Control GT mismatch: {name}")
        gt = scored / "gt" / name / "gt/gt.txt"
        gt.parent.mkdir(parents=True)
        shutil.copyfile(original_gt, gt)
        ground_truth[name] = pd.read_csv(gt, header=None)
        for label in labels:
            run = output / label / name
            info = json.loads((run / "replay.json").read_text())
            expected = frame_counts.setdefault(name, info["frames"])
            if expected != info["frames"] or (label in SOURCES and not info["control_ids_and_mot_verified"]):
                raise ValueError(f"Unverified or misaligned replay: {label} {name}")
            destination = scored / "trackers" / label / "data" / f"{name}.txt"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run / "predictions.txt", destination)
            details[label][name] = info

    results, _ = evaluate_tracks(scored, frame_counts, labels)
    combined, examples = {}, []
    for label in labels:
        for name in frame_counts:
            run = output / label / name
            info = details[label][name]
            rates, counts = metric_values(results[label][name]["pedestrian"])
            if label in SOURCES:
                original = json.loads((SOURCES[label][name] / "evaluation/summary.json").read_text())
                if counts != original["counts"] or not all(
                    np.isclose(value, original["scores_fraction"][key], rtol=0, atol=1e-12)
                    for key, value in rates.items()
                ):
                    raise ValueError(f"Control metrics differ: {label} {name}")
            info.update(scores_fraction=rates, counts=counts)
            events = json.loads((run / "reactivations.json").read_text())
            matched = gt_matches(ground_truth[name], pd.read_csv(run / "predictions.txt", header=None))
            event_counts = dict.fromkeys(["same_gt", "different_gt", "unmatched_endpoint"], 0)
            long_counts = event_counts.copy()
            for event in events:
                identity = event["track_id"]
                before, after = (matched.get((event[key], identity)) for key in ("last_frame", "frame"))
                outcome = ("unmatched_endpoint" if None in (before, after)
                           else "same_gt" if before == after else "different_gt")
                event_counts[outcome] += 1
                if event["missing_frames"] >= 30:
                    long_counts[outcome] += 1
                    if outcome != "unmatched_endpoint":
                        examples.append({"config": label, "sequence": name, **event,
                                         "before_gt": before, "after_gt": after, "outcome": outcome})
            info.update(reactivations=event_counts, reactivations_gap_at_least_30=long_counts)

        rates, counts = metric_values(results[label]["COMBINED_SEQ"]["pedestrian"])
        if any(value != sum(run["counts"][key] for run in details[label].values()) for key, value in counts.items()):
            raise ValueError(f"Combined counts differ: {label}")
        combined[label] = {
            "scores_fraction": rates, "counts": counts,
            "tracker_fps": sum(frame_counts.values()) / sum(run["tracker_seconds"] for run in details[label].values()),
            **{key: sum(run[key] for run in details[label].values())
               for key in ("person_ids", "short_lived", "gaps", "ids_with_gaps")},
        }
    summary = {"frames": frame_counts, "per_sequence": details, "combined": combined, "examples": examples}
    (scored / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def score_in_environment(python, output, labels):
    subprocess.run([str(python), "-B", "-m", "experiments.track_buffer_experiment",
                    "score", str(output), "--labels", *labels], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "score"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--track-buffers", nargs=2, type=int, default=(60, 90), metavar=("A_C", "B_D"))
    parser.add_argument("--labels", nargs="+", default=(*SOURCES, *PARENT))
    args = parser.parse_args()
    if args.stage == "replay":
        if not 30 < args.track_buffers[0] < args.track_buffers[1]:
            parser.error("sweep buffers must be increasing and above the 30-frame control")
        run_replay(args.output, args.track_buffers)
    else:
        run_score(args.output, tuple(args.labels))
