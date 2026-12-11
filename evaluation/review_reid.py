"""Plot E08 and audit sampled appearance-assisted assignments against ground truth."""

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

from evaluation.review_tracker_comparison import endpoint, main as review, plt
from experiments.run_reid_comparison import LABELS
from experiments.track_buffer_experiment import gt_matches
from experiments.tracker_comparison import SEQUENCES


def latency(ms):
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(np.mean(ms))}


def main(output):
    review(output, LABELS, repeats=False, compare_to_reference=True)
    review_path = output / "scored/review.json"
    report = json.loads(review_path.read_text())
    report["appearance"] = {}
    report["native_extraction"] = {}
    report["bridged_observations"] = {}
    for name in SEQUENCES:
        extraction = json.loads((output / "native" / name / "extraction.json").read_text())
        report["native_extraction"][name] = {
            **{k: extraction[k] for k in ("frames", "features", "peak_working_set_bytes")},
            "feature_gather": latency(extraction["gather_ms"]),
            "feature_enabled_postprocess": latency(extraction["postprocess_ms"]),
        }
        gt = pd.read_csv(output / "scored/gt" / name / "gt/gt.txt", header=None)
        reference = pd.read_csv(output / "E07-B" / name / "predictions.txt", header=None)
        reference_ids = {(frame, gt_id): identity for (frame, identity), gt_id in gt_matches(gt, reference).items()}
        for label in LABELS[1:]:
            run = output / label / name
            audit = json.loads((run / "appearance_audit.json").read_text())
            assigned = pd.read_csv(run / "predictions.txt", header=None)
            matches = gt_matches(gt, assigned)
            for event in json.loads((run / "reactivations.json").read_text()):
                a, b, identity = (event[key] for key in ("last_frame", "frame", "track_id"))
                gt_id = matches.get((a, identity))
                if event["missing_frames"] and gt_id is not None and matches.get((b, identity)) == gt_id:
                    ref = [reference_ids.get((f, gt_id)) for f in (a, b)]
                    case = {"sequence": name, "frames": [a, b], "gt_id": gt_id,
                            "prediction_ids": {"E07-B": ref, label: [identity, identity]}}
                    report["bridged_observations"][f"{label}/{name}"] = case
                    images = Path("input/sportsmot") / name / "img1"
                    panels = [endpoint(f, identity, gt_id, gt, assigned, images) for f in (a, b)]
                    target = output / "scored" / f"{label}_{name}_bridge.png"
                    if not cv2.imwrite(str(target), np.hstack(panels)):
                        raise OSError(f"Could not save local bridge case: {target}")
                    break
            history = defaultdict(list)
            for frame, track in sorted(matches):
                history[track].append(frame)
            rows = {int(frame) + 1: group.track_id.to_numpy()
                    for frame, group in pd.read_csv(run / "tracks.csv").groupby("frame_id")}
            assisted_pairs = 0
            verified = dict.fromkeys(("same_gt", "different_gt", "unverified"), 0)
            examples = {}
            for sample in audit["sampled_costs"]:
                frame = sample["frame"]
                assisted_pairs += sample["appearance_pairs"]
                for case in sample["examples"]:
                    track = case["track"]
                    if rows[frame][case["detection_index"]] != track:
                        continue
                    prior = bisect_left(history[track], frame)
                    before_frame = history[track][prior - 1] if prior else None
                    before = matches.get((before_frame, track))
                    after = matches.get((frame, track))
                    key = ("unverified" if None in (before, after) else
                           "same_gt" if before == after else "different_gt")
                    verified[key] += 1
                    reduction = case["geometry"] - case["fused"]
                    if key not in examples or reduction > examples[key]["cost_reduction"]:
                        examples[key] = {"frame": frame, "previous_gt_match_frame": before_frame,
                                         "previous_gt": before, "current_gt": after, "cost_reduction": reduction, **case}
            per_frame = np.zeros(extraction["frames"])
            for call in audit["encoder_calls"]:
                per_frame[call["frame"] - 1] += call["ms"]
            report["appearance"].setdefault(label, {})[name] = {
                "candidate_costs_reduced": assisted_pairs, "returned_pairs": verified,
                "examples": examples, "encoder_ms_per_frame": latency(per_frame),
            }
            images = Path("input/sportsmot") / name / "img1"
            for kind in ("same_gt", "different_gt"):
                if kind not in examples:
                    continue
                example = examples[kind]
                panels = [endpoint(example["previous_gt_match_frame"], example["track"],
                                   example["previous_gt"], gt, assigned, images),
                          endpoint(example["frame"], example["track"], example["current_gt"], gt, assigned, images)]
                target = output / "scored" / f"{label}_{name}_{kind}_cost.png"
                if not cv2.imwrite(str(target), np.hstack(panels)):
                    raise OSError(f"Could not save local appearance case: {target}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    positions = np.arange(len(SEQUENCES))
    for index, label in enumerate(LABELS[1:]):
        values = [100 * (report["per_sequence"][label][name]["scores_fraction"]["HOTA"] -
                         report["per_sequence"][LABELS[0]][name]["scores_fraction"]["HOTA"]) for name in SEQUENCES]
        axes[0].bar(positions + (.15 if index else -.15), values, width=.3, label=label)
    axes[0].axhline(0, color="black", linewidth=.7)
    axes[0].set(title="HOTA change from GMC-only", ylabel="Percentage points",
                xticks=positions, xticklabels=["Clip 1", "Clip 2"])
    axes[0].legend()
    components = [[report["native_extraction"][name]["feature_gather"]["median_ms"] for name in SEQUENCES],
                  [report["appearance"]["E08-B"][name]["encoder_ms_per_frame"]["median_ms"] for name in SEQUENCES]]
    for index, (label, values) in enumerate(zip(("Native gather", "Crop encoder"), components)):
        axes[1].bar(positions + (.15 if index else -.15), values, width=.3, label=label)
    axes[1].set(title="Appearance extraction components", ylabel="Median ms per frame",
                xticks=positions, xticklabels=["Clip 1", "Clip 2"])
    axes[1].legend()
    fig.savefig(output / "scored/appearance_components.png", dpi=150)
    plt.close(fig)
    review_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output.resolve())
