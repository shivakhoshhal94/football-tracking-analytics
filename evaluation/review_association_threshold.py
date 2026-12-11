"""Find ground-truth identity examples and trace the native first-stage cost."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import pandas as pd

from experiments.association_threshold_experiment import THRESHOLDS
from experiments.track_buffer_experiment import SOURCES, frozen_tracker_settings, gt_matches, replay


def select(output):
    import cv2
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from evaluation.plot_track_buffer import endpoint

    scored = output / "scored"
    summary = json.loads((scored / "summary.json").read_text())
    combined = summary["combined"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    ordered = sorted(THRESHOLDS, key=THRESHOLDS.get)
    for ax, metric in zip(axes.flat, ("HOTA", "IDF1", "AssA", "IDSW")):
        for label, color, group in [
            ("Combined", "#2563a6", combined),
            *[(name, color, {k: v[name] for k, v in summary["per_sequence"].items()})
              for name, color in zip(summary["frames"], ("#a14c16", "#27825f"))],
        ]:
            values = [group[k]["counts"][metric] if metric == "IDSW"
                      else 100 * group[k]["scores_fraction"][metric] for k in ordered]
            ax.plot([THRESHOLDS[k] for k in ordered], values, "o-", label=label, color=color)
        ax.axvline(.8, color="grey", linestyle=":", linewidth=1)
        ax.set(title=metric, xlabel="First-stage cost limit", ylabel="Count" if metric == "IDSW" else "Score (%)",
               xticks=sorted(THRESHOLDS.values()))
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("E03 | Association threshold on the SportsMOT development clips")
    fig.savefig(scored / "comparison.png", dpi=150)

    cases = []
    for config, wanted in (("E03-A", "switch_added"), ("E03-C", "switch_avoided")):
        best = None
        for name in summary["frames"]:
            gt = pd.read_csv(scored / "gt" / name / "gt/gt.txt", header=None)
            runs = {run: pd.read_csv(output / run / name / "predictions.txt", header=None)
                    for run in ("E01", config)}
            matches = {run: {(frame, gt_id): identity for (frame, identity), gt_id in gt_matches(gt, rows).items()}
                       for run, rows in runs.items()}
            reference = matches["E01"]
            variant = matches[config]
            for frame, gt_id in sorted(reference):
                prior = (frame - 1, gt_id)
                current = (frame, gt_id)
                if prior not in reference or prior not in variant or current not in variant:
                    continue
                ids = {run: [lookup[prior], lookup[current]] for run, lookup in matches.items()}
                before, after = (ids[run][0] != ids[run][1] for run in ("E01", config))
                if (before, after) != ((False, True) if wanted == "switch_added" else (True, False)):
                    continue
                observed = {run: rows.loc[rows[0].eq(frame) & rows[1].eq(ids[run][1])].iloc[0, 2:7]
                            for run, rows in runs.items()}
                # Prefer examples with the same target detection in both runs and the same prior ID.
                rank = (observed["E01"].equals(observed[config]), ids["E01"][0] == ids[config][0])
                if best is None or rank > best[0]:
                    best = (rank, name, frame, gt_id, ids)
        if best is None:
            continue
        _, name, frame, gt_id, ids = best
        case = {"config": config, "outcome": wanted, "sequence": name, "frame": frame, "gt_id": gt_id, "ids": ids}
        cases.append(case)
        gt = pd.read_csv(scored / "gt" / name / "gt/gt.txt", header=None)
        images = Path("input/sportsmot") / name / "img1"
        panels = []
        for run, pair in ids.items():
            rows = pd.read_csv(output / run / name / "predictions.txt", header=None)
            row = np.hstack([endpoint(f, identity, gt_id, gt, rows, images)
                             for f, identity in zip((frame - 1, frame), pair)])
            row = cv2.copyMakeBorder(row, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(row, run, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
            panels.append(row)
        if not cv2.imwrite(str(scored / f"{config}_identity.png"), np.vstack(panels)):
            raise RuntimeError(f"Unable to save comparison for {config}")
    (scored / "identity_cases.json").write_text(json.dumps(cases, indent=2) + "\n")


def trace(output):
    import numpy as np
    from ultralytics.trackers.utils import matching

    scored = output / "scored"
    cases = json.loads((scored / "identity_cases.json").read_text())
    settings = frozen_tracker_settings()
    with tempfile.TemporaryDirectory() as temporary:
        for i, case in enumerate(cases):
            name, frame = case["sequence"], case["frame"]
            case["native_costs"] = {}
            for run, (prior_id, current_id) in case["ids"].items():
                target = Path(temporary) / f"{i}-{run}"
                replay(SOURCES["E01"][name], target, settings, match_thresh=THRESHOLDS[run], trace_frames=[frame])
                if (target / "predictions.txt").read_bytes() != (output / run / name / "predictions.txt").read_bytes():
                    raise ValueError(f"Diagnostic replay changed predictions: {run} {name}")
                matrix = json.loads((target / "association_costs.json").read_text())[str(frame)]
                with (target / "tracks.csv").open(newline="") as file:
                    rows = [r for r in csv.DictReader(file) if int(r["frame_id"]) == frame - 1]
                index = next(j for j, row in enumerate(rows) if row["track_id"] == str(current_id))
                tracks = matrix["track_ids"]
                detections = matrix["detection_indices"]
                cost = (matrix["costs"][tracks.index(prior_id)][detections.index(index)]
                        if prior_id in tracks and index in detections else None)
                costs = np.asarray(matrix["costs"], dtype=np.float32).reshape(len(tracks), len(detections))
                pairs, _, _ = matching.linear_assignment(costs, thresh=THRESHOLDS[run])
                prior_choice = next((int(j) for i, j in pairs if tracks[i] == prior_id), None)
                detection_choice = next((int(i) for i, j in pairs if detections[j] == index), None)
                case["native_costs"][run] = {
                    "limit": THRESHOLDS[run], "prior_track_to_current_detection": cost,
                    "prior_id_in_first_stage": prior_id in tracks, "detection_in_first_stage": index in detections,
                    "detection_confidence": float(rows[index]["confidence"]),
                    "prior_track_chosen_detection": detections[prior_choice] if prior_choice is not None else None,
                    "prior_track_chosen_cost": float(costs[tracks.index(prior_id), prior_choice])
                    if prior_choice is not None else None,
                    "detection_chosen_track": tracks[detection_choice] if detection_choice is not None else None,
                }
    (scored / "identity_cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "trace"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (select if args.stage == "select" else trace)(args.output)
