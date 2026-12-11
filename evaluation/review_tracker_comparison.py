"""Summarize timings and compare local identity continuity using GT matches."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from trackeval.datasets import MotChallenge2DBox

from evaluation.plot_track_buffer import endpoint, plt
from experiments.track_buffer_experiment import gt_matches
from experiments.tracker_comparison import LABELS, SEQUENCES


def main(output, labels=LABELS, *, repeats=True, compare_to_reference=False):
    scored = output / "scored"
    summary = json.loads((scored / "summary.json").read_text())
    profiles = {label: {} for label in labels}
    warps = {}
    for label in labels:
        for root in ((output, output / "repeat") if repeats else (output,)):
            pooled = []
            for name in SEQUENCES:
                data = json.loads((root / label / name / "profile.json").read_text())
                ms = data["update_ms"]
                profiles[label].setdefault(name, []).append(timing(ms))
                pooled.extend(ms)
                if label == "E07-B" and root == output:
                    warps[name] = np.asarray(data["gmc_warps"])
                    if len(warps[name]) != len(ms):
                        raise ValueError(f"GMC did not run on all frames: {name}")
            profiles[label].setdefault("combined", []).append(timing(pooled))

    fig, axes = plt.subplots(2, 3, figsize=(10, 5), layout="constrained")
    combined = summary["combined"]
    for ax, metric in zip(axes.flat, ("HOTA", "IDF1", "AssA", "IDSW", "Frag", "Update latency")):
        values = []
        for label in labels:
            row = combined[label]
            if metric in row["scores_fraction"]:
                values.append(100 * row["scores_fraction"][metric])
            elif metric in row["counts"]:
                values.append(row["counts"][metric])
            else:
                values.append(profiles[label]["combined"][0]["median_ms"])
        ax.bar(labels, values, color=["#32638c", "#b06126", "#347e67"])
        ax.set(title=metric, ylabel="ms" if metric == "Update latency" else
               "Count" if metric in ("IDSW", "Frag") else "%")
        ax.grid(axis="y", alpha=.2)
    fig.savefig(scored / "comparison.png", dpi=150)
    plt.close(fig)

    rankings = {}
    for name in SEQUENCES:
        truth = pd.read_csv(scored / "gt" / name / "gt/gt.txt", header=None)
        overlap = {}
        for frame, rows in truth.groupby(0):
            boxes = rows.iloc[:, 2:6].to_numpy()
            iou = MotChallenge2DBox._calculate_box_ious(boxes, boxes, box_format="xywh")
            np.fill_diagonal(iou, 0)
            overlap.update({(frame, gt): float(value) for gt, value in zip(rows[1], iou.max(axis=1))})
        predictions = {label: pd.read_csv(output / label / name / "predictions.txt", header=None)
                       for label in labels}
        matched = {label: {(frame, gt): identity for (frame, identity), gt
                           in gt_matches(truth, prediction).items()}
                   for label, prediction in predictions.items()}
        images = Path("input/sportsmot") / name / "img1"
        # Compare adjacent observations and observed endpoints around a short interruption.
        references = (labels[0],) * (len(labels) - 1) if compare_to_reference else labels
        for reference, variant in zip(references, labels[1:]):
            common = set(matched[reference]) & set(matched[variant])
            for b, gt in sorted(common):
                for gap in (1, 2, 3, 4, 5, 6):
                    a = b - gap
                    if (a, gt) not in common:
                        continue
                    interrupted = gap > 1 and not any(
                        (f, gt) in matched[label] for f in range(a + 1, b) for label in (reference, variant))
                    if gap > 1 and not interrupted:
                        continue
                    ids = {label: [matched[label][(f, gt)] for f in (a, b)] for label in (reference, variant)}
                    stable = [first == last for first, last in ids.values()]
                    if stable[0] == stable[1]:
                        continue
                    shift = float(np.linalg.norm(warps[name][b - 1, :, 2]))
                    key = f"{variant}_{'recovery' if stable[1] else 'failure'}"
                    if interrupted:
                        key += "_gap"
                    rank = shift if variant != "E07-A" else gap
                    max_overlap = max(overlap.get((a, gt), 0), overlap.get((b, gt), 0))
                    case = {"sequence": name, "frames": [a, b], "gt_id": gt, "prediction_ids": ids,
                            "gmc_translation_px_at_last_frame": shift, "other_player_max_iou": max_overlap}
                    candidates = [(key, rank)]
                    if not interrupted and max_overlap >= .10:
                        candidates.append((key + "_overlap", max_overlap))
                    for category, value in candidates:
                        if category not in rankings or value > rankings[category][0]:
                            rankings[category] = (value, case, truth, predictions, images)
    cases = {}
    for key, (_, case, truth, predictions, images) in rankings.items():
        panels = []
        for label, pair in case["prediction_ids"].items():
            panel = np.hstack([endpoint(f, identity, case["gt_id"], truth, predictions[label], images)
                               for f, identity in zip(case["frames"], pair)])
            panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(panel, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
            panels.append(panel)
        if not cv2.imwrite(str(scored / f"{key}.png"), np.vstack(panels)):
            raise RuntimeError(f"Unable to render {key}")
        cases[key] = case
    summary.update(timing=profiles, cases=cases, configuration=json.loads((output / "configs.json").read_text()))
    (scored / "review.json").write_text(json.dumps(summary, indent=2) + "\n")


def timing(ms):
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(np.mean(ms)), "tracker_fps": 1000 * len(ms) / sum(ms)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output.resolve())
