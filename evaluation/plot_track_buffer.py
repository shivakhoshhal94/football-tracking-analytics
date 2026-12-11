"""Plot the E02 sweep and render private ground-truth endpoint comparisons."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

from experiments.track_buffer_experiment import ROOT, PARENT, gt_matches

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def endpoint(frame, identity, truth_id, gt, predictions, images):
    truth = gt.loc[gt[0].eq(frame) & gt[1].eq(truth_id)].iloc[0, 2:6].to_numpy()
    track = predictions.loc[predictions[0].eq(frame) & predictions[1].eq(identity)].iloc[0, 2:6].to_numpy()
    image = cv2.imread(str(images / f"{frame:06d}.jpg"))
    for box, color in [(truth, (30, 230, 60)), (track, (255, 140, 20))]:
        x, y, w, h = map(lambda value: round(float(value)), box)
        cv2.rectangle(image, (x - 1, y - 1), (x + w - 1, y + h - 1), color, 2)
    x, y, w, h = truth
    half_size = 95
    cx = min(max(round(x + w / 2), half_size), image.shape[1] - half_size)
    cy = min(max(round(y + h / 2), half_size), image.shape[0] - half_size)
    crop = image[cy-half_size:cy+half_size, cx-half_size:cx+half_size]
    crop = cv2.resize(crop, (380, 380))
    caption = cv2.copyMakeBorder(crop, 34, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(caption, f"Frame {frame} | GT {truth_id} | Track {identity}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1, cv2.LINE_AA)
    return caption


def main(output):
    scored = output / "scored"
    summary = json.loads((scored / "summary.json").read_text())
    combined = summary["combined"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, metric in zip(axes.flat, ("HOTA", "IDF1", "AssA", "IDSW")):
        for labels, legend, color in [(("E01", "E02-A", "E02-B"), "Confidence 0.10", "#2563a6"),
                                      (("E00", "E02-C", "E02-D"), "Confidence 0.25", "#a14c16")]:
            buffers = [next(iter(summary["per_sequence"][label].values()))["track_buffer"] for label in labels]
            values = [combined[label]["counts"][metric] if metric == "IDSW"
                      else 100 * combined[label]["scores_fraction"][metric] for label in labels]
            ax.plot(buffers, values, "o-", label=legend, color=color)
        ax.set(title=metric, xlabel="Track buffer (frames)", ylabel="Count" if metric == "IDSW" else "Score (%)",
               xticks=buffers)
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend()
    fig.suptitle("E02 | Combined SportsMOT development sequences")
    fig.savefig(scored / "comparison.png", dpi=150)

    cases = []
    for config, outcome in [("E02-A", "same_gt"), ("E02-B", "different_gt")]:
        case = max((x for x in summary["examples"] if x["config"] == config
                    and x["outcome"] == outcome and x["missing_frames"] > 30),
                   key=lambda x: x["missing_frames"])
        name = case["sequence"]
        gt = pd.read_csv(scored / "gt" / name / "gt/gt.txt", header=None)
        prediction = pd.read_csv(output / config / name / "predictions.txt", header=None)
        control = pd.read_csv(output / PARENT[config] / name / "predictions.txt", header=None)
        control_matches = {(frame, gt_id): identity for (frame, identity), gt_id in gt_matches(gt, control).items()}
        endpoints = [(case["last_frame"], case["before_gt"]), (case["frame"], case["after_gt"])]
        case["control_ids"] = [control_matches.get(endpoint) for endpoint in endpoints]
        case["control_config"] = PARENT[config]
        images = Path("input/sportsmot") / name / "img1"
        image = np.hstack([endpoint(frame, case["track_id"], truth_id, gt, prediction, images)
                           for frame, truth_id in endpoints])
        if not cv2.imwrite(str(scored / f"{outcome}.png"), image):
            raise RuntimeError(f"Unable to save private case: {outcome}")
        cases.append(case)
    (scored / "reviewed_cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
