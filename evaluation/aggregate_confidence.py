"""Use TrackEval to combine saved confidence runs across development clips."""

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib
import numpy as np

from src.sportsmot_benchmark import evaluate_tracks, metric_values

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main(output, pairs):
    output.mkdir(parents=True, exist_ok=False)
    sequences = {}
    details = {}
    totals = {label: {"seconds": 0.0, "bands": {}} for label in ("e00", "e01")}
    for before, after, comparison in pairs:
        comparison_data = json.loads((comparison / "summary.json").read_text())
        name = comparison_data["sequence"]
        if name in sequences:
            raise ValueError(f"Duplicate sequence: {name}")
        details[name] = {}
        gt_destination = output / "gt" / name / "gt" / "gt.txt"
        gt_destination.parent.mkdir(parents=True)
        for label, work in (("e00", before), ("e01", after)):
            metrics = json.loads((work / "evaluation/summary.json").read_text())
            run = json.loads((work / "outputs/baseline/run_summary.json").read_text())
            expected_confidence = {"e00": 0.25, "e01": 0.10}[label]
            if (metrics["sequence"] != name or metrics["device"] != "cpu"
                    or run.get("detector_confidence", 0.25) != expected_confidence):
                raise ValueError(f"Invalid sequence, device or confidence for {name} {label}")
            gt = work / "evaluation/gt" / name / "gt/gt.txt"
            if label == "e00":
                shutil.copyfile(gt, gt_destination)
                sequences[name] = metrics["frame_count"]
            elif gt.read_bytes() != gt_destination.read_bytes() or metrics["frame_count"] != sequences[name]:
                raise ValueError(f"Ground truth or sequence length differs for {name}")
            prediction = output / "trackers" / label / "data" / f"{name}.txt"
            prediction.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / "predictions.txt", prediction)
            bands = comparison_data["score_bands"][label]
            totals[label]["seconds"] += run["processing_time_seconds"]
            details[name][label] = {
                "scores_fraction": metrics["scores_fraction"], "counts": metrics["counts"],
                "fps": run["average_processing_fps"], "seconds": run["processing_time_seconds"],
                "bands": bands, "gt_boxes": metrics["gt_boxes"], "gt_ids": metrics["gt_ids"],
            }
            for category, values in bands.items():
                accumulated = totals[label]["bands"].setdefault(category, dict.fromkeys(values, 0))
                for key, value in values.items():
                    accumulated[key] += value

    results, _ = evaluate_tracks(output, sequences, ("e00", "e01"))
    for label, summary in totals.items():
        for name in sequences:
            rates, counts = metric_values(results[label][name]["pedestrian"])
            reference = details[name][label]
            if counts != reference["counts"] or not all(
                math.isclose(value, reference["scores_fraction"][key], abs_tol=1e-12)
                for key, value in rates.items()
            ):
                raise ValueError(f"Combined run did not reproduce the individual score for {name} {label}")
        rates, counts = metric_values(results[label]["COMBINED_SEQ"]["pedestrian"])
        if any(value != sum(details[name][label]["counts"][key] for name in sequences)
               for key, value in counts.items()):
            raise ValueError(f"Combined counts do not match the per-sequence totals for {label}")
        summary.update(scores_fraction=rates, counts=counts, fps=sum(sequences.values()) / summary["seconds"])

    data = {"frames": sequences, "sequences": details, "combined": totals}
    (output / "summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, field, keys, units in [
        (axes[0], "scores_fraction", ["HOTA", "IDF1", "DetA", "AssA", "recall"], "Percentage-point change"),
        (axes[1], "counts", ["FP", "FN", "IDSW", "Frag"], "Relative change (%)"),
    ]:
        positions = np.arange(len(keys))
        for offset, (name, runs) in enumerate({**details, "Combined": totals}.items()):
            before, after = runs["e00"][field], runs["e01"][field]
            values = [100 * (after[key] - before[key]) if field == "scores_fraction"
                      else 100 * (after[key] - before[key]) / before[key] if before[key] else np.nan
                      for key in keys]
            ax.barh(positions + (offset - len(details) / 2) * 0.22, values, height=0.2, label=name)
        ax.set(yticks=positions, yticklabels=keys, xlabel=units)
        ax.invert_yaxis()
        ax.axvline(0, color="grey", linewidth=1)
    axes[0].legend(fontsize=8)
    fig.suptitle("E01 minus E00 | SportsMOT development clips")
    fig.savefig(output / "comparison.png", dpi=150)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", nargs=3, action="append", type=Path, required=True,
                        metavar=("E00", "E01", "COMPARISON"))
    args = parser.parse_args()
    main(args.output, args.pair)
