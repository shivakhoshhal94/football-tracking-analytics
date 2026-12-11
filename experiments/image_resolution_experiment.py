"""Run or score the E05 image-size comparison on the saved SportsMOT inputs."""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.nms_iou_experiment import SIZE_BINS, render_detector_cases, score
from src.sportsmot_benchmark import infer
from experiments.track_buffer_experiment import SOURCES, frozen_tracker_settings

CONFIGS = {"E03-C": 640, "E05-A": 960, "E05-B": 1280}


def run_inference(output):
    frozen_tracker_settings()
    output.mkdir(parents=True, exist_ok=False)
    (output / "size_protocol.txt").write_text(
        "Original-image GT area in px^2: small <4096, medium [4096,9216), large >=9216.\n"
    )
    for label, size in CONFIGS.items():
        for name, source in SOURCES["E01"].items():
            infer(Path("input/sportsmot") / name, output / label / name,
                  confidence=.10, nms_iou=.50, match_thresh=.90, imgsz=size,
                  staged_video=(source / "input/match_20s.mp4").resolve())


def review(output, variant):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    scored = output / "scored"
    data = json.loads((scored / "summary.json").read_text())
    combined = data["combined"]
    sizes = list(CONFIGS.values())
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 7))
    for name in SIZE_BINS:
        axes[0, 0].plot(sizes, [combined[k]["detector"]["sizes"][name]["recall"] * 100 for k in CONFIGS],
                        "o-", label=name)
    axes[0, 0].set(title="Detector recall by player size", ylabel="Recall (%)")
    for metric in ("HOTA", "IDF1", "AssA"):
        axes[0, 1].plot(sizes, [100 * combined[k]["scores_fraction"][metric] for k in CONFIGS],
                        "o-", label=metric)
    axes[0, 1].set(title="Combined tracking", ylabel="Score (%)")
    for ax in axes[0]:
        ax.set(xlabel="Requested image size", xticks=sizes)
        ax.legend()
    axes[1, 0].plot([combined[k]["fps"] for k in CONFIGS],
                    [100 * combined[k]["scores_fraction"]["HOTA"] for k in CONFIGS], "o-")
    for label, size in CONFIGS.items():
        row = combined[label]
        axes[1, 0].annotate(str(size), (row["fps"], 100 * row["scores_fraction"]["HOTA"]),
                           xytext=(5, 5), textcoords="offset points")
    axes[1, 0].margins(x=.16, y=.15)
    axes[1, 0].set(title="Accuracy versus throughput", xlabel="End-to-end CPU FPS", ylabel="HOTA (%)")
    axes[1, 1].plot(sizes, [combined[k]["inference_latency_ms"]["median"] for k in CONFIGS],
                    "o-", label="Median")
    axes[1, 1].plot(sizes, [combined[k]["inference_latency_ms"]["p95"] for k in CONFIGS],
                    "o-", label="95th percentile")
    axes[1, 1].set(title="Model inference latency", xlabel="Requested image size", ylabel="ms/frame", xticks=sizes)
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.savefig(scored / "comparison.png", dpi=150)
    plt.close(fig)

    selected = {}
    for name in data["frames"]:
        tables = {label: pd.read_csv(output / label / name / "detector_frames.csv").set_index("frame")
                  for label in ("E03-C", variant)}
        left, right = tables["E03-C"], tables[variant]
        small_gain = right.small_matched - left.small_matched
        fp_gain = right.FP - left.FP
        for outcome, change, secondary in (("small_player_recovery", small_gain, -fp_gain),
                                           ("additional_false_positives", fp_gain, -small_gain)):
            eligible = change[change > 0]
            if eligible.empty:
                continue
            frame = max(eligible.index, key=lambda x: (change[x], secondary[x]))
            rank = (int(change[frame]), int(secondary[frame]))
            if outcome not in selected or rank > selected[outcome]["rank"]:
                selected[outcome] = {
                    "sequence": name, "frame": int(frame), "rank": rank,
                    "counts": {label: {k: int(v) for k, v in table.loc[frame].items() if not k.endswith("_iou_sum")}
                               for label, table in tables.items()},
                }
    render_detector_cases(output, variant, selected, report_name="resolution_cases.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "score", "review"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=("E05-A", "E05-B"), default="E05-B")
    args = parser.parse_args()
    if args.stage == "infer":
        run_inference(args.output.resolve())
    elif args.stage == "score":
        score(args.output, CONFIGS, "imgsz", stratify=True)
    else:
        review(args.output, args.variant)
