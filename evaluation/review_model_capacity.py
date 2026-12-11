"""Plot the capacity sweep and inspect same-size detector and identity cases."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.model_capacity_experiment import MODELS, SIZES
from experiments.nms_iou_experiment import latency_stats, render_detector_cases
from experiments.track_buffer_experiment import SOURCES, gt_matches

REFERENCE, VARIANT = "E05-A", "E06-A"


def repeat_latency(output):
    import cv2
    from ultralytics import YOLO

    frames = [cv2.imread(str(Path("input/sportsmot") / name / "img1" / f"{index:06d}.jpg"))
              for name in SOURCES["E01"] for index in range(25, 451, 45)]
    if any(frame is None for frame in frames):
        raise ValueError("Missing a latency sample frame")
    trials = {label: [] for label in SIZES}
    for order in (list(SIZES), list(reversed(SIZES))):
        for label in order:
            model = YOLO(MODELS[label])
            options = dict(imgsz=SIZES[label], conf=.10, iou=.50, classes=[0, 32], device="cpu", verbose=False)
            for frame in frames[:4]:
                model.predict(frame, **options)
            samples = [model.predict(frame, **options)[0].speed["inference"] for frame in frames]
            trials[label].append(latency_stats(samples))
            print(label, trials[label][-1], flush=True)
    with (output / "repeated_latency.json").open("x", encoding="utf-8") as file:
        json.dump({"warmup_frames": 4, "frames_per_trial": len(frames),
                   "sample_indices_per_sequence": list(range(25, 451, 45)), "trials": trials}, file, indent=2)


def review(output):
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from evaluation.plot_track_buffer import endpoint

    scored = output / "scored"
    s = json.loads((scored / "summary.json").read_text())
    combined = s["combined"]
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 7))
    for label, style, color, names in [
        ("YOLO11n", "o-", "#2563a6", ("E03-C", "E05-A")),
        ("YOLO11s", "s-", "#a14c16", ("E06-B", "E06-A")),
    ]:
        sizes = [SIZES[name] for name in names]
        for ax, title, values in [
            (axes[0, 0], "Combined HOTA (%)", [100 * combined[k]["scores_fraction"]["HOTA"] for k in names]),
            (axes[0, 1], "Small-player recall (%)", [100 * combined[k]["detector"]["sizes"]["small"]["recall"] for k in names]),
            (axes[1, 0], "Detector precision (%)", [100 * combined[k]["detector"]["precision"] for k in names]),
        ]:
            ax.plot(sizes, values, style, color=color, label=label)
            ax.set(title=title, xlabel="Requested image size", xticks=sizes)
        ax = axes[1, 1]
        for name in names:
            row = combined[name]
            point = (row["fps"], 100 * row["scores_fraction"]["HOTA"])
            ax.scatter(*point, color=color, marker=style[0])
            offset = (5, 9) if name == "E06-B" else (5, -12)
            align = "left"
            if name == "E03-C":
                offset, align = (-5, -12), "right"
            ax.annotate(f"{label} {SIZES[name]}", point, xytext=offset,
                        textcoords="offset points", ha=align)
        ax.set(title="Accuracy versus throughput", xlabel="End-to-end CPU FPS", ylabel="HOTA (%)")
        ax.margins(x=.23, y=.22)
    axes[0, 0].legend()
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.savefig(scored / "comparison.png", dpi=150)
    plt.close(fig)

    detector_cases, identity_cases = {}, {}
    for name in s["frames"]:
        tables = {label: pd.read_csv(output / label / name / "detector_frames.csv").set_index("frame")
                  for label in (REFERENCE, VARIANT)}
        left, right = tables[REFERENCE], tables[VARIANT]
        small_gain = right.small_matched - left.small_matched
        fp_gain = right.FP - left.FP
        for outcome, change, secondary in (("small_player_recovery", small_gain, -fp_gain),
                                           ("additional_false_positives", fp_gain, -small_gain)):
            eligible = change[change > 0]
            if eligible.empty:
                continue
            frame = max(eligible.index, key=lambda x: (change[x], secondary[x]))
            rank = (int(change[frame]), int(secondary[frame]))
            if outcome not in detector_cases or rank > detector_cases[outcome]["rank"]:
                detector_cases[outcome] = {
                    "sequence": name, "frame": int(frame), "rank": rank,
                    "counts": {label: {k: int(v) for k, v in table.loc[frame].items() if not k.endswith("_iou_sum")}
                               for label, table in tables.items()},
                }

        gt = pd.read_csv(scored / "gt" / name / "gt/gt.txt", header=None)
        predictions = {label: pd.read_csv(output / label / name / "predictions.txt", header=None)
                       for label in (REFERENCE, VARIANT)}
        matches = {label: {(frame, gt_id): identity for (frame, identity), gt_id in gt_matches(gt, rows).items()}
                   for label, rows in predictions.items()}
        for frame, identity in sorted(matches[REFERENCE]):
            points = [(frame - 1, identity), (frame, identity)]
            if not all(point in mapping for mapping in matches.values() for point in points):
                continue
            ids = {label: [mapping[point] for point in points] for label, mapping in matches.items()}
            switched = [pair[0] != pair[1] for pair in ids.values()]
            if switched[0] == switched[1]:
                continue
            outcome = "identity_preserved" if switched[0] else "identity_switch_added"
            if outcome in identity_cases:
                continue
            images = Path("input/sportsmot") / name / "img1"
            panels = []
            for label, pair in ids.items():
                image = np.hstack([endpoint(f, track, identity, gt, predictions[label], images)
                                   for f, track in zip((frame - 1, frame), pair)])
                image = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(image, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
                panels.append(image)
            if not cv2.imwrite(str(scored / f"{outcome}.png"), np.vstack(panels)):
                raise RuntimeError(f"Unable to save private case: {outcome}")
            identity_cases[outcome] = {"sequence": name, "frame": frame, "gt_id": identity, "ids": ids}
    render_detector_cases(output, VARIANT, detector_cases, report_name="capacity_detector_cases.json", reference=REFERENCE)
    (scored / "capacity_identity_cases.json").write_text(json.dumps(identity_cases, indent=2) + "\n")
    print(json.dumps(identity_cases, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("review", "repeat-latency"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (review if args.stage == "review" else repeat_latency)(args.output.resolve())
