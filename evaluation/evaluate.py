import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    source = Path("outputs/baseline")
    destination = Path("assets/evaluation")
    run = json.loads((source / "run_summary.json").read_text(encoding="utf-8"))
    detections = pd.read_csv(
        source / "tracks.csv",
        usecols=["frame_id", "track_id", "class_name", "confidence"],
        dtype={"track_id": "Int64"},
    )
    fps = run["input_fps"]
    classes = ["person", "sports ball"]
    frames = pd.RangeIndex(run["processed_frames"], name="frame_id")
    short_track_max_frames = 5

    frame_counts = (
        detections.groupby(["frame_id", "class_name"]).size().unstack(fill_value=0)
        .reindex(index=frames, columns=classes, fill_value=0)
    )
    frame_counts.columns = ["person_detections", "ball_detections"]
    frame_counts.insert(0, "timestamp_seconds", frames / fps)

    assigned = detections["track_id"].notna()
    tracks = detections.loc[assigned].groupby(["class_name", "track_id"]).agg(
        observed_frames=("frame_id", "nunique"),
        first_frame=("frame_id", "min"),
        last_frame=("frame_id", "max"),
    )
    tracks["elapsed_seconds"] = (tracks["last_frame"] - tracks["first_frame"]) / fps
    tracks["short_lived"] = tracks["observed_frames"].le(short_track_max_frames)

    detections_by_class = detections.groupby("class_name").size().reindex(classes, fill_value=0)
    assigned_by_class = assigned.groupby(detections["class_name"]).sum().reindex(classes, fill_value=0)
    assignments = pd.DataFrame({"assigned": assigned_by_class, "unassigned": detections_by_class - assigned_by_class})
    assignments.loc["overall"] = assignments.sum()
    assignment_pct = assignments.div(assignments.sum(axis=1).replace(0, float("nan")), axis=0) * 100
    short_counts = tracks.groupby(level="class_name")["short_lived"].sum().reindex(classes, fill_value=0)
    ball_frames = int(frame_counts["ball_detections"].gt(0).sum())

    colors = ["#2563a6", "#a14c16"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    confidence_bins = [value / 100 for value in range(25, 101, 5)]
    confidence_histograms = {}
    for ax, name, color in zip(axes[0], classes, colors):
        scores = detections.loc[detections["class_name"].eq(name), "confidence"]
        counts, _, _ = ax.hist(scores, bins=confidence_bins, color=color, edgecolor="white")
        confidence_histograms[name] = counts.astype(int).tolist()
        ax.set(title=f"{name.capitalize()} confidence", xlabel="Detection confidence", ylabel="Detections", xlim=(0.25, 1))

    times = frame_counts["timestamp_seconds"]
    axes[1, 0].step(times, frame_counts["person_detections"], where="post", color=colors[0], linewidth=1)
    axes[1, 0].set(title="Person detections per frame", xlabel="Clip time (s)", ylabel="Detections in frame")
    ball = frame_counts.loc[frame_counts["ball_detections"].gt(0)]
    axes[1, 1].vlines(ball["timestamp_seconds"], 0, ball["ball_detections"], color=colors[1], linewidth=1)
    axes[1, 1].set(title="Ball detection timeline", xlabel="Clip time (s)", ylabel="Detections in frame")
    axes[1, 1].yaxis.get_major_locator().set_params(integer=True)
    for ax in axes[1]:
        ax.set(xlim=(0, len(frames) / fps), ylim=(0, None))

    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / "detections.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    for row, name, color in zip(axes, classes, colors):
        class_tracks = tracks.loc[tracks.index.get_level_values("class_name") == name]
        for ax, field, units in zip(row, ["observed_frames", "elapsed_seconds"], ["Observed frames", "Elapsed time (s)"]):
            ax.hist(class_tracks[field], bins=12, color=color, edgecolor="white")
            ax.set(title=f"{name.capitalize()} tracks", xlabel=units, ylabel="Tracks")
            ax.yaxis.get_major_locator().set_params(integer=True)
    assignment_pct.plot.barh(ax=axes[0, 2], stacked=True, color=["#2563a6", "#bdc5cc"], rot=0)
    axes[0, 2].set(title="Track ID assignment", xlabel="Share of detections", ylabel="", xlim=(0, 100))
    axes[0, 2].xaxis.set_major_formatter(PercentFormatter(100))
    axes[0, 2].legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, 1.1))
    bars = axes[1, 2].barh(short_counts.index, short_counts, color=colors)
    axes[1, 2].bar_label(bars, padding=4)
    axes[1, 2].set(title=f"Short-lived tracks (≤{short_track_max_frames} observed frames)", xlabel="Tracks")
    axes[1, 2].margins(x=0.2)
    axes[1, 2].xaxis.get_major_locator().set_params(integer=True)
    fig.savefig(destination / "tracks.png", dpi=150)
    plt.close(fig)

    confidence = detections.groupby("class_name")["confidence"].describe().round(4)
    lengths = tracks.groupby(level="class_name")[["observed_frames", "elapsed_seconds"]].describe().round(4)
    lengths.columns = ["_".join(column) for column in lengths.columns]
    summary = {
        "run": run,
        "confidence_by_class": confidence.to_dict(orient="index"),
        "confidence_histogram": {"bin_edges": confidence_bins, "counts_by_class": confidence_histograms},
        "person_detections_per_frame": frame_counts["person_detections"].describe().round(4).to_dict(),
        "ball_detection_frames": ball_frames,
        "ball_detection_frame_pct": round(100 * ball_frames / len(frames), 4),
        "track_id_counts": assignments.to_dict(orient="index"),
        "track_id_pct": json.loads(assignment_pct.to_json(orient="index", double_precision=4)),
        "track_lengths_by_class": lengths.to_dict(orient="index"),
        "short_lived_max_observed_frames": short_track_max_frames,
        "short_lived_tracks_by_class": short_counts.to_dict(),
    }
    frame_counts.to_csv(destination / "frame_counts.csv", float_format="%.6f")
    tracks.to_csv(destination / "track_lengths.csv", float_format="%.6f")
    (destination / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
