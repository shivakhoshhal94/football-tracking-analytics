import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    source = Path("outputs/baseline")
    destination = Path("assets/tracking_diagnostics")
    run = json.loads((source / "run_summary.json").read_text(encoding="utf-8"))
    detections = pd.read_csv(source / "tracks.csv", dtype={"track_id": "Int64"})
    classes = ["person", "sports ball"]
    keys = ["class_name", "track_id"]
    frames = pd.RangeIndex(run["processed_frames"], name="frame_id")
    fps = run["input_fps"]
    width, height = (run["input_resolution"][key] for key in ("width", "height"))

    assigned = detections.dropna(subset="track_id")
    observations = assigned[keys + ["frame_id"]].drop_duplicates().sort_values(keys + ["frame_id"])
    tracks = observations.groupby(keys).frame_id.agg(
        observations="size", first_frame="min", last_frame="max"
    )
    observations["missing_before"] = observations.groupby(keys).frame_id.diff().sub(1).fillna(0).astype(int)
    gaps = observations.loc[observations.missing_before.gt(0)]
    tracks["gap_events"] = gaps.groupby(keys).size().reindex(tracks.index, fill_value=0)
    tracks["missing_in_span"] = tracks.last_frame - tracks.first_frame + 1 - tracks.observations
    tracks["longest_gap"] = gaps.groupby(keys).missing_before.max().reindex(tracks.index, fill_value=0)
    tracks["elapsed_seconds"] = (tracks.last_frame - tracks.first_frame) / fps
    tracks["short_lived"] = tracks.observations.le(5)

    active = observations.groupby(["frame_id", "class_name"]).size().unstack(fill_value=0)
    active = active.reindex(index=frames, columns=classes, fill_value=0)
    births = tracks.reset_index().groupby(["first_frame", "class_name"]).size().unstack(fill_value=0)
    births = births.reindex(index=frames, columns=classes, fill_value=0)
    per_frame = pd.DataFrame({"timestamp_seconds": frames / fps}, index=frames)
    for name in classes:
        per_frame[f"{name}_active"] = active[name]
        per_frame[f"{name}_births"] = births[name]

    finite = np.isfinite(detections[["x1", "y1", "x2", "y2"]]).all(axis=1)
    positive = detections.x2.gt(detections.x1) & detections.y2.gt(detections.y1)
    in_image = detections.x1.ge(0) & detections.y1.ge(0) & detections.x2.le(width) & detections.y2.le(height)
    duplicate = assigned.duplicated(["frame_id", "track_id"], keep=False)
    duplicate_groups = assigned.loc[duplicate, ["frame_id", "track_id"]].drop_duplicates()
    summary = {
        "processed_frames": len(frames),
        "duplicate_frame_id_groups": len(duplicate_groups),
        "rows_in_duplicate_groups": int(duplicate.sum()),
        "ids_seen_in_both_classes": int(assigned.groupby("track_id").class_name.nunique().gt(1).sum()),
        "invalid_boxes": int((~(finite & positive & in_image)).sum()),
        "nonfinite_boxes": int((~finite).sum()),
        "nonpositive_boxes": int((finite & ~positive).sum()),
        "out_of_bounds_boxes": int((finite & ~in_image).sum()),
        "out_of_range_frame_rows": int((~detections.frame_id.isin(frames)).sum()),
        "short_lived_max_observations": 5,
        "classes": {},
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    timeline, timeline_axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for i, (name, color) in enumerate(zip(classes, ["#2563a6", "#a14c16"])):
        per_track = tracks.loc[name]
        counts = active[name]
        class_births = births[name]
        class_rows = detections.loc[detections.class_name.eq(name)]
        summary["classes"][name] = {
            "detections": len(class_rows),
            "missing_id_rows": int(class_rows.track_id.isna().sum()),
            "assigned_observations": int(per_track.observations.sum()),
            "tracks": len(per_track),
            "observation_min_median_max": [int(per_track.observations.min()), float(per_track.observations.median()), int(per_track.observations.max())],
            "median_elapsed_seconds": round(float(per_track.elapsed_seconds.median()), 6),
            "short_lived_tracks": int(per_track.short_lived.sum()),
            "singleton_tracks": int(per_track.observations.eq(1).sum()),
            "tracks_with_gaps": int(per_track.gap_events.gt(0).sum()),
            "gap_events": int(per_track.gap_events.sum()),
            "missing_observations_in_spans": int(per_track.missing_in_span.sum()),
            "max_gap_frames": int(per_track.longest_gap.max()),
            "mean_active_ids": round(float(counts.mean()), 6),
            "median_active_ids": float(counts.median()),
            "max_active_ids": int(counts.max()),
            "frames_without_active_ids": int(counts.eq(0).sum()),
            "birth_frames": int(class_births.gt(0).sum()),
            "births_in_first_frame": int(class_births.iloc[0]),
            "max_births_per_frame": int(class_births.max()),
        }
        axes[0, i].hist(per_track.observations, bins=15, color=color, edgecolor="white")
        axes[0, i].set(title=f"{name.capitalize()} track lengths", xlabel="Observed frames", ylabel="Tracks")
        axes[0, i].xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0, i].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[1, 0].step(frames / fps, counts, where="post", label=name, color=color)
        first_observed = class_births[class_births.gt(0)]
        axes[1, 1].scatter(first_observed.index / fps, first_observed, s=22, alpha=0.75, label=name, color=color)
        ordered_ids = per_track.sort_values(["first_frame", "last_frame"]).index
        samples = observations.loc[observations.class_name.eq(name)]
        timeline_axes[i].scatter(samples.frame_id / fps, ordered_ids.get_indexer(samples.track_id),
                                 marker="s", s=2, linewidths=0, color=color)
        timeline_axes[i].set(title=f"{name.capitalize()} track observations", ylabel="IDs by first observation")
        timeline_axes[i].set_ylim(len(ordered_ids) - 0.5, -0.5)

    for ax, title in zip(axes[1], ["Active IDs per frame", "First appearances per frame"]):
        ax.set(title=title, xlabel="Clip time (s)", ylabel="IDs", xlim=(0, len(frames) / fps), ylim=(0, None))
        ax.legend()
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    timeline_axes[-1].set(xlabel="Clip time (s)", xlim=(0, len(frames) / fps))

    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / "track_activity.png", dpi=150)
    timeline.savefig(destination / "track_timeline.png", dpi=150)
    plt.close("all")
    per_frame.to_csv(destination / "per_frame.csv", float_format="%.6f")
    tracks.to_csv(destination / "per_track.csv", float_format="%.6f")
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
