import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def convert(source, destination, frame_count):
    rows = pd.read_csv(source, dtype={"frame_id": "Int64", "track_id": "Int64"})
    people = rows.loc[rows.class_name.eq("person") & rows.track_id.notna()].copy()
    if not people.frame_id.between(0, frame_count - 1).fillna(False).all() or people.track_id.le(0).any():
        raise ValueError("Expected zero-based frame indices in range and positive ByteTrack IDs")
    if people.duplicated(["frame_id", "track_id"]).any():
        raise ValueError("Duplicate person ID within a frame")
    people["width"] = people.x2 - people.x1
    people["height"] = people.y2 - people.y1
    if not np.isfinite(people[["x1", "y1", "width", "height", "confidence"]]).all().all():
        raise ValueError("Nonfinite box or confidence")
    if people[["width", "height"]].le(0).any().any() or people[["x1", "y1"]].lt(0).any().any():
        raise ValueError("Invalid box origin or size")
    people = people.sort_values(["frame_id", "track_id"])
    mot = people[["frame_id", "track_id", "x1", "y1", "width", "height", "confidence"]].copy()
    # MOTChallenge uses one-based frame indices and image origins.
    mot[["frame_id", "x1", "y1"]] += 1
    mot[["world_x", "world_y", "world_z"]] = -1
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as output:
        mot.to_csv(output, header=False, index=False, lineterminator="\n")
    return len(mot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export assigned person detections to MOTChallenge format")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frames", type=int, default=600)
    args = parser.parse_args()
    print(f"Exported {convert(args.source, args.destination, args.frames)} assigned person observations")
