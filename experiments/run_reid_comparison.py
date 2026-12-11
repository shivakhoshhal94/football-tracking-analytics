"""Verify E06/E07 parity, then replay native and crop-based ReID."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.track_buffer_experiment import ROOT, frozen_tracker_settings, replay, score_in_environment
from experiments.tracker_comparison import E06, SEQUENCES, aligned_frames, verify_scores

E07 = ROOT / "e07_tracker"
LABELS = ("E07-B", "E08-A", "E08-B")


def verify_reference(output):
    saved = json.loads((E07 / "scored/summary.json").read_text())
    current = json.loads((output / "scored/summary.json").read_text())
    pairs = [(saved["combined"]["E07-B"], current["combined"]["E07-B"])]
    pairs += [(saved["per_sequence"]["E07-B"][name], current["per_sequence"]["E07-B"][name])
              for name in SEQUENCES]
    for before, after in pairs:
        for key in ("scores_fraction", "counts", "person_ids", "short_lived", "gaps", "ids_with_gaps"):
            if before[key] != after[key]:
                raise ValueError(f"ReID-off reference differs from E07-B: {key}")


def audit_encoder():
    from time import perf_counter

    from ultralytics.trackers.utils import matching

    audit = {"encoder_calls": [], "vectors": 0, "missing": 0, "dimensions": [], "sampled_costs": []}

    def install(tracker):
        if tracker.encoder is None:
            raise ValueError("Enabled ReID did not create an encoder")
        encoder, native_cost = tracker.encoder, tracker.get_dists
        if hasattr(encoder, "model"):
            predictor = encoder.model.predictor
            audit["crop_encoder"] = {
                "model_yaml": encoder.model.model.yaml.get("yaml_file"),
                "embedding_layer": predictor.args.embed,
                "device": str(encoder.device),
                "imgsz": list(predictor.imgsz),
                "transforms": str(predictor.transforms),
                "checkpoint_license": encoder.model.ckpt.get("license"),
            }

        def encode(*args):
            start = perf_counter()
            vectors = encoder(*args)
            audit["encoder_calls"].append({"frame": tracker.frame_id, "ms": (perf_counter() - start) * 1000})
            if len(vectors) != len(args[1]):
                raise ValueError("Appearance encoder returned the wrong number of features")
            present = [vector for vector in vectors if vector is not None]
            audit["missing"] += len(vectors) - len(present)
            if present:
                matrix = np.asarray(present)
                if matrix.ndim != 2 or not np.isfinite(matrix).all() or (np.linalg.norm(matrix, axis=1) < 1e-12).any():
                    raise ValueError("Appearance encoder returned invalid features")
                audit["vectors"] += len(present)
                if matrix.shape[1] not in audit["dimensions"]:
                    audit["dimensions"].append(matrix.shape[1])
            return vectors

        def get_dists(tracks, detections):
            fused = native_cost(tracks, detections)
            frame = tracker.frame_id
            if fused.size and (230 <= frame <= 240 or 375 <= frame <= 390 or frame % 50 == 0):
                spatial = matching.iou_distance(tracks, detections)
                geometry = matching.fuse_score(spatial, detections)
                appearance = matching.embedding_distance(tracks, detections) / 2
                improved = np.argwhere(fused < geometry)
                audit["sampled_costs"].append({
                    "frame": frame, "appearance_pairs": len(improved),
                    "examples": [{"track": int(tracks[i].track_id), "detection_index": int(detections[j].idx),
                                  "iou": float(1 - spatial[i, j]), "cosine": float(1 - 2 * appearance[i, j]),
                                  "geometry": float(geometry[i, j]), "fused": float(fused[i, j])}
                                 for i, j in improved],
                })
            return fused

        tracker.encoder = encode
        tracker.get_dists = get_dists

    return install, audit


def replay_controls(output, settings, eval_python):
    gate = output / "control_gate"
    gate.mkdir(exist_ok=False)
    byte = dict(frozen_tracker_settings(), match_thresh=.90)
    for name in SEQUENCES:
        source = E06 / "E06-A" / name
        replay(source, gate / "E06-A" / name, byte, verify=True)
        target = gate / "E07-B" / name
        replay(source, target, settings, images=aligned_frames(name), profile=True)
        if (target / "predictions.txt").read_bytes() != (E07 / "E07-B" / name / "predictions.txt").read_bytes():
            raise ValueError(f"BoT-SORT reference predictions differ: {name}")
    score_in_environment(eval_python, gate, ("E06-A", "E07-B"))
    verify_scores(gate)
    verify_reference(gate)
    print("Both control prediction files and TrackEval summaries reproduced on each clip.", flush=True)


def main(output, encoder, eval_python):
    import psutil

    prior = json.loads((E07 / "configs.json").read_text())
    reference = prior["resolved"]["E07-B"]
    if not encoder.is_file():
        raise FileNotFoundError(encoder)
    sha = hashlib.sha256(encoder.read_bytes()).hexdigest()
    if sha != "c62d41bf9625777760018bf914d2e6cd472420ccd01706d97a61cb6c82502bd7":
        raise ValueError("Use the preselected Ultralytics YOLO11n-cls checkpoint")
    for name in SEQUENCES:
        target = output / "native" / name
        if not (target / "extraction.json").is_file() or not (target / "features.npz").is_file():
            raise FileNotFoundError(f"Native parity-verified cache missing: {target}")
    settings = dict(zip(LABELS, (reference, dict(reference, with_reid=True),
                                dict(reference, with_reid=True, model=str(encoder), device="cpu"))))
    replay_controls(output, reference, eval_python)
    (output / "E07-B").mkdir()
    for name in SEQUENCES:
        (output / "control_gate/E07-B" / name).rename(output / "E07-B" / name)
    audits = {}
    for label in LABELS[1:]:
        for name in SEQUENCES:
            install, audit = audit_encoder()
            target = output / label / name
            cache = output / "native" / name / "features.npz"
            features = None
            if label == "E08-A":
                with np.load(cache) as data:
                    matrix, offsets = data["features"], data["offsets"]
                features = (matrix[a:b] for a, b in zip(offsets[:-1], offsets[1:]))
            replay(E06 / "E06-A" / name, target, settings[label], images=aligned_frames(name),
                   features=features, profile=True, inspect_tracker=install)
            if not audit["vectors"] or not any(row["appearance_pairs"] for row in audit["sampled_costs"]):
                raise ValueError(f"ReID did not affect sampled association costs: {label} {name}")
            (target / "appearance_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
            audits[f"{label}/{name}"] = {key: value for key, value in audit.items()
                                        if key in ("vectors", "missing", "dimensions", "crop_encoder")}
            print(label, name, audits[f"{label}/{name}"], flush=True)
    score_in_environment(eval_python, output, LABELS)
    verify_reference(output)
    settings["E08-B"]["model"] = encoder.name
    (output / "configs.json").write_text(json.dumps({
        "ultralytics": "8.4.227", "opencv": prior["opencv"], "resolved": settings,
            "appearance_checkpoint": {
                "file": encoder.name, "sha256": sha, "bytes": encoder.stat().st_size,
                "source": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-cls.pt",
            },
        "appearance_audits": audits, "replay_process_peak_working_set_bytes": psutil.Process().memory_info().peak_wset,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("--eval-python", required=True, type=Path)
    args = parser.parse_args()
    main(args.output.resolve(), args.encoder.resolve(), args.eval_python.resolve())
