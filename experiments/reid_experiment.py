"""Cache native detection features and evaluate the frozen E08 ReID comparisons."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.tracker_comparison import E06, SEQUENCES, aligned_frames


def extract(output, names):
    import psutil
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn.modules.head import Detect

    if ultralytics.__version__ != "8.4.227":
        raise ValueError("This feature extraction uses the Ultralytics 8.4.227 Detect hook")
    for name in names:
        target = output / "native" / name
        if (target / "features.npz").is_file() and (target / "extraction.json").is_file():
            continue
        reference = E06 / "E06-A" / name / "outputs/baseline/tracks.csv"
        with reference.open(newline="") as file:
            rows = list(csv.DictReader(file))
        frames = [int(row["frame_id"]) for row in rows]
        offsets = np.searchsorted(frames, np.arange(frames[-1] + 2))
        model = YOLO("yolo11s.pt")
        handle = None
        extraction_ms = []

        def setup(predictor):
            nonlocal handle
            if handle is not None:
                return
            head = predictor.model.model.model[-1]
            if not isinstance(head, Detect) or head.end2end or hasattr(head, "lrpc"):
                raise ValueError("Detector head is incompatible with native anchor features")

            def capture(module, inputs):
                predictor._feats = inputs[0][:module.nl]

            def timed_features(*args):
                start = perf_counter()
                features = gather(*args)
                extraction_ms.append((perf_counter() - start) * 1000)
                return features

            gather = predictor.get_obj_feats
            predictor.get_obj_feats = timed_features
            handle = head.register_forward_pre_hook(capture)

        model.add_callback("on_predict_start", setup)
        vectors = []
        postprocess_ms = []
        try:
            for index, image in enumerate(aligned_frames(name)):
                result = model.predict(image, imgsz=960, conf=.10, iou=.50, classes=[0, 32],
                                       device="cpu", verbose=False)[0]
                selected = rows[offsets[index]:offsets[index + 1]]
                expected = np.asarray([
                    [float(row[k]) for k in ("x1", "y1", "x2", "y2", "confidence")] +
                    [0 if row["class_name"] == "person" else 32] for row in selected
                ], dtype=np.float32).reshape(-1, 6)
                np.testing.assert_array_equal(result.boxes.data.cpu().numpy(), expected,
                                              err_msg=f"Detector cache mismatch: {name} frame {index + 1}")
                feats = result.feats.cpu().numpy()
                if len(feats) != len(expected) or feats.ndim != 2 or not np.isfinite(feats).all():
                    raise ValueError(f"Unaligned or invalid features: {name} frame {index + 1}")
                if len(feats) and (np.linalg.norm(feats, axis=1) <= 1e-12).any():
                    raise ValueError(f"Zero-norm native feature: {name} frame {index + 1}")
                vectors.append(feats)
                postprocess_ms.append(result.speed["postprocess"])
                if (index + 1) % 100 == 0:
                    print(name, "verified frames", index + 1, flush=True)
        finally:
            if handle is not None:
                handle.remove()
        if len(vectors) != len(offsets) - 1:
            raise ValueError(f"Unexpected frame count: {name}")
        features = np.concatenate(vectors)
        target.mkdir(parents=True, exist_ok=False)
        np.savez(target / "features.npz", features=features, offsets=offsets)
        (target / "extraction.json").write_text(json.dumps({
            "frames": len(vectors), "features": list(features.shape), "gather_ms": extraction_ms,
            "postprocess_ms": postprocess_ms, "peak_working_set_bytes": psutil.Process().memory_info().peak_wset,
        }, indent=2) + "\n")
        print(name, "cached", features.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract",))
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequence", choices=SEQUENCES)
    args = parser.parse_args()
    extract(args.output.resolve(), (args.sequence,) if args.sequence else SEQUENCES)
