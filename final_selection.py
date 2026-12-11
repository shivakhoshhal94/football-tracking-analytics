"""Freeze the validation selection from the official split files before inference."""

import argparse
import hashlib
import json
from pathlib import Path


def main(val, football, destination):
    rows = val.read_text().split()
    sport = set(football.read_text().split())
    excluded = {"v_ITo3sCnpw_k", "v_2QhNRucNC7E"}
    groups = {}
    for row in rows:
        source = row.rsplit("_c", 1)[0]
        if row in sport and source not in excluded:
            groups.setdefault(source, []).append(row)
    selected = [clips[round_] for round_ in range(max(map(len, groups.values())))
                for clips in groups.values() if round_ < len(clips)][:5]
    with destination.open("x", encoding="utf-8") as file:
        json.dump({
            "dataset": "SportsMOT", "split": "val", "sport": "football",
            "rule": "Round-robin by source in official validation-list order, then by clip order within source. Take up to five.",
            "excluded_source_ids": sorted(excluded), "eligible_by_source": groups,
            "selected": selected,
            "official_lists": {name: {
                "url": f"https://huggingface.co/datasets/MCG-NJU/SportsMOT/resolve/main/splits_txt/{name}.txt",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            } for name, path in (("val", val), ("football", football))},
        }, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "football", "destination"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
