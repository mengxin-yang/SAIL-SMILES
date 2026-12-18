"""S6 and S7a: count distinct shared identities, not pairs of records."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

from check import DATASETS, SEEDS, digest


def intersections(values, split):
    groups = [{values[i] for i in split[part]} for part in ("train", "valid", "test")]
    return [len(left & right) for left, right in combinations(groups, 2)]


def audit(folder):
    full, connectivity = {}, {}
    for name, spec in DATASETS.items():
        if name == "BACE":
            full[name] = None  # No stored key column: NR in S6, not a zero.
            continue
        p = folder / name / "evaluation.csv"
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["evaluation_sha256"]:
                raise ValueError(f"Mismatched cohort: {name}")
        with p.open(encoding="utf8", newline="") as f:
            reader = csv.reader(f)
            index = next(reader).index("inchikey")
            keys = [r[index] for r in reader]
        split = json.loads((p.parent / "splits.json").read_bytes())
        for col in SEEDS:
            seed = col.removeprefix("seed_")
            parts = split[seed]
            if {k: digest(v) for k, v in parts.items()} != spec["splits"][seed]["sha256"]:
                raise ValueError(f"Mismatched partition: {name}/{seed}")
            full.setdefault(name, {})[seed] = intersections(keys, parts)
            if name in ("FreeSolv", "ESOL", "Lipophilicity", "ClinTox", "Tox21"):
                connectivity.setdefault(name, {})[seed] = intersections([k[:14] for k in keys], parts)
    return {"full": full, "connectivity": connectivity}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    print(json.dumps(audit(p.parse_args().data), indent=2))
