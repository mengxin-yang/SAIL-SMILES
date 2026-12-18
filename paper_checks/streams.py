"""Verify pretraining stream identities and calculate the Figure 3 / Table S10a data."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
HASHES = json.loads((ROOT / "src/sail_smiles/resources/streams.json").read_bytes())


def verify(folder, original):
    histories = {}
    result = {}
    for arm in "ABCDEFHS":
        path = folder / arm / "model.metrics.jsonl"
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if len(rows) != 16:
            raise ValueError(f"{arm}: expected 16 complete epochs")
        histories[arm] = rows
        for e, r in enumerate(rows, 1):
            if (
                not r["epoch_complete"]
                or r["epoch"] != e
                or r["molecules_processed"] != 5_000_000
                or r["global_step"] != 78125 * e
                or not math.isfinite(r["loss"])
            ):
                raise ValueError(f"{arm} epoch {e}: incomplete or unstable run")
            if original and r["batch_stream_sha256"] != HASHES[arm][e - 1]:
                raise ValueError(f"{arm} epoch {e}: not an exact replay of IDs and augmented views")
            coverage = r["neighbor_coverage"]
            identity = arm in "AH"
            mass = r.get("external_target_mass", 0.0) if identity else r["external_target_mass"]
            count = r.get("avg_soft_neighbors", 0.0) if identity else r["avg_soft_neighbors"]
            if not (
                0 <= coverage <= 1
                and (0 if identity else coverage) <= count <= (0 if identity else 5 * coverage)
                and math.isclose(mass, 0 if identity else 0.2 * coverage, abs_tol=1e-7)
            ):
                raise ValueError(f"{arm} epoch {e}: inconsistent recipient statistics")
        result[arm] = dict(
            coverage=mean(r["neighbor_coverage"] for r in rows),
            mean_external_probability=mean(r.get("external_target_mass", 0.0) for r in rows),
            recipients=mean(r.get("avg_soft_neighbors", 0.0) for r in rows),
        )
    for arms in ["AB", "CHS"]:
        for rows in zip(*(histories[a] for a in arms), strict=True):
            for field in ["batch_stream_sha256", "neighbor_coverage"]:
                if len({r[field] for r in rows}) != 1:
                    raise ValueError(f"{arms}: unmatched {field}")
    if result["C"] != result["S"]:
        raise ValueError("C and S differ in eligible anchors, recipients or mass")
    for c, s in zip(histories["C"], histories["S"], strict=True):
        if any(c[key] != s[key] for key in ["external_target_mass", "avg_soft_neighbors"]):
            raise ValueError("S changed the external mass or number of recipients")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pretraining", type=Path, help="Folder with one subdirectory per pretrained arm")
    parser.add_argument("--original", action="store_true", help="Also require the archived stream hashes")
    args = parser.parse_args()
    print(json.dumps(verify(args.pretraining, args.original), indent=2))
