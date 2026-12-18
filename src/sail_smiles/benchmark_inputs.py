"""Extract structure evidence for all benchmark partitions."""

import gzip
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(source, target):
    target.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((Path(__file__).with_name("resources") / "exclusions.json").read_text())
    entries = []
    for dataset in catalog["datasets"]:
        for item in dataset["files"]:
            relative = item["path"]
            path = source / relative
            if not (path.name.endswith((".csv", ".csv.gz", ".mat")) or dataset["name"] == "PDBbind"):
                continue
            if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
                raise ValueError("Benchmark source changed: " + relative)
            entry = {"dataset": dataset["name"], "source": relative, "source_sha256": item["sha256"]}
            if path.suffix == ".mat":
                data = loadmat(path)
                if dataset["name"] == "QM7":
                    numbers = data["Z"]
                else:
                    diagonal = np.diagonal(data["X"], axis1=1, axis2=2)
                    numbers = np.rint(np.maximum(2 * diagonal, 0) ** (1 / 2.4))
                    if not np.allclose(diagonal, 0.5 * numbers**2.4, rtol=5e-6, atol=1e-6):
                        raise ValueError("Coulomb diagonal does not certify atomic numbers")
                if len(numbers) != item["validation"]["rows"]:
                    raise ValueError("MAT row count changed")
                name = dataset["name"] + "_atomic_numbers.jsonl"
                with (target / name).open("w", encoding="ascii") as handle:
                    for row in numbers:
                        if not np.all(row == np.rint(row)) or np.any((row < 0) | (row > 118)):
                            raise ValueError("Invalid nuclear charge")
                        atoms = [int(z) for z in row if z]
                        if not atoms:
                            raise ValueError("Empty benchmark structure")
                        handle.write(json.dumps(atoms, separators=(",", ":")) + "\n")
                entry.update(
                    kind="composition",
                    path=name,
                    records=len(numbers),
                    method="All heavy-atom compositions, a conservative overlap superset",
                )
            elif dataset["name"] == "PDBbind":
                name = path.name.replace(".tar.gz", "_ligands.jsonl.gz")
                count = 0
                with (
                    tarfile.open(path, "r|gz") as archive,
                    gzip.open(target / name, "wt", encoding="utf-8") as out,
                ):
                    for member in archive:
                        if member.isfile() and member.name.endswith("_ligand.sdf"):
                            raw = archive.extractfile(member).read()
                            block = raw.decode("utf-8")
                            out.write(
                                json.dumps(
                                    {"member": member.name, "molblock": block}, separators=(",", ":")
                                )
                                + "\n"
                            )
                            count += 1
                if count != item["validation"]["counts"]["_ligand.sdf"]:
                    raise ValueError("PDBbind ligand coverage mismatch")
                entry.update(
                    kind="sdf",
                    path=name,
                    records=count,
                    method="Every ligand file; exact connectivity and conservative composition",
                )
            else:
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
                entry.update(
                    kind="csv",
                    path=relative,
                    records=item["validation"]["rows"],
                    smiles_column="mol" if dataset["name"] == "BACE" else "smiles",
                )
            entry["sha256"] = digest(target / entry["path"])
            entries.append(entry)
            print(dataset["name"], entry["records"], flush=True)
    names = sorted({entry["dataset"] for entry in entries})
    if len(names) != 17:
        raise ValueError("Require all 17 collected MoleculeNet datasets")
    manifest = {
        "catalog_sha256": digest(Path(__file__).with_name("resources") / "exclusions.json"),
        "datasets": names,
        "scope": "All raw benchmark rows, across train/validation/test",
        "files": entries,
        "qm_composition_policy": "Conservative supersets; no inferred bond mapping",
    }
    (target / "benchmark_inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
