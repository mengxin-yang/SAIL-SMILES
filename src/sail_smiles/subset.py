"""Deterministic sampling and exact identity checks."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import selection as base
from .files import atomic_json
from .indexed_corpus import sha256


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_indices(population, target, seed):
    if not 0 < target <= population:
        raise ValueError("Invalid subset size")
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.sort(rng.choice(population, size=target, replace=False)).astype("<u8")


def sample_pairs(population, target, seed):
    if population < 2 or not 0 < target <= population * (population - 1) // 2:
        raise ValueError("Not enough distinct non-self molecular pairs")
    rng = np.random.Generator(np.random.PCG64(seed))
    codes = np.empty(0, dtype=np.int64)
    # Every unordered non-self pair has equal probability; rejection removes repeats.
    while len(codes) < target:
        left = rng.integers(population, size=target - len(codes), dtype=np.int64)
        right = (left + rng.integers(1, population, size=len(left), dtype=np.int64)) % population
        new = np.minimum(left, right) * population + np.maximum(left, right)
        codes = np.unique(np.concatenate((codes, new)))
    rng.shuffle(codes)
    return np.column_stack((codes // population, codes % population)).astype("<u4")


def save_array(path, array):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)


def extract_selection(source, destination, ids, expected_rows, expected_sha):
    temporary = destination.with_suffix(".partial")
    digest, position, rows = hashlib.sha256(), 0, 0
    with source.open("rb") as incoming, temporary.open("wb") as outgoing:
        for index, line in enumerate(incoming):
            digest.update(line)
            rows += 1
            if position < len(ids) and index == ids[position]:
                outgoing.write(line)
                position += 1
    if rows != expected_rows or digest.hexdigest() != expected_sha or position != len(ids):
        raise ValueError("Subset membership or full parent-stream verification failed")
    os.replace(temporary, destination)


def audit_uniqueness(selected, target, work):
    report_path = work / "uniqueness.json"
    selected_sha = sha256(selected)
    if report_path.exists():
        prior = read_json(report_path)
        if prior["selected_sha256"] != selected_sha or prior["rows"] != target:
            raise ValueError("Stale uniqueness proof")
        return prior
    with tempfile.TemporaryDirectory(prefix="subset_", dir=work) as temp:
        scratch = Path(temp)
        paths = [scratch / "canonical.txt", scratch / "inchikey.txt"]
        with selected.open("rb") as source, paths[0].open("wb") as a, paths[1].open("wb") as b:
            for line in source:
                _, key, _, smiles, _ = base.parse_ranked(line)
                a.write(smiles.encode("ascii") + b"\n")
                b.write(key.encode("ascii") + b"\n")
        hashes = {}
        for path in paths:
            ordered = path.with_suffix(".sorted")
            subprocess.run(
                ["sort", "--parallel=4", "-S", "4G", "-T", str(scratch), "-o", str(ordered), str(path)],
                env=dict(os.environ, LC_ALL="C"),
                check=True,
            )
            previous, count = None, 0
            with ordered.open("rb") as handle:
                for line in handle:
                    if previous is not None and line <= previous:
                        raise ValueError("Duplicate molecular identity in subset")
                    previous, count = line, count + 1
            if count != target:
                raise ValueError("Identity count differs from exact subset size")
            hashes[path.stem] = sha256(ordered)
    report = dict(
        rows=target,
        canonical_unique=target,
        inchikey_unique=target,
        selected_sha256=selected_sha,
        sorted_identity_sha256=hashes,
        method="Exact external sorting, strict adjacent inequality for both identities",
    )
    atomic_json(report_path, report)
    return report
