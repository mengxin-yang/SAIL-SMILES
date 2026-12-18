"""Independent calibration on the full parent population, not on training neighbors."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import subset
from .chemistry import NAMES, fingerprints, generators, similarity
from .files import atomic_json as write
from .files import reference, verify
from .indexed_corpus import IndexedSmilesCorpus, sha256
from .protocol import CUTOFFS


def read(p):
    return json.loads(Path(p).read_text())


def init_worker(parent, root):
    global HERE
    HERE = root
    global CORPUS, PAIRS, GENS
    CORPUS = IndexedSmilesCorpus(parent)
    PAIRS = np.load(HERE / "calibration/pairs.npy", mmap_mode="r")
    GENS = generators()


def score_chunk(bounds):
    start, stop = bounds
    path = HERE / "calibration/chunks" / f"{start:09d}.npy"
    marker = path.with_suffix(".json")
    if marker.exists():
        old = read(marker)
        if old["start"] != start or old["stop"] != stop or sha256(path) != old["sha256"]:
            raise ValueError("Calibration checkpoint changed")
        return old
    began = time.monotonic()
    values = np.empty((stop - start, len(NAMES)), dtype=np.float64)
    for offset, (i, j) in enumerate(PAIRS[start:stop]):
        a = fingerprints(CORPUS[int(i)], GENS)
        b = fingerprints(CORPUS[int(j)], GENS)
        values[offset] = [similarity(x, y, name) for x, y, name in zip(a, b, NAMES)]
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1 + 1e-12):
        raise ValueError("Invalid calibration scores")
    values = np.clip(values, 0, 1)
    subset.save_array(path, values)
    record = {"start": start, "stop": stop, "sha256": sha256(path), "seconds": time.monotonic() - began}
    write(marker, record)
    return record


def statistics(values, quantile):
    threshold = float(np.quantile(values, quantile, method="higher"))
    return {
        "threshold": threshold,
        "quantile": quantile,
        "method": "higher",
        "pairs": len(values),
        "strictly_above": int(np.count_nonzero(values > threshold)),
        "at_threshold": int(np.count_nonzero(values == threshold)),
        "at_or_above": int(np.count_nonzero(values >= threshold)),
        "nonzero": int(np.count_nonzero(values)),
        "maximum": float(values.max()),
    }


def calibrate(root, workers):
    folder = root / "calibration"
    (folder / "chunks").mkdir(parents=True, exist_ok=True)
    pairs = folder / "pairs.npy"
    spec = reference("corpus.json")
    n = 100_000_000
    if not pairs.exists():
        subset.save_array(pairs, subset.sample_pairs(n, n, 2026101702))
    verify(pairs, spec["pairs"])
    parent = root / "parent"
    corpus = IndexedSmilesCorpus(parent)
    if len(corpus) != n or corpus.ready["ranked_sha256"] != spec["parent"]:
        raise ValueError("Calibration requires the verified 100M parent")
    corpus.verify()
    target = folder / "scores.npy"
    joined = np.lib.format.open_memmap(target, "w+", dtype=np.float64, shape=(n, len(NAMES)))
    chunks = ((i, min(i + 8192, n)) for i in range(0, n, 8192))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(parent, root)) as pool:
        for receipt in pool.map(score_chunk, chunks):
            start, stop = receipt["start"], receipt["stop"]
            path = folder / "chunks" / f"{start:09d}.npy"
            verify(path, receipt["sha256"])
            joined[start:stop] = np.load(path, allow_pickle=False)
    joined.flush()
    results = {name: statistics(joined[:, i], 0.99999) for i, name in enumerate(NAMES)}
    write(folder / "thresholds.json", results)
    if {name: r["threshold"] for name, r in results.items()} != CUTOFFS:
        raise ValueError("Recomputed thresholds differ; do not change the paper constants")
    verify(target, spec["calibration"])
