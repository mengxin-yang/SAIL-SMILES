"""Fingerprint cache and audited approximate search. Exact similarities are used for reranking."""

import argparse
import hashlib
import json
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from scipy import sparse

from .chemistry import NAMES, SETTINGS, generators
from .files import atomic_json as write
from .files import reference
from .indexed_corpus import IndexedSmilesCorpus, sha256
from .protocol import CORPUS_HASH, CUTOFFS
from .vocabulary import VOCAB_SHA256

ARMS = {name: dict(value, threshold=CUTOFFS[name]) for name, value in SETTINGS.items()}
LOOKUP = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def read(path):
    return json.loads(Path(path).read_text())


def feature_chunk(task):
    path, smiles, arm = task
    path = Path(path)
    generator = generators()[NAMES.index(arm)]
    rows, offsets, weights = [], [0], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None or Chem.MolToSmiles(mol, isomericSmiles=True) != s:
            raise ValueError("Noncanonical/invalid source molecule")
        if arm == "TT":
            rows.append(
                np.frombuffer(
                    DataStructs.BitVectToBinaryText(generator.GetFingerprint(mol)), dtype=np.uint8
                )
            )
            continue
        fp = generator.GetSparseCountFingerprint(mol).GetNonzeroElements()
        ids = np.array(sorted(fp), dtype=np.uint32)
        rows.append(ids)
        offsets.append(offsets[-1] + len(ids))
        if arm == "AP":
            weights.append(np.array([fp[int(k)] for k in ids], dtype=np.uint32))
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        if arm == "TT":
            np.savez(handle, packed=np.stack(rows))
        else:
            np.savez(
                handle,
                features=np.concatenate(rows),
                offsets=np.asarray(offsets, dtype=np.int64),
                counts=np.concatenate(weights) if weights else np.empty(0, dtype=np.uint32),
            )
    temporary.replace(path)
    write(path.with_suffix(".json"), {"sha256": sha256(path), "rows": len(rows), "features": offsets[-1]})


def signed_projection(ids, weights, dimension=512):
    # Two independent signed hashes per exact feature; this is ANN-only.
    proxy = np.zeros(dimension, dtype=np.float32)
    keys = ids.astype(np.uint64)
    for salt in (np.uint64(0x243F6A8885A308D3), np.uint64(0x13198A2E03707344)):
        h = keys ^ salt
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
        np.add.at(
            proxy, (h % dimension).astype(np.int64), weights * np.where(h >> np.uint64(63), 1.0, -1.0)
        )
    norm = np.linalg.norm(proxy)
    return proxy / norm if norm else proxy


def prepare_features(corpus, cache, work, workers, arm):
    marker = work / "features_complete.json"
    if marker.exists():
        receipt = read(marker)
        for name, digest in receipt["cache"].items():
            if sha256(cache / name) != digest:
                raise ValueError("Feature cache changed")
        if arm != "TT" and sha256(work / "proxy.npy") != receipt["proxy_sha256"]:
            raise ValueError("Feature search proxy changed")
        return
    chunks = work / "chunks"
    chunks.mkdir(exist_ok=True)
    pending = deque()
    paths = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        block = []
        for i, smiles in enumerate(corpus):
            block.append(smiles)
            if len(block) == 8192 or i == len(corpus) - 1:
                path = chunks / f"{i + 1 - len(block):08d}.npz"
                paths.append(path)
                if path.with_suffix(".json").exists():
                    if sha256(path) != read(path.with_suffix(".json"))["sha256"]:
                        raise ValueError("Chunk changed")
                else:
                    pending.append(pool.submit(feature_chunk, (str(path), block, arm)))
                block = []
                if len(pending) >= 2 * workers:
                    pending.popleft().result()
        while pending:
            pending.popleft().result()
    if arm == "TT":
        packed = np.lib.format.open_memmap(
            cache / "packed.npy", "w+", dtype=np.uint8, shape=(len(corpus), 256)
        )
        row = 0
        for path in paths:
            with np.load(path) as chunk:
                block = chunk["packed"]
                packed[row : row + len(block)] = block
                row += len(block)
        if row != len(corpus):
            raise ValueError("TT row count mismatch")
        packed.flush()
        del packed
        write(marker, {"cache": {"packed.npy": sha256(cache / "packed.npy")}})
        return
    total = sum(read(p.with_suffix(".json"))["features"] for p in paths)
    features = np.lib.format.open_memmap(cache / "features.npy", "w+", dtype=np.uint32, shape=(total,))
    offsets = np.lib.format.open_memmap(
        cache / "indptr.npy", "w+", dtype=np.int64, shape=(len(corpus) + 1,)
    )
    proxy = np.lib.format.open_memmap(
        work / "proxy.npy", "w+", dtype=np.float32 if arm == "AP" else np.uint8, shape=(len(corpus), 512)
    )
    weights = (
        np.lib.format.open_memmap(cache / "counts.npy", "w+", dtype=np.uint32, shape=(total,))
        if arm == "AP"
        else None
    )
    cursor = row = 0
    offsets[0] = 0
    for path in paths:
        with np.load(path) as chunk:
            ids, ptr = chunk["features"], chunk["offsets"]
            features[cursor : cursor + len(ids)] = ids
            if weights is not None:
                weights[cursor : cursor + len(ids)] = chunk["counts"]
            offsets[row + 1 : row + len(ptr)] = ptr[1:] + cursor
            for local in range(len(ptr) - 1):
                if arm == "AP":
                    proxy[row + local] = signed_projection(
                        ids[ptr[local] : ptr[local + 1]], chunk["counts"][ptr[local] : ptr[local + 1]]
                    )
                else:
                    columns = ids[ptr[local] : ptr[local + 1]] % 4096
                    proxy[row + local] = 0
                    np.bitwise_or.at(
                        proxy[row + local], columns // 8, (1 << (columns % 8)).astype(np.uint8)
                    )
            cursor += len(ids)
            row += len(ptr) - 1
    if row != len(corpus) or cursor != total:
        raise ValueError("Feature assembly count mismatch")
    features.flush()
    offsets.flush()
    proxy.flush()
    if weights is not None:
        weights.flush()
        del weights
    del features, offsets, proxy
    names = ["features.npy", "indptr.npy"] + (["counts.npy"] if arm == "AP" else [])
    write(
        marker,
        {
            "cache": {name: sha256(cache / name) for name in names},
            "proxy_sha256": sha256(work / "proxy.npy"),
        },
    )


def load_matrix(cache, work, arm):
    if arm == "TT":
        packed = np.load(cache / "packed.npy", mmap_mode="r")
        counts = np.empty(len(packed), dtype=np.int64)
        for start in range(0, len(packed), 8192):
            counts[start : start + 8192] = LOOKUP[packed[start : start + 8192]].sum(1)
        return packed, counts
    # Compact columns are for CPU retrieval only; training uses exact raw IDs.
    path = work / "compact.npz"
    if path.exists() and (work / "compact.json").exists():
        if sha256(path) != read(work / "compact.json")["sha256"]:
            raise ValueError("Compact matrix changed")
        matrix = sparse.load_npz(path)
    else:
        features = np.load(cache / "features.npy", mmap_mode="r")
        offsets = np.load(cache / "indptr.npy", mmap_mode="r")
        dictionary, inverse = np.unique(features, return_inverse=True)
        weights = (
            np.load(cache / "counts.npy", mmap_mode="r").astype(np.float64)
            if arm == "AP"
            else np.ones(len(inverse), dtype=np.float64)
        )
        matrix = sparse.csr_matrix((weights, inverse, offsets), shape=(len(offsets) - 1, len(dictionary)))
        tmp = work / "compact.tmp.npz"
        sparse.save_npz(tmp, matrix, compressed=False)
        tmp.replace(path)
        write(work / "compact.json", {"sha256": sha256(path)})
    norms = (
        np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel())
        if arm == "AP"
        else np.diff(matrix.indptr)
    )
    return matrix, norms


def scores(matrix, counts, arm, query, ids):
    if arm == "TT":
        intersection = LOOKUP[np.bitwise_and(matrix[query], matrix[ids])].sum(1).astype(np.float64)
        a, b = counts[query], counts[ids]
        denominator = 2 * a * b
        return np.divide(
            intersection * (a + b), denominator, out=np.zeros_like(intersection), where=denominator > 0
        )
    intersection = (matrix[ids] @ matrix[query].T).toarray().ravel().astype(np.float64)
    union = counts[query] * counts[ids] if arm == "AP" else counts[query] + counts[ids] - intersection
    return np.clip(np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0), 0, 1)


def exact_audit(graph, matrix, counts, arm, probes=128):
    threshold = ARMS[arm]["threshold"]
    queries = np.random.default_rng(87123).choice(len(graph), min(probes, len(graph)), replace=False)
    rows = []
    for query in queries:
        values = np.empty(len(graph), dtype=np.float64)
        for start in range(0, len(graph), 65536):
            ids = np.arange(start, min(start + 65536, len(graph)))
            values[ids] = scores(matrix, counts, arm, query, ids)
        values[query] = -1
        expected = min(16, int((values >= threshold).sum()))
        selected = graph[query][graph[query] >= 0]
        if (
            len(set(selected.tolist())) != len(selected)
            or query in selected
            or np.any(values[selected] < threshold)
        ):
            raise ValueError("Invalid graph edge during exact audit")
        cutoff = max(threshold, np.partition(values, -expected)[-expected]) if expected else threshold
        recall = float((values[selected] >= cutoff - 1e-12).sum() / expected) if expected else None
        rows.append(
            {
                "query": int(query),
                "exact_qualified_top16": expected,
                "retrieved": len(selected),
                "recall": recall,
            }
        )
    valid = [r["recall"] for r in rows if r["recall"] is not None]
    degree = (graph >= 0).sum(1)
    return {
        "queries": rows,
        "mean_tie_aware_recall_at16": float(np.mean(valid)) if valid else 0.0,
        "graph_coverage": float((degree > 0).mean()),
        "mean_degree": float(degree.mean()),
        "coverage_at5": float((degree >= 5).mean()),
        "exact_scan_molecules": len(graph),
    }


def validate_graph(graph):
    for start in range(0, len(graph), 8192):
        block = graph[start : start + 8192]
        if np.any((block < -1) | (block >= len(graph))):
            raise ValueError("Out-of-range neighbor")
        if np.any(block == np.arange(start, start + len(block))[:, None]):
            raise ValueError("Self neighbor")
        ordered = np.sort(block, axis=1)
        if np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)):
            raise ValueError("Duplicate neighbor")


def build_graph(cache, work, arm, workers):
    import faiss

    faiss.omp_set_num_threads(min(workers, 32))
    proxy = np.load(cache / "packed.npy" if arm == "TT" else work / "proxy.npy", mmap_mode="r")
    index_path = work / "index.faiss"
    if index_path.exists() and (work / "index.json").exists():
        if sha256(index_path) != read(work / "index.json")["sha256"]:
            raise ValueError("Search index changed")
        with index_path.open("rb") as handle:
            reader = faiss.read_index if arm == "AP" else faiss.read_index_binary
            index = reader(faiss.PyCallbackIOReader(handle.read))
    else:
        index = (
            faiss.IndexHNSWFlat(proxy.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            if arm == "AP"
            else faiss.IndexBinaryHNSW(proxy.shape[1] * 8, 32)
        )
        index.hnsw.efConstruction = 200
        for start in range(0, len(proxy), 65536):
            index.add(np.ascontiguousarray(proxy[start : start + 65536]))
            print(json.dumps({"stage": "index", "rows": min(start + 65536, len(proxy))}), flush=True)
        with (work / "index.tmp").open("wb") as handle:
            writer = faiss.write_index if arm == "AP" else faiss.write_index_binary
            writer(index, faiss.PyCallbackIOWriter(handle.write))
        (work / "index.tmp").replace(index_path)
        write(work / "index.json", {"sha256": sha256(index_path)})
    matrix, counts = load_matrix(cache, work, arm)
    for candidates in (2048,) if arm == "TT" else (512,):
        index.hnsw.efSearch = max(513, candidates + 1)
        path = work / f"graph_{candidates}.npy"
        progress = work / f"graph_{candidates}.json"
        start_row = read(progress)["rows"] if progress.exists() else 0
        graph = (
            np.load(path, mmap_mode="r+")
            if start_row
            else np.lib.format.open_memmap(path, "w+", dtype=np.int32, shape=(len(proxy), 16))
        )
        for start in range(start_row, len(proxy), 256):
            _, found = index.search(
                np.ascontiguousarray(proxy[start : start + 256]), min(candidates + 1, len(proxy))
            )
            for offset, found_row in enumerate(found):
                query = start + offset
                ids = np.unique(found_row[(found_row >= 0) & (found_row != query)])
                values = scores(matrix, counts, arm, query, ids)
                valid = np.flatnonzero(values >= ARMS[arm]["threshold"])
                order = valid[np.lexsort((ids[valid], -values[valid]))][:16]
                graph[query] = -1
                graph[query, : len(order)] = ids[order]
            if start % 32768 == 0 or start + 256 >= len(proxy):
                graph.flush()
                write(progress, {"rows": min(start + 256, len(proxy))})
                print(
                    json.dumps(
                        {
                            "stage": "graph",
                            "arm": arm,
                            "rows": min(start + 256, len(proxy)),
                            "candidates": candidates,
                        }
                    ),
                    flush=True,
                )
        validate_graph(graph)
        report = exact_audit(graph, matrix, counts, arm)
        report.update(candidates=candidates, faiss_version=faiss.__version__, exact_reranking=True)
        write(work / f"retrieval_audit_{candidates}.json", report)
        if arm == "TT":
            return stratified(cache, work, matrix, counts, graph)
        if report["mean_tie_aware_recall_at16"] >= 0.8:
            shutil.copyfile(path, cache / "neighbors.npy")
            write(cache / "retrieval_audit.json", report)
            return report
    raise RuntimeError("Recall@16 failed .8 acceptance criterion; do not train")


def possible(query_count, low, high, threshold):
    # K <= (1 + min(a,b)/max(a,b))/2; skip only provably impossible bins.
    ratio = 2 * threshold - 1
    if ratio <= 0:
        return np.ones_like(query_count, dtype=bool)
    return (high >= ratio * query_count - 1e-12) & (low <= query_count / ratio + 1e-12)


def build_bins(packed, counts, directory):
    import faiss

    directory.mkdir(exist_ok=True)
    bins = []
    for group in np.unique(counts // 16):
        ids = np.flatnonzero(counts // 16 == group).astype(np.int64)
        path = directory / ("bin_%03d.faiss" % group)
        marker = path.with_suffix(".json")
        if marker.exists():
            if sha256(path) != read(marker)["sha256"]:
                raise ValueError("Bin index changed")
            with path.open("rb") as f:
                index = faiss.read_index_binary(faiss.PyCallbackIOReader(f.read))
        else:
            index = faiss.IndexBinaryFlat(2048) if len(ids) < 2048 else faiss.IndexBinaryHNSW(2048, 32)
            if hasattr(index, "hnsw"):
                index.hnsw.efConstruction = 200
            for start in range(0, len(ids), 65536):
                index.add(np.ascontiguousarray(packed[ids[start : start + 65536]]))
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as f:
                faiss.write_index_binary(index, faiss.PyCallbackIOWriter(f.write))
            temp.replace(path)
            write(marker, {"sha256": sha256(path), "rows": len(ids), "group": int(group)})
        if index.ntotal != len(ids):
            raise ValueError("Bin membership mismatch")
        bins.append((ids, index, int(counts[ids].min()), int(counts[ids].max())))
        print(json.dumps({"stage": "count_bin", "bin": int(group), "rows": len(ids)}), flush=True)
    return bins


def retrieve(queries, packed, counts, bins, candidates, threshold, previous=None):
    gathered = [[] for _ in queries]
    for ids, index, low, high in bins:
        local = np.flatnonzero(possible(counts[queries], low, high, threshold))
        if not len(local):
            continue
        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = max(256, 2 * candidates)
        _, found = index.search(np.ascontiguousarray(packed[queries[local]]), min(candidates + 1, len(ids)))
        for offset, row in zip(local, found):
            gathered[offset].append(ids[row[row >= 0]])
    graph = np.full((len(queries), 16), -1, dtype=np.int32)
    for offset, query in enumerate(queries):
        if previous is not None:
            gathered[offset].append(previous[query][previous[query] >= 0])
        if not gathered[offset]:
            continue
        ids = np.unique(np.concatenate(gathered[offset]))
        ids = ids[ids != query]
        values = scores(packed, counts, "TT", query, ids)
        valid = np.flatnonzero(values >= threshold)
        selected = valid[np.lexsort((ids[valid], -values[valid]))][:16]
        graph[offset, : len(selected)] = ids[selected]
    return graph


def stratified(cache, work, packed, counts, previous):
    import faiss

    bins = build_bins(packed, counts, work / "bins")
    chosen = 64
    threshold = CUTOFFS["TT"]
    progress = work / "progress.json"
    start_row = read(progress)["rows"] if progress.exists() else 0
    path = work / "neighbors.npy"
    graph = (
        np.load(path, mmap_mode="r+")
        if start_row
        else np.lib.format.open_memmap(path, "w+", dtype=np.int32, shape=(len(packed), 16))
    )
    for start in range(start_row, len(packed), 256):
        end = min(start + 256, len(packed))
        graph[start:end] = retrieve(
            np.arange(start, end), packed, counts, bins, chosen, threshold, previous
        )
        if start % 32768 == 0 or end == len(packed):
            graph.flush()
            write(progress, {"rows": end})
            print(json.dumps({"stage": "graph", "rows": end, "candidates_per_bin": chosen}), flush=True)
    validate_graph(graph)
    report = exact_audit(graph, packed, counts, "TT", probes=512)
    report.update(
        method="count_stratified_hamming_candidates_exact_kulczynski",
        candidates_per_bin=chosen,
        bin_width=16,
        independent_final_probes=len(report["queries"]),
        exact_reranking=True,
        faiss_version=faiss.__version__,
    )
    write(work / "retrieval_audit.json", report)
    if report["mean_tie_aware_recall_at16"] < 0.8:
        raise ValueError("Independent recall check failed")

    shutil.copyfile(path, cache / "neighbors.npy")
    write(cache / "retrieval_audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    began = time.monotonic()
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("RDKit version mismatch")
    corpus = IndexedSmilesCorpus(args.corpus)
    ready_sha = sha256(Path(args.corpus) / "READY.json")
    if args.workers < 1:
        parser.error("Positive worker count required")
    smoke = corpus.ready.get("smoke_only", False)
    if not smoke and len(corpus) != 5_000_000:
        raise ValueError("Expected the paper corpus")
    if sha256(Path(args.corpus) / "smirk_vocab.txt") != VOCAB_SHA256:
        raise ValueError("Vocabulary differs")
    corpus.verify()
    cache = Path(args.output) / args.arm
    work = Path(args.output) / "work" / args.arm
    cache.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    protocol = {
        "corpus_ready_sha256": ready_sha,
        "arm": args.arm,
        "settings": ARMS[args.arm],
        "source_sha256": {
            name: sha256(Path(__file__).parent / name)
            for name in ("cache.py", "indexed_corpus.py", "chemistry.py")
        },
    }
    marker = work / "protocol.json"
    if marker.exists() and read(marker) != protocol:
        raise ValueError("Do not resume preparation with changed inputs or code")
    write(marker, protocol)
    if (cache / "READY.json").exists():
        raise FileExistsError("Cache already published; do not replace it")
    prepare_features(corpus, cache, work, args.workers, args.arm)
    report = build_graph(cache, work, args.arm, args.workers)
    digest = hashlib.sha256()
    for smiles in corpus:
        digest.update(smiles.encode("ascii") + b"\n")
    if not smoke and digest.hexdigest() != CORPUS_HASH:
        raise ValueError("Ordered SMILES differ")
    files = read(work / "features_complete.json")["cache"]
    files.update({name: sha256(cache / name) for name in ("neighbors.npy", "retrieval_audit.json")})
    hashes = reference("cache_hashes.json")[args.arm]
    if not smoke and any(files[k] != h for k, h in hashes.items() if k != "neighbors.npy"):
        raise ValueError("Fingerprint arrays differ from the paper")
    match = files["neighbors.npy"] == hashes["neighbors.npy"]
    if not smoke and not match:
        print("New approximate graph; not an exact replay of archived neighbor batches.")
    manifest = {
        "training_ready": True,
        "matches_archived_graph": match,
        "smoke_only": smoke,
        "rows": len(corpus),
        "corpus_ready_sha256": ready_sha,
        "signature": {
            "format_version": 1,
            "molecules": len(corpus),
            "smiles_sha256": digest.hexdigest(),
            "fingerprint": ARMS[args.arm]["fingerprint"],
            "rdkit_version": rdBase.rdkitVersion,
        },
        **{k: v for k, v in ARMS[args.arm].items() if k != "fingerprint"},
        "keep": 16,
        "smirk_vocab_sha256": sha256(Path(args.corpus) / "smirk_vocab.txt"),
        "files": files,
        "graph_summary": {k: v for k, v in report.items() if k != "queries"},
        "elapsed_seconds": time.monotonic() - began,
        "preparation": protocol,
    }
    write(cache / "READY.json", manifest)
    print(
        json.dumps(
            {"stage": "READY", "arm": args.arm, "rows": len(corpus), "graph": manifest["graph_summary"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
