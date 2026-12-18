"""Build the fixed parent and 5M subset on Linux. No source data are downloaded."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import benchmark_inputs, curate, refine, selection, subset
from .calibrate import calibrate
from .files import atomic_json, reference, verify
from .indexed_corpus import IndexedSmilesCorpus
from .vocabulary import write_vocab


def prepare_parent(root, pubchem, benchmarks, workers):
    spec = reference("corpus.json")
    inputs, folder = root / "inputs", root / "parent"
    folder.mkdir(parents=True, exist_ok=True)
    vocab = folder / "smirk_vocab.txt"
    write_vocab(vocab)
    benchmark_inputs.prepare(benchmarks, inputs)
    exclusions = selection.build_exclusions(inputs, folder, workers)
    if exclusions["files"] != reference("exclusions.json")["files"]:
        raise ValueError("Different benchmark exclusion sets")
    curate.run(
        argparse.Namespace(source=pubchem, output=root, workers=workers, vocab=vocab, max_records=None)
    )
    keys, formulas, graphs, _ = selection.load_exclusions(folder)
    with TemporaryDirectory(dir=root) as scratch:
        ranked, report = selection.select_pool(
            root / "eligible_pool.sqlite",
            root,
            Path(scratch),
            keys,
            formulas,
            graphs=graphs,
            workers=workers,
            vocab=vocab,
        )
    if report["ranked_file_sha256"] != spec["ranked"]:
        raise ValueError("Ranked candidate pool differs")
    selected = folder / "selected.tsv"
    refine.filter_ranked(ranked, selected, folder, workers)
    verify(selected, spec["parent"])
    publish_index(selected, folder, folder, selection.TARGET, workers, spec["parent"])


def publish_index(selected, folder, exclusions, n, workers, digest):
    vocab = folder / "smirk_vocab.txt"
    write_vocab(vocab)
    unique = subset.audit_uniqueness(selected, n, folder)
    shards = selection.export_shards(selected, folder, target=n)
    keys, formulas, graphs, coverage = selection.load_exclusions(exclusions)
    if coverage["files"] != reference("exclusions.json")["files"]:
        raise ValueError("Exclusion hashes differ")
    audit = selection.audit_shards(
        selected, folder, shards, vocab, keys, formulas, {"ranked_sha256": digest}, workers, graphs=graphs
    )
    if audit["audited_rows"] != n or audit["benchmark_overlaps"] != 0:
        raise ValueError("Incomplete audit")
    audit["unique_identities"] = unique
    ready = dict(
        training_ready=True,
        rows=n,
        shard_rows=1_000_000,
        shards=shards,
        ranked_sha256=digest,
        benchmark_exclusions_applied=True,
        benchmark_datasets=coverage["datasets"],
        audit=audit,
        strict_canonical_reencoding_verified_before_selection=True,
    )
    atomic_json(folder / "READY.json", ready)
    IndexedSmilesCorpus(folder).verify()


def prepare_subset(root, workers):
    spec = reference("corpus.json")
    parent, folder = root / "parent", root / "5m"
    folder.mkdir(exist_ok=True)
    ids = subset.sample_indices(selection.TARGET, 5_000_000, 2026101701)
    subset.save_array(folder / "parent_indices.npy", ids)
    selected = folder / "selected.tsv"
    subset.extract_selection(parent / "selected.tsv", selected, ids, selection.TARGET, spec["parent"])
    for name, digest in spec["subset"].items():
        verify(folder / name, digest)
    publish_index(selected, folder, parent, len(ids), workers, spec["subset"]["selected.tsv"])
    for name, digest in spec["shards"].items():
        verify(folder / name, digest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["parent", "subset", "calibrate"])
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--pubchem", type=Path)
    p.add_argument("--benchmarks", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if sys.platform != "linux" or args.workers < 1:
        p.error("Use Linux with GNU sort and at least one worker")
    root = args.root.resolve()
    if args.stage == "parent":
        if not args.pubchem or not args.benchmarks:
            p.error("parent requires --pubchem and --benchmarks")
        prepare_parent(root, args.pubchem, args.benchmarks, args.workers)
    elif args.stage == "subset":
        prepare_subset(root, args.workers)
    else:
        calibrate(root, args.workers)


if __name__ == "__main__":
    main()
