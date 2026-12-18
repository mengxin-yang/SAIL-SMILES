"""Exclude benchmarks, select by frozen rank, export and audit every released molecule."""

import csv
import gzip
import hashlib
import json
import os
import sqlite3
import struct
import subprocess
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing

from rdkit import Chem, rdBase

from .files import atomic_json
from .screen import MoleculeScreen, sha256

TARGET = 100000000
SEED = 20261012
AUDIT_SCREEN = None
AUDIT_KEYS = None
AUDIT_COMPOSITIONS = None
AUDIT_GRAPHS = None
SELECT_GRAPHS = None
SELECT_SCREEN = None


def composition(numbers):
    counts = Counter(int(z) for z in numbers if int(z) > 1)
    return ",".join("%d:%d" % item for item in sorted(counts.items()))


def molecular_composition(mol):
    return composition(atom.GetAtomicNum() for atom in mol.GetAtoms())


def heavy_graph(mol):
    graph, mapping = Chem.RWMol(), {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            node = Chem.Atom(atom.GetAtomicNum())
            node.SetNoImplicit(True)
            mapping[atom.GetIdx()] = graph.AddAtom(node)
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in mapping and b in mapping:
            graph.AddBond(mapping[a], mapping[b], Chem.BondType.SINGLE)
    encoded = Chem.MolToSmiles(
        graph.GetMol(), canonical=True, isomericSmiles=False, allBondsExplicit=True, allHsExplicit=True
    )
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def graph_overlap(mol, graphs):
    formula = molecular_composition(mol)
    return formula in graphs and heavy_graph(mol) in graphs[formula]


def benchmark_identity(item):
    kind, payload = item
    if kind == "missing_structure":
        if payload != "FAIL":
            raise ValueError("Unrecognized missing-structure marker")
        return set(), set(), set(), "upstream_missing_structure_FAIL"
    if kind == "composition":
        return set(), {composition(payload)}, set(), "composition_superset"
    if kind == "sdf":
        payload = payload.replace("\r\n", "\n")
        blocks = [
            block[1:] if index and block.startswith("\n") else block
            for index, block in enumerate(payload.split("$$$$"))
            if block.strip()
        ]
        if len(blocks) > 1:
            keys, formulas, graphs = set(), set(), set()
            for block in blocks:
                found, broad, edges, _ = benchmark_identity(("sdf", block))
                keys.update(found)
                formulas.update(broad)
                graphs.update(edges)
            return keys, formulas, graphs, "all_sdf_structures"
    with rdBase.BlockLogs():
        if kind == "sdf":
            mol = Chem.MolFromMolBlock(payload, sanitize=False, removeHs=False, strictParsing=False)
        else:
            mol = Chem.MolFromSmiles(payload, sanitize=False)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError("Unresolved benchmark structure; refuse incomplete exclusions")
        broad = set()
        try:
            Chem.SanitizeMol(mol)
            fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            keys = set()
            for fragment in (mol,) + fragments:
                key = Chem.MolToInchiKey(fragment)
                if not key or len(key.split("-")[0]) != 14:
                    raise ValueError("Missing benchmark InChI identity")
                keys.add(key.split("-")[0])
                canonical = Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=True)
                encoded = Chem.MolFromSmiles(canonical)
                encoded_key = Chem.MolToInchiKey(encoded) if encoded is not None else ""
                if not encoded_key or len(encoded_key.split("-")[0]) != 14:
                    raise ValueError("Missing re-encoded benchmark identity")
                keys.add(encoded_key.split("-")[0])
            return keys, broad, set(), "connectivity_and_fragments"
        except (ValueError, RuntimeError):
            # Existing atom adjacency is usable even when valence or InChI is not.
            graphs = set()
            for fragment in (mol,) + Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False):
                formula = molecular_composition(fragment)
                if formula:
                    graphs.add((formula, heavy_graph(fragment)))
                else:
                    broad.add("")
            return set(), broad, graphs, "heavy_graph_superset"


def benchmark_batch(items):
    keys, formulas, graphs, reasons = set(), set(), set(), Counter()
    for item in items:
        found, broad, edges, reason = benchmark_identity(item)
        keys.update(found)
        formulas.update(broad)
        graphs.update(edges)
        reasons[reason] += 1
    return keys, formulas, graphs, reasons


def records(root, entry):
    path = root / entry["path"]
    if entry["kind"] == "csv":
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                value = row[entry["smiles_column"]]
                kind = (
                    "missing_structure" if entry["dataset"] == "ToxCast" and value == "FAIL" else "smiles"
                )
                yield kind, value
    elif entry["kind"] == "sdf":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                yield "sdf", json.loads(line)["molblock"]
    else:
        with path.open() as handle:
            for line in handle:
                yield "composition", json.loads(line)


def build_exclusions(root, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "benchmark_inputs.json").read_text())
    keys, formulas, graphs, coverage = set(), set(), set(), []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for entry in manifest["files"]:
            if sha256(root / entry["path"]) != entry["sha256"]:
                raise ValueError("Benchmark input checksum mismatch")
            pending, batch, count, reasons = deque(), [], 0, Counter()

            def collect():
                found, broad, edges, outcomes = pending.popleft().result()
                keys.update(found)
                formulas.update(broad)
                graphs.update(edges)
                reasons.update(outcomes)

            for item in records(root, entry):
                batch.append(item)
                count += 1
                if len(batch) == 2048:
                    pending.append(pool.submit(benchmark_batch, batch))
                    batch = []
                    if len(pending) >= 2 * workers:
                        collect()
            if batch:
                pending.append(pool.submit(benchmark_batch, batch))
            while pending:
                collect()
            if count != entry["records"] or sum(reasons.values()) != count:
                raise ValueError("Incomplete benchmark coverage: " + entry["path"])
            missing = reasons["upstream_missing_structure_FAIL"]
            if missing != (15 if entry["dataset"] == "ToxCast" else 0):
                raise ValueError("Unexpected missing-structure coverage")
            coverage.append(
                dict(
                    entry,
                    accounted_records=count,
                    covered_molecular_records=count - missing,
                    upstream_missing_structure_records=missing,
                    identity_methods=dict(reasons),
                )
            )
            print(
                json.dumps({"stage": "benchmark_covered", "dataset": entry["dataset"], "records": count}),
                flush=True,
            )
    for name, values in (("connectivity.txt", keys), ("compositions.txt", formulas)):
        (output / name).write_text(
            "".join(value + "\n" for value in sorted(values)), encoding="ascii", newline="\n"
        )
    (output / "graphs.tsv").write_text(
        "".join("%s\t%s\n" % item for item in sorted(graphs)), encoding="ascii", newline="\n"
    )
    report = {
        "status": "verified",
        "datasets": manifest["datasets"],
        "coverage": coverage,
        "benchmark_inputs_sha256": sha256(root / "benchmark_inputs.json"),
        "connectivity_count": len(keys),
        "composition_count": len(formulas),
        "heavy_graph_count": len(graphs),
        "upstream_missing_structure_records": sum(
            item["upstream_missing_structure_records"] for item in coverage
        ),
        "missing_structure_policy": "The pinned ToxCast file has 15 literal FAIL placeholders with no chemical identity. They are recorded, never assigned invented structures, and cannot be used as benchmark molecules. Zero-overlap coverage is for all identified benchmark structures.",
        "conservative_policy": "All raw rows and fragments, including raw and canonical-reencoded InChI aliases; QM matrices use composition supersets. Known adjacency with unresolved valence/InChI uses element-labelled heavy-atom graph supersets ignoring bond orders, charges, hydrogen counts, isotopes and stereo.",
        "files": {
            name: sha256(output / name) for name in ("connectivity.txt", "compositions.txt", "graphs.tsv")
        },
    }
    atomic_json(output / "exclusions.json", report)
    return report


def load_exclusions(output):
    report = json.loads((output / "exclusions.json").read_text())
    if report["status"] != "verified" or len(report["datasets"]) != 17:
        raise ValueError("Benchmark coverage is incomplete")
    for name, digest in report["files"].items():
        if sha256(output / name) != digest:
            raise ValueError("Exclusion identity file changed")
    graphs = {}
    for line in (output / "graphs.tsv").read_text().splitlines():
        formula, identity = line.split("\t")
        graphs.setdefault(formula, set()).add(identity)
    return (
        set((output / "connectivity.txt").read_text().splitlines()),
        set((output / "compositions.txt").read_text().splitlines()),
        graphs,
        report,
    )


def initialize_selection(graphs, vocab):
    global SELECT_GRAPHS, SELECT_SCREEN
    SELECT_GRAPHS = graphs
    SELECT_SCREEN = MoleculeScreen(vocab) if vocab is not None else None


def ranked_line(row):
    return ("%019d\t%s\t%d\t%s\t%d\n" % row[:5]).encode("ascii")


def select_graph_batch(rows):
    survivors, rejected = [], Counter()
    for row in rows:
        if SELECT_SCREEN is not None:
            record, reason = SELECT_SCREEN.screen(row[3])
            if record is None:
                rejected["canonical_rescreen_" + reason] += 1
                continue
            if (record["canonical_smiles"], record["inchikey"], record["tokens"]) != (
                row[3],
                row[1],
                row[4],
            ):
                rejected["canonical_reencode_identity_or_tokens"] += 1
                continue
        mol = Chem.MolFromSmiles(row[3])
        if mol is None:
            raise ValueError("Invalid molecule in frozen eligible pool")
        if graph_overlap(mol, SELECT_GRAPHS):
            rejected["benchmark_heavy_graph_superset"] += 1
        else:
            survivors.append(ranked_line(row))
    return rejected, b"".join(survivors), len(survivors)


def sort_records(source, target, temporary):
    environment = dict(os.environ, LC_ALL="C")
    subprocess.run(
        [
            "sort",
            "-t",
            "\t",
            "-k1,1",
            "-k2,2",
            "--parallel=8",
            "-S",
            "8G",
            "-T",
            str(temporary),
            "-o",
            str(target),
            str(source),
        ],
        env=environment,
        check=True,
    )


def select_pool(
    database, work, temporary, keys, formulas, target=TARGET, graphs=None, workers=1, vocab=None
):
    work.mkdir(parents=True, exist_ok=True)
    unsorted = temporary / "survivors.tsv"
    counts = Counter()
    graphs = graphs or {}
    with (
        closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db,
        unsorted.open("wb") as handle,
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize_selection,
            initargs=(graphs, str(vocab) if vocab else None),
        ) as pool,
    ):
        pending, batch = deque(), []

        def collect():
            excluded, lines, accepted = pending.popleft().result()
            counts.update(excluded)
            counts["survivors"] += accepted
            handle.write(lines)

        for row in db.execute(
            "SELECT selection_rank,inchikey,cid,canonical,tokens,heavy_composition FROM molecules"
        ):
            rank, key, cid, smiles, tokens, formula = row
            counts["eligible_pool"] += 1
            if key[:14] in keys:
                counts["benchmark_connectivity"] += 1
            elif formula in formulas:
                counts["benchmark_composition_superset"] += 1
            else:
                batch.append(row)
                if len(batch) == 8192:
                    pending.append(pool.submit(select_graph_batch, batch))
                    batch = []
                    if len(pending) >= 2 * workers:
                        collect()
            if counts["eligible_pool"] % 5000000 == 0:
                print(json.dumps({"stage": "exclude_and_select", "counts": dict(counts)}), flush=True)
        if batch:
            pending.append(pool.submit(select_graph_batch, batch))
        while pending:
            collect()
    if sum(value for name, value in counts.items() if name != "eligible_pool") != counts["eligible_pool"]:
        raise ValueError("Benchmark exclusion count reconciliation failed")
    if counts["survivors"] < target:
        raise ValueError("Insufficient distinct survivors: %d; target %d" % (counts["survivors"], target))
    ordered = work / "ranked_survivors.tsv"
    sort_records(unsorted, ordered.with_suffix(".tsv.tmp"), temporary)
    os.replace(ordered.with_suffix(".tsv.tmp"), ordered)
    unsorted.unlink()
    report = {
        "counts": dict(counts),
        "selected": target,
        "seed": SEED,
        "strict_canonical_reencoding_verified": vocab is not None,
        "ordering": "BLAKE2b 63-bit rank, then full Standard InChIKey; lowest ranks across the complete source",
        "ranked_file_sha256": sha256(ordered),
    }
    return ordered, report


def parse_ranked(line):
    rank, key, cid, smiles, tokens = line.decode("ascii").rstrip("\n").split("\t")
    return int(rank), key, int(cid), smiles, int(tokens)


def export_shards(ordered, output, target=TARGET, shard_rows=1000000):
    output.mkdir(parents=True, exist_ok=True)
    receipts, previous = [], None
    with ordered.open("rb") as source:
        for number, start in enumerate(range(0, target, shard_rows)):
            count = min(shard_rows, target - start)
            prefix = "shard-%05d" % number
            receipt_path = output / (prefix + ".json")
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt["rows"] != count:
                    raise ValueError("Resumed shard row count changed")
                for name, digest in receipt["sha256"].items():
                    if sha256(output / name) != digest:
                        raise ValueError("Existing released shard changed")
                consumed = hashlib.sha256()
                for _ in range(count):
                    line = source.readline()
                    rank, key, *_ = parse_ranked(line)
                    if previous is not None and (rank, key) <= previous:
                        raise ValueError("Rank order is not strictly increasing")
                    previous = rank, key
                    consumed.update(line)
                if consumed.hexdigest() != receipt["source_rows_sha256"]:
                    raise ValueError("Resumed shard does not match frozen selection")
                receipts.append(receipt)
                continue
            names = [prefix + ".smiles", prefix + ".offsets.u64", prefix + ".metadata.tsv.gz"]
            temporary = [output / (name + ".partial") for name in names]
            consumed = hashlib.sha256()
            with (
                temporary[0].open("wb") as smiles_out,
                temporary[1].open("wb") as offsets,
                temporary[2].open("wb") as raw,
            ):
                offsets.write(struct.pack("<Q", 0))
                with gzip.GzipFile(
                    filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0
                ) as metadata:
                    metadata.write(b"cid\tsmiles\tinchikey\ttoken_length\tselection_rank\n")
                    for _ in range(count):
                        line = source.readline()
                        rank, key, cid, smiles, tokens = parse_ranked(line)
                        if previous is not None and (rank, key) <= previous:
                            raise ValueError("Rank order is not strictly increasing")
                        previous = rank, key
                        consumed.update(line)
                        smiles_out.write(smiles.encode("ascii") + b"\n")
                        offsets.write(struct.pack("<Q", smiles_out.tell()))
                        metadata.write(
                            ("%d\t%s\t%s\t%d\t%d\n" % (cid, smiles, key, tokens, rank)).encode("ascii")
                        )
                for handle in (smiles_out, offsets, raw):
                    handle.flush()
                    os.fsync(handle.fileno())
            for partial, name in zip(temporary, names):
                os.replace(partial, output / name)
            receipt = {
                "rows": count,
                "smiles": names[0],
                "offsets": names[1],
                "metadata": names[2],
                "source_rows_sha256": consumed.hexdigest(),
                "sha256": {name: sha256(output / name) for name in names},
            }
            atomic_json(receipt_path, receipt)
            receipts.append(receipt)
            print(
                json.dumps({"stage": "shard_exported", "shard": number, "rows": start + count}), flush=True
            )
    return receipts


def initialize_audit(vocab, keys, formulas, graphs):
    global AUDIT_SCREEN, AUDIT_KEYS, AUDIT_COMPOSITIONS, AUDIT_GRAPHS
    AUDIT_SCREEN = MoleculeScreen(vocab)
    AUDIT_KEYS, AUDIT_COMPOSITIONS = keys, formulas
    AUDIT_GRAPHS = graphs


def audit_batch(rows):
    histogram = Counter()
    for smiles, key, tokens, rank in rows:
        record, reason = AUDIT_SCREEN.screen(smiles)
        if (
            record is None
            or record["canonical_smiles"] != smiles
            or record["inchikey"] != key
            or record["tokens"] != tokens
        ):
            raise ValueError("Full screening audit failed: %s %s" % (key, reason))
        expected = int.from_bytes(
            hashlib.blake2b(("%d:%s" % (SEED, key)).encode("ascii"), digest_size=8).digest(), "big"
        ) & (2**63 - 1)
        mol = Chem.MolFromSmiles(smiles)
        if (
            expected != rank
            or key[:14] in AUDIT_KEYS
            or molecular_composition(mol) in AUDIT_COMPOSITIONS
            or graph_overlap(mol, AUDIT_GRAPHS)
        ):
            raise ValueError("Selection rank or benchmark exclusion audit failed: " + key)
        histogram[tokens] += 1
    return histogram


def audit_shards(ordered, output, receipts, vocab, keys, formulas, audit_identity, workers, graphs=None):
    histogram, audited = Counter(), 0
    with (
        ordered.open("rb") as selected,
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize_audit,
            initargs=(str(vocab), keys, formulas, graphs or {}),
        ) as pool,
    ):
        for receipt in receipts:
            proof_path = output / (receipt["smiles"] + ".audit.json")
            prior = json.loads(proof_path.read_text()) if proof_path.exists() else None
            skip = prior is not None and prior["identity"] == audit_identity and prior["receipt"] == receipt
            for name, digest in receipt["sha256"].items():
                if sha256(output / name) != digest:
                    raise ValueError("Shard checksum mismatch before audit")
            if (output / receipt["offsets"]).stat().st_size != (receipt["rows"] + 1) * 8:
                raise ValueError("Offset count mismatch")
            count, position, source_digest, pending, batch, shard_histogram = (
                0,
                0,
                hashlib.sha256(),
                deque(),
                [],
                Counter(),
            )
            with (
                (output / receipt["smiles"]).open("rb") as smiles_file,
                (output / receipt["offsets"]).open("rb") as offsets,
                gzip.open(output / receipt["metadata"], "rt", encoding="ascii", newline="") as meta,
            ):
                if offsets.read(8) != struct.pack("<Q", 0):
                    raise ValueError("First offset must be zero")
                for row in csv.DictReader(meta, delimiter="\t"):
                    line = selected.readline()
                    rank, key, cid, smiles, tokens = parse_ranked(line)
                    if (
                        row["smiles"],
                        row["inchikey"],
                        int(row["cid"]),
                        int(row["token_length"]),
                        int(row["selection_rank"]),
                    ) != (smiles, key, cid, tokens, rank):
                        raise ValueError("Export does not equal the deterministic selected prefix")
                    encoded = smiles.encode("ascii") + b"\n"
                    if smiles_file.readline() != encoded:
                        raise ValueError("SMILES and metadata disagree")
                    position += len(encoded)
                    if offsets.read(8) != struct.pack("<Q", position):
                        raise ValueError("Random-access offset mismatch")
                    source_digest.update(line)
                    count += 1
                    if not skip:
                        batch.append((smiles, key, tokens, rank))
                        if len(batch) == 8192:
                            pending.append(pool.submit(audit_batch, batch))
                            batch = []
                            if len(pending) >= 2 * workers:
                                shard_histogram.update(pending.popleft().result())
                if (
                    smiles_file.read(1)
                    or offsets.read(1)
                    or count != receipt["rows"]
                    or source_digest.hexdigest() != receipt["source_rows_sha256"]
                ):
                    raise ValueError("Shard row count or selected-prefix checksum mismatch")
            if batch:
                pending.append(pool.submit(audit_batch, batch))
            while pending:
                shard_histogram.update(pending.popleft().result())
            if skip:
                shard_histogram = Counter({int(k): v for k, v in prior["token_histogram"].items()})
            if sum(shard_histogram.values()) != count:
                raise ValueError("Every molecule must pass the independent screening audit")
            proof = {
                "identity": audit_identity,
                "receipt": receipt,
                "audited_rows": count,
                "token_histogram": dict(shard_histogram),
                "benchmark_overlaps": 0,
                "all_frozen_screening_checks_repeated": True,
            }
            atomic_json(proof_path, proof)
            histogram.update(shard_histogram)
            audited += count
            print(json.dumps({"stage": "shard_audited", "rows": audited}), flush=True)
    return {
        "audited_rows": audited,
        "token_histogram": dict(histogram),
        "benchmark_overlaps": 0,
        "unique_identities": "Exact selected-prefix equality to an integrity-checked SQLite pool with both UNIQUE identity indexes",
    }
