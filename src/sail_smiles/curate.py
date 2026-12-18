"""Build a checkpointed unique eligible pool; release requires benchmark exclusion."""

import gzip
import hashlib
import json
import shutil
import sqlite3
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem

from .screen import MoleculeScreen, sha256

SCREEN = None
SELECTION_SEED = 20261012


def initialize_worker(vocab):
    global SCREEN
    SCREEN = MoleculeScreen(vocab)


def process_batch(batch):
    end_offset, lines = batch
    results = []
    for line in lines:
        parts = line.rstrip(b"\r\n").split(b"\t")
        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) <= 0:
            results.append((None, "malformed_source_record"))
            continue
        try:
            smiles = parts[1].decode("utf-8")
        except UnicodeDecodeError:
            results.append((None, "malformed_source_record"))
            continue
        row, reason = SCREEN.screen(smiles)
        if row is not None:
            row["cid"] = int(parts[0])
            atoms = Counter(
                a.GetAtomicNum()
                for a in Chem.MolFromSmiles(row["canonical_smiles"]).GetAtoms()
                if a.GetAtomicNum() > 1
            )
            row["heavy_composition"] = ",".join(f"{z}:{n}" for z, n in sorted(atoms.items()))
            payload = f"{SELECTION_SEED}:{row['inchikey']}".encode("ascii")
            row["selection_rank"] = int.from_bytes(
                hashlib.blake2b(payload, digest_size=8).digest(), "big"
            ) & (2**63 - 1)
        results.append((row, reason))
    return end_offset, results


def input_batches(handle, remaining=None, batch_size=1024):
    while remaining is None or remaining > 0:
        size = batch_size if remaining is None else min(batch_size, remaining)
        lines = []
        for _ in range(size):
            line = handle.readline()
            if not line:
                break
            lines.append(line)
        if not lines:
            return
        yield handle.tell(), lines
        if remaining is not None:
            remaining -= len(lines)


def open_database(path, protocol):
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=DELETE")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA cache_size=-2097152")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS molecules ("
        "inchikey TEXT PRIMARY KEY, canonical TEXT UNIQUE NOT NULL, "
        "cid INTEGER NOT NULL, tokens INTEGER NOT NULL, "
        "heavy_composition TEXT NOT NULL, selection_rank INTEGER NOT NULL) WITHOUT ROWID"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), "
        "protocol TEXT NOT NULL, offset INTEGER NOT NULL, counts TEXT NOT NULL)"
    )
    encoded = json.dumps(protocol, sort_keys=True)
    previous = connection.execute("SELECT protocol, offset, counts FROM state WHERE id=1").fetchone()
    if previous is None:
        with connection:
            connection.execute("INSERT INTO state VALUES (1, ?, 0, ?)", (encoded, "{}"))
        return connection, 0, Counter()
    if previous[0] != encoded:
        connection.close()
        raise ValueError("Resume refused: source or frozen screening protocol changed")
    return connection, previous[1], Counter(json.loads(previous[2]))


def commit_batch(connection, offset, results, counts):
    updated = counts.copy()
    with connection:
        for row, reason in results:
            updated["processed"] += 1
            if row is not None:
                cursor = connection.execute(
                    "INSERT INTO molecules VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                    (
                        row["inchikey"],
                        row["canonical_smiles"],
                        row["cid"],
                        row["tokens"],
                        row["heavy_composition"],
                        row["selection_rank"],
                    ),
                )
                reason = "accepted_unique" if cursor.rowcount else "duplicate_identity"
            updated[reason] += 1
        connection.execute(
            "UPDATE state SET offset=?, counts=? WHERE id=1",
            (offset, json.dumps(dict(updated), sort_keys=True)),
        )
    return updated


def save_status(output, data):
    temporary = output / "curation_status.json.tmp"
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "curation_status.json")


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    expected = json.loads((Path(__file__).with_name("resources") / "corpus.json").read_bytes())["pubchem"]
    if args.source.stat().st_size != expected["bytes"] or sha256(args.source) != expected["sha256"]:
        raise ValueError("PubChem snapshot differs from the paper")
    from . import screen
    from .vocabulary import VOCAB_SHA256

    freeze = [sha256(__file__), sha256(screen.__file__), VOCAB_SHA256]
    protocol = {
        "source_sha256": expected["sha256"],
        "freeze_sha256": freeze,
        "selection_seed": SELECTION_SEED,
        "target": 100000000,
        "identity": "canonical isomeric SMILES and full Standard InChIKey",
        "max_tokens": 1024,
        "benchmark_exclusions_applied": False,
    }
    connection, offset, counts = open_database(args.output / "eligible_pool.sqlite", protocol)
    started = time.monotonic()
    initial = counts.get("processed", 0)
    state = {
        "status": "screening",
        "protocol": protocol,
        "workers": args.workers,
        "training_ready": False,
        "updated_unix": time.time(),
    }
    save_status(args.output, {**state, "counts": dict(counts), "uncompressed_offset": offset})
    remaining = None if args.max_records is None else max(0, args.max_records - initial)
    try:
        with (
            gzip.open(args.source, "rb") as source,
            ProcessPoolExecutor(
                max_workers=args.workers, initializer=initialize_worker, initargs=(str(args.vocab),)
            ) as pool,
        ):
            source.seek(offset)
            batches = iter(input_batches(source, remaining))
            pending = deque()
            last_update = time.monotonic()
            exhausted = False
            # Bound outstanding tasks so a slow disk writer cannot grow worker results unboundedly.
            while pending or not exhausted:
                while not exhausted and len(pending) < 2 * args.workers:
                    batch = next(batches, None)
                    if batch is None:
                        exhausted = True
                    else:
                        pending.append(pool.submit(process_batch, batch))
                if not pending:
                    break
                if shutil.disk_usage(args.output).free < 30 * 2**30:
                    raise RuntimeError("Preserve 30 GiB filesystem free; checkpoint retained")
                offset, results = pending.popleft().result()
                counts = commit_batch(connection, offset, results, counts)
                if time.monotonic() - last_update >= 60:
                    save_status(
                        args.output,
                        {
                            **state,
                            "counts": dict(counts),
                            "uncompressed_offset": offset,
                            "updated_unix": time.time(),
                            "run_records_per_second": (counts["processed"] - initial)
                            / (time.monotonic() - started),
                        },
                    )
                    print(json.dumps({"counts": dict(counts), "offset": offset}), flush=True)
                    last_update = time.monotonic()
            complete = not source.read(1)
        outcomes = sum(v for k, v in counts.items() if k != "processed")
        actual_unique = connection.execute("SELECT COUNT(*) FROM molecules").fetchone()[0]
        if outcomes != counts.get("processed", 0) or actual_unique != counts.get("accepted_unique", 0):
            raise ValueError("Source accounting or unique-row reconciliation failed")
        state.update(
            {
                "status": "eligible_pool_complete_unreleased" if complete else "pilot_checkpoint_complete",
                "counts": dict(counts),
                "uncompressed_offset": offset,
                "updated_unix": time.time(),
                "complete_source_scan": complete,
                "target_met_before_benchmark_exclusion": actual_unique >= 100000000,
                "release_gate": "Benchmark exclusions, deterministic selection and shard audit pending",
            }
        )
        save_status(args.output, state)
        print(json.dumps(state), flush=True)
    except BaseException as error:
        committed = connection.execute("SELECT offset,counts FROM state WHERE id=1").fetchone()
        save_status(
            args.output,
            {
                **state,
                "status": "interrupted_or_failed",
                "error": str(error),
                "counts": json.loads(committed[1]),
                "uncompressed_offset": committed[0],
                "updated_unix": time.time(),
            },
        )
        raise
    finally:
        connection.close()
