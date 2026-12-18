"""Re-evaluate each ordered candidate and its two deterministic streams of enumerations."""

import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from rdkit import Chem, rdBase

from . import selection as base
from .data import randomize_smiles as RANDOMIZE
from .data import tokenize_smiles as TOKENIZE
from .screen import MoleculeScreen

SEED = 20261015


def initialize(folder):
    global SCREEN, KEYS, FORMULAS, GRAPHS, KNOWN
    SCREEN = MoleculeScreen(folder / "smirk_vocab.txt")
    KEYS, FORMULAS, GRAPHS, _ = base.load_exclusions(folder)
    KNOWN = set(
        json.loads((Path(__file__).with_name("resources") / "view_failure_hashes.json").read_bytes())
    )


def view_counts(length):
    if length >= 768:
        return (512, 128)
    if length >= 512:
        return (256, 64)
    return (32, 8)


def validate_view(view, smiles, key, max_tokens=1024):
    mol = Chem.MolFromSmiles(view, SCREEN.parser)
    if mol is None:
        return "view_parse_error", None
    if Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) != smiles:
        return "view_structure_mismatch", None
    if Chem.MolToInchiKey(mol) != key:
        return "view_inchikey_mismatch", None
    tokens = TOKENIZE(view, "smirk", smirk=SCREEN.tokenizer)
    if not tokens or "[UNK]" in tokens or any(t not in SCREEN.vocab for t in tokens):
        return "view_token_oov", len(tokens)
    if len(tokens) > max_tokens:
        return "view_overlength", len(tokens)
    decoded = Chem.MolFromSmiles("".join(tokens), SCREEN.parser)
    if (
        decoded is None
        or Chem.MolToSmiles(decoded, canonical=True, isomericSmiles=True) != smiles
        or Chem.MolToInchiKey(decoded) != key
    ):
        return "view_token_roundtrip_mismatch", len(tokens)
    return None, len(tokens)


def inspect_row(row):
    index, rank, key, cid, smiles, length = row
    result = dict(
        index=index,
        rank=rank,
        inchikey=key,
        cid=cid,
        canonical_smiles=smiles,
        canonical_tokens=length,
        attempted_views=0,
        max_view_tokens=0,
    )
    with rdBase.BlockLogs():
        record, reason = SCREEN.screen(smiles)
        if record is None:
            return dict(result, reason="canonical_" + reason)
        if (record["canonical_smiles"], record["inchikey"], record["tokens"]) != (smiles, key, length):
            return dict(result, reason="canonical_metadata_mismatch")
        expected_rank = int.from_bytes(
            hashlib.blake2b(("%d:%s" % (base.SEED, key)).encode("ascii"), digest_size=8).digest(), "big"
        ) & (2**63 - 1)
        if rank != expected_rank:
            raise ValueError("Source selection rank is corrupt")
        mol = Chem.MolFromSmiles(smiles, SCREEN.parser)
        if (
            key[:14] in KEYS
            or base.molecular_composition(mol) in FORMULAS
            or base.graph_overlap(mol, GRAPHS)
        ):
            return dict(result, reason="benchmark_overlap")
        message = f"{index}:{cid}:{smiles}".encode("ascii")
        if hashlib.sha256(message).hexdigest() in KNOWN:
            return dict(result, reason="historical_augmentation_failure")
        for phase, count in zip(("screen", "validation"), view_counts(length)):
            seed = int.from_bytes(
                hashlib.blake2b(("%s:%s:%s" % (SEED, phase, key)).encode("ascii"), digest_size=8).digest(),
                "big",
            )
            random.seed(seed)
            for view_number in range(count):
                result["attempted_views"] += 1
                view = None
                try:
                    view = RANDOMIZE(smiles)
                    reason, size = validate_view(view, smiles, key)
                except (ValueError, RuntimeError) as error:
                    return dict(
                        result,
                        reason="augmentation_exception",
                        phase=phase,
                        view_number=view_number,
                        view=view,
                        error=str(error),
                    )
                if size is not None:
                    result["max_view_tokens"] = max(result["max_view_tokens"], size)
                if reason:
                    return dict(
                        result,
                        reason=reason,
                        phase=phase,
                        view_number=view_number,
                        view=view,
                        view_tokens=size,
                    )
    return result


def filter_ranked(ordered, destination, folder, workers):
    """Retain passing rows in rank order, drawing replacements from the tail."""
    accepted = original_rejects = historical = 0
    temporary = destination.with_suffix(".partial")
    with (
        ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(folder,)) as pool,
        ordered.open("rb") as source,
        temporary.open("wb") as out,
    ):
        candidates = enumerate(source)
        while accepted < base.TARGET:
            batch = list(islice(candidates, min(10000, base.TARGET - accepted)))
            if not batch:
                raise ValueError("Ranked pool exhausted")
            rows = ((index, *base.parse_ranked(line)) for index, line in batch)
            for (index, line), record in zip(batch, pool.map(inspect_row, rows, chunksize=32), strict=True):
                if "reason" in record:
                    original_rejects += index < base.TARGET
                    historical += record["reason"] == "historical_augmentation_failure"
                else:
                    out.write(line)
                    accepted += 1
    if historical != 115 or original_rejects != 2183:
        raise ValueError(f"Refinement differs: {historical} historical, {original_rejects} total")
    temporary.replace(destination)
