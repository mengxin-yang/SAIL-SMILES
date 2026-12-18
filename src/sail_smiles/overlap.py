"""Check external cohorts against the indexed pretraining population."""

import csv
import gzip
import hashlib

from .files import verify
from .indexed_corpus import IndexedSmilesCorpus, contained_path
from .protocol import CORPUS_HASH


def scan(root, identities):
    """Return matched identifiers, never a collection of 5M molecules."""
    corpus = IndexedSmilesCorpus(root)
    if len(corpus) != 5_000_000:
        raise ValueError("Expected 5M pretraining records")
    corpus.verify()
    smiles = set(identities)
    keys = set(identities.values())
    prefixes = {k[:14] for k in keys}
    matches = [set(), set(), set()]
    digest = hashlib.sha256()
    n = 0
    for shard in corpus.shards:
        path = contained_path(root, shard["metadata"])
        verify(path, shard["sha256"][shard["metadata"]])
        with gzip.open(path, "rt", encoding="ascii") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                s, k = row["smiles"], row["inchikey"]
                digest.update(s.encode("ascii") + b"\n")
                if s in smiles:
                    matches[0].add(s)
                if k in keys:
                    matches[1].add(k)
                if k[:14] in prefixes:
                    matches[2].add(k[:14])
                n += 1
    if n != len(corpus) or digest.hexdigest() != CORPUS_HASH:
        raise ValueError("5M metadata or order changed")
    return matches
