"""Generate a synthetic batch to exercise the index, retrieval and training paths."""

import argparse
from itertools import combinations_with_replacement
from pathlib import Path

from .files import atomic_json
from .screen import MoleculeScreen
from .selection import export_shards, ranked_line
from .vocabulary import write_vocab


def make_corpus(folder):
    folder.mkdir(parents=True, exist_ok=False)
    vocab = folder / "smirk_vocab.txt"
    write_vocab(vocab)
    screen = MoleculeScreen(vocab)
    # Artificial homologous series; never used for fitting or scoring paper models.
    with (folder / "demo.tsv").open("wb") as stream:
        for i, (left, right) in enumerate(combinations_with_replacement(range(6, 18), 2)):
            record, reason = screen.screen("C" * left + "O" + "C" * right)
            if record is None:
                raise ValueError(reason)
            stream.write(
                ranked_line((i, record["inchikey"], i + 1, record["canonical_smiles"], record["tokens"]))
            )
            if i == 63:
                break
    shards = export_shards(folder / "demo.tsv", folder, target=64)
    atomic_json(
        folder / "READY.json",
        dict(
            training_ready=True, smoke_only=True, benchmark_exclusions_applied=False, rows=64, shards=shards
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    make_corpus(parser.parse_args().folder)
