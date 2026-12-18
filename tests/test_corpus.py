from contextlib import closing

import numpy as np
import pytest

from sail_smiles import curate, refine, subset
from sail_smiles.calibrate import statistics
from sail_smiles.vocabulary import write_vocab


def test_curation_deduplicates_and_checks_resume_identity(tmp_path, monkeypatch):
    vocab = tmp_path / "vocab.txt"
    write_vocab(vocab)
    monkeypatch.setattr(curate, "SCREEN", None)
    curate.initialize_worker(vocab)
    lines = [b"1\tCCO\n", b"2\tOCC\n", b"3\tCC.O\n", b"not-a-cid\tCCO\n"]
    offset, rows = curate.process_batch((sum(map(len, lines)), lines))
    path = tmp_path / "pool.sqlite"
    protocol = {"selection_seed": curate.SELECTION_SEED}
    db, start, counts = curate.open_database(path, protocol)
    with closing(db):
        assert start == 0
        counts = curate.commit_batch(db, offset, rows, counts)
        assert counts["processed"] == 4
        assert counts["accepted_unique"] == counts["duplicate_identity"] == 1
        assert db.execute("SELECT cid,canonical FROM molecules").fetchall() == [(1, "CCO")]
    db, resumed, saved = curate.open_database(path, protocol)
    with closing(db):
        assert resumed == offset and counts == saved
    with pytest.raises(ValueError, match="Resume refused"):
        curate.open_database(path, {"selection_seed": 0})


def test_calibration_is_unordered_without_replacement():
    pairs = subset.sample_pairs(55, 500, 2026101702)
    assert (pairs[:, 0] < pairs[:, 1]).all() and pairs.max() < 55
    assert len(np.unique(pairs, axis=0)) == 500
    np.testing.assert_array_equal(pairs, subset.sample_pairs(55, 500, 2026101702))
    counts = statistics(np.array([0, 0.25, 0.75, 0.75, 1]), 0.4)
    assert counts["threshold"] == 0.75 and counts["at_or_above"] == 3
    assert [refine.view_counts(n) for n in (511, 512, 767, 768)] == [
        (32, 8),
        (256, 64),
        (256, 64),
        (512, 128),
    ]
