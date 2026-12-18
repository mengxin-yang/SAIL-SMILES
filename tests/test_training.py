"""Small deterministic checks that do not require archived data or parameters."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sail_smiles.checkpoint import atomic_torch_save, capture_rng, restore_rng, validate_resume
from sail_smiles.chemistry import NAMES, fingerprints, generators, similarity
from sail_smiles.encode import embed, get_encoder, tokenize
from sail_smiles.neighbors import NeighborBatchSampler, validate_neighbors
from sail_smiles.protocol import ARMS, SHUFFLE_SEED, pretraining_args
from sail_smiles.stability import scheduled_lr
from sail_smiles.vocabulary import tokens, vocabulary_bytes


def test_presets(monkeypatch):
    for arm, (prior, neighbors, rule) in ARMS.items():
        monkeypatch.setenv("WORLD_SIZE", "2" if arm == "F" else "1")
        args = pretraining_args([arm, "--cache", "cache", "--corpus", "corpus", "--output", "out"])
        assert args.training_cache.endswith(prior)
        assert (args.sampling == "neighbor") == neighbors
        assert (args.loss_type == "simson") == (arm in "AH")
        assert args.target_shuffle_seed == (SHUFFLE_SEED if rule == "shuffled" else None)
        assert args.batch_size * args.max_steps == 5_000_000 * args.epochs
        assert args.distributed == (arm == "F")
    assert scheduled_lr(10000, 3e-5, 10000, 1250000, 0.1) == pytest.approx(3e-5)
    assert scheduled_lr(1250000, 3e-5, 10000, 1250000, 0.1) == pytest.approx(3e-6)


def test_disjoint_pair_budget_no_dropped_samples():
    ids = np.arange(132)
    graph = (ids ^ 1)[:, None]
    sampler = NeighborBatchSampler(graph, batch_size=64)
    batches = list(sampler)
    assert [len(b) for b in batches] == [64, 64, 4]
    assert sampler.last_pair_quotas == [16, 16, 1]
    assert sorted(i for b in batches for i in b) == ids.tolist()
    assert batches == list(sampler)
    sampler.set_epoch(1)
    assert batches != list(sampler)
    with pytest.raises(ValueError, match="self"):
        validate_neighbors(ids[:, None])
    with pytest.raises(ValueError, match="duplicate"):
        validate_neighbors(np.repeat(graph, 2, axis=1))


def test_checkpoint_restores_all_cpu_random_streams(tmp_path):
    loader = SimpleNamespace(generator=torch.Generator().manual_seed(44))
    device = torch.device("cpu")

    def draw():
        return (
            random.random(),
            np.random.rand(),
            torch.rand(()).item(),
            torch.rand((), generator=loader.generator).item(),
        )

    state = capture_rng(loader, device)
    expected = draw()
    path = tmp_path / "rng.pt"
    atomic_torch_save(state, path)
    restore_rng(torch.load(path, weights_only=True), loader, device)
    assert draw() == expected
    with pytest.raises(ValueError, match="complete-epoch"):
        validate_resume({"resume_version": 1, "history": [{"epoch_complete": False}]}, {}, {}, {}, None)


def test_vocabulary_aliases_and_pooling():
    assert len(tokens()) == 159 and vocabulary_bytes().startswith(b"\xef\xbb\xbf")
    seq = tokenize(["CCO", "OCC", "CC(=O)O"])
    assert seq[0] == seq[1]
    torch.manual_seed(42)
    model = get_encoder("G")
    h, z = embed(model, seq, projection=True)
    assert h.shape == (3, 512) and z.shape == (3, 128)
    np.testing.assert_allclose(h[0], h[1], atol=2e-6)
    np.testing.assert_allclose(h[:1], embed(model, seq[:1]), atol=1e-5)
    with pytest.raises(ValueError, match="checkpoint"):
        get_encoder("C")


def test_fingerprints_do_not_distinguish_chirality():
    gens = generators()
    a = fingerprints("CC[C@H](O)C", gens)
    b = fingerprints("CC[C@@H](O)C", gens)
    for left, right, name in zip(a, b, NAMES, strict=True):
        assert similarity(left, right, name) == pytest.approx(1.0)
    assert similarity({1: 2, 2: 1}, {1: 1}, "AP") == pytest.approx(2 / 5**0.5)
    assert similarity({1, 2}, {1, 3}, "FM") == pytest.approx(1 / 3)
