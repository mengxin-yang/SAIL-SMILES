"""Paper Eqs. 1-6, including empty rows, ties and the recipient-shuffle control."""

import math

import pytest
import torch

from sail_smiles.losses import (
    gated_similarity_loss,
    gated_soft_targets,
    ntxent_loss,
    shuffle_gated_targets,
)
from sail_smiles.protocol import CUTOFFS, SHUFFLE_SEED


def test_figure_1_one_neighbor_and_fallback():
    n = 64
    sim = torch.eye(n)
    sim[0, 1] = sim[1, 0] = CUTOFFS["TT"]
    sim[0, 2] = sim[2, 0] = CUTOFFS["TT"] - 1e-4
    targets, mask = gated_soft_targets(sim.requires_grad_(), min_similarity=CUTOFFS["TT"])
    assert targets.shape == (128, 128) and not targets.requires_grad
    torch.testing.assert_close(targets.sum(1), torch.ones(128))
    assert not targets.diag().any() and not mask.diag().any()
    assert mask.sum() == 2 and mask[0, 1]
    torch.testing.assert_close(targets[0, [n, 1, n + 1]], torch.tensor([0.8, 0.1, 0.1]))
    assert targets[2, 2 + n] == 1 and targets[2 + n, 2] == 1
    # Identical unit embeddings: all 127 non-self views have equal probability.
    z = torch.ones(n, 4)
    loss, metrics = gated_similarity_loss(z, z, sim, soft_min_similarity=CUTOFFS["TT"])
    assert loss.item() == pytest.approx(math.log(127))
    assert metrics["neighbor_coverage"] == 2 / n
    assert metrics["external_target_mass"] == pytest.approx(0.2 * 2 / n)


def test_top_five_and_molecular_softmax():
    sim = torch.eye(9)
    sim[0, 1:] = torch.tensor([0.99, 0.97, 0.94, 0.92, 0.91, 0.91, 0.85, 0.5])
    sim[1:, 0] = sim[0, 1:]
    y, mask = gated_soft_targets(sim, min_similarity=0.85)
    assert mask[0].sum() == 5 and mask[0, 1:5].all()
    # torch.topk may select either member of a tie at the boundary.
    assert mask[0, 5:7].sum() == 1
    expected = torch.softmax(sim[0, mask[0]] / 0.2, dim=0) * 0.2
    by_molecule = y[0, :9] + y[0, 9:]
    torch.testing.assert_close(by_molecule[mask[0]], expected)
    assert by_molecule[0].item() == pytest.approx(0.8)
    assert not by_molecule[7:].any()


def test_shuffled_targets_share_recipients_across_views():
    n = 16
    sim = torch.eye(n)
    sim[0, 1:3] = sim[1:3, 0] = torch.tensor([0.86, 0.98])
    y, _ = gated_soft_targets(sim)
    s = shuffle_gated_targets(y, SHUFFLE_SEED, 1)
    assert torch.equal(s, shuffle_gated_targets(y, SHUFFLE_SEED, 1))
    assert not torch.equal(s, shuffle_gated_targets(y, SHUFFLE_SEED, 2))
    rows = torch.arange(2 * n)
    paired = (rows + n) % (2 * n)
    assert torch.equal(y[rows, paired], s[rows, paired])
    assert not s.diag().any()
    assert torch.equal(y.sort(1).values, s.sort(1).values)
    external = s.clone()
    external[rows, paired] = 0
    assert torch.equal(external, external[:n, :n].repeat(2, 2))
    assert (external[y == 0] > 0).any()


def test_zero_beta_matches_identity_loss_and_gradient():
    torch.manual_seed(42)
    z = torch.randn(2, 7, 8, requires_grad=True)
    sim = torch.rand(7, 7, requires_grad=True)
    identity, _ = ntxent_loss(*z)
    soft, _ = gated_similarity_loss(*z, sim, beta=0)
    torch.testing.assert_close(identity, soft)
    torch.testing.assert_close(torch.autograd.grad(identity, z)[0], torch.autograd.grad(soft, z)[0])
    assert sim.grad is None
