from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score

from sail_smiles import finetune
from sail_smiles.budgets import PERCENTAGES, nested_subsets
from sail_smiles.encode import get_encoder
from sail_smiles.labeled import compute_regression_label_stats
from sail_smiles.probes import scale_features


@pytest.mark.parametrize("classification", [False, True])
def test_nested_budgets_never_see_held_out_labels(classification):
    full = {"train": list(range(200)), "valid": [200, 201], "test": [202, 203]}
    y = np.random.default_rng(42).integers(0, 2, (204, 3))
    mask = np.ones_like(y, dtype=bool)
    mask[::5, 1] = False
    observed, _ = nested_subsets(y, mask, full, 42, classification)
    y[200:] = 1 - y[200:]
    mask[200:] = False
    assert nested_subsets(y, mask, full, 42, classification)[0] == observed
    previous = set()
    for fraction in PERCENTAGES:
        split = observed[str(fraction)]
        assert len(split["train"]) == fraction * 2
        assert split["test"] == full["test"] and split["valid"] == full["valid"]
        assert previous < set(split["train"]) <= set(full["train"])
        previous = set(split["train"])
    assert observed["100"] == full


def test_train_only_scaling_and_masks():
    x = np.array([[1, 0], [3, 0], [100, 10]], dtype=float)
    train = [0, 1]
    dense, _, _ = scale_features(x, train)
    np.testing.assert_array_equal(dense[train, 0], [-1, 1])
    sparse, scaler, active = scale_features(csr_matrix(x), train)
    assert sparse.shape == (3, 1) and active.tolist() == [True, False]
    assert not scaler.with_mean
    dataset = SimpleNamespace(
        records=[dict(labels=row, label_mask=[True, i == 1]) for i, row in enumerate(x)]
    )
    mean, std = compute_regression_label_stats(dataset, train, 2)
    np.testing.assert_array_equal(mean, [2, 0])
    np.testing.assert_array_equal(std, [1, 1])
    pred = torch.tensor([[1.0, 2.0]], requires_grad=True)
    loss = finetune.masked_loss(pred, torch.zeros_like(pred), torch.tensor([[True, False]]), "regression")
    loss.backward()
    assert pred.grad.tolist() == [[2.0, 0.0]]


def test_trapezoidal_prc_is_not_average_precision():
    y = np.array([0, 0, 0, 1])
    p = np.full(4, 0.5)
    assert finetune.binary_prc_auc(y, p) == pytest.approx(0.625)
    assert average_precision_score(y, p) == pytest.approx(0.25)
    assert finetune.binary_auc(y, p) == pytest.approx(0.5)
    assert np.isnan(finetune.binary_prc_auc(y[:3], p[:3]))


def test_paired_heads_and_trainable_sets(monkeypatch):
    # Substitute an untrained instance of the same architecture only for this unit test.
    monkeypatch.setattr(finetune, "get_encoder", lambda *_: get_encoder("G"))
    heads = []
    for mode in ("lora", "full"):
        torch.manual_seed(43)
        model, n = finetune.adapt_model("C", mode, None, 2)
        heads.append([p.detach().clone() for p in model.head.parameters()])
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        assert not any("projection" in name for name in trainable)
        # Table S8: two prediction tasks, including both output biases.
        assert (
            sum(p.numel() for p in model.parameters() if p.requires_grad)
            == {
                "lora": 1_181_442,
                "full": 25_957_634,
            }[mode]
        )
        if mode == "lora":
            assert n == 8
            assert all(
                "_lora_" in name or name.startswith(("encoder.final_norm.", "head.")) for name in trainable
            )
            assert (
                sum(p.numel() for name, p in model.named_parameters() if "_lora_" in name)
                == 8 * 2 * 2 * 512 * 64
            )
        else:
            assert n == 0
            assert all(p.requires_grad for name, p in model.named_parameters() if "projection" not in name)
        del model
    for a, b in zip(*heads, strict=True):
        assert torch.equal(a, b)
    for arm in ("G", "R"):
        with pytest.raises(ValueError):
            finetune.adapt_model(arm, "lora", None, 2)
