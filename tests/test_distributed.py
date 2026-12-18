"""Two CPU ranks vs. the unsharded global loss, including one padded encoder row."""

import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing import spawn

from sail_smiles import parallel
from sail_smiles.losses import gated_similarity_loss


def _rank(rank, path):
    torch.set_num_threads(1)
    store = dist.FileStore(path, 2)
    dist.init_process_group("gloo", store=store, world_size=2, rank=rank, timeout=timedelta(seconds=90))
    try:
        torch.manual_seed(42)
        # Odd N also verifies that the padding copy cannot enter the denominator.
        batch = {}
        for view in [1, 2]:
            batch[f"input_ids_{view}"] = torch.randn(7, 4)
            batch[f"attention_mask_{view}"] = torch.ones(7, 4)
        model = nn.Bilinear(4, 4, 3)
        similarity = torch.rand(7, 7)
        reference = parallel.ContrastiveViews(model, "float32")
        expected = parallel.forward_global(reference, batch, 0, 1)
        loss, _ = gated_similarity_loss(*expected, similarity)
        loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        ddp = parallel.wrap(model, "float32", torch.device("cpu"), 2)
        actual = parallel.forward_global(ddp, batch, rank, 2)
        for x, y in zip(expected, actual, strict=True):
            torch.testing.assert_close(x, y)
        distributed_loss, _ = gated_similarity_loss(*actual, similarity)
        torch.testing.assert_close(loss, distributed_loss)
        distributed_loss.backward()
        for p, g in zip(model.parameters(), grads, strict=True):
            torch.testing.assert_close(p.grad, g, atol=2e-6, rtol=2e-5)
    finally:
        dist.destroy_process_group()


def test_global_denominator():
    if not dist.is_gloo_available():
        import pytest

        pytest.skip("This PyTorch build has no Gloo backend")
    # FileStore may not decode non-ASCII Windows paths encoded in a file:// URI.
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp).resolve().relative_to(Path.cwd().resolve()) / "rendezvous"
        spawn(_rank, nprocs=2, args=(str(path),))


if __name__ == "__main__":
    test_global_denominator()
    print("Single-rank and two-rank outputs, losses and gradients agree.")
