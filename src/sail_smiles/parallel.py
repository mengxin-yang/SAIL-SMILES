"""Split encoder work while keeping the complete global contrastive objective."""

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel


def initialize(distributed, device):
    if not distributed:
        return device, 0, 1
    local_rank = int(os.environ["LOCAL_RANK"])
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return device, dist.get_rank(), dist.get_world_size()


class ContrastiveViews(nn.Module):
    def __init__(self, model, precision):
        super().__init__()
        self.model = model
        self.precision = precision

    def forward(self, ids1, mask1, ids2, mask2):
        with torch.autocast(
            device_type=ids1.device.type, dtype=torch.bfloat16, enabled=self.precision == "bfloat16"
        ):
            a = self.model(ids1, mask1)
            b = self.model(ids2, mask2)
        # Keep softmax, similarity targets and contrastive loss in FP32.
        return a.float(), b.float()


def wrap(model, precision, device, world):
    views = ContrastiveViews(model, precision)
    if world == 1:
        return views
    return DistributedDataParallel(views, device_ids=[device.index] if device.type == "cuda" else None)


def forward_global(model, batch, rank, world):
    keys = ("input_ids_1", "attention_mask_1", "input_ids_2", "attention_mask_2")
    if world == 1:
        return model(*(batch[k] for k in keys))
    n = len(batch["input_ids_1"])
    width = (n + world - 1) // world
    # Padding only balances encoder work; padded embeddings are removed BEFORE loss.
    ids = torch.arange(rank * width, (rank + 1) * width, device=batch[keys[0]].device).clamp(max=n - 1)
    a, b = model(*(batch[k][ids] for k in keys))
    # Differentiable gather sums remote contributions; DDP's gradient mean cancels
    # that factor because every rank evaluates the same full global loss.
    return torch.cat(all_gather(a), dim=0)[:n], torch.cat(all_gather(b), dim=0)[:n]


def collect_rng(state, world):
    if world == 1:
        return [state]
    states = [None] * world
    dist.all_gather_object(states, state)
    return states


def verify_stream(digest, world):
    if world > 1:
        values = [None] * world
        dist.all_gather_object(values, digest)
        if len(set(values)) != 1:
            raise ValueError("DDP ranks used different global batches or augmented SMILES")


def finish(world):
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
