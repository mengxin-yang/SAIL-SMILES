"""Stateless learning-rate schedule and read-only A stability measurements."""

import math

import torch
import torch.nn.functional as F


def scheduled_lr(step, peak, warmup, total, end_ratio):
    if not 1 <= step <= total or not 0 <= warmup < total or not 0 <= end_ratio <= 1:
        raise ValueError("Invalid learning-rate schedule")
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * (end_ratio + (1 - end_ratio) * (1 + math.cos(math.pi * progress)) / 2)


@torch.no_grad()
def geometry(values):
    x = values.detach().float()
    unit = F.normalize(x, dim=-1)
    different = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    return {
        "negative_cosine": (unit @ unit.T)[different].mean().item(),
        "normalized_std": unit.std(dim=0, unbiased=False).mean().item(),
        "raw_std": x.std(dim=0, unbiased=False).mean().item(),
        "mean_norm": x.norm(dim=-1).mean().item(),
    }


@torch.no_grad()
def gradient_norm(parameters):
    norms = [p.grad.detach().float().norm() for p in parameters if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0
