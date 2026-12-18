from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa

SIMILARITY_METRICS = ("tanimoto", "cosine", "dice", "sokal", "kulczynski")


def ntxent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    tau: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = z1.device
    batch_size = z1.size(0)

    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    z = torch.cat([z1, z2], dim=0)

    logits = torch.matmul(z, z.T) / tau
    self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
    logits = logits.masked_fill(self_mask, -1e9)

    targets = torch.arange(2 * batch_size, device=device)
    targets = (targets + batch_size) % (2 * batch_size)
    loss = F.cross_entropy(logits, targets)

    with torch.no_grad():
        pos_sim = (z1 * z2).sum(dim=-1).mean()

    return loss, {
        "loss": float(loss.detach().cpu()),
        "instance_loss": float(loss.detach().cpu()),
        "soft_loss": 0.0,
        "pos_sim": float(pos_sim.detach().cpu()),
    }


def batch_fingerprint_similarity(
    fingerprints: torch.Tensor,
    metric: str = "tanimoto",
    eps: float = 1e-8,
) -> torch.Tensor:
    metric = metric.lower()
    if metric not in SIMILARITY_METRICS:
        raise ValueError(
            f"Unknown similarity metric: {metric}. Choose from: {', '.join(SIMILARITY_METRICS)}"
        )

    fps = fingerprints.float()
    intersection = torch.matmul(fps, fps.T)
    sums = fps.sum(dim=1, keepdim=True)

    if metric == "tanimoto":
        denominator = sums + sums.T - intersection
        similarity = intersection / denominator.clamp(min=eps)
    elif metric == "cosine":
        denominator = torch.sqrt(sums @ sums.T)
        similarity = intersection / denominator.clamp(min=eps)
    elif metric == "dice":
        denominator = sums + sums.T
        similarity = 2.0 * intersection / denominator.clamp(min=eps)
    elif metric == "sokal":
        denominator = 2.0 * sums + 2.0 * sums.T - 3.0 * intersection
        similarity = intersection / denominator.clamp(min=eps)
    else:
        denominator = 2.0 * (sums @ sums.T)
        similarity = intersection * (sums + sums.T) / denominator.clamp(min=eps)

    return similarity.clamp(0.0, 1.0)


def topk_neighbor_mask(
    similarity: torch.Tensor,
    top_k: int,
    min_similarity: float = 0.0,
) -> torch.Tensor:
    batch_size = similarity.size(0)
    device = similarity.device
    offdiag = ~torch.eye(batch_size, dtype=torch.bool, device=device)

    if batch_size <= 1:
        return torch.zeros_like(similarity, dtype=torch.bool)
    if top_k < 0:
        raise ValueError("top_k must be >= 0. Use top_k=0 to keep all off-diagonal neighbors.")

    if top_k == 0 or top_k >= batch_size - 1:
        mask = offdiag
    else:
        scores = similarity.masked_fill(~offdiag, -1.0)
        topk_indices = torch.topk(scores, k=top_k, dim=1).indices
        mask = torch.zeros_like(similarity, dtype=torch.bool)
        mask.scatter_(1, topk_indices, True)

    if min_similarity > 0.0:
        mask = mask & (similarity >= min_similarity)
    return mask


def gated_soft_targets(
    similarity: torch.Tensor,
    beta: float = 0.2,
    tau_s: float = 0.2,
    top_k: int = 5,
    min_similarity: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be between 0 and 1")
    if not tau_s > 0 or not 0.0 <= min_similarity <= 1.0 or top_k < 0:
        raise ValueError("Require tau_s > 0, threshold in [0, 1] and top_k >= 0")
    similarity = similarity.detach().float()
    size = similarity.size(0)
    mask = topk_neighbor_mask(similarity, top_k, min_similarity)
    active = mask.any(dim=1)
    scores = similarity.masked_fill(~mask, -torch.inf)
    # Empty rows must remain zero, not softmax(-inf, ..., -inf).
    row_max = torch.where(active[:, None], scores.max(dim=1, keepdim=True).values, 0.0)
    weights = ((scores - row_max) / tau_s).exp()
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    gate = beta * active.repeat(2).float()
    targets = gate[:, None] * weights.repeat(2, 2) / 2
    rows = torch.arange(2 * size, device=similarity.device)
    targets[rows, (rows + size) % (2 * size)] += 1 - gate
    return targets, mask


def gated_sail_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    fingerprints: torch.Tensor,
    tau: float = 0.2,
    tau_s: float = 0.2,
    beta: float = 0.2,
    soft_top_k: int = 5,
    soft_min_similarity: float = 0.5,
    similarity_metric: str = "tanimoto",
    target_shuffle_seed: int | None = None,
    target_shuffle_step: int = 0,
) -> tuple[torch.Tensor, dict[str, float]]:
    if not tau > 0:
        raise ValueError("tau must be positive")
    similarity = batch_fingerprint_similarity(fingerprints.to(z1.device), similarity_metric)
    return gated_similarity_loss(
        z1,
        z2,
        similarity,
        tau,
        tau_s,
        beta,
        soft_top_k,
        soft_min_similarity,
        target_shuffle_seed,
        target_shuffle_step,
    )


def shuffle_gated_targets(targets, seed, step):
    """Permute nonself molecular destinations, sharing the map across both views."""
    size = targets.shape[0] // 2
    generator = torch.Generator(device="cpu").manual_seed(seed + step)
    indices = torch.arange(size).repeat(size, 1)
    offdiag = ~torch.eye(size, dtype=torch.bool)
    for row in range(size):
        candidates = indices[row, offdiag[row]].clone()
        indices[row, offdiag[row]] = candidates[torch.randperm(size - 1, generator=generator)]
    block = targets[:size, :size]
    shuffled = block.gather(1, indices.to(targets.device))
    result = shuffled.repeat(2, 2)
    rows = torch.arange(2 * size, device=targets.device)
    positive = (rows + size) % (2 * size)
    result[rows, positive] = targets[rows, positive]
    assert torch.equal(block.sort(dim=1).values, shuffled.sort(dim=1).values)
    assert torch.equal(result.diag(), targets.diag())
    assert torch.allclose(result.sum(1), targets.sum(1), atol=1e-6, rtol=0)
    return result


def gated_similarity_loss(
    z1,
    z2,
    similarity,
    tau=0.2,
    tau_s=0.2,
    beta=0.2,
    soft_top_k=5,
    soft_min_similarity=0.5,
    target_shuffle_seed=None,
    target_shuffle_step=0,
):
    if not tau > 0:
        raise ValueError("tau must be positive")
    similarity = similarity.detach().float().to(z1.device)
    if similarity.shape != (len(z1), len(z1)) or not torch.isfinite(similarity).all():
        raise ValueError("Invalid chemical similarity matrix")
    targets, neighbors = gated_soft_targets(
        similarity,
        beta,
        tau_s,
        soft_top_k,
        soft_min_similarity,
    )
    shuffle_metrics = {}
    if target_shuffle_seed is not None:
        original = targets
        targets = shuffle_gated_targets(original, target_shuffle_seed, target_shuffle_step)
        size = len(z1)
        weights = targets[:size, :size] * 2
        assigned = weights > 0
        mass = weights.sum().clamp_min(1e-12)

        def entropy(q):
            return -(q * q.clamp_min(1e-30).log()).sum(1)

        shuffle_metrics = {
            "shuffle_original_mean_chem": similarity[neighbors].mean().item() if neighbors.any() else 0.0,
            "shuffle_assigned_mean_chem": similarity[assigned].mean().item() if assigned.any() else 0.0,
            "shuffle_mass_weighted_chem": ((weights * similarity).sum() / mass).item(),
            "shuffle_mass_on_true_neighbors": ((weights * neighbors).sum() / mass).item(),
            "shuffle_mass_above_threshold": (
                (weights * (similarity >= soft_min_similarity)).sum() / mass
            ).item(),
            "shuffle_row_mass_max_error": (targets.sum(1) - original.sum(1)).abs().max().item(),
            "shuffle_entropy_max_error": (entropy(targets) - entropy(original)).abs().max().item(),
        }
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    z = torch.cat([z1, z2], dim=0)
    logits = (z @ z.T) / tau
    logits = logits.masked_fill(torch.eye(len(z), dtype=torch.bool, device=z.device), -1e9)
    log_prob = F.log_softmax(logits, dim=1)
    loss = -(targets * log_prob).sum(dim=1).mean()
    size = z1.size(0)
    paired = (torch.arange(2 * size, device=z.device) + size) % (2 * size)
    with torch.no_grad():
        coverage = neighbors.any(dim=1).float().mean()
        selected = similarity[neighbors]
        metrics = {
            "loss": loss.item(),
            "instance_loss": F.cross_entropy(logits, paired).item(),
            "pos_sim": (z1 * z2).sum(dim=-1).mean().item(),
            "neighbor_coverage": coverage.item(),
            "avg_soft_neighbors": neighbors.sum(dim=1).float().mean().item(),
            "avg_selected_chem": selected.mean().item() if selected.numel() else 0.0,
            "external_target_mass": (beta * coverage).item(),
            **shuffle_metrics,
        }
    return loss, metrics
