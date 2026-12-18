from __future__ import annotations

import hashlib
import math
import random

import numpy as np
from rdkit import rdBase
from torch.utils.data import Sampler


def dataset_signature(dataset) -> dict:
    if hasattr(dataset, "precomputed_signature"):
        return dict(dataset.precomputed_signature)
    digest = hashlib.sha256()
    for smiles in dataset.canonical_smiles:
        digest.update(smiles.encode("utf-8") + b"\n")
    return {
        "format_version": 1,
        "molecules": len(dataset),
        "smiles_sha256": digest.hexdigest(),
        "fingerprint": dataset.fingerprint_config,
        "rdkit_version": rdBase.rdkitVersion,
    }


def validate_neighbors(neighbors: np.ndarray) -> None:
    if neighbors.ndim != 2 or not np.issubdtype(neighbors.dtype, np.integer):
        raise ValueError("Neighbor graph must be a 2D integer array")
    n = len(neighbors)
    for start in range(0, n, 8192):
        block = neighbors[start : start + 8192]
        if np.any((block < -1) | (block >= n)):
            raise ValueError("Neighbor ID out of range; only -1 is allowed as padding")
        if np.any(block == np.arange(start, start + len(block))[:, None]):
            raise ValueError("Neighbor graph contains self edges")
        ordered = np.sort(block, axis=1)
        if np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)):
            raise ValueError("Neighbor graph contains duplicate edges")


class NeighborBatchSampler(Sampler[list[int]]):
    """Disjoint pairs, uniformly spread across an epoch, with no dropped samples."""

    def __init__(self, neighbors: np.ndarray, batch_size: int, seed: int = 42):
        validate_neighbors(neighbors)
        if batch_size < 2:
            raise ValueError("batch_size must be at least 2")
        self.neighbors = neighbors
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.last_pair_quotas: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(len(self.neighbors) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        n = len(self.neighbors)
        order = list(range(n))
        rng.shuffle(order)
        used = np.zeros(n, dtype=bool)
        pairs = []
        for i in order:
            if used[i]:
                continue
            eligible = [int(j) for j in self.neighbors[i] if j >= 0 and not used[j]]
            if eligible:
                j = rng.choice(eligible)
                pairs.append((i, j))
                used[i] = used[j] = True
        rng.shuffle(pairs)
        sizes = [min(self.batch_size, n - i) for i in range(0, n, self.batch_size)]
        capacities = [size // 4 for size in sizes]
        pairs = pairs[: sum(capacities)]
        matched = {i for pair in pairs for i in pair}
        singles = [i for i in order if i not in matched]
        rng.shuffle(singles)
        quotas = [0] * len(sizes)
        remaining = len(pairs)
        batch_order = list(range(len(sizes)))
        while remaining:
            rng.shuffle(batch_order)
            for i in batch_order:
                if remaining and quotas[i] < capacities[i]:
                    quotas[i] += 1
                    remaining -= 1
        self.last_pair_quotas = quotas
        pair_position = single_position = 0
        for size, quota in zip(sizes, quotas):
            batch = [i for pair in pairs[pair_position : pair_position + quota] for i in pair]
            pair_position += quota
            needed = size - len(batch)
            batch.extend(singles[single_position : single_position + needed])
            single_position += needed
            rng.shuffle(batch)
            yield batch
