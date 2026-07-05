"""Federated aggregation rules: FedAvg + Byzantine-robust alternatives."""
from __future__ import annotations

import torch


def fedavg(updates: list[torch.Tensor],
           weights: list[float] | None = None) -> torch.Tensor:
    """Weighted average of flattened weight vectors."""
    if weights is None:
        weights = [1.0] * len(updates)
    total = sum(weights)
    stacked = torch.stack(updates)
    w = torch.tensor(weights, dtype=stacked.dtype).view(-1, 1) / total
    return (stacked * w).sum(0)


def coordinate_median(updates: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(updates).median(0).values


def trimmed_mean(updates: list[torch.Tensor],
                 trim_ratio: float = 0.2) -> torch.Tensor:
    stacked = torch.stack(updates)
    n = stacked.shape[0]
    k = int(n * trim_ratio)
    if k == 0 or n - 2 * k <= 0:
        return stacked.mean(0)
    sorted_vals, _ = stacked.sort(0)
    return sorted_vals[k:n - k].mean(0)


def krum(updates: list[torch.Tensor], f: int = 1) -> torch.Tensor:
    """Select the update closest to its n-f-2 nearest neighbours."""
    n = len(updates)
    stacked = torch.stack(updates)
    dists = torch.cdist(stacked, stacked) ** 2
    k = max(1, n - f - 2)
    scores = []
    for i in range(n):
        d = torch.cat([dists[i, :i], dists[i, i + 1:]])
        scores.append(d.topk(k, largest=False).values.sum())
    return updates[int(torch.tensor(scores).argmin())]


AGGREGATORS = {
    "fedavg": fedavg,
    "median": lambda u, w=None: coordinate_median(u),
    "trimmed_mean": lambda u, w=None: trimmed_mean(u),
    "krum": lambda u, w=None: krum(u),
}
