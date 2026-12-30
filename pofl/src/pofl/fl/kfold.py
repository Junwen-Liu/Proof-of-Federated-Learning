"""K-fold cross-validation of m variants + Algorithm 2 selection.

Algorithm 2 (proposal): rank variants by K-fold validation-accuracy mean;
prune any model whose mean is dominated (>= ratio_gate x lower mean by a
better model); among survivors pick the minimum-variance (most stable) one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset


@dataclass
class VariantScore:
    variant_id: int
    fold_accuracies: list[float]

    @property
    def mean(self) -> float:
        return float(np.mean(self.fold_accuracies))

    @property
    def variance(self) -> float:
        return float(np.var(self.fold_accuracies))


def kfold_indices(n: int, k: int, seed: int = 0) -> list[tuple[list, list]]:
    """Non-overlapping validation folds (no sample reuse across folds)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        val = folds[i].tolist()
        train = np.concatenate([folds[j] for j in range(k) if j != i]).tolist()
        out.append((train, val))
    return out


def train_epochs(model: nn.Module, dataset: Dataset, epochs: int,
                 lr: float = 1e-3, batch_size: int = 64,
                 device: str = "cpu", seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    model = model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate(model: nn.Module, dataset: Dataset, device: str = "cpu",
             batch_size: int = 256) -> float:
    model = model.to(device).eval()
    correct = total = 0
    for x, y in DataLoader(dataset, batch_size=batch_size):
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / max(total, 1)


def kfold_validate_variants(variants: list[nn.Module], dataset: Dataset,
                            k: int = 5, epochs: int = 1, lr: float = 1e-3,
                            device: str = "cpu", seed: int = 0,
                            batch_size: int = 64,
                            max_samples: int = 0) -> list[VariantScore]:
    import copy
    if max_samples > 0 and len(dataset) > max_samples:
        idx = np.random.default_rng(seed).choice(
            len(dataset), size=max_samples, replace=False).tolist()
        dataset = Subset(dataset, sorted(idx))
    scores = []
    folds = kfold_indices(len(dataset), k, seed)
    for vid, variant in enumerate(variants):
        accs = []
        for fi, (tr_idx, va_idx) in enumerate(folds):
            model = copy.deepcopy(variant)
            model = train_epochs(model, Subset(dataset, tr_idx), epochs,
                                 lr=lr, device=device,
                                 seed=seed + 1000 * vid + fi,
                                 batch_size=batch_size)
            accs.append(evaluate(model, Subset(dataset, va_idx),
                                 device=device))
        scores.append(VariantScore(vid, accs))
    return scores


def select_best(scores: list[VariantScore], top_n: int = 3,
                ratio_gate: float = 1.5) -> VariantScore:
    """Algorithm 2: mean-dominance filter, then minimum variance."""
    by_mean = sorted(scores, key=lambda s: s.mean, reverse=True)[:top_n]
    survivors = [by_mean[0]]
    for s in by_mean[1:]:
        if survivors[-1].mean >= ratio_gate * max(s.mean, 1e-12):
            break  # dominated: drop this and everything below
        survivors.append(s)
    return min(survivors, key=lambda s: s.variance)
