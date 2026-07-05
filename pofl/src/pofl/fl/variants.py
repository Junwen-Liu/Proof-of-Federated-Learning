"""Algorithm 1 (proposal): generate m model variants via evolutionary
mutation + crossover on flattened weights.

Deterministic given (base weights, seed) — a deliberate upgrade over the
original: the variant schedule doubles as a replayable workload unit for
proof verification (docs/BRAINSTORM.md §3.8).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .models import flatten_weights, load_flat_weights


def generate_variants(base_model: nn.Module, m: int, seed: int = 0,
                      mutation_rate: float = 0.01,
                      mutation_scale: float = 0.05) -> list[nn.Module]:
    """Return m variants. Variant 0 mutates the base; variants 1..m-1 are
    crossovers between base and the mutant at random matching loci (the
    proposal's chromosome-crossover analogy)."""
    if m < 1:
        return []
    gen = torch.Generator().manual_seed(seed)
    base_flat = flatten_weights(base_model)
    n = base_flat.numel()

    # step 1: point mutations at random loci
    n_mut = max(1, int(n * mutation_rate))
    mut_idx = torch.randperm(n, generator=gen)[:n_mut]
    mutant = base_flat.clone()
    mutant[mut_idx] += torch.randn(n_mut, generator=gen) * mutation_scale

    variants_flat = [mutant]
    # step 2: crossovers between base and mutant at random cut points
    for _ in range(m - 1):
        cross = base_flat.clone()
        n_swap = max(1, int(n * mutation_rate))
        swap_idx = torch.randperm(n, generator=gen)[:n_swap]
        cross[swap_idx] = mutant[swap_idx]
        # small independent mutation so crossovers are not degenerate
        extra_idx = torch.randperm(n, generator=gen)[:n_mut // 2 + 1]
        cross[extra_idx] += torch.randn(len(extra_idx), generator=gen) \
            * mutation_scale * 0.5
        variants_flat.append(cross)

    variants = []
    for flat in variants_flat:
        model = copy.deepcopy(base_model)
        load_flat_weights(model, flat)
        variants.append(model)
    return variants
