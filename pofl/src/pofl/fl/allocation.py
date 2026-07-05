"""Demand-driven compute allocation (proposal Eq. 1, extended).

Original:  m_i = m0 * (alpha * n_i/n_avg + beta * Dsize_avg/Dsize_i)
Extended:  + gamma * tau_i/tau_avg   (measured node throughput, samples/s)

The gamma term is the heterogeneity-aware upgrade (BRAINSTORM §3.3): on a
mixed x86+RTX4090 / aarch64 Grace-Blackwell cluster, ignoring throughput
creates stragglers. gamma=0 reproduces the original formula exactly
(ablation arm E3-c).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NodeSpec:
    node_id: str
    demand: float          # n_i: requested on-chain data quota (relative units)
    dataset_size: float    # Dsize_i: local dataset size (GB or #samples)
    throughput: float = 1.0  # tau_i: benchmarked training samples/s


def allocate_variants(nodes: list[NodeSpec], m0: int = 4,
                      alpha: float = 0.5, beta: float = 0.5,
                      gamma: float = 0.0, m_min: int = 1,
                      m_max: int = 16) -> dict[str, int]:
    """Return node_id -> m_i (number of model variants to K-fold validate)."""
    if gamma > 0:
        total = alpha + beta + gamma
        alpha, beta, gamma = alpha / total, beta / total, gamma / total
    else:
        total = alpha + beta
        alpha, beta = alpha / total, beta / total

    n_avg = sum(n.demand for n in nodes) / len(nodes)
    d_avg = sum(n.dataset_size for n in nodes) / len(nodes)
    t_avg = sum(n.throughput for n in nodes) / len(nodes)

    out = {}
    for n in nodes:
        m = m0 * (alpha * n.demand / max(n_avg, 1e-12)
                  + beta * d_avg / max(n.dataset_size, 1e-12)
                  + gamma * n.throughput / max(t_avg, 1e-12))
        out[n.node_id] = int(max(m_min, min(m_max, round(m))))
    return out
