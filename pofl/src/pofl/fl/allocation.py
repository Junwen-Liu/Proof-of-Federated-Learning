r"""Demand-driven compute allocation (paper Eq. (2), \label{eq:allocation}).

Original:  m_i = m0 * (alpha * n_i/n_avg + beta * Dsize_avg/Dsize_i)
Extended:  + gamma * tau_i/tau_avg   (measured node throughput, samples/s)

The gamma term is the heterogeneity-aware upgrade: on a heterogeneous
x86 workstation / aarch64 Grace-Blackwell (DGX Spark GB10) cluster, ignoring
throughput creates stragglers. gamma=0 reproduces the original formula
(ablation arm E3-c).
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class NodeSpec:
    node_id: str
    demand: float          # n_i: requested on-chain data quota (relative units)
    dataset_size: float    # Dsize_i: local dataset size (GB or #samples)
    throughput: float = 1.0  # tau_i: benchmarked training samples/s


def effective_weights(alpha: float, beta: float,
                      gamma: float) -> tuple[float, float, float]:
    """Return normalized (alpha, beta, gamma) weights used by allocation."""
    if gamma > 0:
        total = alpha + beta + gamma
        return alpha / total, beta / total, gamma / total
    total = alpha + beta
    return alpha / total, beta / total, 0.0


def allocate_variants(nodes: list[NodeSpec], m0: int = 4,
                      alpha: float = 0.5, beta: float = 0.5,
                      gamma: float = 0.0, m_min: int = 1,
                      m_max: int = 16,
                      preserve_total: bool = True) -> dict[str, int]:
    """Return node_id -> m_i via largest-remainder rounding under bounds.

    When preserve_total=True, selects integer counts in [m_min, m_max]
    summing to target = clamp(round(sum(raw)), N * m_min, N * m_max).
    When sum(raw) == m0 * len(nodes) (e.g., uniform demand and equal-size
    shards Dsize_i == D_avg, as in E3-c and the E6 allocation fixture, provided
    m_min <= m0 <= m_max), this equals the fixed budget m0 * len(nodes)
    across gamma; under heterogeneous Dsize_i, AM-HM yields
    sum(D_avg / Dsize_i) > len(nodes), so round(sum(raw)) can exceed
    m0 * len(nodes) (e.g., 36, 35, 35 for real E6 shard counts at m0=8).
    """
    a, b, g = effective_weights(alpha, beta, gamma)

    n_avg = sum(n.demand for n in nodes) / len(nodes)
    d_avg = sum(n.dataset_size for n in nodes) / len(nodes)
    t_avg = sum(n.throughput for n in nodes) / len(nodes)

    raw = [
        m0 * (a * n.demand / max(n_avg, 1e-12)
              + b * d_avg / max(n.dataset_size, 1e-12)
              + g * n.throughput / max(t_avg, 1e-12))
        for n in nodes
    ]
    if not preserve_total:
        return {n.node_id: int(max(m_min, min(m_max, round(r))))
                for n, r in zip(nodes, raw)}

    target = int(max(len(nodes) * m_min,
                     min(len(nodes) * m_max, round(sum(raw)))))
    vals = [int(max(m_min, min(m_max, math.floor(r)))) for r in raw]
    rems = [r - math.floor(r) for r in raw]
    diff = target - sum(vals)
    while diff > 0:
        progressed = False
        for idx in sorted(range(len(nodes)),
                          key=lambda i: (-rems[i], -raw[i], nodes[i].node_id)):
            if vals[idx] < m_max:
                vals[idx] += 1
                diff -= 1
                progressed = True
                if diff == 0:
                    break
        if not progressed:
            break
    while diff < 0:
        progressed = False
        for idx in sorted(range(len(nodes)),
                          key=lambda i: (rems[i], raw[i], nodes[i].node_id)):
            if vals[idx] > m_min:
                vals[idx] -= 1
                diff += 1
                progressed = True
                if diff == 0:
                    break
        if not progressed:
            break
    return {n.node_id: v for n, v in zip(nodes, vals)}
