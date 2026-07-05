"""Consensus engine interface.

Engines are usable in two modes with identical logic:
- simulation mode: one process drives N logical validators (controlled
  experiments; real crypto work is still performed so time/energy
  measurements are honest);
- networked mode: each validator is a process/host exchanging real messages
  (see pofl.node).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..chain.block import Block
from ..chain.blockchain import Blockchain
from ..chain.transactions import Transaction


class ConsensusEngine(ABC):
    name: str = "base"

    @abstractmethod
    def propose(self, chain: Blockchain, txs: list[Transaction],
                keypair) -> Optional[Block]:
        """Build (and prove) the next block. May be expensive (e.g. PoW)."""

    @abstractmethod
    def validate(self, block: Block, chain: Blockchain) -> bool:
        """Check the block satisfies this engine's consensus rules."""

    def select_proposer(self, chain: Blockchain,
                        validators: list[str]) -> Optional[str]:
        """Deterministic proposer for the next height, if the engine is
        round-based. Lottery engines (PoW) return None."""
        return None
