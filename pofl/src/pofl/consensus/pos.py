"""Proof-of-Stake baseline: stake-weighted deterministic proposer election.

The election seed is the previous block hash, so every honest node computes
the same proposer for a given height (follow-the-satoshi style selection).
"""
from __future__ import annotations

from typing import Optional

from ..chain.block import Block
from ..chain.blockchain import Blockchain
from ..chain.transactions import Transaction
from ..crypto import sha256
from .base import ConsensusEngine


class ProofOfStake(ConsensusEngine):
    name = "pos"

    def __init__(self, stakes: dict[str, float]):
        """stakes: address -> stake amount (static for experiments)."""
        self.stakes = dict(stakes)

    def elect(self, prev_hash: str, height: int) -> str:
        seed = int(sha256(f"{prev_hash}:{height}".encode()), 16)
        total = sum(self.stakes.values())
        point = (seed % 10 ** 12) / 10 ** 12 * total
        acc = 0.0
        for addr in sorted(self.stakes):
            acc += self.stakes[addr]
            if point < acc:
                return addr
        return sorted(self.stakes)[-1]

    def select_proposer(self, chain: Blockchain,
                        validators: list[str]) -> Optional[str]:
        return self.elect(chain.head.block_hash, chain.height + 1)

    def propose(self, chain: Blockchain, txs: list[Transaction],
                keypair) -> Optional[Block]:
        if self.elect(chain.head.block_hash, chain.height + 1) != keypair.address:
            return None
        block = Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                      proposer=keypair.address, transactions=txs,
                      consensus={"type": self.name})
        return block.sign(keypair)

    def validate(self, block: Block, chain: Blockchain) -> bool:
        if block.consensus.get("type") != self.name:
            return False
        return block.proposer == self.elect(block.prev_hash, block.index)
