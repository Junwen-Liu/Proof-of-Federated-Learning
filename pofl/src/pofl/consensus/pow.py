"""Proof-of-Work baseline (Bitcoin-style hash grinding)."""
from __future__ import annotations

from typing import Optional

from ..chain.block import Block
from ..chain.blockchain import Blockchain
from ..chain.transactions import Transaction
from ..crypto import canonical_json, hash_obj, sha256
from .base import ConsensusEngine


class ProofOfWork(ConsensusEngine):
    name = "pow"

    def __init__(self, difficulty_bits: int = 20, max_nonce: int = 2 ** 40):
        self.difficulty_bits = difficulty_bits
        self.max_nonce = max_nonce

    @property
    def target(self) -> int:
        return 1 << (256 - self.difficulty_bits)

    def _pow_hash(self, block: Block, nonce: int) -> int:
        header = block.header()
        header["consensus"] = {"type": self.name,
                               "difficulty": self.difficulty_bits,
                               "nonce": nonce}
        return int(hash_obj(header), 16)

    def propose(self, chain: Blockchain, txs: list[Transaction],
                keypair) -> Optional[Block]:
        block = Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                      proposer=keypair.address, transactions=txs)
        # like real miners, grind over a FIXED serialized header: the tx
        # Merkle root is computed once, not per nonce attempt
        block.consensus = {"type": self.name,
                           "difficulty": self.difficulty_bits, "nonce": 0}
        template = canonical_json(block.header()).decode()
        needle = '"nonce":0'
        assert needle in template
        target = self.target
        for nonce in range(self.max_nonce):
            candidate = template.replace(needle, f'"nonce":{nonce}', 1)
            if int(sha256(candidate.encode()), 16) < target:
                block.consensus = {"type": self.name,
                                   "difficulty": self.difficulty_bits,
                                   "nonce": nonce}
                return block.sign(keypair)
        return None

    def validate(self, block: Block, chain: Blockchain) -> bool:
        c = block.consensus
        if c.get("type") != self.name:
            return False
        if c.get("difficulty", 0) < self.difficulty_bits:
            return False
        return int(block.block_hash, 16) < (1 << (256 - c["difficulty"]))
