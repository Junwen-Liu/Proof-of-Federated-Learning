"""PBFT baseline: view-based leader + 2f+1 commit certificate.

In networked mode the three phases (pre-prepare / prepare / commit) are real
message rounds (pofl.node drives them). In simulation mode `gather_commits`
performs the same signing work locally so latency/energy accounting reflects
the true cryptographic cost; message latency is contributed by the harness.
"""
from __future__ import annotations

from typing import Optional

from ..chain.block import Block
from ..chain.blockchain import Blockchain
from ..chain.transactions import Transaction
from ..crypto import verify_obj_signature
from .base import ConsensusEngine


class PBFT(ConsensusEngine):
    name = "pbft"

    def __init__(self, validators: list[str],
                 pubkeys: Optional[dict[str, str]] = None,
                 require_two_phase: bool = False):
        self.validators = sorted(validators)
        self.pubkeys = pubkeys or {}
        self.require_two_phase = require_two_phase

    @property
    def f(self) -> int:
        return (len(self.validators) - 1) // 3

    @property
    def quorum(self) -> int:
        # n - f equals 2f + 1 for n = 3f + 1 and preserves >= f + 1 quorum
        # intersection for arbitrary committee sizes n >= 3f + 1.
        return len(self.validators) - self.f

    def leader(self, height: int, view: int = 0) -> str:
        return self.validators[(height + view) % len(self.validators)]

    def select_proposer(self, chain: Blockchain,
                        validators: list[str]) -> Optional[str]:
        return self.leader(chain.height + 1)

    def propose(self, chain: Blockchain, txs: list[Transaction],
                keypair, view: int = 0) -> Optional[Block]:
        if self.leader(chain.height + 1, view) != keypair.address:
            return None
        block = Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                      proposer=keypair.address, transactions=txs,
                      consensus={"type": self.name, "view": view,
                                 "prepare_sigs": {}, "commit_sigs": {}})
        return block.sign(keypair)

    @staticmethod
    def prepare_payload(block: Block) -> dict:
        return {"phase": "prepare", "index": block.index,
                "prev_hash": block.prev_hash, "tx_root": block.tx_root,
                "view": int(block.consensus.get("view", 0))}

    @staticmethod
    def commit_payload(block: Block) -> dict:
        return {"phase": "commit", "index": block.index,
                "prev_hash": block.prev_hash, "tx_root": block.tx_root,
                "view": int(block.consensus.get("view", 0))}

    def gather_prepares(self, block: Block, keypairs: list) -> Block:
        """Simulation-mode helper: collect prepare signatures from validators."""
        payload = self.prepare_payload(block)
        sigs = {}
        for kp in keypairs:
            sigs[kp.address] = kp.sign_obj(payload)
            self.pubkeys.setdefault(kp.address, kp.public_pem)
        block.consensus["prepare_sigs"] = sigs
        return block

    def gather_commits(self, block: Block, keypairs: list) -> Block:
        """Simulation-mode helper: collect commit signatures from validators."""
        payload = self.commit_payload(block)
        sigs = {}
        for kp in keypairs:
            sigs[kp.address] = kp.sign_obj(payload)
            self.pubkeys.setdefault(kp.address, kp.public_pem)
        block.consensus["commit_sigs"] = sigs
        return block

    def _count_valid_sigs(self, payload: dict, sig_map: object) -> int:
        if not isinstance(sig_map, dict):
            return 0
        valid = 0
        for addr, sig in sig_map.items():
            if addr not in self.validators:
                continue
            pub = self.pubkeys.get(addr)
            if pub and verify_obj_signature(pub, payload, sig):
                valid += 1
        return valid

    def validate_proposal(self, block: Block, chain: Blockchain) -> bool:
        c = block.consensus
        if c.get("type") != self.name:
            return False
        return block.proposer == self.leader(block.index, int(c.get("view", 0)))

    def validate(self, block: Block, chain: Blockchain) -> bool:
        if not self.validate_proposal(block, chain):
            return False
        c = block.consensus
        if self.require_two_phase or bool(c.get("prepare_sigs")):
            if self._count_valid_sigs(
                    self.prepare_payload(block),
                    c.get("prepare_sigs")) < self.quorum:
                return False
        return self._count_valid_sigs(
            self.commit_payload(block), c.get("commit_sigs")) >= self.quorum
