"""Block structure with Merkle-committed transactions."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any

from ..crypto import hash_obj, merkle_root
from .transactions import Transaction


@dataclass
class Block:
    index: int
    prev_hash: str
    proposer: str                          # node address
    transactions: list[Transaction]
    timestamp: float = field(default_factory=time.time)
    consensus: dict[str, Any] = field(default_factory=dict)
    # consensus payload examples:
    #   PoW:  {"nonce": int, "difficulty": int}
    #   PoS:  {"stake_seed": str, "signature": str}
    #   PBFT: {"view": int, "commit_sigs": {addr: sig}}
    #   PoFL: {"credit_id": str, "proof_root": str, "spend_sig": str}
    proposer_pubkey: str = ""
    proposer_signature: str = ""

    @property
    def tx_root(self) -> str:
        return merkle_root([tx.tx_id for tx in self.transactions])

    def header(self) -> dict:
        # prepare_sigs and commit_sigs are post-proposal attestation
        # certificates (PBFT / PoFL 2-phase finality); neither may alter the
        # block hash or proposer signature.
        consensus = {k: v for k, v in self.consensus.items()
                     if k not in ("prepare_sigs", "commit_sigs")}
        return {
            "index": self.index,
            "prev_hash": self.prev_hash,
            "proposer": self.proposer,
            "timestamp": self.timestamp,
            "tx_root": self.tx_root,
            "consensus": consensus,
        }

    @property
    def block_hash(self) -> str:
        return hash_obj(self.header())

    def sign(self, keypair) -> "Block":
        self.proposer_pubkey = keypair.public_pem
        self.proposer_signature = keypair.sign_obj(self.header())
        return self

    def to_dict(self) -> dict:
        d = asdict(self)
        d["transactions"] = [tx.to_dict() for tx in self.transactions]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Block":
        d = dict(d)
        d["transactions"] = [Transaction.from_dict(t) for t in d["transactions"]]
        return cls(**d)


def genesis_block() -> Block:
    return Block(index=0, prev_hash="0" * 64, proposer="genesis",
                 transactions=[], timestamp=0.0,
                 consensus={"type": "genesis"})
