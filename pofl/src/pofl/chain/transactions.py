"""Transaction model.

Medical access-control transactions are first-class citizens: the chain's
purpose is patient-centric cross-hospital authorization and audit. Raw
medical data never goes on chain — only content hashes / pointers (off-chain
storage), policies, compute credits, and model provenance records.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any

from ..crypto import hash_obj, verify_obj_signature

# Transaction types
TX_DATA = "DATA"                    # generic payload pointer (off-chain hash)
TX_GRANT = "GRANT"                  # patient grants hospital access (scope, ttl)
TX_REVOKE = "REVOKE"                # patient revokes a grant
TX_ACCESS_LOG = "ACCESS_LOG"        # audited record access event
TX_MODEL_UPDATE = "MODEL_UPDATE"    # FL round: global model hash (provenance)
TX_CREDIT = "CREDIT"                # verified compute-credit registration
TX_CREDIT_SPEND = "CREDIT_SPEND"    # credit consumed to buy on-chain quota

VALID_TYPES = {TX_DATA, TX_GRANT, TX_REVOKE, TX_ACCESS_LOG,
               TX_MODEL_UPDATE, TX_CREDIT, TX_CREDIT_SPEND}


@dataclass
class Transaction:
    tx_type: str
    sender: str                      # node address
    payload: dict[str, Any]          # type-specific fields
    timestamp: float = field(default_factory=time.time)
    sender_pubkey: str = ""
    signature: str = ""

    def signing_body(self) -> dict:
        return {
            "tx_type": self.tx_type,
            "sender": self.sender,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }

    @property
    def tx_id(self) -> str:
        return hash_obj(self.signing_body())

    def sign(self, keypair) -> "Transaction":
        self.sender_pubkey = keypair.public_pem
        self.signature = keypair.sign_obj(self.signing_body())
        return self

    def verify(self) -> bool:
        if self.tx_type not in VALID_TYPES:
            return False
        if not self.signature or not self.sender_pubkey:
            return False
        return verify_obj_signature(self.sender_pubkey, self.signing_body(),
                                    self.signature)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Transaction":
        return cls(**d)


def make_grant(keypair, patient_id: str, grantee_hospital: str,
               scope: str = "history", ttl_seconds: int = 30 * 86400) -> Transaction:
    return Transaction(TX_GRANT, keypair.address, {
        "patient_id": patient_id,
        "grantee": grantee_hospital,
        "scope": scope,
        "ttl": ttl_seconds,
    }).sign(keypair)


def make_revoke(keypair, patient_id: str, grantee_hospital: str,
                grant_tx_id: str) -> Transaction:
    return Transaction(TX_REVOKE, keypair.address, {
        "patient_id": patient_id,
        "grantee": grantee_hospital,
        "grant_tx_id": grant_tx_id,
    }).sign(keypair)


def make_data(keypair, record_hash: str, size_bytes: int,
              storage_uri: str = "") -> Transaction:
    return Transaction(TX_DATA, keypair.address, {
        "record_hash": record_hash,
        "size_bytes": size_bytes,
        "storage_uri": storage_uri,
    }).sign(keypair)


def make_model_update(keypair, round_num: int, model_hash: str,
                      metrics: dict, credit_id: str = "",
                      proof_root: str = "") -> Transaction:
    return Transaction(TX_MODEL_UPDATE, keypair.address, {
        "round": round_num,
        "model_hash": model_hash,
        "metrics": metrics,
        "credit_id": credit_id,
        "proof_root": proof_root,
    }).sign(keypair)
