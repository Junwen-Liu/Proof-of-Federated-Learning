"""Chain state machine: validation, fork choice, access-policy state, persistence."""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Optional

from ..crypto import verify_obj_signature
from .block import Block, genesis_block
from .transactions import (Transaction, TX_GRANT, TX_REVOKE, TX_CREDIT,
                           TX_CREDIT_SPEND, TX_MODEL_UPDATE)


class Blockchain:
    """Single-chain state with pluggable consensus validation.

    `consensus_validator(block, chain) -> bool` is injected by the consensus
    engine; the chain enforces structural rules (linkage, signatures, tx
    validity) itself.
    """

    def __init__(self, consensus_validator: Optional[Callable] = None,
                 storage_path: Optional[str] = None):
        self.blocks: list[Block] = [genesis_block()]
        self.consensus_validator = consensus_validator
        self.storage_path = storage_path
        # Derived state
        self.active_grants: dict[str, dict] = {}   # grant_tx_id -> grant payload
        self.credits: dict[str, dict] = {}         # credit_id -> credit record
        self.spent_credits: set[str] = set()
        self.confirmed_tx_ids: set[str] = set()
        self.model_updates: list[dict] = []

    # ------------------------------------------------------------------ #
    @property
    def head(self) -> Block:
        return self.blocks[-1]

    @property
    def height(self) -> int:
        return self.head.index

    def structural_valid(self, block: Block) -> tuple[bool, str]:
        head = self.head
        if block.index != head.index + 1:
            return False, f"bad index {block.index} (head {head.index})"
        if block.prev_hash != head.block_hash:
            return False, "prev_hash mismatch"
        if block.proposer != "genesis":
            if not block.proposer_signature:
                return False, "unsigned block"
            if not verify_obj_signature(block.proposer_pubkey, block.header(),
                                        block.proposer_signature):
                return False, "bad proposer signature"
        seen_tx_ids: set[str] = set()
        pending_grants: dict[str, dict] = {}
        pending_credits: set[str] = set()
        pending_spent: set[str] = set()
        for tx in block.transactions:
            if not tx.verify():
                return False, f"invalid tx {tx.tx_id[:12]}"
            if tx.tx_type == TX_CREDIT:
                cid = tx.payload.get("credit_id")
                if not cid or cid in self.credits or cid in pending_credits:
                    return False, f"duplicate credit {cid}"
                pending_credits.add(cid)
            elif tx.tx_type == TX_CREDIT_SPEND:
                cid = tx.payload.get("credit_id")
                if cid in self.spent_credits or cid in pending_spent:
                    return False, f"credit {cid} already spent"
                pending_spent.add(cid)
            if tx.tx_id in self.confirmed_tx_ids or tx.tx_id in seen_tx_ids:
                return False, f"duplicate tx {tx.tx_id[:12]}"
            seen_tx_ids.add(tx.tx_id)
            if tx.tx_type == TX_GRANT:
                pending_grants[tx.tx_id] = {
                    **tx.payload, "granted_at": tx.timestamp,
                    "patient": tx.sender,
                }
            elif tx.tx_type == TX_REVOKE:
                gid = tx.payload.get("grant_tx_id")
                grant = self.active_grants.get(gid) or pending_grants.get(gid)
                if grant is None:
                    return False, f"unknown grant {gid}"
                if tx.sender != grant["patient"]:
                    return False, f"unauthorized revoke for grant {gid}"
        return True, "ok"

    def add_block(self, block: Block) -> tuple[bool, str]:
        ok, reason = self.structural_valid(block)
        if not ok:
            return False, reason
        if self.consensus_validator is not None:
            if not self.consensus_validator(block, self):
                return False, "consensus validation failed"
        self.blocks.append(block)
        self._apply_state(block)
        if self.storage_path:
            self._persist(block)
        return True, "ok"

    def _apply_state(self, block: Block) -> None:
        for tx in block.transactions:
            self.confirmed_tx_ids.add(tx.tx_id)
            if tx.tx_type == TX_GRANT:
                self.active_grants[tx.tx_id] = {**tx.payload,
                                                "granted_at": tx.timestamp,
                                                "patient": tx.sender}
            elif tx.tx_type == TX_REVOKE:
                self.active_grants.pop(tx.payload.get("grant_tx_id"), None)
            elif tx.tx_type == TX_CREDIT:
                self.credits[tx.payload["credit_id"]] = {**tx.payload,
                                                         "owner": tx.sender}
            elif tx.tx_type == TX_CREDIT_SPEND:
                self.spent_credits.add(tx.payload["credit_id"])
            elif tx.tx_type == TX_MODEL_UPDATE:
                self.model_updates.append({
                    **tx.payload, "tx_id": tx.tx_id,
                    "sender": tx.sender, "height": block.index,
                })

    # ------------------------------------------------------------------ #
    def has_access(self, patient_id: str, hospital: str,
                   scope: Optional[str] = None,
                   now: Optional[float] = None) -> bool:
        """Fine-grained cross-hospital access check derived from chain state."""
        now = now if now is not None else time.time()
        for g in self.active_grants.values():
            if (g["patient_id"] == patient_id and g["grantee"] == hospital
                    and g["granted_at"] + g["ttl"] > now):
                if scope is None or g.get("scope") in (scope, "*", "all"):
                    return True
        return False

    # ------------------------------------------------------------------ #
    def _persist(self, block: Block) -> None:
        os.makedirs(os.path.dirname(self.storage_path) or ".", exist_ok=True)
        with open(self.storage_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(block.to_dict()) + "\n")
            f.flush()

    @classmethod
    def load(cls, storage_path: str, consensus_validator=None) -> "Blockchain":
        chain = cls(consensus_validator=consensus_validator,
                    storage_path=storage_path)
        if os.path.exists(storage_path):
            with open(storage_path, encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        # Crash during append can leave a truncated trailing line.
                        continue
                    block = Block.from_dict(data)
                    if block.index == 0 or block.index != chain.height + 1:
                        continue
                    chain.blocks.append(block)
                    chain._apply_state(block)
        return chain

    def replace_if_longer(self, other_blocks: list[Block]) -> bool:
        """Longest-valid-chain fork choice (used by PoW/PoS arms; the PoFL-BFT
        arm finalizes instantly and never forks)."""
        if len(other_blocks) <= len(self.blocks):
            return False
        candidate = Blockchain(consensus_validator=self.consensus_validator)
        for b in other_blocks[1:]:
            ok, _ = candidate.add_block(b)
            if not ok:
                return False
        self.blocks = candidate.blocks
        self.active_grants = candidate.active_grants
        self.credits = candidate.credits
        self.spent_credits = candidate.spent_credits
        self.confirmed_tx_ids = candidate.confirmed_tx_ids
        self.model_updates = candidate.model_updates
        return True
