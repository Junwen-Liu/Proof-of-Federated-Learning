"""Proof-of-Federated-Learning consensus (this project's contribution).

Design (see docs/BRAINSTORM.md §3.1–3.2):

- Useful-work METERING, not lottery: verified federated-learning compute
  credits (TX_CREDIT, carrying a Merkle root over training checkpoints and a
  workload descriptor) grant on-chain write quota. No hash grinding anywhere.
- Proposer election: credit-weighted deterministic rotation, seeded by the
  previous block hash — energy cost ~0 beyond the useful training itself.
- Every proposed block must SPEND one unspent credit owned by the proposer
  (TX_CREDIT_SPEND, "pay-before-use", one-time use enforced by chain state).
- Finality: PBFT-style commit certificate from the hospital-consortium
  committee (2f+1 signatures) — instant deterministic finality, no forks.
- Credit verification (spot-check replay of training segments) is delegated
  to an injected `proof_verifier` so this module stays torch-free; see
  pofl.fl.proof for the real verifier.
"""
from __future__ import annotations

import uuid
from typing import Callable, Optional

from ..chain.block import Block
from ..chain.blockchain import Blockchain
from ..chain.transactions import (Transaction, TX_CREDIT, TX_CREDIT_SPEND)
from ..crypto import sha256, verify_obj_signature
from .base import ConsensusEngine


class ProofOfFederatedLearning(ConsensusEngine):
    name = "pofl"

    def __init__(self, validators: list[str],
                 pubkeys: Optional[dict[str, str]] = None,
                 proof_verifier: Optional[Callable[[dict], bool]] = None,
                 require_finality: bool = True):
        self.validators = sorted(validators)
        self.pubkeys = pubkeys or {}
        self.proof_verifier = proof_verifier
        self.require_finality = require_finality

    # --------------------------- credits ------------------------------ #
    @staticmethod
    def make_credit_tx(keypair, proof_root: str, workload: dict,
                       verifier_sigs: Optional[dict[str, str]] = None) -> Transaction:
        """Register a verified compute credit on chain.

        workload: {"m_variants": int, "k_folds": int, "steps": int,
                   "dataset_size": int, "score": float}
        verifier_sigs: attestations from spot-check verifiers.
        """
        return Transaction(TX_CREDIT, keypair.address, {
            "credit_id": uuid.uuid4().hex,
            "proof_root": proof_root,
            "workload": workload,
            "verifier_sigs": verifier_sigs or {},
        }).sign(keypair)

    @staticmethod
    def make_spend_tx(keypair, credit_id: str) -> Transaction:
        return Transaction(TX_CREDIT_SPEND, keypair.address,
                           {"credit_id": credit_id}).sign(keypair)

    def unspent_credits(self, chain: Blockchain, owner: str) -> list[dict]:
        return [c for cid, c in chain.credits.items()
                if c["owner"] == owner and cid not in chain.spent_credits]

    def credit_weight(self, chain: Blockchain, addr: str) -> float:
        """Write quota = sum of verified workload scores of unspent credits."""
        return sum(c["workload"].get("score", 1.0)
                   for c in self.unspent_credits(chain, addr))

    # --------------------------- election ------------------------------ #
    def is_bootstrap(self, chain: Blockchain) -> bool:
        """True when no validator holds an unspent credit: the chain can only
        advance by registering new useful work (bootstrap block)."""
        return all(self.credit_weight(chain, v) <= 0 for v in self.validators)

    def _bootstrap_proposer(self, height: int) -> str:
        return self.validators[height % len(self.validators)]

    def select_proposer(self, chain: Blockchain,
                        validators: Optional[list[str]] = None) -> Optional[str]:
        validators = sorted(validators or self.validators)
        weights = {v: self.credit_weight(chain, v) for v in validators}
        eligible = {v: w for v, w in weights.items() if w > 0}
        if not eligible:
            # bootstrap: round-robin proposer may register fresh credits
            return self._bootstrap_proposer(chain.height + 1)
        seed = int(sha256(f"{chain.head.block_hash}:{chain.height + 1}"
                          .encode()), 16)
        total = sum(eligible.values())
        point = (seed % 10 ** 12) / 10 ** 12 * total
        acc = 0.0
        for v in sorted(eligible):
            acc += eligible[v]
            if point < acc:
                return v
        return sorted(eligible)[-1]

    # --------------------------- propose ------------------------------- #
    def propose(self, chain: Blockchain, txs: list[Transaction],
                keypair) -> Optional[Block]:
        if self.select_proposer(chain) != keypair.address:
            return None
        if self.is_bootstrap(chain):
            # bootstrap block: no credit to spend; must register new credits
            credit_txs = [t for t in txs if t.tx_type == TX_CREDIT]
            if not credit_txs:
                return None
            block = Block(index=chain.height + 1,
                          prev_hash=chain.head.block_hash,
                          proposer=keypair.address, transactions=list(txs),
                          consensus={"type": self.name, "bootstrap": True,
                                     "commit_sigs": {}})
            return block.sign(keypair)
        credits = self.unspent_credits(chain, keypair.address)
        if not credits:
            return None
        credit = credits[0]
        spend = self.make_spend_tx(keypair, credit["credit_id"])
        block = Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                      proposer=keypair.address,
                      transactions=list(txs) + [spend],
                      consensus={"type": self.name,
                                 "credit_id": credit["credit_id"],
                                 "proof_root": credit["proof_root"],
                                 "commit_sigs": {}})
        return block.sign(keypair)

    # --------------------------- finality ------------------------------ #
    @property
    def f(self) -> int:
        return (len(self.validators) - 1) // 3

    @property
    def quorum(self) -> int:
        return 2 * self.f + 1

    @staticmethod
    def commit_payload(block: Block) -> dict:
        return {"phase": "pofl-commit", "index": block.index,
                "prev_hash": block.prev_hash, "tx_root": block.tx_root}

    def gather_commits(self, block: Block, keypairs: list) -> Block:
        payload = self.commit_payload(block)
        sigs = {}
        for kp in keypairs:
            sigs[kp.address] = kp.sign_obj(payload)
            self.pubkeys.setdefault(kp.address, kp.public_pem)
        block.consensus["commit_sigs"] = sigs
        return block

    # --------------------------- validate ------------------------------ #
    def validate_credit_tx(self, tx: Transaction) -> bool:
        """Full credit validation, including (optionally) spot-check replay."""
        if tx.tx_type != TX_CREDIT or not tx.verify():
            return False
        p = tx.payload
        if not p.get("proof_root") or "workload" not in p:
            return False
        if self.proof_verifier is not None:
            return self.proof_verifier(p)
        return True

    def validate(self, block: Block, chain: Blockchain) -> bool:
        c = block.consensus
        if c.get("type") != self.name:
            return False
        # 1. proposer must be the elected one
        if block.proposer != self.select_proposer(chain):
            return False
        # bootstrap path: no credits exist chain-wide; the block must
        # register at least one valid new credit and spend none
        if self.is_bootstrap(chain):
            if c.get("bootstrap") is not True:
                return False
            credit_txs = [t for t in block.transactions
                          if t.tx_type == TX_CREDIT]
            if not credit_txs:
                return False
            if any(t.tx_type == TX_CREDIT_SPEND for t in block.transactions):
                return False
            if not all(self.validate_credit_tx(t) for t in credit_txs):
                return False
            return self._check_finality(block, c)
        # 2. block must spend exactly one unspent credit owned by proposer
        spends = [t for t in block.transactions if t.tx_type == TX_CREDIT_SPEND]
        if len(spends) != 1:
            return False
        cid = spends[0].payload["credit_id"]
        if cid != c.get("credit_id") or cid in chain.spent_credits:
            return False
        credit = chain.credits.get(cid)
        if credit is None or credit["owner"] != block.proposer:
            return False
        # 3. any new credits registered in this block must verify
        for tx in block.transactions:
            if tx.tx_type == TX_CREDIT and not self.validate_credit_tx(tx):
                return False
        # 4. committee finality certificate
        return self._check_finality(block, c)

    def _check_finality(self, block: Block, c: dict) -> bool:
        if not self.require_finality:
            return True
        payload = self.commit_payload(block)
        valid = sum(
            1 for addr, sig in c.get("commit_sigs", {}).items()
            if addr in self.validators and addr in self.pubkeys
            and verify_obj_signature(self.pubkeys[addr], payload, sig))
        return valid >= self.quorum
