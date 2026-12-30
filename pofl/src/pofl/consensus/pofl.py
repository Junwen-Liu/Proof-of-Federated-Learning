"""Proof-of-Federated-Learning consensus (this project's contribution).

Design overview:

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
                 require_finality: bool = True,
                 require_attestations: bool = False,
                 verifier_quorum: Optional[int] = None,
                 require_two_phase: bool = False):
        self.validators = sorted(validators)
        self.pubkeys = pubkeys or {}
        self.proof_verifier = proof_verifier
        self.require_finality = require_finality
        self.require_attestations = require_attestations
        self.verifier_quorum = verifier_quorum
        self.require_two_phase = require_two_phase

    # --------------------------- credits ------------------------------ #
    @staticmethod
    def credit_attestation_payload(proof_root: str, workload: dict,
                                   owner: str) -> dict:
        return {
            "phase": "pofl-credit-attest",
            "proof_root": proof_root,
            "workload": workload,
            "owner": owner,
        }

    @staticmethod
    def attest_credit(keypair, proof_root: str, workload: dict,
                      owner: str) -> str:
        return keypair.sign_obj(
            ProofOfFederatedLearning.credit_attestation_payload(
                proof_root, workload, owner))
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
    def _eligible_holders(self, chain: Blockchain,
                          validators: Optional[list[str]] = None) -> dict[str, float]:
        vals = sorted(validators or self.validators)
        weights = {v: self.credit_weight(chain, v) for v in vals}
        return {v: w for v, w in weights.items() if w > 0}

    def is_bootstrap(self, chain: Blockchain) -> bool:
        """True when no validator holds an unspent credit: the chain can only
        advance by registering new useful work (bootstrap block)."""
        return len(self._eligible_holders(chain)) == 0

    def _emergency_bootstrap(self, chain: Blockchain, attempt: int = 0) -> bool:
        holders = self._eligible_holders(chain)
        return len(holders) == 0 or attempt >= len(holders)

    def _bootstrap_proposer(self, height: int) -> str:
        return self.validators[height % len(self.validators)]

    def select_proposer(self, chain: Blockchain,
                        validators: Optional[list[str]] = None,
                        attempt: int = 0) -> Optional[str]:
        """Deterministic proposer for the next height.

        attempt 0 is the credit-weighted draw. attempt k>0 is the pacemaker
        fallback (HotStuff-style): if the elected proposer is unresponsive,
        after k timeouts the k-th credit-holding validator in a
        head-hash-seeded rotation may propose instead — restoring liveness
        under crash faults without giving un-credited nodes write access.
        Once all existing credit holders are exhausted (attempt >= |holders|),
        committee bootstrap rotation permits registering fresh attested work.
        """
        eligible = self._eligible_holders(chain, validators)
        holders = sorted(eligible)
        if not eligible or attempt >= len(holders):
            # bootstrap / emergency recovery: round-robin proposer registers fresh credits
            cand = self._bootstrap_proposer(chain.height + 1 + attempt)
            if (len(holders) == 1 and cand == holders[0]
                    and len(self.validators) > 1):
                cand = self._bootstrap_proposer(chain.height + 2 + attempt)
            return cand
        seed = int(sha256(f"{chain.head.block_hash}:{chain.height + 1}"
                          .encode()), 16)
        total = sum(eligible.values())
        point = (seed % 10 ** 12) / 10 ** 12 * total
        acc = 0.0
        primary = holders[-1]
        for v in holders:
            acc += eligible[v]
            if point < acc:
                primary = v
                break
        if attempt == 0:
            return primary
        # fallback rotation over the OTHER credit holders (never repeats
        # the unresponsive primary), seeded for cross-node determinism
        others = [holders[(seed + i) % len(holders)]
                  for i in range(len(holders))]
        others = [v for v in dict.fromkeys(others) if v != primary]
        return others[(attempt - 1) % len(others)]

    # --------------------------- propose ------------------------------- #
    def propose(self, chain: Blockchain, txs: list[Transaction],
                keypair, attempt: int = 0) -> Optional[Block]:
        if self.select_proposer(chain, attempt=attempt) != keypair.address:
            return None
        if self._emergency_bootstrap(chain, attempt):
            # bootstrap block: strictly TX_CREDIT registrations only (never TX_DATA)
            credit_txs = [t for t in txs if t.tx_type == TX_CREDIT]
            if not credit_txs:
                return None
            block = Block(index=chain.height + 1,
                          prev_hash=chain.head.block_hash,
                          proposer=keypair.address, transactions=credit_txs,
                          consensus={"type": self.name, "bootstrap": True,
                                     "attempt": attempt,
                                     "prepare_sigs": {}, "commit_sigs": {}})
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
                                 "attempt": attempt,
                                 "prepare_sigs": {}, "commit_sigs": {}})
        return block.sign(keypair)

    # --------------------------- finality ------------------------------ #
    @property
    def f(self) -> int:
        return (len(self.validators) - 1) // 3

    @property
    def quorum(self) -> int:
        # n - f equals 2f + 1 for n = 3f + 1 and guarantees >= f + 1 quorum
        # intersection for arbitrary committee sizes n >= 3f + 1.
        return len(self.validators) - self.f

    @staticmethod
    def prepare_payload(block: Block) -> dict:
        return {"phase": "pofl-prepare", "index": block.index,
                "prev_hash": block.prev_hash, "tx_root": block.tx_root,
                "attempt": int(block.consensus.get("attempt", 0))}

    @staticmethod
    def commit_payload(block: Block) -> dict:
        return {"phase": "pofl-commit", "index": block.index,
                "prev_hash": block.prev_hash, "tx_root": block.tx_root,
                "attempt": int(block.consensus.get("attempt", 0))}

    def gather_prepares(self, block: Block, keypairs: list) -> Block:
        payload = self.prepare_payload(block)
        sigs = {}
        for kp in keypairs:
            sigs[kp.address] = kp.sign_obj(payload)
            self.pubkeys.setdefault(kp.address, kp.public_pem)
        block.consensus["prepare_sigs"] = sigs
        return block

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
        """Full credit validation: signature, structural payload, optional
        committee verifier attestations, and optional local proof_verifier."""
        if tx.tx_type != TX_CREDIT or not tx.verify():
            return False
        p = tx.payload
        if not p.get("proof_root") or not isinstance(p.get("workload"), dict):
            return False
        if self.require_attestations:
            req_q = (self.verifier_quorum if self.verifier_quorum is not None
                     else self.f + 1)
            sigs = p.get("verifier_sigs")
            if not isinstance(sigs, dict):
                return False
            payload = self.credit_attestation_payload(
                p["proof_root"], p["workload"], tx.sender)
            valid_attesters = set()
            for addr, sig in sigs.items():
                if addr not in self.validators or addr not in self.pubkeys:
                    continue
                if len(self.validators) > 1 and addr == tx.sender:
                    continue
                if verify_obj_signature(self.pubkeys[addr], payload, sig):
                    valid_attesters.add(addr)
            if len(valid_attesters) < req_q:
                return False
        if self.proof_verifier is not None:
            return bool(self.proof_verifier(p))
        return True

    def validate_proposal(self, block: Block, chain: Blockchain) -> bool:
        """Validate proposer eligibility, credit spend, and credit txs before voting."""
        c = block.consensus
        if c.get("type") != self.name:
            return False
        attempt = int(c.get("attempt", 0))
        if not 0 <= attempt <= len(self.validators):
            return False
        if block.proposer != self.select_proposer(chain, attempt=attempt):
            return False
        if self._emergency_bootstrap(chain, attempt):
            if c.get("bootstrap") is not True or not block.transactions:
                return False
            return all(
                t.tx_type == TX_CREDIT and self.validate_credit_tx(t)
                for t in block.transactions
            )
        spends = [t for t in block.transactions if t.tx_type == TX_CREDIT_SPEND]
        if len(spends) != 1:
            return False
        cid = spends[0].payload.get("credit_id")
        if cid != c.get("credit_id") or cid in chain.spent_credits:
            return False
        credit = chain.credits.get(cid)
        if (credit is None or credit["owner"] != block.proposer
                or spends[0].sender != block.proposer):
            return False
        for tx in block.transactions:
            if tx.tx_type == TX_CREDIT and not self.validate_credit_tx(tx):
                return False
        return True

    def validate(self, block: Block, chain: Blockchain) -> bool:
        if not self.validate_proposal(block, chain):
            return False
        return self._check_finality(block, block.consensus)

    def _count_valid_sigs(self, payload: dict, sig_map: object) -> int:
        if not isinstance(sig_map, dict):
            return 0
        valid = 0
        for addr, sig in sig_map.items():
            if (addr in self.validators and addr in self.pubkeys
                    and verify_obj_signature(self.pubkeys[addr], payload, sig)):
                valid += 1
        return valid

    def _check_finality(self, block: Block, c: dict) -> bool:
        if not self.require_finality:
            return True
        if self.require_two_phase or bool(c.get("prepare_sigs")):
            if self._count_valid_sigs(
                    self.prepare_payload(block),
                    c.get("prepare_sigs")) < self.quorum:
                return False
        return self._count_valid_sigs(
            self.commit_payload(block), c.get("commit_sigs")) >= self.quorum
