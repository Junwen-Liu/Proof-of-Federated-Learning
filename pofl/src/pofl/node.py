"""Full validator node: blockchain validator + (optionally) FL participant.

Round-based engines (pos, pbft, pofl) follow a propose -> commit-vote ->
finalize flow; PoW mines in chunks so incoming blocks can preempt mining.

Config-driven so the same code runs N processes on localhost or 4 physical
hosts (x86 NVIDIA RTX PRO 4000 Blackwell workstation [CPU fallback under
PyTorch 2.4.0 in locked E6/E7] + 3x aarch64 DGX Spark GB10) — see configs/*.yaml
and scripts/launch_local_cluster.sh / scripts/deploy_spark.sh.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Callable, Optional

from .chain import Block, Blockchain, Mempool, Transaction
from .chain.transactions import TX_CREDIT
from .consensus.base import ConsensusEngine
from .consensus.pofl import ProofOfFederatedLearning
from .consensus.pow import ProofOfWork
from .crypto import KeyPair, hash_obj, sha256, verify_obj_signature
from .net.p2p import P2PNode

log = logging.getLogger("pofl.node")


class VoteStore:
    """Durable per-node BFT vote & lock state preventing double-voting."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.prepared: dict[str, str] = {}
        self.locked: dict[str, dict] = {}
        self.committed: dict[str, str] = {}
        if self.path and os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            self.prepared = dict(data.get("prepared", {}))
            self.locked = dict(data.get("locked", {}))
            self.committed = dict(data.get("committed", {}))

    def _save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = f"{self.path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({
                "prepared": self.prepared,
                "locked": self.locked,
                "committed": self.committed,
            }, f)
        try:
            for attempt in range(5):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.01)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    def can_prepare(self, height: int, attempt: int, block_hash: str) -> bool:
        key = f"{height}:{attempt}"
        if key in self.prepared and self.prepared[key] != block_hash:
            return False
        lock = self.locked.get(str(height))
        if lock is not None and lock["block_hash"] != block_hash:
            return False
        return True

    def record_prepare(self, height: int, attempt: int,
                       block_hash: str) -> bool:
        if not self.can_prepare(height, attempt, block_hash):
            return False
        key = f"{height}:{attempt}"
        if self.prepared.get(key) != block_hash:
            self.prepared[key] = block_hash
            self._save()
        return True

    def record_lock(self, height: int, attempt: int, block_hash: str) -> bool:
        hkey = str(height)
        lock = self.locked.get(hkey)
        if lock is not None and lock["block_hash"] != block_hash:
            return False
        if lock is None or attempt > lock["attempt"]:
            self.locked[hkey] = {"attempt": attempt, "block_hash": block_hash}
            self._save()
        return True

    def can_commit(self, height: int, attempt: int, block_hash: str) -> bool:
        lock = self.locked.get(str(height))
        if lock is None or lock["block_hash"] != block_hash:
            return False
        key = f"{height}:{attempt}"
        if key in self.committed and self.committed[key] != block_hash:
            return False
        return True

    def record_commit(self, height: int, attempt: int,
                      block_hash: str) -> bool:
        if not self.can_commit(height, attempt, block_hash):
            return False
        key = f"{height}:{attempt}"
        if self.committed.get(key) != block_hash:
            self.committed[key] = block_hash
            self._save()
        return True


class ValidatorNode:
    def __init__(self, node_id: str, keypair: KeyPair, host: str, port: int,
                 peers: list[tuple[str, int]], engine: ConsensusEngine,
                 block_interval: float = 1.0, max_txs_per_block: int = 500,
                 storage_path: Optional[str] = None,
                 canary_verifier: Optional[Callable[[dict], bool]] = None,
                 event_log_path: Optional[str] = None):
        self.node_id = node_id
        self.keypair = keypair
        self.engine = engine
        self.chain = (
            Blockchain.load(storage_path, consensus_validator=engine.validate)
            if storage_path and os.path.exists(storage_path)
            else Blockchain(consensus_validator=engine.validate,
                            storage_path=storage_path)
        )
        vote_path = f"{storage_path}.votes.json" if storage_path else None
        self.vote_store = VoteStore(vote_path)
        self.mempool = Mempool()
        self.p2p = P2PNode(node_id, host, port, peers)
        self.block_interval = block_interval
        self.max_txs = max_txs_per_block
        self.canary_verifier = canary_verifier
        self.event_log_path = event_log_path
        self._running = False
        self._proposals: dict[str, Block] = {}
        self._pending_prepares: dict[str, dict[str, str]] = {}
        self._pending_commits: dict[str, dict[str, str]] = {}
        self._pending_attestations: dict[str, dict[str, str]] = {}
        self._bg_tasks: set[asyncio.Task] = set()
        self._my_attests: dict[str, str] = {}
        self._locked_certs: dict[int, Block] = {}
        self._prepared_blocks: dict[tuple[int, int], Block] = {}
        self.stats = {"blocks_proposed": 0, "blocks_accepted": 0,
                      "txs_confirmed": 0, "votes_cast": 0}
        self._last_block_at = time.monotonic()
        self.proposer_timeout = max(4.0, 3 * block_interval)

        self.p2p.on("tx", self._on_tx)
        self.p2p.on("block", self._on_block)
        self.p2p.on("propose", self._on_propose)
        self.p2p.on("prepare_vote", self._on_prepare_vote)
        self.p2p.on("prepare_cert", self._on_prepare_cert)
        self.p2p.on("commit_vote", self._on_commit_vote)
        self.p2p.on("credit_req", self._on_credit_req)
        self.p2p.on("credit_attest", self._on_credit_attest)
        self.p2p.on("get_chain", self._on_get_chain)
        self.p2p.on("chain_blocks", self._on_chain_blocks)

    def _log_event(self, event: str, **fields) -> None:
        if not self.event_log_path:
            return
        os.makedirs(os.path.dirname(self.event_log_path) or ".", exist_ok=True)
        rec = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "mono": round(time.monotonic(), 6),
            "node_id": self.node_id,
            "event": event,
            **fields,
        }
        with open(self.event_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    # ------------------------------ handlers --------------------------- #
    async def _on_tx(self, msg: dict) -> None:
        # flood novel transactions to peers; confirmed + mempool dedup breaks loops
        tx = Transaction.from_dict(msg["tx"])
        if tx.tx_id in self.chain.confirmed_tx_ids:
            return
        if (tx.tx_type == TX_CREDIT
                and hasattr(self.engine, "validate_credit_tx")
                and not self.engine.validate_credit_tx(tx)):
            self._log_event("CREDIT_REJECTED", reason="invalid_credit_tx",
                            tx_id=tx.tx_id, owner=tx.sender)
            return
        if self.mempool.add(tx):
            await self.p2p.broadcast({"type": "tx", "tx": msg["tx"]})

    def _clear_committed_height(self, height: int) -> None:
        self._locked_certs.pop(height, None)
        for k in [k for k in self._prepared_blocks if k[0] <= height]:
            self._prepared_blocks.pop(k, None)

    async def _on_block(self, msg: dict) -> None:
        block = Block.from_dict(msg["block"])
        ok, reason = self.chain.add_block(block)
        if ok:
            self.stats["blocks_accepted"] += 1
            self.stats["txs_confirmed"] += len(block.transactions)
            self.mempool.remove_confirmed(block.transactions)
            self._last_block_at = time.monotonic()
            self._clear_committed_height(block.index)
            self._log_event("BLOCK_FINALIZED", role="peer",
                            height=block.index, block_hash=block.block_hash,
                            n_txs=len(block.transactions))
        elif block.index > self.chain.height + 1:
            log.info("%s behind (got %d, at %d) -> requesting sync",
                     self.node_id, block.index, self.chain.height)
            await self.p2p.broadcast({"type": "get_chain",
                                      "from_height": self.chain.height + 1})
        else:
            log.debug("%s rejected block %d: %s", self.node_id, block.index,
                      reason)

    async def _on_get_chain(self, msg: dict) -> None:
        start = max(1, int(msg.get("from_height", 1)))
        blocks = [b.to_dict() for b in self.chain.blocks[start:]]
        if blocks:
            await self.p2p.broadcast({"type": "chain_blocks",
                                      "blocks": blocks})

    async def _on_chain_blocks(self, msg: dict) -> None:
        caught_up = False
        for bd in msg["blocks"]:
            block = Block.from_dict(bd)
            if block.index != self.chain.height + 1:
                continue
            ok, _ = self.chain.add_block(block)
            if ok:
                caught_up = True
                self.stats["blocks_accepted"] += 1
                self.stats["txs_confirmed"] += len(block.transactions)
                self.mempool.remove_confirmed(block.transactions)
                self._last_block_at = time.monotonic()
                self._clear_committed_height(block.index)
                self._log_event("BLOCK_FINALIZED", role="sync",
                                height=block.index, block_hash=block.block_hash,
                                n_txs=len(block.transactions))
        if caught_up:
            self._log_event("SYNC_CAUGHT_UP", height=self.chain.height)

    @staticmethod
    def _block_attempt(block: Block) -> int:
        c = block.consensus
        return int(c.get("attempt", c.get("view", 0)))

    def _valid_proposal(self, block: Block) -> bool:
        ok, _ = self.chain.structural_valid(block)
        if not ok:
            return False
        if hasattr(self.engine, "validate_proposal"):
            return bool(self.engine.validate_proposal(block, self.chain))
        return True

    def _register_validator_pubkey(self, addr: str, pubkey: str) -> bool:
        validators = getattr(self.engine, "validators", None)
        if validators is not None and addr not in validators:
            return False
        if not pubkey or sha256(pubkey.encode())[:40] != addr:
            return False
        pubkeys = getattr(self.engine, "pubkeys", None)
        if isinstance(pubkeys, dict):
            existing = pubkeys.get(addr)
            if existing is not None and existing != pubkey:
                return False
            pubkeys.setdefault(addr, pubkey)
        return True

    def _valid_votes(self, payload: dict, sig_map: dict[str, str]) -> dict[str, str]:
        validators = getattr(self.engine, "validators", None)
        pubkeys = getattr(self.engine, "pubkeys", {})
        out: dict[str, str] = {}
        for addr, sig in sig_map.items():
            if validators is not None and addr not in validators:
                continue
            pub = pubkeys.get(addr)
            if pub and verify_obj_signature(pub, payload, sig):
                out[addr] = sig
        return out

    async def _on_propose(self, msg: dict) -> None:
        """2-phase BFT phase 1: validate proposal & vote prepare if unlocked."""
        block = Block.from_dict(msg["block"])
        if not self._valid_proposal(block):
            return
        bh = block.block_hash
        attempt = self._block_attempt(block)
        if not self.vote_store.record_prepare(block.index, attempt, bh):
            return
        self._proposals[bh] = block
        payload = (self.engine.prepare_payload(block)
                   if hasattr(self.engine, "prepare_payload")
                   else self.engine.commit_payload(block))
        sig = self.keypair.sign_obj(payload)
        self._pending_prepares.setdefault(bh, {})[self.keypair.address] = sig
        self.stats["votes_cast"] += 1
        await self.p2p.broadcast({
            "type": "prepare_vote", "block_hash": bh,
            "addr": self.keypair.address, "pubkey": self.keypair.public_pem,
            "sig": sig})

    async def _on_prepare_vote(self, msg: dict) -> None:
        addr, pubkey = msg.get("addr", ""), msg.get("pubkey", "")
        if not self._register_validator_pubkey(addr, pubkey):
            return
        bh = msg["block_hash"]
        self._pending_prepares.setdefault(bh, {})[addr] = msg["sig"]

    async def _try_finalize_locked(self, block: Block, role: str = "peer") -> bool:
        if block.index != self.chain.height + 1:
            return False
        quorum = getattr(self.engine, "quorum", 1)
        comm_payload = self.engine.commit_payload(block)
        valid_comm = self._valid_votes(
            comm_payload, self._pending_commits.get(block.block_hash, {}))
        if len(valid_comm) < quorum:
            return False
        finalized_block = Block.from_dict(block.to_dict())
        finalized_block.consensus["commit_sigs"] = valid_comm
        ok, reason = self.chain.add_block(finalized_block)
        if not ok:
            log.debug("%s locked block %d finalize skipped: %s",
                      self.node_id, block.index, reason)
            return False
        if finalized_block.proposer == self.keypair.address:
            self.stats["blocks_proposed"] += 1
            stat_role = "proposer"
        else:
            self.stats["blocks_accepted"] += 1
            stat_role = role
        if finalized_block.proposer != self.keypair.address:
            self.stats["txs_confirmed"] += len(finalized_block.transactions)
        self._last_block_at = time.monotonic()
        self.mempool.remove_confirmed(finalized_block.transactions)
        self._clear_committed_height(finalized_block.index)
        self._log_event("BLOCK_FINALIZED", role=stat_role,
                        height=finalized_block.index,
                        block_hash=finalized_block.block_hash,
                        n_txs=len(finalized_block.transactions))
        await self.p2p.broadcast({"type": "block",
                                  "block": finalized_block.to_dict()})
        return True

    async def _on_prepare_cert(self, msg: dict) -> None:
        """2-phase BFT phase 2: verify prepare cert, lock height, vote commit."""
        block = Block.from_dict(msg["block"])
        if block.index <= self.chain.height:
            return
        if not self._valid_proposal(block):
            return
        bh = block.block_hash
        attempt = self._block_attempt(block)
        prepare_sigs = block.consensus.get("prepare_sigs", {})
        if hasattr(self.engine, "prepare_payload"):
            valid_prep = self._valid_votes(
                self.engine.prepare_payload(block), prepare_sigs)
        else:
            valid_prep = {}
        quorum = getattr(self.engine, "quorum", 1)
        if len(valid_prep) < quorum:
            return
        if not self.vote_store.record_lock(block.index, attempt, bh):
            return
        if not self.vote_store.record_commit(block.index, attempt, bh):
            return
        block.consensus["prepare_sigs"] = valid_prep
        self._proposals[bh] = block
        self._locked_certs[block.index] = block
        payload = self.engine.commit_payload(block)
        sig = self.keypair.sign_obj(payload)
        commits = self._pending_commits.setdefault(bh, {})
        if self.keypair.address not in commits:
            self.stats["votes_cast"] += 1
        commits[self.keypair.address] = sig
        await self.p2p.broadcast({
            "type": "commit_vote", "block_hash": bh,
            "addr": self.keypair.address, "pubkey": self.keypair.public_pem,
            "sig": sig})
        await self._try_finalize_locked(block, role="peer")

    async def _on_commit_vote(self, msg: dict) -> None:
        addr, pubkey = msg.get("addr", ""), msg.get("pubkey", "")
        if not self._register_validator_pubkey(addr, pubkey):
            return
        bh = msg["block_hash"]
        self._pending_commits.setdefault(bh, {})[addr] = msg["sig"]
        locked_b = self._locked_certs.get(self.chain.height + 1)
        if locked_b is not None and locked_b.block_hash == bh:
            await self._try_finalize_locked(locked_b, role="peer")

    @staticmethod
    def _attest_key(proof_root: str, workload: dict, owner: str) -> str:
        return hash_obj(ProofOfFederatedLearning.credit_attestation_payload(
            proof_root, workload, owner))

    async def _verify_and_attest_credit(self, msg: dict) -> None:
        proof_root = msg.get("proof_root", "")
        workload = msg.get("workload")
        owner = msg.get("owner", "")
        akey = self._attest_key(proof_root, workload, owner)
        cached_sig = self._my_attests.get(akey)
        if cached_sig is not None:
            await self.p2p.broadcast({
                "type": "credit_attest",
                "proof_root": proof_root,
                "workload": workload,
                "owner": owner,
                "addr": self.keypair.address,
                "pubkey": self.keypair.public_pem,
                "sig": cached_sig,
            })
            return
        loop = asyncio.get_running_loop()
        verdict = await loop.run_in_executor(None, self.canary_verifier, msg)
        if isinstance(verdict, tuple):
            ok = bool(verdict[0])
            meta = dict(verdict[1]) if len(verdict) > 1 and verdict[1] else {}
        else:
            ok, meta = bool(verdict), {}
        if not ok:
            self._log_event("CREDIT_REJECTED", proof_root=proof_root,
                            owner=owner, **meta)
            return
        sig = ProofOfFederatedLearning.attest_credit(
            self.keypair, proof_root, workload, owner)
        self._my_attests[akey] = sig
        self._log_event("CREDIT_ATTESTED", role="verifier",
                        proof_root=proof_root, owner=owner, **meta)
        await self.p2p.broadcast({
            "type": "credit_attest",
            "proof_root": proof_root,
            "workload": workload,
            "owner": owner,
            "addr": self.keypair.address,
            "pubkey": self.keypair.public_pem,
            "sig": sig,
        })

    async def _on_credit_req(self, msg: dict) -> None:
        proof_root = msg.get("proof_root", "")
        workload = msg.get("workload")
        owner = msg.get("owner", "")
        owner_pubkey = msg.get("owner_pubkey", "")
        if (not proof_root or not isinstance(workload, dict)
                or not owner or owner == self.keypair.address):
            return
        validators = getattr(self.engine, "validators", None)
        if validators is not None and owner not in validators:
            return
        if owner_pubkey and not self._register_validator_pubkey(owner, owner_pubkey):
            return
        if self.canary_verifier is None:
            return
        # Run replay in background so P2P _serve never stalls consensus votes.
        task = asyncio.create_task(self._verify_and_attest_credit(msg))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _on_credit_attest(self, msg: dict) -> None:
        proof_root = msg.get("proof_root", "")
        workload = msg.get("workload")
        owner = msg.get("owner", "")
        addr = msg.get("addr", "")
        pubkey = msg.get("pubkey", "")
        sig = msg.get("sig", "")
        if (not proof_root or not isinstance(workload, dict)
                or not owner or not sig or addr == owner):
            return
        if not self._register_validator_pubkey(addr, pubkey):
            return
        payload = ProofOfFederatedLearning.credit_attestation_payload(
            proof_root, workload, owner)
        pub = getattr(self.engine, "pubkeys", {}).get(addr, pubkey)
        if not verify_obj_signature(pub, payload, sig):
            return
        akey = self._attest_key(proof_root, workload, owner)
        self._pending_attestations.setdefault(akey, {})[addr] = sig
        self._log_event("CREDIT_ATTESTED", role="collector",
                        proof_root=proof_root, owner=owner, attester=addr)

    async def request_credit_attestation(
        self,
        proof_root: str,
        workload: dict,
        proof_bundle: dict,
        timeout: float = 10.0,
    ) -> dict[str, str]:
        """Broadcast a canary proof bundle and collect f+1 peer verifier signatures."""
        req_q = getattr(self.engine, "verifier_quorum", None)
        if req_q is None:
            req_q = getattr(self.engine, "f", 0) + 1
        akey = self._attest_key(proof_root, workload, self.keypair.address)
        self._pending_attestations.setdefault(akey, {})
        req_msg = {
            "type": "credit_req",
            "proof_root": proof_root,
            "workload": workload,
            "owner": self.keypair.address,
            "owner_pubkey": self.keypair.public_pem,
            "proof_bundle": proof_bundle,
        }
        await self.p2p.broadcast(req_msg)
        deadline = time.monotonic() + timeout
        retried = False
        while time.monotonic() < deadline:
            sigs = self._pending_attestations.get(akey, {})
            if len(sigs) >= req_q:
                return dict(sigs)
            if not retried and time.monotonic() >= deadline - timeout * 0.5:
                retried = True
                await self.p2p.broadcast(req_msg)
            await asyncio.sleep(0.05)
        return dict(self._pending_attestations.get(akey, {}))

    # ------------------------------ actions ---------------------------- #
    async def submit_tx(self, tx: Transaction) -> None:
        if tx.tx_id in self.chain.confirmed_tx_ids:
            return
        self.mempool.add(tx)
        await self.p2p.broadcast({"type": "tx", "tx": tx.to_dict()})

    def _select(self, attempt: int = 0):
        try:
            return self.engine.select_proposer(self.chain, None,
                                               attempt=attempt)
        except TypeError:
            return self.engine.select_proposer(self.chain, None) \
                if attempt == 0 else None

    async def _finalize_round_based(self, block: Block) -> None:
        """2-phase propose -> prepare_cert -> commit_cert -> finalize."""
        bh = block.block_hash
        attempt = self._block_attempt(block)
        if not self.vote_store.record_prepare(block.index, attempt, bh):
            return
        self._proposals[bh] = block
        self._prepared_blocks[(block.index, attempt)] = block
        self._register_validator_pubkey(self.keypair.address,
                                        self.keypair.public_pem)
        prep_payload = (self.engine.prepare_payload(block)
                        if hasattr(self.engine, "prepare_payload")
                        else self.engine.commit_payload(block))
        self._pending_prepares.setdefault(bh, {})[self.keypair.address] = (
            self.keypair.sign_obj(prep_payload))
        await self.p2p.broadcast({"type": "propose",
                                  "block": block.to_dict()})

        quorum = getattr(self.engine, "quorum", 1)
        collect_timeout = max(10.0, 2.0 * self.proposer_timeout)
        deadline = time.monotonic() + collect_timeout
        valid_prep: dict[str, str] = {}
        while time.monotonic() < deadline:
            if self.chain.height >= block.index:
                self._clear_committed_height(block.index)
                return
            valid_prep = self._valid_votes(
                prep_payload, self._pending_prepares.get(bh, {}))
            if len(valid_prep) >= quorum:
                break
            await asyncio.sleep(0.02)
        if len(valid_prep) < quorum:
            return

        block.consensus["prepare_sigs"] = valid_prep
        if not self.vote_store.record_lock(block.index, attempt, bh):
            return
        if not self.vote_store.record_commit(block.index, attempt, bh):
            return
        self._locked_certs[block.index] = block
        comm_payload = self.engine.commit_payload(block)
        self._pending_commits.setdefault(bh, {})[self.keypair.address] = (
            self.keypair.sign_obj(comm_payload))
        await self.p2p.broadcast({"type": "prepare_cert",
                                  "block": block.to_dict()})

        deadline = time.monotonic() + collect_timeout
        valid_comm: dict[str, str] = {}
        while time.monotonic() < deadline:
            if self.chain.height >= block.index:
                self._clear_committed_height(block.index)
                return
            valid_comm = self._valid_votes(
                comm_payload, self._pending_commits.get(bh, {}))
            if len(valid_comm) >= quorum:
                break
            await asyncio.sleep(0.02)
        if len(valid_comm) < quorum:
            return

        block.consensus["commit_sigs"] = valid_comm
        ok, reason = self.chain.add_block(block)
        if ok:
            self.stats["blocks_proposed"] += 1
            self._last_block_at = time.monotonic()
            self.mempool.remove_confirmed(block.transactions)
            self._clear_committed_height(block.index)
            self._log_event("BLOCK_FINALIZED", role="proposer",
                            height=block.index, block_hash=block.block_hash,
                            n_txs=len(block.transactions))
            await self.p2p.broadcast({"type": "block",
                                      "block": block.to_dict()})
        else:
            log.warning("%s own block rejected: %s", self.node_id, reason)

    async def _proposer_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self.block_interval)
            next_h = self.chain.height + 1
            silence = time.monotonic() - self._last_block_at
            locked_b = self._locked_certs.get(next_h)
            if locked_b is not None:
                if await self._try_finalize_locked(locked_b):
                    continue
                if (locked_b.proposer == self.keypair.address
                        or silence >= self.proposer_timeout):
                    comm_payload = self.engine.commit_payload(locked_b)
                    sig = self.keypair.sign_obj(comm_payload)
                    bh = locked_b.block_hash
                    self._pending_commits.setdefault(bh, {})[
                        self.keypair.address] = sig
                    await self.p2p.broadcast({
                        "type": "prepare_cert", "block": locked_b.to_dict()})
                    await self.p2p.broadcast({
                        "type": "commit_vote", "block_hash": bh,
                        "addr": self.keypair.address,
                        "pubkey": self.keypair.public_pem, "sig": sig})
                    await self._try_finalize_locked(locked_b)
                continue

            raw_txs = self.mempool.take(self.max_txs)
            stale = [t for t in raw_txs
                     if t.tx_id in self.chain.confirmed_tx_ids
                     or (t.tx_type == TX_CREDIT
                         and hasattr(self.engine, "validate_credit_tx")
                         and not self.engine.validate_credit_tx(t))]
            if stale:
                self.mempool.remove_confirmed(stale)
            stale_ids = {t.tx_id for t in stale}
            txs = [t for t in raw_txs if t.tx_id not in stale_ids]
            if not txs:
                continue
            if isinstance(self.engine, ProofOfWork):
                await self._mine_pow(txs)
                continue
            # pacemaker: escalate the proposer fallback as silence grows
            n_vals = len(getattr(self.engine, "validators", (self.keypair.address,)))
            max_attempt = min(n_vals, int(silence // self.proposer_timeout))
            attempt = next(
                (a for a in range(max_attempt + 1)
                 if self._select(a) == self.keypair.address), None)
            if attempt is None:
                continue
            cached = self._prepared_blocks.get((next_h, attempt))
            if (cached is not None
                    and cached.prev_hash == self.chain.head.block_hash
                    and self._valid_proposal(cached)):
                block = cached
            else:
                try:
                    block = self.engine.propose(self.chain, txs, self.keypair,
                                                attempt=attempt)
                except TypeError:  # engines without pacemaker support
                    if self._select(0) != self.keypair.address:
                        continue
                    block = self.engine.propose(self.chain, txs, self.keypair)
            if block is None:
                continue
            if "commit_sigs" in block.consensus:
                await self._finalize_round_based(block)
            else:
                ok, _ = self.chain.add_block(block)
                if ok:
                    self.stats["blocks_proposed"] += 1
                    self._last_block_at = time.monotonic()
                    self.mempool.remove_confirmed(block.transactions)
                    self._clear_committed_height(block.index)
                    self._log_event("BLOCK_FINALIZED", role="proposer",
                                    height=block.index, block_hash=block.block_hash,
                                    n_txs=len(block.transactions))
                    await self.p2p.broadcast({"type": "block",
                                              "block": block.to_dict()})

    async def _mine_pow(self, txs: list[Transaction]) -> None:
        """Chunked mining so a peer's block preempts wasted work."""
        engine: ProofOfWork = self.engine  # type: ignore[assignment]
        height0 = self.chain.height
        block = Block(index=height0 + 1, prev_hash=self.chain.head.block_hash,
                      proposer=self.keypair.address, transactions=txs)
        loop = asyncio.get_running_loop()
        chunk = 20_000
        for start in range(0, engine.max_nonce, chunk):
            if self.chain.height != height0:
                return  # someone else won this height
            found = await loop.run_in_executor(
                None, self._grind, engine, block, start, chunk)
            if found is not None:
                block.consensus = {"type": "pow",
                                   "difficulty": engine.difficulty_bits,
                                   "nonce": found}
                block.sign(self.keypair)
                ok, _ = self.chain.add_block(block)
                if ok:
                    self.stats["blocks_proposed"] += 1
                    self.mempool.remove_confirmed(txs)
                    self._log_event("BLOCK_FINALIZED", role="miner",
                                    height=block.index, block_hash=block.block_hash,
                                    n_txs=len(txs))
                    await self.p2p.broadcast({"type": "block",
                                              "block": block.to_dict()})
                return

    @staticmethod
    def _grind(engine: ProofOfWork, block: Block, start: int,
               chunk: int) -> Optional[int]:
        for nonce in range(start, start + chunk):
            if engine._pow_hash(block, nonce) < engine.target:
                return nonce
        return None

    # ------------------------------ lifecycle -------------------------- #
    async def start(self) -> None:
        self._running = True
        await self.p2p.start()
        self._log_event("STARTED", height=self.chain.height,
                        addr=self.keypair.address)
        asyncio.create_task(self._proposer_loop())
        asyncio.create_task(self._startup_sync())

    async def _startup_sync(self) -> None:
        """Late joiners must not wait for the next broadcast to catch up."""
        for delay in (0.3, 1.5, 3.5):
            await asyncio.sleep(delay)
            await self.p2p.broadcast({"type": "get_chain",
                                      "from_height": self.chain.height + 1})

    async def stop(self) -> None:
        self._running = False
        for task in list(self._bg_tasks):
            task.cancel()
        self._bg_tasks.clear()
        await self.p2p.stop()
