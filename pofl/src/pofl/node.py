"""Full validator node: blockchain validator + (optionally) FL participant.

Round-based engines (pos, pbft, pofl) follow a propose -> commit-vote ->
finalize flow; PoW mines in chunks so incoming blocks can preempt mining.

Config-driven so the same code runs N processes on localhost or 4 physical
hosts (RTX 4090 workstation + 3 DGX Sparks) — see configs/*.yaml and
scripts/launch_local_cluster.sh / scripts/deploy_spark.sh.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from .chain import Block, Blockchain, Mempool, Transaction
from .consensus.base import ConsensusEngine
from .consensus.pow import ProofOfWork
from .crypto import KeyPair
from .net.p2p import P2PNode

log = logging.getLogger("pofl.node")


class ValidatorNode:
    def __init__(self, node_id: str, keypair: KeyPair, host: str, port: int,
                 peers: list[tuple[str, int]], engine: ConsensusEngine,
                 block_interval: float = 1.0, max_txs_per_block: int = 500,
                 storage_path: Optional[str] = None):
        self.node_id = node_id
        self.keypair = keypair
        self.engine = engine
        self.chain = Blockchain(consensus_validator=engine.validate,
                                storage_path=storage_path)
        self.mempool = Mempool()
        self.p2p = P2PNode(node_id, host, port, peers)
        self.block_interval = block_interval
        self.max_txs = max_txs_per_block
        self._running = False
        self._pending_votes: dict[str, dict[str, str]] = {}  # blockhash->sigs
        self._pending_block: Optional[Block] = None
        self.stats = {"blocks_proposed": 0, "blocks_accepted": 0,
                      "txs_confirmed": 0, "votes_cast": 0}
        self._last_block_at = time.monotonic()
        self.proposer_timeout = max(4.0, 3 * block_interval)

        self.p2p.on("tx", self._on_tx)
        self.p2p.on("block", self._on_block)
        self.p2p.on("propose", self._on_propose)
        self.p2p.on("commit_vote", self._on_commit_vote)
        self.p2p.on("get_chain", self._on_get_chain)
        self.p2p.on("chain_blocks", self._on_chain_blocks)

    # ------------------------------ handlers --------------------------- #
    async def _on_tx(self, msg: dict) -> None:
        # flood novel transactions to peers; mempool dedup breaks loops
        if self.mempool.add(Transaction.from_dict(msg["tx"])):
            await self.p2p.broadcast({"type": "tx", "tx": msg["tx"]})

    async def _on_block(self, msg: dict) -> None:
        block = Block.from_dict(msg["block"])
        ok, reason = self.chain.add_block(block)
        if ok:
            self.stats["blocks_accepted"] += 1
            self.stats["txs_confirmed"] += len(block.transactions)
            self.mempool.remove_confirmed(block.transactions)
            self._last_block_at = time.monotonic()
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
        for bd in msg["blocks"]:
            block = Block.from_dict(bd)
            if block.index != self.chain.height + 1:
                continue
            ok, _ = self.chain.add_block(block)
            if ok:
                self.stats["blocks_accepted"] += 1
                self.stats["txs_confirmed"] += len(block.transactions)
                self.mempool.remove_confirmed(block.transactions)
                self._last_block_at = time.monotonic()

    async def _on_propose(self, msg: dict) -> None:
        """Round-based finality phase 1: validate and send commit vote."""
        block = Block.from_dict(msg["block"])
        ok, _ = self.chain.structural_valid(block)
        if not ok:
            return
        payload = self.engine.commit_payload(block) \
            if hasattr(self.engine, "commit_payload") else block.header()
        sig = self.keypair.sign_obj(payload)
        self.stats["votes_cast"] += 1
        await self.p2p.broadcast({
            "type": "commit_vote", "block_hash": block.block_hash,
            "addr": self.keypair.address, "pubkey": self.keypair.public_pem,
            "sig": sig})

    async def _on_commit_vote(self, msg: dict) -> None:
        bh = msg["block_hash"]
        self._pending_votes.setdefault(bh, {})[msg["addr"]] = msg["sig"]
        if hasattr(self.engine, "pubkeys"):
            self.engine.pubkeys.setdefault(msg["addr"], msg["pubkey"])

    # ------------------------------ actions ---------------------------- #
    async def submit_tx(self, tx: Transaction) -> None:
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
        """Propose, gather quorum votes, attach certificate, broadcast."""
        self._pending_votes[block.block_hash] = {
            self.keypair.address: self.keypair.sign_obj(
                self.engine.commit_payload(block))}
        if hasattr(self.engine, "pubkeys"):
            self.engine.pubkeys.setdefault(self.keypair.address,
                                           self.keypair.public_pem)
        await self.p2p.broadcast({"type": "propose",
                                  "block": block.to_dict()})
        quorum = getattr(self.engine, "quorum", 1)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if len(self._pending_votes.get(block.block_hash, {})) >= quorum:
                break
            await asyncio.sleep(0.02)
        block.consensus["commit_sigs"] = \
            self._pending_votes.get(block.block_hash, {})
        ok, reason = self.chain.add_block(block)
        if ok:
            self.stats["blocks_proposed"] += 1
            self._last_block_at = time.monotonic()
            self.mempool.remove_confirmed(block.transactions)
            await self.p2p.broadcast({"type": "block",
                                      "block": block.to_dict()})
        else:
            log.warning("%s own block rejected: %s", self.node_id, reason)

    async def _proposer_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self.block_interval)
            if not len(self.mempool):
                continue
            txs = self.mempool.take(self.max_txs)
            if isinstance(self.engine, ProofOfWork):
                await self._mine_pow(txs)
                continue
            # pacemaker: escalate the proposer fallback as silence grows
            silence = time.monotonic() - self._last_block_at
            max_attempt = int(silence // self.proposer_timeout)
            attempt = next(
                (a for a in range(max_attempt + 1)
                 if self._select(a) == self.keypair.address), None)
            if attempt is None:
                continue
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
                    self.mempool.remove_confirmed(block.transactions)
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
        asyncio.create_task(self._proposer_loop())
        asyncio.create_task(self._startup_sync())

    async def _startup_sync(self) -> None:
        """Late joiners must not wait for the next broadcast to catch up."""
        for _ in range(3):
            await asyncio.sleep(2.0)
            await self.p2p.broadcast({"type": "get_chain",
                                      "from_height": self.chain.height + 1})

    async def stop(self) -> None:
        self._running = False
        await self.p2p.stop()
