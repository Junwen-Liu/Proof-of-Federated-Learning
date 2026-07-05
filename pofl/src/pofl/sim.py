"""Controlled single-process simulation of an N-validator network.

Used for the consensus comparison (E1) and ablations: all cryptographic and
computational work is performed for real (hash grinding, signing, signature
verification, FL training for PoFL credits), so time and energy measurements
are honest; only message transport is abstracted (its cost is measured
separately in networked mode).

Energy accounting view:
- 'winner' energy: work performed by the block producer.
- 'network' energy: PoW's defining pathology is that ALL miners grind
  simultaneously and losers discard their work; we model network energy as
  N x winner-grind energy for PoW (documented approximation) while for
  round-based engines network energy = proposer work + N validations.
"""
from __future__ import annotations

import random
import string
import time
from dataclasses import dataclass, field
from typing import Optional

from .chain import Blockchain, Transaction
from .chain.block import Block
from .chain.transactions import make_data
from .consensus.pbft import PBFT
from .consensus.pofl import ProofOfFederatedLearning
from .consensus.pos import ProofOfStake
from .consensus.pow import ProofOfWork
from .crypto import KeyPair, sha256
from .metrics import EnergyMeter


@dataclass
class BlockRecord:
    height: int
    latency_s: float
    n_txs: int
    payload_bytes: int
    proposer_energy_j: float
    network_energy_j: float
    validation_energy_j: float
    useful_energy_j: float = 0.0
    extra: dict = field(default_factory=dict)


@dataclass
class SimResult:
    engine: str
    n_nodes: int
    blocks: list[BlockRecord] = field(default_factory=list)
    setup: dict = field(default_factory=dict)

    def summary(self) -> dict:
        if not self.blocks:
            return {"engine": self.engine, "blocks": 0}
        lat = [b.latency_s for b in self.blocks]
        net_e = [b.network_energy_j for b in self.blocks]
        txs = sum(b.n_txs for b in self.blocks)
        total_time = sum(lat)
        total_net = sum(net_e)
        useful = sum(b.useful_energy_j for b in self.blocks)
        return {
            "engine": self.engine,
            "n_nodes": self.n_nodes,
            "blocks": len(self.blocks),
            "total_txs": txs,
            "mean_block_latency_s": sum(lat) / len(lat),
            "p95_block_latency_s": sorted(lat)[int(0.95 * (len(lat) - 1))],
            "throughput_tps": txs / max(total_time, 1e-9),
            "total_network_energy_j": total_net,
            "energy_per_tx_j": total_net / max(txs, 1),
            "useful_energy_j": useful,
            "uwr": useful / max(total_net + useful, 1e-12),
            **self.setup,
        }


def _default_miner_train(device: str = "cpu", steps: int = 30):
    """Small real training quantum, identical to the default PoFL credit
    workload, so lottery and metering are compared on equal quanta."""
    from .fl.data import load_synthetic
    from .fl.kfold import evaluate
    from .fl.models import make_model
    from .fl.proof import traced_train

    ds = load_synthetic(n=400, seed=1)
    val = load_synthetic(n=200, seed=99)

    def miner_train(keypair, seed: int = 0):
        with EnergyMeter() as m:
            model = make_model(seed=seed % 10_000)
            model, _ = traced_train(model, ds, steps=steps,
                                    checkpoint_every=10, lr=0.01,
                                    batch_size=32, seed=seed, device=device)
            score = evaluate(model, val, device=device)
        return score, m.report.total_energy_j, m.report.wall_time_s

    return miner_train


def _make_txs(keypair: KeyPair, n: int, payload_bytes: int,
              seed: int = 0) -> list[Transaction]:
    rng = random.Random(seed)
    txs = []
    for _ in range(n):
        blob = "".join(rng.choices(string.hexdigits, k=payload_bytes))
        txs.append(make_data(keypair, record_hash=sha256(blob.encode()),
                             size_bytes=payload_bytes, storage_uri=blob))
    return txs


class ConsensusSimulator:
    def __init__(self, n_nodes: int = 4, seed: int = 0):
        self.n_nodes = n_nodes
        self.seed = seed
        self.keypairs = [KeyPair() for _ in range(n_nodes)]
        self.addresses = [kp.address for kp in self.keypairs]
        self.by_addr = {kp.address: kp for kp in self.keypairs}

    # ------------------------------------------------------------------ #
    def run_pow(self, n_blocks: int, txs_per_block: int, payload_bytes: int,
                difficulty_bits: int = 18) -> SimResult:
        engine = ProofOfWork(difficulty_bits=difficulty_bits)
        chain = Blockchain(consensus_validator=engine.validate)
        result = SimResult("pow", self.n_nodes,
                           setup={"difficulty_bits": difficulty_bits,
                                  "payload_bytes": payload_bytes})
        for h in range(n_blocks):
            proposer = self.keypairs[h % self.n_nodes]
            txs = _make_txs(proposer, txs_per_block, payload_bytes, seed=h)
            with EnergyMeter() as m_prop:
                block = engine.propose(chain, txs, proposer)
            assert block is not None
            with EnergyMeter() as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            e_prop = m_prop.report.total_energy_j
            result.blocks.append(BlockRecord(
                height=h + 1, latency_s=m_prop.report.wall_time_s
                + m_val.report.wall_time_s,
                n_txs=len(txs), payload_bytes=payload_bytes,
                proposer_energy_j=e_prop,
                # all N miners grind concurrently; losers discard work
                network_energy_j=e_prop * self.n_nodes
                + m_val.report.total_energy_j,
                validation_energy_j=m_val.report.total_energy_j,
                extra={"nonce": block.consensus["nonce"]}))
        return result

    # ------------------------------------------------------------------ #
    def run_pos(self, n_blocks: int, txs_per_block: int,
                payload_bytes: int) -> SimResult:
        stakes = {a: 100.0 for a in self.addresses}
        engine = ProofOfStake(stakes)
        chain = Blockchain(consensus_validator=engine.validate)
        result = SimResult("pos", self.n_nodes,
                           setup={"payload_bytes": payload_bytes})
        for h in range(n_blocks):
            proposer_addr = engine.elect(chain.head.block_hash,
                                         chain.height + 1)
            proposer = self.by_addr[proposer_addr]
            txs = _make_txs(proposer, txs_per_block, payload_bytes, seed=h)
            with EnergyMeter() as m_prop:
                block = engine.propose(chain, txs, proposer)
            assert block is not None
            with EnergyMeter() as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            result.blocks.append(BlockRecord(
                height=h + 1,
                latency_s=m_prop.report.wall_time_s + m_val.report.wall_time_s,
                n_txs=len(txs), payload_bytes=payload_bytes,
                proposer_energy_j=m_prop.report.total_energy_j,
                network_energy_j=m_prop.report.total_energy_j
                + m_val.report.total_energy_j,
                validation_energy_j=m_val.report.total_energy_j))
        return result

    # ------------------------------------------------------------------ #
    def run_pbft(self, n_blocks: int, txs_per_block: int,
                 payload_bytes: int) -> SimResult:
        engine = PBFT(self.addresses,
                      pubkeys={kp.address: kp.public_pem
                               for kp in self.keypairs})
        chain = Blockchain(consensus_validator=engine.validate)
        result = SimResult("pbft", self.n_nodes,
                           setup={"payload_bytes": payload_bytes,
                                  "quorum": engine.quorum})
        for h in range(n_blocks):
            leader_addr = engine.leader(chain.height + 1)
            leader = self.by_addr[leader_addr]
            txs = _make_txs(leader, txs_per_block, payload_bytes, seed=h)
            with EnergyMeter() as m_prop:
                block = engine.propose(chain, txs, leader)
                assert block is not None
                # three-phase message pattern: 2f+1 commit signatures
                engine.gather_commits(block, self.keypairs)
            with EnergyMeter() as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            result.blocks.append(BlockRecord(
                height=h + 1,
                latency_s=m_prop.report.wall_time_s + m_val.report.wall_time_s,
                n_txs=len(txs), payload_bytes=payload_bytes,
                proposer_energy_j=m_prop.report.total_energy_j,
                network_energy_j=m_prop.report.total_energy_j
                + m_val.report.total_energy_j,
                validation_energy_j=m_val.report.total_energy_j,
                extra={"messages": 2 * self.n_nodes ** 2}))
        return result

    # ------------------------------------------------------------------ #
    def run_pofl_lottery(self, n_blocks: int, txs_per_block: int,
                         payload_bytes: int, miner_train=None) -> SimResult:
        """Lottery-style Proof of Federated Learning baseline (the structure
        of Qu et al., TPDS'21): for EVERY block, ALL N miners train the same
        quantum; the highest validation score wins the block and the losers'
        training is discarded. Each miner performs the same training quantum
        as one metered credit in run_pofl, so the two designs are directly
        comparable: the lottery banks 1 of N quanta per block, metering banks
        all N.

        miner_train(keypair, seed) -> (score, useful_energy_j, wall_s);
        default: a small real traced training on synthetic data (same as the
        default credit maker).
        """
        if miner_train is None:
            miner_train = _default_miner_train()
        stakes = {a: 1.0 for a in self.addresses}
        engine = ProofOfStake(stakes)  # signing/validation mechanics only
        chain = Blockchain()
        result = SimResult("pofl_lottery", self.n_nodes,
                           setup={"payload_bytes": payload_bytes})
        for h in range(n_blocks):
            # all miners train concurrently; wall time = slowest miner,
            # energy = sum of all miners (losers discard their work)
            outcomes = []
            train_j = 0.0
            train_wall = []
            for i, kp in enumerate(self.keypairs):
                score, e_j, w_s = miner_train(kp, seed=h * 131 + i)
                outcomes.append((score, kp))
                train_j += e_j
                train_wall.append(w_s)
            winner_score, winner = max(outcomes, key=lambda t: t[0])
            useful_j = train_j / self.n_nodes  # only the winner's quantum
            txs = _make_txs(winner, txs_per_block, payload_bytes, seed=h)
            with EnergyMeter() as m_prop:
                block = Block(index=chain.height + 1,
                              prev_hash=chain.head.block_hash,
                              proposer=winner.address, transactions=txs,
                              consensus={"type": "pofl-lottery",
                                         "winner_score": winner_score})
                block.sign(winner)
            with EnergyMeter() as m_val:
                for _ in range(self.n_nodes - 1):
                    pass  # winner-score re-evaluation cost is in miner_train
                ok, reason = chain.add_block(block)
            assert ok, reason
            result.blocks.append(BlockRecord(
                height=block.index,
                latency_s=max(train_wall) + m_prop.report.wall_time_s
                + m_val.report.wall_time_s,
                n_txs=len(txs), payload_bytes=payload_bytes,
                proposer_energy_j=train_j / self.n_nodes
                + m_prop.report.total_energy_j,
                # ALL miners' training is consensus expenditure here; the
                # winner's quantum is useful, the other N-1 are discarded
                network_energy_j=(train_j - useful_j)
                + m_prop.report.total_energy_j
                + m_val.report.total_energy_j,
                validation_energy_j=m_val.report.total_energy_j,
                useful_energy_j=useful_j,
                extra={"winner_score": winner_score,
                       "total_training_j": train_j}))
        return result

    # ------------------------------------------------------------------ #
    def run_pofl(self, n_blocks: int, txs_per_block: int, payload_bytes: int,
                 credit_maker=None, verify_credit=None,
                 spot_check_cost_j: float = 0.0) -> SimResult:
        """PoFL: credits produced by (real) traced FL training via
        `credit_maker(keypair) -> (credit_tx, useful_energy_j)`; if None, a
        pre-verified stub credit is used (consensus-layer-only measurement).
        """
        engine = ProofOfFederatedLearning(
            self.addresses,
            pubkeys={kp.address: kp.public_pem for kp in self.keypairs},
            proof_verifier=verify_credit)
        chain = Blockchain(consensus_validator=engine.validate)
        result = SimResult("pofl", self.n_nodes,
                           setup={"payload_bytes": payload_bytes,
                                  "quorum": engine.quorum})

        # 1. register enough credits (this is the useful work)
        useful_j_per_node: dict[str, float] = {}
        credit_txs = []
        for kp in self.keypairs:
            for _ in range((n_blocks // self.n_nodes) + 2):
                if credit_maker is not None:
                    tx, useful_j = credit_maker(kp)
                else:
                    tx = engine.make_credit_tx(
                        kp, proof_root=sha256(kp.address.encode()),
                        workload={"m_variants": 4, "k_folds": 5,
                                  "steps": 100, "score": 1.0})
                    useful_j = 0.0
                useful_j_per_node[kp.address] = \
                    useful_j_per_node.get(kp.address, 0.0) + useful_j
                credit_txs.append(tx)
        # bootstrap block carrying the credits (validated incl. spot-checks)
        with EnergyMeter() as m_boot:
            boot_addr = engine.select_proposer(chain)
            boot_kp = self.by_addr[boot_addr]
            block = engine.propose(chain, credit_txs, boot_kp)
            assert block is not None
            engine.gather_commits(block, self.keypairs)
            ok, reason = chain.add_block(block)
        assert ok, reason
        result.setup["bootstrap_energy_j"] = m_boot.report.total_energy_j
        result.setup["bootstrap_time_s"] = m_boot.report.wall_time_s

        total_useful = sum(useful_j_per_node.values())
        useful_per_block = total_useful / max(n_blocks, 1)

        # 2. metered block production
        for h in range(n_blocks):
            proposer_addr = engine.select_proposer(chain)
            assert proposer_addr is not None, "no credits left"
            proposer = self.by_addr[proposer_addr]
            txs = _make_txs(proposer, txs_per_block, payload_bytes, seed=h)
            with EnergyMeter() as m_prop:
                block = engine.propose(chain, txs, proposer)
                assert block is not None
                engine.gather_commits(block, self.keypairs)
            with EnergyMeter() as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            result.blocks.append(BlockRecord(
                height=block.index,
                latency_s=m_prop.report.wall_time_s + m_val.report.wall_time_s,
                n_txs=txs_per_block, payload_bytes=payload_bytes,
                proposer_energy_j=m_prop.report.total_energy_j,
                network_energy_j=m_prop.report.total_energy_j
                + m_val.report.total_energy_j + spot_check_cost_j,
                validation_energy_j=m_val.report.total_energy_j,
                useful_energy_j=useful_per_block))
        return result
