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
    cpu_energy_j: float = 0.0
    gpu_energy_j: float = 0.0
    dram_energy_j: float = 0.0
    nvml_samples: int = 0
    cpu_provenance: str = "model"
    gpu_provenance: str = "none"
    bft_energy_j: float = 0.0
    spot_check_energy_j: float = 0.0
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
        txs = sum(b.n_txs for b in self.blocks)
        total_time = sum(lat)
        marginal_net = sum(b.network_energy_j for b in self.blocks)
        boot_e = float(self.setup.get("bootstrap_energy_j", 0.0))
        boot_t = float(self.setup.get("bootstrap_time_s", 0.0))
        full_net = marginal_net + boot_e
        useful = sum(b.useful_energy_j for b in self.blocks)
        verify_e = sum(b.spot_check_energy_j for b in self.blocks)
        bft_e = (sum(b.bft_energy_j for b in self.blocks)
                 if any(b.bft_energy_j > 0 for b in self.blocks)
                 else marginal_net - verify_e)
        full_lifecycle = useful + full_net
        cpu_e = sum(b.cpu_energy_j for b in self.blocks) + float(
            self.setup.get("bootstrap_cpu_energy_j", 0.0))
        gpu_e = sum(b.gpu_energy_j for b in self.blocks) + float(
            self.setup.get("bootstrap_gpu_energy_j", 0.0))
        dram_e = sum(b.dram_energy_j for b in self.blocks) + float(
            self.setup.get("bootstrap_dram_energy_j", 0.0))
        nvml_samples = sum(b.nvml_samples for b in self.blocks) + int(
            self.setup.get("bootstrap_nvml_samples", 0))
        return {
            "engine": self.engine,
            "n_nodes": self.n_nodes,
            "blocks": len(self.blocks),
            "total_txs": txs,
            "mean_block_latency_s": sum(lat) / len(lat),
            "p95_block_latency_s": sorted(lat)[int(0.95 * (len(lat) - 1))],
            "marginal_throughput_tps": txs / max(total_time, 1e-9),
            "throughput_tps": txs / max(total_time + boot_t, 1e-9),
            "marginal_network_energy_j": marginal_net,
            "bootstrap_energy_j": boot_e,
            "total_network_energy_j": full_net,
            "consensus_only_energy_j": bft_e,
            "consensus_only_energy_per_tx_j": bft_e / max(txs, 1),
            "bft_consensus_energy_j": bft_e,
            "bft_energy_per_tx_j": bft_e / max(txs, 1),
            "verification_energy_j": verify_e,
            "verification_energy_per_tx_j": verify_e / max(txs, 1),
            "consensus_overhead_energy_j": full_net,
            "consensus_overhead_per_tx_j": full_net / max(txs, 1),
            "full_lifecycle_energy_j": full_lifecycle,
            "full_lifecycle_energy_per_tx_j": full_lifecycle / max(txs, 1),
            "full_system_lifecycle_energy_j": full_lifecycle,
            "full_system_energy_per_tx_j": full_lifecycle / max(txs, 1),
            "marginal_energy_per_tx_j": marginal_net / max(txs, 1),
            "energy_per_tx_j": full_net / max(txs, 1),
            "useful_energy_j": useful,
            "marginal_uwr": useful / max(marginal_net + useful, 1e-12),
            "uwr": useful / max(full_lifecycle, 1e-12),
            "cpu_energy_j": cpu_e,
            "gpu_energy_j": gpu_e,
            "dram_energy_j": dram_e,
            "nvml_samples": nvml_samples,
            "cpu_provenances": sorted({b.cpu_provenance for b in self.blocks}),
            "gpu_provenances": sorted({b.gpu_provenance for b in self.blocks}),
            **self.setup,
        }


def _merge_prov(p1: str, p2: str, prefer: str) -> str:
    if p1 == prefer or p2 == prefer:
        return prefer
    return p1 if p1 != "none" else p2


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
        with EnergyMeter(measure_gpu=device.startswith("cuda")) as m:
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
            with EnergyMeter(measure_gpu=False) as m_prop:
                block = engine.propose(chain, txs, proposer)
            assert block is not None
            with EnergyMeter(measure_gpu=False) as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            e_prop = m_prop.report.total_energy_j
            r_p, r_v = m_prop.report, m_val.report
            result.blocks.append(BlockRecord(
                height=h + 1, latency_s=r_p.wall_time_s + r_v.wall_time_s,
                n_txs=len(txs), payload_bytes=payload_bytes,
                proposer_energy_j=e_prop,
                # all N miners grind concurrently; losers discard work
                network_energy_j=e_prop * self.n_nodes + r_v.total_energy_j,
                validation_energy_j=r_v.total_energy_j,
                cpu_energy_j=r_p.cpu_energy_j * self.n_nodes + r_v.cpu_energy_j,
                gpu_energy_j=r_p.gpu_energy_j * self.n_nodes + r_v.gpu_energy_j,
                dram_energy_j=r_p.dram_energy_j * self.n_nodes + r_v.dram_energy_j,
                nvml_samples=r_p.samples + r_v.samples,
                cpu_provenance=_merge_prov(r_p.cpu_provenance, r_v.cpu_provenance, "rapl"),
                gpu_provenance=_merge_prov(r_p.gpu_provenance, r_v.gpu_provenance, "nvml"),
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
            with EnergyMeter(measure_gpu=False) as m_prop:
                block = engine.propose(chain, txs, proposer)
            assert block is not None
            with EnergyMeter(measure_gpu=False) as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            r_p, r_v = m_prop.report, m_val.report
            result.blocks.append(BlockRecord(
                height=h + 1,
                latency_s=r_p.wall_time_s + r_v.wall_time_s,
                n_txs=len(txs), payload_bytes=payload_bytes,
                proposer_energy_j=r_p.total_energy_j,
                network_energy_j=r_p.total_energy_j + r_v.total_energy_j,
                validation_energy_j=r_v.total_energy_j,
                cpu_energy_j=r_p.cpu_energy_j + r_v.cpu_energy_j,
                gpu_energy_j=r_p.gpu_energy_j + r_v.gpu_energy_j,
                dram_energy_j=r_p.dram_energy_j + r_v.dram_energy_j,
                nvml_samples=r_p.samples + r_v.samples,
                cpu_provenance=_merge_prov(r_p.cpu_provenance, r_v.cpu_provenance, "rapl"),
                gpu_provenance=_merge_prov(r_p.gpu_provenance, r_v.gpu_provenance, "nvml")))
        return result

    # ------------------------------------------------------------------ #
    def run_pbft(self, n_blocks: int, txs_per_block: int,
                 payload_bytes: int) -> SimResult:
        engine = PBFT(self.addresses,
                      pubkeys={kp.address: kp.public_pem
                               for kp in self.keypairs},
                      require_two_phase=True)
        chain = Blockchain(consensus_validator=engine.validate)
        result = SimResult("pbft", self.n_nodes,
                           setup={"payload_bytes": payload_bytes,
                                  "quorum": engine.quorum,
                                  "two_phase": True})
        for h in range(n_blocks):
            leader_addr = engine.leader(chain.height + 1)
            leader = self.by_addr[leader_addr]
            txs = _make_txs(leader, txs_per_block, payload_bytes, seed=h)
            with EnergyMeter(measure_gpu=False) as m_prop:
                block = engine.propose(chain, txs, leader)
                assert block is not None
                engine.gather_prepares(block, self.keypairs)
                engine.gather_commits(block, self.keypairs)
            with EnergyMeter(measure_gpu=False) as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            r_p, r_v = m_prop.report, m_val.report
            result.blocks.append(BlockRecord(
                height=h + 1,
                latency_s=r_p.wall_time_s + r_v.wall_time_s,
                n_txs=len(txs), payload_bytes=payload_bytes,
                proposer_energy_j=r_p.total_energy_j,
                network_energy_j=r_p.total_energy_j + r_v.total_energy_j,
                validation_energy_j=r_v.total_energy_j,
                cpu_energy_j=r_p.cpu_energy_j + r_v.cpu_energy_j,
                gpu_energy_j=r_p.gpu_energy_j + r_v.gpu_energy_j,
                dram_energy_j=r_p.dram_energy_j + r_v.dram_energy_j,
                nvml_samples=r_p.samples + r_v.samples,
                cpu_provenance=_merge_prov(r_p.cpu_provenance, r_v.cpu_provenance, "rapl"),
                gpu_provenance=_merge_prov(r_p.gpu_provenance, r_v.gpu_provenance, "nvml"),
                extra={"messages": 2 * self.n_nodes ** 2, "two_phase": True}))
        return result

    # ------------------------------------------------------------------ #
    def run_pofl_lottery(self, n_blocks: int, txs_per_block: int,
                         payload_bytes: int, miner_train=None) -> SimResult:
        """Lottery-style Proof of Federated Learning baseline (the structure
        of Qu et al., TPDS'21): for each block, all N miners execute the same
        training quantum plus evaluation scoring; the highest score wins and
        the losers' training is discarded (the lottery uses 1 of N quanta per
        block). This simulator runs the N participants sequentially in a
        blocking loop, models parallel block latency as max(train_wall) plus
        commit overhead, sums total energy across all N participants, and
        estimates useful winner energy as train_j / N (compare with run_pofl,
        which pre-registers n_blocks round-robin credits before metering block
        finality).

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
            # execute all N miners sequentially; model parallel wall time =
            # slowest miner; energy = sum of all miners (losers discard work)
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
            with EnergyMeter(measure_gpu=False) as m_prop:
                block = Block(index=chain.height + 1,
                              prev_hash=chain.head.block_hash,
                              proposer=winner.address, transactions=txs,
                              consensus={"type": "pofl-lottery",
                                         "winner_score": winner_score})
                block.sign(winner)
            with EnergyMeter(measure_gpu=False) as m_val:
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
                 spot_check_cost_j: float = 0.0,
                 spot_check_meta: dict | None = None) -> SimResult:
        """PoFL: exact n_blocks round-robin credits (1 credit/block) pre-registered
        and attested in bootstrap before metered 2-phase BFT finality.

        mean_block_latency_s measures post-credit propose/validate finality
        (excluding upfront credit generation and peer attestation), while
        total_network_energy_j and uwr include bootstrap + (f+1) verification
        energy."""
        engine = ProofOfFederatedLearning(
            self.addresses,
            pubkeys={kp.address: kp.public_pem for kp in self.keypairs},
            proof_verifier=verify_credit,
            require_attestations=True,
            require_two_phase=True)
        chain = Blockchain(consensus_validator=engine.validate)
        setup_info = {
            "payload_bytes": payload_bytes,
            "quorum": engine.quorum,
            "two_phase": True,
            "spot_check_cost_j_per_credit": spot_check_cost_j,
        }
        if spot_check_meta:
            setup_info.update(spot_check_meta)
        result = SimResult("pofl", self.n_nodes, setup=setup_info)

        # 1. register exact `n_blocks` credits (1 credit consumed per block)
        useful_j_per_node: dict[str, float] = {}
        credit_txs = []
        att_e, att_cpu, att_gpu, att_dram, att_samples, att_t = (
            0.0, 0.0, 0.0, 0.0, 0, 0.0)
        req_q = max(1, engine.f + 1) if self.n_nodes > 1 else 0
        for idx in range(n_blocks):
            kp = self.keypairs[idx % self.n_nodes]
            if credit_maker is not None:
                tx, useful_j = credit_maker(kp)
            else:
                tx = engine.make_credit_tx(
                    kp, proof_root=sha256(f"{kp.address}:{idx}".encode()),
                    workload={"m_variants": 4, "k_folds": 5,
                              "steps": 100, "score": 1.0})
                useful_j = 0.0
            sigs = dict(tx.payload.get("verifier_sigs") or {})
            if len(sigs) < req_q:
                peers = [p for p in self.keypairs if p.address != kp.address]
                with EnergyMeter(measure_gpu=False) as m_att:
                    for p in peers[:req_q]:
                        sigs[p.address] = engine.attest_credit(
                            p, tx.payload["proof_root"],
                            tx.payload["workload"], kp.address)
                    tx = engine.make_credit_tx(
                        kp, proof_root=tx.payload["proof_root"],
                        workload=tx.payload["workload"], verifier_sigs=sigs)
                att_e += m_att.report.total_energy_j
                att_cpu += m_att.report.cpu_energy_j
                att_gpu += m_att.report.gpu_energy_j
                att_dram += m_att.report.dram_energy_j
                att_samples += m_att.report.samples
                att_t += m_att.report.wall_time_s
            useful_j_per_node[kp.address] = \
                useful_j_per_node.get(kp.address, 0.0) + useful_j
            credit_txs.append(tx)

        # bootstrap block carrying the attested credits
        with EnergyMeter(measure_gpu=False) as m_boot:
            boot_addr = engine.select_proposer(chain)
            boot_kp = self.by_addr[boot_addr]
            block = engine.propose(chain, credit_txs, boot_kp)
            assert block is not None
            engine.gather_prepares(block, self.keypairs)
            engine.gather_commits(block, self.keypairs)
            for _ in range(self.n_nodes - 1):
                assert engine.validate(block, chain)
            ok, reason = chain.add_block(block)
        assert ok, reason
        r_b = m_boot.report
        result.setup["bootstrap_energy_j"] = r_b.total_energy_j + att_e
        result.setup["bootstrap_time_s"] = r_b.wall_time_s + att_t
        result.setup["bootstrap_cpu_energy_j"] = r_b.cpu_energy_j + att_cpu
        result.setup["bootstrap_gpu_energy_j"] = r_b.gpu_energy_j + att_gpu
        result.setup["bootstrap_dram_energy_j"] = r_b.dram_energy_j + att_dram
        result.setup["bootstrap_nvml_samples"] = r_b.samples + att_samples

        total_useful = sum(useful_j_per_node.values())
        useful_per_block = total_useful / max(n_blocks, 1)

        # 2. metered block production (2-phase BFT + amortized spot-check cost)
        for h in range(n_blocks):
            proposer_addr = engine.select_proposer(chain)
            assert proposer_addr is not None, "no credits left"
            proposer = self.by_addr[proposer_addr]
            txs = _make_txs(proposer, txs_per_block, payload_bytes, seed=h)
            with EnergyMeter(measure_gpu=False) as m_prop:
                block = engine.propose(chain, txs, proposer)
                assert block is not None
                engine.gather_prepares(block, self.keypairs)
                engine.gather_commits(block, self.keypairs)
            with EnergyMeter(measure_gpu=False) as m_val:
                for _ in range(self.n_nodes - 1):
                    assert engine.validate(block, chain)
                ok, reason = chain.add_block(block)
            assert ok, reason
            r_p, r_v = m_prop.report, m_val.report
            bft_e = r_p.total_energy_j + r_v.total_energy_j
            result.blocks.append(BlockRecord(
                height=block.index,
                latency_s=r_p.wall_time_s + r_v.wall_time_s,
                n_txs=txs_per_block, payload_bytes=payload_bytes,
                proposer_energy_j=r_p.total_energy_j,
                network_energy_j=bft_e + spot_check_cost_j,
                validation_energy_j=r_v.total_energy_j,
                useful_energy_j=useful_per_block,
                cpu_energy_j=r_p.cpu_energy_j + r_v.cpu_energy_j,
                gpu_energy_j=r_p.gpu_energy_j + r_v.gpu_energy_j,
                dram_energy_j=r_p.dram_energy_j + r_v.dram_energy_j,
                nvml_samples=r_p.samples + r_v.samples,
                cpu_provenance=_merge_prov(r_p.cpu_provenance, r_v.cpu_provenance, "rapl"),
                gpu_provenance=_merge_prov(r_p.gpu_provenance, r_v.gpu_provenance, "nvml"),
                bft_energy_j=bft_e,
                spot_check_energy_j=spot_check_cost_j))
        return result

    # ------------------------------------------------------------------ #
    def run_pbft_plus_fl(self, n_blocks: int, txs_per_block: int,
                         payload_bytes: int, fl_train_fn=None) -> SimResult:
        """Baseline: Ordinary 2-phase PBFT + sequential FL performing matched
        `n_blocks` quanta (no credit gating / no canary check; in E1,
        `fl_train_fn` meters traced training plus `evaluate()`)."""
        if fl_train_fn is None:
            fl_train_fn = _default_miner_train()
        pbft_res = self.run_pbft(n_blocks, txs_per_block, payload_bytes)
        total_useful = 0.0
        for h in range(n_blocks):
            _, e_j, _ = fl_train_fn(
                self.keypairs[h % self.n_nodes], seed=h * 97 + self.seed)
            total_useful += e_j
        useful_per_block = total_useful / max(n_blocks, 1)
        for br in pbft_res.blocks:
            br.useful_energy_j = useful_per_block
        pbft_res.engine = "pbft_fl"
        pbft_res.setup["free_rider_vulnerable"] = True
        return pbft_res

    # ------------------------------------------------------------------ #
    def run_freerider_benchmark(self, n_blocks: int = 8) -> dict:
        """Compare block write quota when node 0 contributes ZERO FL work."""
        freerider = self.addresses[0]
        pubkeys = {kp.address: kp.public_pem for kp in self.keypairs}

        pbft = PBFT(self.addresses, pubkeys=pubkeys, require_two_phase=True)
        pbft_fr = sum(1 for h in range(1, n_blocks + 1)
                      if pbft.leader(h) == freerider)

        pos = ProofOfStake({a: 100.0 for a in self.addresses})
        pos_chain = Blockchain(consensus_validator=pos.validate)
        pos_fr = 0
        for h in range(n_blocks):
            p_addr = pos.elect(pos_chain.head.block_hash, pos_chain.height + 1)
            if p_addr == freerider:
                pos_fr += 1
            b = pos.propose(pos_chain, [], self.by_addr[p_addr])
            assert b is not None
            assert pos_chain.add_block(b)[0]

        pofl = ProofOfFederatedLearning(
            self.addresses, pubkeys=pubkeys,
            require_attestations=True, require_two_phase=True)
        pofl_chain = Blockchain(consensus_validator=pofl.validate)
        # Honest nodes 1..N-1 earn attested credits; freerider submits self-signed fake
        fake_wl = {"steps": 100, "score": 1.0}
        fake_root = sha256(b"freerider-fake")
        fake_credit = pofl.make_credit_tx(
            self.keypairs[0], proof_root=fake_root, workload=fake_wl,
            verifier_sigs={freerider: pofl.attest_credit(
                self.keypairs[0], fake_root, fake_wl, freerider)})
        fake_rejected = not pofl.validate_credit_tx(fake_credit)

        honest_credits = []
        for i in range(n_blocks):
            honest_kp = self.keypairs[1 + (i % max(1, self.n_nodes - 1))]
            root = sha256(f"honest:{i}".encode())
            wl = {"steps": 30, "score": 1.0}
            peers = [p for p in self.keypairs if p.address != honest_kp.address]
            sigs = {p.address: pofl.attest_credit(p, root, wl, honest_kp.address)
                    for p in peers[:pofl.f + 1]}
            honest_credits.append(pofl.make_credit_tx(
                honest_kp, proof_root=root, workload=wl, verifier_sigs=sigs))
        boot_kp = self.by_addr[pofl.select_proposer(pofl_chain)]
        boot_b = pofl.propose(pofl_chain, honest_credits, boot_kp)
        assert boot_b is not None
        pofl.gather_prepares(boot_b, self.keypairs)
        pofl.gather_commits(boot_b, self.keypairs)
        assert pofl_chain.add_block(boot_b)[0]

        pofl_fr = 0
        for _ in range(n_blocks):
            p_addr = pofl.select_proposer(pofl_chain)
            if p_addr == freerider:
                pofl_fr += 1
            b = pofl.propose(pofl_chain, [], self.by_addr[p_addr])
            assert b is not None
            pofl.gather_prepares(b, self.keypairs)
            pofl.gather_commits(b, self.keypairs)
            assert pofl_chain.add_block(b)[0]

        return {
            "n_nodes": self.n_nodes,
            "n_blocks": n_blocks,
            "pbft": {"freerider_blocks": pbft_fr,
                     "freerider_share": pbft_fr / max(n_blocks, 1)},
            "pos": {"freerider_blocks": pos_fr,
                    "freerider_share": pos_fr / max(n_blocks, 1)},
            "pofl": {"freerider_blocks": pofl_fr,
                     "freerider_share": pofl_fr / max(n_blocks, 1),
                     "self_attested_fake_rejected": fake_rejected},
        }
