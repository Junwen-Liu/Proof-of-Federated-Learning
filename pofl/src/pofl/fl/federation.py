"""Integrated federated-learning rounds, optionally chain-coupled.

One round (chain-coupled PoFL mode):
 1. allocation: Eq.1(+gamma) assigns each hospital m_i variants to explore
 2. local work: generate variants, K-fold validate, select best (Alg.1/2),
    then traced-train the selected model on the full local shard
 3. proof: Merkle-committed training trace -> TX_CREDIT (+optional replay
    spot-check by a verifier committee)
 4. aggregation: FedAvg (or robust rule) over local weights
 5. provenance: TX_MODEL_UPDATE with the new global model hash

Plain-FedAvg mode (chain=None) skips 3 and 5 — the E2 baseline.
"""
from __future__ import annotations

import copy
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from ..metrics import EnergyMeter
from .aggregation import AGGREGATORS
from .allocation import NodeSpec, allocate_variants
from .data import dirichlet_partition, iid_partition
from .kfold import evaluate, kfold_validate_variants, select_best
from .models import flatten_weights, load_flat_weights, make_model, model_hash
from .proof import traced_train, verify_trace
from .variants import generate_variants


@dataclass
class HospitalNode:
    node_id: str
    dataset: object                 # local shard (never leaves the node)
    demand: float = 1.0
    throughput: float = 1.0
    keypair: object = None          # only in chain-coupled mode
    poisoned: bool = False          # E4: label-flip adversary
    lazy: bool = False              # E4: claims work without doing it


@dataclass
class RoundRecord:
    round_num: int
    global_acc: float
    wall_time_s: float
    train_energy_j: float
    chain_energy_j: float
    allocations: dict[str, int]
    proofs_ok: dict[str, bool] = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


class Federation:
    def __init__(self, hospitals: list[HospitalNode], test_dataset,
                 model_name: str = "medcnn", in_channels: int = 3,
                 num_classes: int = 9, device: str = "cpu",
                 aggregator: str = "fedavg", seed: int = 0,
                 m0: int = 4, k_folds: int = 3, kfold_epochs: int = 1,
                 local_steps: int = 30, checkpoint_every: int = 10,
                 lr: float = 0.01, batch_size: int = 32,
                 alpha: float = 0.5, beta: float = 0.5, gamma: float = 0.0,
                 use_variants: bool = True,
                 credit_sink: Optional[Callable] = None,
                 verify_rate: float = 1.0, verify_tolerance: float = 1e-3):
        self.hospitals = hospitals
        self.test_dataset = test_dataset
        self.device = device
        self.aggregator = AGGREGATORS[aggregator]
        self.seed = seed
        self.cfg = dict(m0=m0, k_folds=k_folds, kfold_epochs=kfold_epochs,
                        local_steps=local_steps,
                        checkpoint_every=checkpoint_every, lr=lr,
                        batch_size=batch_size, alpha=alpha, beta=beta,
                        gamma=gamma, use_variants=use_variants,
                        verify_rate=verify_rate,
                        verify_tolerance=verify_tolerance)
        self.model_factory = lambda: make_model(model_name, in_channels,
                                                num_classes, seed=seed)
        self.global_model = self.model_factory()
        self.credit_sink = credit_sink  # callable(node, trace, root, workload)
        self.history: list[RoundRecord] = []

    # ------------------------------------------------------------------ #
    def _local_update(self, hospital: HospitalNode, m_i: int,
                      round_num: int) -> tuple[torch.Tensor, dict]:
        """Variant search + traced training on one hospital's shard."""
        dataset = hospital.dataset
        if hospital.poisoned:
            dataset = _LabelFlipped(dataset)
        base = copy.deepcopy(self.global_model)
        info: dict = {"m_i": m_i}
        # stable across processes (unlike hash()) -> reproducible experiments
        rseed = self.seed + 7919 * round_num \
            + zlib.crc32(hospital.node_id.encode()) % 1000

        if self.cfg["use_variants"] and m_i > 1:
            variants = generate_variants(base, m=m_i, seed=rseed)
            scores = kfold_validate_variants(
                variants, dataset, k=self.cfg["k_folds"],
                epochs=self.cfg["kfold_epochs"], lr=self.cfg["lr"],
                device=self.device, seed=rseed,
                batch_size=self.cfg["batch_size"])
            best = select_best(scores)
            start_model = variants[best.variant_id]
            info["kfold_mean"] = best.mean
            info["kfold_var"] = best.variance
        else:
            start_model = base

        if hospital.lazy:
            # adversary: skips training, fabricates the trace end state
            from .proof import forge_trace
            _, trace = traced_train(copy.deepcopy(start_model), dataset,
                                    steps=self.cfg["checkpoint_every"],
                                    checkpoint_every=self.cfg["checkpoint_every"],
                                    lr=self.cfg["lr"],
                                    batch_size=self.cfg["batch_size"],
                                    seed=rseed, device=self.device)
            trace = forge_trace(trace, "lazy")
            trained = start_model
        else:
            trained, trace = traced_train(
                copy.deepcopy(start_model), dataset,
                steps=self.cfg["local_steps"],
                checkpoint_every=self.cfg["checkpoint_every"],
                lr=self.cfg["lr"], batch_size=self.cfg["batch_size"],
                seed=rseed, device=self.device)

        info["trace"] = trace
        info["proof_root"] = trace.root()
        return flatten_weights(trained), info

    # ------------------------------------------------------------------ #
    def run_round(self, round_num: int) -> RoundRecord:
        specs = [NodeSpec(h.node_id, h.demand, max(len(h.dataset), 1),
                          h.throughput) for h in self.hospitals]
        alloc = allocate_variants(specs, m0=self.cfg["m0"],
                                  alpha=self.cfg["alpha"],
                                  beta=self.cfg["beta"],
                                  gamma=self.cfg["gamma"])
        updates, weights, proofs_ok = [], [], {}
        chain_j = 0.0
        with EnergyMeter() as m_round:
            for h in self.hospitals:
                flat, info = self._local_update(h, alloc[h.node_id], round_num)
                # verification (spot-check replay) by the committee
                ok = True
                if self.cfg["verify_rate"] > 0:
                    with EnergyMeter() as m_verify:
                        res = verify_trace(
                            lambda: _clone_arch(self.global_model),
                            h.dataset if not h.poisoned
                            else _LabelFlipped(h.dataset),
                            info["trace"], info["proof_root"],
                            n_challenges=max(1, int(
                                self.cfg["verify_rate"]
                                * (len(info["trace"].checkpoints) - 1))),
                            tolerance=self.cfg["verify_tolerance"],
                            challenge_seed=round_num,
                            device=self.device)
                        ok = res.ok
                    chain_j += m_verify.report.total_energy_j
                proofs_ok[h.node_id] = ok
                if ok:
                    updates.append(flat)
                    weights.append(float(len(h.dataset)))
                    if self.credit_sink is not None and h.keypair is not None:
                        self.credit_sink(h, info["trace"],
                                         info["proof_root"],
                                         {"m_variants": alloc[h.node_id],
                                          "k_folds": self.cfg["k_folds"],
                                          "steps": self.cfg["local_steps"],
                                          "score": 1.0})
            if updates:
                new_flat = self.aggregator(updates, weights)
                load_flat_weights(self.global_model, new_flat)
        acc = evaluate(self.global_model, self.test_dataset,
                       device=self.device)
        rec = RoundRecord(
            round_num=round_num, global_acc=acc,
            wall_time_s=m_round.report.wall_time_s,
            train_energy_j=m_round.report.total_energy_j - chain_j,
            chain_energy_j=chain_j,
            allocations=alloc, proofs_ok=proofs_ok,
            extra={"model_hash": model_hash(self.global_model),
                   "accepted": len(updates)})
        self.history.append(rec)
        return rec

    def run(self, rounds: int, log=None) -> list[RoundRecord]:
        for r in range(rounds):
            rec = self.run_round(r)
            if log:
                log(f"round {r}: acc={rec.global_acc:.4f} "
                    f"accepted={rec.extra['accepted']}/{len(self.hospitals)}")
        return self.history


def _clone_arch(model):
    m = copy.deepcopy(model)
    return m


class _LabelFlipped(torch.utils.data.Dataset):
    """E4 label-flip poisoning wrapper."""

    def __init__(self, base, num_classes: int = 9):
        self.base = base
        self.num_classes = num_classes

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, (int(y) + 1) % self.num_classes


def build_federation(dataset, test_dataset, n_hospitals: int = 4,
                     partition: str = "dirichlet", beta: float = 0.5,
                     seed: int = 0, demands: Optional[list[float]] = None,
                     **fed_kwargs) -> Federation:
    parts = (dirichlet_partition(dataset, n_hospitals, beta=beta, seed=seed)
             if partition == "dirichlet"
             else iid_partition(dataset, n_hospitals, seed=seed))
    demands = demands or [1.0] * n_hospitals
    hospitals = [HospitalNode(f"hospital-{i}", parts[i], demand=demands[i])
                 for i in range(n_hospitals)]
    return Federation(hospitals, test_dataset, seed=seed, **fed_kwargs)
