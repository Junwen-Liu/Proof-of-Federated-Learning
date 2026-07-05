"""Replay-verifiable Proof of Federated Work (BRAINSTORM §3.1).

Prover side: training runs step-driven with explicitly recorded batch
indices and RNG seed; every `checkpoint_every` steps a checkpoint is taken
(full model state kept off-chain by the prover; only its hash is committed).
The on-chain commitment is a Merkle root over checkpoint leaves:

    leaf_i = H(step_i || H(state_i) || H(batches since i-1) || seed || metrics_i)

Verifier side: sample random segments (challenge seed can be a block hash,
making challenges unpredictable); the prover reveals the two enclosing
checkpoints + Merkle proofs; the verifier re-executes the segment and checks
the reproduced state matches the committed one within tolerance delta.

Forging a trace that passes replay requires actually performing equivalent
gradient-descent work (Jia et al., IEEE S&P 2021) — this is what makes the
credit *computationally* unforgeable rather than merely signed.

Determinism notes: traced training uses plain SGD (no momentum), so a
checkpoint's full state (params + buffers) is sufficient to replay the next
segment; batch composition is recorded explicitly, not re-derived from RNG.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from ..crypto import hash_obj, merkle_root, merkle_proof, verify_merkle_proof


# ------------------------- state serialization ------------------------- #
def flat_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Full state (parameters AND buffers, e.g. BatchNorm running stats)."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_hash(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].contiguous().numpy().tobytes())
    return h.hexdigest()


def load_state(model: nn.Module, state: dict[str, torch.Tensor],
               device: str = "cpu") -> nn.Module:
    model.load_state_dict({k: v.to(device) for k, v in state.items()})
    return model.to(device)


def state_max_diff(a: dict[str, torch.Tensor],
                   b: dict[str, torch.Tensor]) -> float:
    diffs = []
    for k in a:
        if a[k].dtype.is_floating_point:
            diffs.append((a[k] - b[k]).abs().max().item())
        else:
            diffs.append(float((a[k] != b[k]).any()))
    return max(diffs) if diffs else 0.0


# ----------------------------- trace types ----------------------------- #
@dataclass
class Checkpoint:
    step: int
    state: dict[str, torch.Tensor]        # kept off-chain by the prover
    batch_indices: list[list[int]]        # batches consumed since previous cp
    metrics: dict = field(default_factory=dict)

    def leaf(self, seed: int) -> str:
        return hash_obj({
            "step": self.step,
            "state_hash": state_hash(self.state),
            "batches_hash": hash_obj(self.batch_indices),
            "seed": seed,
            "metrics": self.metrics,
        })


@dataclass
class TrainingTrace:
    seed: int
    lr: float
    batch_size: int
    checkpoints: list[Checkpoint] = field(default_factory=list)

    def leaves(self) -> list[str]:
        return [c.leaf(self.seed) for c in self.checkpoints]

    def root(self) -> str:
        return merkle_root(self.leaves())

    @property
    def total_steps(self) -> int:
        return self.checkpoints[-1].step if self.checkpoints else 0


# ----------------------------- prover side ----------------------------- #
def _sgd_steps(model: nn.Module, dataset: Dataset,
               batches: list[list[int]], lr: float,
               device: str = "cpu") -> nn.Module:
    """Plain-SGD steps over explicit batch index lists (replay-exact)."""
    model = model.to(device).train()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)
    for idx in batches:
        x = torch.stack([dataset[i][0] for i in idx]).to(device)
        y = torch.stack([torch.as_tensor(dataset[i][1]) for i in idx]).to(device)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    return model


def traced_train(model: nn.Module, dataset: Dataset, steps: int,
                 checkpoint_every: int = 10, lr: float = 0.01,
                 batch_size: int = 32, seed: int = 0,
                 device: str = "cpu") -> tuple[nn.Module, TrainingTrace]:
    """Train `steps` SGD steps, recording a replay-verifiable trace."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        # same-device replay must be bit-reproducible
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(seed)
    trace = TrainingTrace(seed=seed, lr=lr, batch_size=batch_size)
    trace.checkpoints.append(Checkpoint(step=0, state=flat_state(model),
                                        batch_indices=[]))
    model = model.to(device)
    pending: list[list[int]] = []
    for step in range(1, steps + 1):
        idx = rng.choice(len(dataset), size=min(batch_size, len(dataset)),
                         replace=False).tolist()
        model = _sgd_steps(model, dataset, [idx], lr, device)
        pending.append(idx)
        if step % checkpoint_every == 0 or step == steps:
            trace.checkpoints.append(Checkpoint(
                step=step, state=flat_state(model),
                batch_indices=pending,
                metrics={"n_batches": len(pending)}))
            pending = []
    return model, trace


# ---------------------------- verifier side ---------------------------- #
@dataclass
class VerificationResult:
    ok: bool
    checked_segments: list[int]
    max_diffs: list[float]
    reason: str = "ok"


def verify_trace(model_factory, dataset: Dataset, trace: TrainingTrace,
                 committed_root: str, n_challenges: int = 2,
                 tolerance: float = 1e-4, challenge_seed: int = 0,
                 device: str = "cpu") -> VerificationResult:
    """Spot-check replay verification against an on-chain committed root.

    model_factory() must build the model architecture (weights are loaded
    from the revealed checkpoint). challenge_seed should come from an
    unpredictable public value (e.g. previous block hash).
    """
    leaves = trace.leaves()
    if merkle_root(leaves) != committed_root:
        return VerificationResult(False, [], [], "trace root != committed root")
    n_seg = len(trace.checkpoints) - 1
    if n_seg < 1:
        return VerificationResult(False, [], [], "empty trace")

    rng = np.random.default_rng(challenge_seed)
    segments = rng.choice(n_seg, size=min(n_challenges, n_seg),
                          replace=False).tolist()
    diffs = []
    for si in segments:
        start, end = trace.checkpoints[si], trace.checkpoints[si + 1]
        # 1. revealed checkpoints must match their committed leaves
        for cp, li in ((start, si), (end, si + 1)):
            proof = merkle_proof(leaves, li)
            if cp.leaf(trace.seed) != leaves[li] or \
                    not verify_merkle_proof(committed_root, proof):
                return VerificationResult(False, segments, diffs,
                                          f"leaf {li} fails Merkle check")
        # 2. re-execute the segment from the revealed start state
        model = model_factory()
        load_state(model, start.state, device)
        model = _sgd_steps(model, dataset, end.batch_indices, trace.lr, device)
        diff = state_max_diff(flat_state(model), end.state)
        diffs.append(diff)
        if diff > tolerance:
            return VerificationResult(
                False, segments, diffs,
                f"segment {si} replay diff {diff:.3e} > tol {tolerance:.0e}")
    return VerificationResult(True, segments, diffs)


# ------------------------------ adversary ------------------------------ #
def forge_trace(honest_trace: TrainingTrace, mode: str = "fake_end") -> TrainingTrace:
    """Adversarial traces for E4: claim work without doing it.

    fake_end:  replace final states with random weights (fabricated result)
    lazy:      skip training in the last segment (reuse earlier state)
    """
    forged = copy.deepcopy(honest_trace)
    if mode == "fake_end":
        for cp in forged.checkpoints[1:]:
            cp.state = {k: torch.randn_like(v) if v.dtype.is_floating_point
                        else v for k, v in cp.state.items()}
    elif mode == "lazy":
        for i in range(1, len(forged.checkpoints)):
            forged.checkpoints[i].state = forged.checkpoints[0].state
    else:
        raise ValueError(mode)
    return forged
