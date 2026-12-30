"""Replay-verifiable Proof of Federated Work.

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

import base64
import copy
import hashlib
import io
import zlib
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from ..crypto import hash_obj, merkle_root, merkle_proof, verify_merkle_proof


def batch_data_hash(x: torch.Tensor, y: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(x.detach().cpu().contiguous().numpy().tobytes())
    h.update(y.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def derive_challenge_seed(prev_block_hash: str, committed_root: str,
                          verifier_id: str = "") -> int:
    raw = (f"{prev_block_hash}:{committed_root}:{verifier_id}"
           if verifier_id else f"{prev_block_hash}:{committed_root}")
    digest = hashlib.sha256(raw.encode()).hexdigest()
    return int(digest[:16], 16)


# ------------------------- state serialization ------------------------- #
def flat_state(model: nn.Module,
               trainable_only: bool = False) -> dict[str, torch.Tensor]:
    """Full state (or trainable parameters + buffers for LoRA replay)."""
    if not trainable_only:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    keep |= {n for n, _ in model.named_buffers()}
    return {k: v.detach().cpu().clone()
            for k, v in model.state_dict().items() if k in keep}


def state_hash(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].contiguous().numpy().tobytes())
    return h.hexdigest()


def load_state(model: nn.Module, state: dict[str, torch.Tensor],
               device: str = "cpu", strict: bool = True) -> nn.Module:
    model.load_state_dict({k: v.to(device) for k, v in state.items()},
                          strict=strict)
    return model.to(device)


def state_max_diff(a: dict[str, torch.Tensor],
                   b: dict[str, torch.Tensor]) -> float:
    diffs = []
    for k in a:
        if k not in b:
            continue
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
    batch_hashes: list[str] = field(default_factory=list)
    segment_kind: str = "private"         # "private" or "canary"
    metrics: dict = field(default_factory=dict)

    def leaf(self, seed: int, prev_block_hash: str = "") -> str:
        return hash_obj({
            "step": self.step,
            "state_hash": state_hash(self.state),
            "batches_hash": hash_obj(self.batch_indices),
            "batch_hashes": hash_obj(self.batch_hashes),
            "segment_kind": self.segment_kind,
            "seed": seed,
            "prev_block_hash": prev_block_hash,
            "metrics": self.metrics,
        })


@dataclass
class TrainingTrace:
    seed: int
    lr: float
    batch_size: int
    checkpoints: list[Checkpoint] = field(default_factory=list)
    prev_block_hash: str = ""
    trainable_only: bool = False
    verification_mode: str = "in_silo"

    def leaves(self) -> list[str]:
        return [c.leaf(self.seed, self.prev_block_hash)
                for c in self.checkpoints]

    def root(self) -> str:
        return merkle_root(self.leaves())

    @property
    def total_steps(self) -> int:
        return self.checkpoints[-1].step if self.checkpoints else 0


# ----------------------------- prover side ----------------------------- #
def _sgd_steps(model: nn.Module, dataset: Dataset,
               batches: list[list[int]], lr: float,
               device: str = "cpu",
               trainable_only: bool = False) -> tuple[nn.Module, list[str]]:
    """Plain-SGD steps over explicit batch index lists (replay-exact)."""
    model = model.to(device).train()
    loss_fn = nn.CrossEntropyLoss()
    params = ([p for p in model.parameters() if p.requires_grad]
              if trainable_only else list(model.parameters()))
    opt = torch.optim.SGD(params, lr=lr, momentum=0.0)
    hashes: list[str] = []
    for idx in batches:
        x = torch.stack([dataset[i][0] for i in idx]).to(device)
        y = torch.stack([torch.as_tensor(dataset[i][1]) for i in idx]).to(device)
        hashes.append(batch_data_hash(x, y))
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    return model, hashes


def traced_train(model: nn.Module, dataset: Dataset, steps: int,
                 checkpoint_every: int = 10, lr: float = 0.01,
                 batch_size: int = 32, seed: int = 0,
                 device: str = "cpu",
                 prev_block_hash: str = "",
                 trainable_only: bool = False,
                 canary_dataset: Dataset | None = None,
                 canary_every_segments: int = 0) -> tuple[nn.Module, TrainingTrace]:
    """Train `steps` SGD steps, recording a replay-verifiable trace."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        # same-device replay must be bit-reproducible
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(seed)
    canary_mode = canary_dataset is not None and canary_every_segments > 0
    trace = TrainingTrace(
        seed=seed, lr=lr, batch_size=batch_size,
        prev_block_hash=prev_block_hash,
        trainable_only=trainable_only,
        verification_mode="canary_anchored" if canary_mode else "in_silo",
    )
    trace.checkpoints.append(
        Checkpoint(step=0, state=flat_state(model, trainable_only=trainable_only),
                   batch_indices=[], batch_hashes=[], segment_kind="init"))
    model = model.to(device)
    pending_idx: list[list[int]] = []
    pending_hashes: list[str] = []
    n_seg_total = max(1, (steps + checkpoint_every - 1) // checkpoint_every)
    had_canary = False
    canary_rng = np.random.default_rng(
        derive_challenge_seed(prev_block_hash or "0", f"canary:{seed}"))
    for step in range(1, steps + 1):
        seg_idx = (step - 1) // checkpoint_every
        is_canary = False
        if canary_mode:
            is_canary = ((seg_idx + 1) % canary_every_segments == 0 or
                         (seg_idx == n_seg_total - 1 and not had_canary))
        ds_cur = canary_dataset if is_canary else dataset
        cur_rng = canary_rng if is_canary else rng
        idx = cur_rng.choice(len(ds_cur), size=min(batch_size, len(ds_cur)),
                             replace=False).tolist()
        model, bh = _sgd_steps(model, ds_cur, [idx], lr, device,
                               trainable_only=trainable_only)
        pending_idx.append(idx)
        pending_hashes.extend(bh)
        if step % checkpoint_every == 0 or step == steps:
            if is_canary:
                had_canary = True
            trace.checkpoints.append(Checkpoint(
                step=step,
                state=flat_state(model, trainable_only=trainable_only),
                batch_indices=pending_idx,
                batch_hashes=pending_hashes,
                segment_kind="canary" if is_canary else "private",
                metrics={"n_batches": len(pending_idx)}))
            pending_idx = []
            pending_hashes = []
    return model, trace


# ---------------------------- verifier side ---------------------------- #
@dataclass
class VerificationResult:
    ok: bool
    checked_segments: list[int]
    max_diffs: list[float]
    reason: str = "ok"


def _verify_segments(model_factory, dataset: Dataset, trace: TrainingTrace,
                     committed_root: str, segments: list[int],
                     tolerance: float, device: str) -> VerificationResult:
    leaves = trace.leaves()
    diffs: list[float] = []
    for si in segments:
        start, end = trace.checkpoints[si], trace.checkpoints[si + 1]
        for cp, li in ((start, si), (end, si + 1)):
            proof = merkle_proof(leaves, li)
            if (cp.leaf(trace.seed, trace.prev_block_hash) != leaves[li]
                    or not verify_merkle_proof(committed_root, proof)):
                return VerificationResult(False, segments, diffs,
                                          f"leaf {li} fails Merkle check")
        model = model_factory()
        load_state(model, start.state, device, strict=not trace.trainable_only)
        model, rep_hashes = _sgd_steps(
            model, dataset, end.batch_indices, trace.lr, device,
            trainable_only=trace.trainable_only)
        if end.batch_hashes and rep_hashes != end.batch_hashes:
            return VerificationResult(
                False, segments, diffs,
                f"segment {si} batch data commitment mismatch")
        diff = state_max_diff(
            flat_state(model, trainable_only=trace.trainable_only), end.state)
        diffs.append(diff)
        if diff > tolerance:
            return VerificationResult(
                False, segments, diffs,
                f"segment {si} replay diff {diff:.3e} > tol {tolerance:.0e}")
    return VerificationResult(True, segments, diffs)


def verify_trace(model_factory, dataset: Dataset, trace: TrainingTrace,
                 committed_root: str, n_challenges: int = 2,
                 tolerance: float = 1e-4,
                 challenge_seed: int | None = None,
                 prev_block_hash: str | None = None,
                 challenge_nonce: str | None = None,
                 verifier_id: str = "",
                 device: str = "cpu") -> VerificationResult:
    """Spot-check replay verification against an on-chain committed root."""
    leaves = trace.leaves()
    if merkle_root(leaves) != committed_root:
        return VerificationResult(False, [], [], "trace root != committed root")
    n_seg = len(trace.checkpoints) - 1
    if n_seg < 1:
        return VerificationResult(False, [], [], "empty trace")
    if challenge_seed is not None:
        c_seed = challenge_seed
    else:
        beacon = (challenge_nonce if challenge_nonce is not None
                  else (prev_block_hash if prev_block_hash is not None
                        else trace.prev_block_hash))
        c_seed = derive_challenge_seed(
            beacon, committed_root, verifier_id=verifier_id)
    rng = np.random.default_rng(c_seed)
    segments = rng.choice(n_seg, size=min(n_challenges, n_seg),
                          replace=False).tolist()
    return _verify_segments(
        model_factory, dataset, trace, committed_root, segments,
        tolerance, device)


def verify_trace_canary(model_factory, canary_dataset: Dataset,
                        trace: TrainingTrace, committed_root: str,
                        n_challenges: int = 2, tolerance: float = 1e-4,
                        prev_block_hash: str = "",
                        challenge_seed: int | None = None,
                        challenge_nonce: str | None = None,
                        verifier_id: str = "",
                        device: str = "cpu",
                        require_private_progress: bool = True) -> VerificationResult:
    """Zero-raw-data-disclosure replay: verifies ONLY public-canary segments."""
    leaves = trace.leaves()
    if merkle_root(leaves) != committed_root:
        return VerificationResult(False, [], [], "trace root != committed root")
    n_seg = len(trace.checkpoints) - 1
    if n_seg < 1:
        return VerificationResult(False, [], [], "empty trace")
    if require_private_progress:
        if state_max_diff(trace.checkpoints[0].state,
                          trace.checkpoints[-1].state) <= 1e-7:
            return VerificationResult(
                False, [], [], "zero weight progress across trace")
        priv_segs = [si for si in range(n_seg)
                     if trace.checkpoints[si + 1].segment_kind == "private"]
        if not priv_segs:
            return VerificationResult(
                False, [], [], "no private segments in trace")
        if any(
            state_max_diff(trace.checkpoints[si].state,
                           trace.checkpoints[si + 1].state) <= 1e-7
            for si in priv_segs
        ):
            return VerificationResult(
                False, [], [], "zero weight progress in private segment")
    canary_segs = [si for si in range(n_seg)
                   if trace.checkpoints[si + 1].segment_kind == "canary"]
    if not canary_segs:
        return VerificationResult(False, [], [], "no canary segments in trace")
    if challenge_seed is not None:
        c_seed = challenge_seed
    else:
        beacon = (challenge_nonce if challenge_nonce is not None
                  else (prev_block_hash or trace.prev_block_hash))
        c_seed = derive_challenge_seed(
            beacon, committed_root, verifier_id=verifier_id)
    rng = np.random.default_rng(c_seed)
    chosen = rng.choice(canary_segs, size=min(n_challenges, len(canary_segs)),
                        replace=False).tolist()
    return _verify_segments(
        model_factory, canary_dataset, trace, committed_root, chosen,
        tolerance, device)


# ------------------------------ adversary ------------------------------ #
def forge_trace(honest_trace: TrainingTrace, mode: str = "fake_end",
                k_forged: int = 1, seed: int = 0) -> TrainingTrace:
    """Adversarial traces for E4 / E3-d: claim work without doing it.

    fake_end:  replace post-init states with random weights
    lazy:      skip training entirely (reuse initial checkpoint state)
    partial:   skip training in exactly `k_forged` trailing segments
    """
    forged = copy.deepcopy(honest_trace)
    if mode == "fake_end":
        for cp in forged.checkpoints[1:]:
            cp.state = {k: torch.randn_like(v) if v.dtype.is_floating_point
                        else v for k, v in cp.state.items()}
    elif mode == "lazy":
        for i in range(1, len(forged.checkpoints)):
            forged.checkpoints[i].state = copy.deepcopy(
                forged.checkpoints[0].state)
    elif mode == "partial":
        n_seg = len(forged.checkpoints) - 1
        k = max(1, min(k_forged, n_seg))
        anchor = copy.deepcopy(forged.checkpoints[n_seg - k].state)
        for i in range(n_seg - k + 1, len(forged.checkpoints)):
            forged.checkpoints[i].state = copy.deepcopy(anchor)
    else:
        raise ValueError(mode)
    return forged


def _encode_state(state: dict[str, torch.Tensor]) -> str:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in state.items()}, buf)
    return base64.b64encode(zlib.compress(buf.getvalue(), level=6)).decode("ascii")


def _decode_state(b64: str) -> dict[str, torch.Tensor]:
    raw = zlib.decompress(base64.b64decode(b64.encode("ascii")))
    loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    return {k: v for k, v in loaded.items()}


def encode_canary_bundle(trace: TrainingTrace) -> dict:
    """Serialize a TrainingTrace into JSON-safe compressed payload for P2P attestation."""
    return {
        "seed": int(trace.seed),
        "lr": float(trace.lr),
        "batch_size": int(trace.batch_size),
        "prev_block_hash": str(trace.prev_block_hash),
        "trainable_only": bool(trace.trainable_only),
        "verification_mode": str(trace.verification_mode),
        "root": trace.root(),
        "checkpoints": [
            {
                "step": int(cp.step),
                "batch_indices": cp.batch_indices,
                "batch_hashes": cp.batch_hashes,
                "segment_kind": cp.segment_kind,
                "metrics": cp.metrics,
                "state_b64": _encode_state(cp.state),
            }
            for cp in trace.checkpoints
        ],
    }


def verify_canary_bundle(
    bundle: dict,
    model_factory,
    canary_dataset: Dataset,
    expected_root: str | None = None,
    n_challenges: int = 2,
    tolerance: float = 1e-4,
    prev_block_hash: str = "",
    challenge_nonce: str | None = None,
    verifier_id: str = "",
    device: str = "cpu",
) -> VerificationResult:
    """Deserialize a P2P proof bundle and verify its canary replay segments."""
    try:
        cps = [
            Checkpoint(
                step=int(c["step"]),
                state=_decode_state(c["state_b64"]),
                batch_indices=list(c["batch_indices"]),
                batch_hashes=list(c.get("batch_hashes", [])),
                segment_kind=str(c.get("segment_kind", "private")),
                metrics=dict(c.get("metrics", {})),
            )
            for c in bundle["checkpoints"]
        ]
        trace = TrainingTrace(
            seed=int(bundle["seed"]),
            lr=float(bundle["lr"]),
            batch_size=int(bundle["batch_size"]),
            checkpoints=cps,
            prev_block_hash=str(bundle.get("prev_block_hash", "")),
            trainable_only=bool(bundle.get("trainable_only", False)),
            verification_mode=str(bundle.get("verification_mode", "canary_anchored")),
        )
    except Exception as exc:
        return VerificationResult(False, [], [], f"invalid proof bundle: {exc}")
    root = expected_root or trace.root()
    return verify_trace_canary(
        model_factory=model_factory,
        canary_dataset=canary_dataset,
        trace=trace,
        committed_root=root,
        n_challenges=n_challenges,
        tolerance=tolerance,
        prev_block_hash=prev_block_hash or trace.prev_block_hash,
        challenge_nonce=challenge_nonce,
        verifier_id=verifier_id,
        device=device,
    )
