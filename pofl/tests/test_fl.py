import pytest

torch = pytest.importorskip("torch")

from pofl.fl.aggregation import coordinate_median, fedavg, krum, trimmed_mean
from pofl.fl.allocation import NodeSpec, allocate_variants, effective_weights
from pofl.fl.data import dirichlet_partition, iid_partition, load_synthetic
from pofl.fl.kfold import (VariantScore, evaluate, kfold_indices,
                           kfold_validate_variants, select_best)
from pofl.fl.models import (LoRALinear, MedCNN, flatten_weights,
                            load_flat_weights, make_model, model_hash,
                            param_counts)
from pofl.fl.proof import (flat_state, forge_trace, state_hash, state_max_diff,
                           traced_train, verify_trace, verify_trace_canary)
from pofl.fl.variants import generate_variants


# ------------------------------ models --------------------------------- #
def test_model_deterministic_init_and_hash():
    m1 = make_model(seed=42)
    m2 = make_model(seed=42)
    assert model_hash(m1) == model_hash(m2)
    m3 = make_model(seed=43)
    assert model_hash(m1) != model_hash(m3)


def test_flatten_load_roundtrip():
    m = make_model(seed=0)
    flat = flatten_weights(m)
    m2 = make_model(seed=1)
    load_flat_weights(m2, flat)
    assert torch.equal(flatten_weights(m2), flat)


# ------------------------------ variants ------------------------------- #
def test_variant_generation_deterministic_and_distinct():
    base = make_model(seed=0)
    v1 = generate_variants(base, m=4, seed=7)
    v2 = generate_variants(base, m=4, seed=7)
    assert [model_hash(a) for a in v1] == [model_hash(b) for b in v2]
    hashes = {model_hash(v) for v in v1}
    assert len(hashes) == 4  # all distinct
    assert model_hash(base) not in hashes
    v3 = generate_variants(base, m=4, seed=8)
    assert model_hash(v3[0]) != model_hash(v1[0])


# ------------------------------ k-fold --------------------------------- #
def test_kfold_indices_no_overlap():
    folds = kfold_indices(100, 5, seed=0)
    all_val = [i for _, val in folds for i in val]
    assert sorted(all_val) == list(range(100))  # each sample in exactly 1 fold
    for train, val in folds:
        assert not set(train) & set(val)


def test_select_best_mean_then_variance():
    scores = [
        VariantScore(0, [0.90, 0.91, 0.89]),   # high mean, low var
        VariantScore(1, [0.99, 0.60, 0.99]),   # similar mean, huge var
        VariantScore(2, [0.30, 0.31, 0.30]),   # dominated (1.5x gate)
    ]
    assert select_best(scores).variant_id == 0


def test_kfold_validation_learns_synthetic():
    ds = load_synthetic(n=600, seed=0)
    base = make_model(seed=0)
    variants = generate_variants(base, m=2, seed=0)
    scores = kfold_validate_variants(variants, ds, k=3, epochs=5, lr=0.01)
    best = select_best(scores)
    assert best.mean > 0.4  # trivial synthetic task must be learnable


# ------------------------------ allocation ----------------------------- #
def test_allocation_proportional_to_demand():
    nodes = [NodeSpec("a", demand=4, dataset_size=1),
             NodeSpec("b", demand=1, dataset_size=1)]
    m = allocate_variants(nodes, m0=4)
    assert m["a"] > m["b"]


def test_allocation_inverse_to_dataset_size():
    nodes = [NodeSpec("a", demand=1, dataset_size=10),
             NodeSpec("b", demand=1, dataset_size=1)]
    m = allocate_variants(nodes, m0=4)
    assert m["b"] > m["a"]


def test_allocation_throughput_extension():
    nodes = [NodeSpec("fast", 1, 1, throughput=10),
             NodeSpec("slow", 1, 1, throughput=1)]
    base = allocate_variants(nodes, m0=4, gamma=0.0)
    het = allocate_variants(nodes, m0=4, gamma=0.5)
    assert base["fast"] == base["slow"]      # original formula is blind
    assert het["fast"] > het["slow"]         # extension sees heterogeneity


# ------------------------------ partition ------------------------------ #
def test_dirichlet_partition_covers_all():
    ds = load_synthetic(n=500)
    parts = dirichlet_partition(ds, 4, beta=0.5, seed=0)
    assert sum(len(p) for p in parts) == 500
    assert min(len(p) for p in parts) >= 10


def test_dirichlet_skew_increases_as_beta_drops():
    import numpy as np
    ds = load_synthetic(n=2000)

    def skew(beta):
        parts = dirichlet_partition(ds, 4, beta=beta, seed=1)
        dists = []
        for p in parts:
            labels = [int(p[i][1]) for i in range(len(p))]
            hist = np.bincount(labels, minlength=9) / len(labels)
            dists.append(hist)
        return np.std(dists, axis=0).mean()

    assert skew(0.1) > skew(100.0)


# ------------------------------ aggregation ---------------------------- #
def test_fedavg_weighted():
    u = [torch.ones(4), torch.zeros(4)]
    out = fedavg(u, weights=[3.0, 1.0])
    assert torch.allclose(out, torch.full((4,), 0.75))


def test_robust_aggregators_resist_outlier():
    honest = [torch.ones(8) + 0.01 * i for i in range(4)]
    poisoned = honest + [torch.full((8,), 1000.0)]
    assert coordinate_median(poisoned).max() < 2.0
    assert trimmed_mean(poisoned).max() < 2.0
    assert krum(poisoned, f=1).max() < 2.0
    assert fedavg(poisoned).max() > 100.0  # plain mean is corrupted


# ------------------------------ proofs --------------------------------- #
@pytest.fixture(scope="module")
def proof_setup():
    ds = load_synthetic(n=200, seed=3)
    factory = lambda: make_model(seed=11)
    model = factory()
    trained, trace = traced_train(model, ds, steps=20, checkpoint_every=5,
                                  lr=0.01, batch_size=16, seed=5)
    return ds, factory, trace


def test_honest_trace_verifies(proof_setup):
    ds, factory, trace = proof_setup
    res = verify_trace(factory, ds, trace, trace.root(), n_challenges=3,
                       challenge_seed=1)
    assert res.ok, res.reason


def test_forged_trace_rejected(proof_setup):
    ds, factory, trace = proof_setup
    forged = forge_trace(trace, "fake_end")
    # forged trace root differs -> caught immediately against commitment
    res = verify_trace(factory, ds, forged, trace.root(), challenge_seed=1)
    assert not res.ok
    # even against its own root, replay fails
    res2 = verify_trace(factory, ds, forged, forged.root(), n_challenges=3,
                        challenge_seed=1)
    assert not res2.ok


def test_lazy_trace_rejected(proof_setup):
    ds, factory, trace = proof_setup
    lazy = forge_trace(trace, "lazy")
    res = verify_trace(factory, ds, lazy, lazy.root(), n_challenges=3,
                       challenge_seed=1)
    assert not res.ok


def test_trace_replay_bit_reproducibility(proof_setup):
    """Same seed + same batches -> replay diff should be ~0 on same device."""
    ds, factory, trace = proof_setup
    res = verify_trace(factory, ds, trace, trace.root(), n_challenges=2,
                       tolerance=1e-4, challenge_seed=2)
    assert res.ok
    assert max(res.max_diffs) < 1e-4


def test_canary_anchored_zero_private_data_and_tamper_detection():
    priv = load_synthetic(n=200, seed=10)
    canary = load_synthetic(n=100, seed=20)
    canary_wrong = load_synthetic(n=100, seed=99)
    factory = lambda: make_model(seed=17)
    prev_h = "ab" * 32
    _, trace = traced_train(
        factory(), priv, steps=20, checkpoint_every=5, lr=0.02, batch_size=16,
        seed=5, prev_block_hash=prev_h, canary_dataset=canary,
        canary_every_segments=2)
    assert trace.verification_mode == "canary_anchored"
    kinds = [cp.segment_kind for cp in trace.checkpoints[1:]]
    assert kinds == ["private", "canary", "private", "canary"]

    res = verify_trace_canary(
        factory, canary, trace, trace.root(), n_challenges=2,
        prev_block_hash=prev_h)
    assert res.ok, res.reason
    assert all(trace.checkpoints[s + 1].segment_kind == "canary"
               for s in res.checked_segments)

    # wrong canary data fails batch-hash check
    res_bad_data = verify_trace_canary(
        factory, canary_wrong, trace, trace.root(), n_challenges=2,
        prev_block_hash=prev_h)
    assert not res_bad_data.ok

    # lazy & fake_end forgeries fail
    for mode in ("lazy", "fake_end"):
        bad = forge_trace(trace, mode=mode)
        assert not verify_trace_canary(
            factory, canary, bad, bad.root(), n_challenges=2,
            prev_block_hash=prev_h).ok


def test_partial_forgery_exact_segment_count():
    ds = load_synthetic(n=200, seed=3)
    factory = lambda: make_model(seed=11)
    _, trace = traced_train(factory(), ds, steps=50, checkpoint_every=5,
                            lr=0.01, batch_size=16, seed=5)
    partial = forge_trace(trace, mode="partial", k_forged=2)
    from pofl.fl.proof import _verify_segments
    per_seg = [
        _verify_segments(factory, ds, partial, partial.root(), [si], 1e-4, "cpu").ok
        for si in range(10)
    ]
    assert per_seg == [True] * 8 + [False, False]


def test_resnet50_and_vit_b16_lora_replay():
    r50 = make_model("resnet50", num_classes=9, seed=0)
    total_r50, _ = param_counts(r50)
    assert total_r50 > 20_000_000

    factory = lambda: make_model("vit_b16_lora", num_classes=9, seed=1, lora_rank=4)
    vit = factory()
    total_vit, trainable_vit = param_counts(vit)
    assert total_vit > 80_000_000
    assert trainable_vit < 3_000_000
    assert len(flat_state(vit, trainable_only=True)) < len(flat_state(vit))

    ds224 = load_synthetic(n=4, size=224, seed=2)
    _, trace = traced_train(
        vit, ds224, steps=2, checkpoint_every=1, lr=0.01, batch_size=2,
        seed=3, trainable_only=True)
    res = verify_trace(factory, ds224, trace, trace.root(), n_challenges=1,
                       tolerance=1e-4, challenge_seed=0)
    assert res.ok, res.reason


def test_allocation_preserves_total_budget_and_effective_weights():
    nodes = [
        NodeSpec("ws-4090", 1.0, 1.0, throughput=4.0),
        NodeSpec("spark-1", 1.0, 1.0, throughput=1.0),
        NodeSpec("spark-2", 1.0, 1.0, throughput=1.0),
        NodeSpec("spark-3", 1.0, 1.0, throughput=1.0),
    ]
    for gamma in (0.0, 0.25, 0.5):
        alloc = allocate_variants(nodes, m0=8, alpha=0.4, beta=0.4,
                                  gamma=gamma, m_max=32, preserve_total=True)
        assert sum(alloc.values()) == 32
        a, b, g = effective_weights(0.4, 0.4, gamma)
        assert a + b + g == pytest.approx(1.0)


def test_canary_requires_private_segments():
    priv = load_synthetic(n=100, seed=10)
    canary = load_synthetic(n=64, seed=20)
    factory = lambda: make_model(seed=17)
    _, trace = traced_train(
        factory(), priv, steps=4, checkpoint_every=2, lr=0.02, batch_size=16,
        seed=5, canary_dataset=canary, canary_every_segments=1)
    assert all(cp.segment_kind == "canary" for cp in trace.checkpoints[1:])
    res_strict = verify_trace_canary(
        factory, canary, trace, trace.root(), n_challenges=1,
        require_private_progress=True)
    assert not res_strict.ok
    assert "no private segments" in res_strict.reason
    res_relaxed = verify_trace_canary(
        factory, canary, trace, trace.root(), n_challenges=1,
        require_private_progress=False)
    assert res_relaxed.ok, res_relaxed.reason


def test_canary_rejects_partial_frozen_private_segment():
    import copy

    priv = load_synthetic(n=120, seed=10)
    canary = load_synthetic(n=64, seed=20)
    factory = lambda: make_model(seed=17)
    _, trace = traced_train(
        factory(), priv, steps=16, checkpoint_every=4, lr=0.02, batch_size=16,
        seed=5, canary_dataset=canary, canary_every_segments=2)
    # Segment 0 is private (checkpoints 0->1), segment 2 is private (checkpoints 2->3).
    # Keep overall movement >0 and segment 0 active, but freeze segment 2.
    frozen = copy.deepcopy(trace)
    frozen.checkpoints[3].state = copy.deepcopy(frozen.checkpoints[2].state)
    res = verify_trace_canary(
        factory, canary, frozen, frozen.root(), n_challenges=2,
        challenge_nonce="n0", verifier_id="v0", require_private_progress=True)
    assert not res.ok
    assert "private segment" in res.reason


def test_post_commitment_challenge_nonce_and_verifier_diversity():
    priv = load_synthetic(n=120, seed=10)
    canary = load_synthetic(n=64, seed=20)
    factory = lambda: make_model(seed=17)
    _, trace = traced_train(
        factory(), priv, steps=32, checkpoint_every=4, lr=0.02, batch_size=16,
        seed=5, canary_dataset=canary, canary_every_segments=2)
    root = trace.root()
    draws = set()
    for i in range(12):
        res = verify_trace_canary(
            factory, canary, trace, root, n_challenges=2,
            challenge_nonce=f"nonce-{i}", verifier_id=f"verifier-{i}")
        assert res.ok, res.reason
        draws.add(tuple(res.checked_segments))
    assert len(draws) >= 3
