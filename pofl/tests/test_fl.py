import pytest

torch = pytest.importorskip("torch")

from pofl.fl.aggregation import coordinate_median, fedavg, krum, trimmed_mean
from pofl.fl.allocation import NodeSpec, allocate_variants
from pofl.fl.data import dirichlet_partition, iid_partition, load_synthetic
from pofl.fl.kfold import (VariantScore, evaluate, kfold_indices,
                           kfold_validate_variants, select_best)
from pofl.fl.models import (MedCNN, flatten_weights, load_flat_weights,
                            make_model, model_hash)
from pofl.fl.proof import (flat_state, forge_trace, state_hash, state_max_diff,
                           traced_train, verify_trace)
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
