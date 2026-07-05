import pytest

torch = pytest.importorskip("torch")

from pofl.fl.data import load_synthetic
from pofl.fl.federation import build_federation


FED_KW = dict(model_name="medcnn", in_channels=3, num_classes=9,
              device="cpu", m0=2, k_folds=3, kfold_epochs=1,
              local_steps=25, checkpoint_every=5, lr=0.02, batch_size=32,
              verify_rate=0.5)


@pytest.fixture(scope="module")
def data():
    return load_synthetic(800, seed=0), load_synthetic(300, seed=99)


def test_federation_learns_and_proofs_verify(data):
    train, test = data
    fed = build_federation(train, test, n_hospitals=4, beta=0.5, **FED_KW)
    hist = fed.run(3)
    assert all(all(r.proofs_ok.values()) for r in hist)
    assert hist[-1].global_acc > hist[0].global_acc * 0.9  # no collapse
    assert hist[-1].global_acc > 0.2                       # actually learns
    # provenance hash recorded each round
    assert all(len(r.extra["model_hash"]) == 64 for r in hist)


def test_federation_rejects_lazy_node(data):
    train, test = data
    fed = build_federation(train, test, n_hospitals=4, beta=0.5, **FED_KW)
    fed.hospitals[2].lazy = True
    rec = fed.run_round(0)
    assert rec.proofs_ok["hospital-2"] is False       # forged trace caught
    assert sum(rec.proofs_ok.values()) == 3           # honest nodes accepted
    assert rec.extra["accepted"] == 3


def test_federation_robust_aggregation_survives_poison(data):
    train, test = data
    clean = build_federation(train, test, n_hospitals=4, beta=0.5,
                             aggregator="median", **FED_KW)
    clean.run(2)
    poisoned = build_federation(train, test, n_hospitals=4, beta=0.5,
                                aggregator="median", **FED_KW)
    poisoned.hospitals[0].poisoned = True
    poisoned.run(2)
    # label-flip proofs still verify (training was real) ...
    assert all(all(r.proofs_ok.values()) for r in poisoned.history)
    # ... but median aggregation keeps global accuracy in family
    assert poisoned.history[-1].global_acc > \
        clean.history[-1].global_acc * 0.5
