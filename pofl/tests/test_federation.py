import pytest

torch = pytest.importorskip("torch")

from pofl.chain import Blockchain
from pofl.chain.transactions import make_model_update
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.crypto import KeyPair
from pofl.fl.data import dirichlet_partition, load_synthetic
from pofl.fl.federation import Federation, HospitalNode, build_federation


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


def test_canary_federation_end_to_end_chain_attested_blocks(data):
    train, test = data
    canary = load_synthetic(120, seed=77)
    parts = dirichlet_partition(train, 4, beta=0.5, seed=0)
    keypairs = [KeyPair() for _ in range(4)]
    addrs = [kp.address for kp in keypairs]
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}
    engine = ProofOfFederatedLearning(
        addrs, pubkeys, require_attestations=True, require_two_phase=True)
    chain = Blockchain(consensus_validator=engine.validate)

    hospitals = [
        HospitalNode(f"hospital-{i}", parts[i], keypair=keypairs[i],
                     lazy=(i == 3))
        for i in range(4)
    ]
    pending_txs = []

    def credit_sink(hosp, trace, root, workload):
        peers = [kp for kp in keypairs if kp.address != hosp.keypair.address]
        sigs = {
            p.address: engine.attest_credit(p, root, workload, hosp.keypair.address)
            for p in peers[:engine.f + 1]
        }
        pending_txs.append(engine.make_credit_tx(
            hosp.keypair, proof_root=root, workload=workload, verifier_sigs=sigs))

    fed = Federation(
        hospitals, test, model_name="medcnn", in_channels=3, num_classes=9,
        device="cpu", m0=1, use_variants=False, local_steps=20,
        checkpoint_every=10, lr=0.02, batch_size=32, verify_rate=1.0,
        verification_mode="canary_anchored", canary_dataset=canary,
        canary_every_segments=2,
        prev_block_hash_fn=lambda: chain.head.block_hash,
        credit_sink=credit_sink)

    for r in range(2):
        pending_txs.clear()
        rec = fed.run_round(r)
        assert rec.proofs_ok["hospital-3"] is False
        assert rec.extra["accepted"] == 3
        assert rec.extra["verification_mode"] == "canary_anchored"
        proposer_addr = engine.select_proposer(chain)
        proposer_kp = next(kp for kp in keypairs if kp.address == proposer_addr)
        if engine.is_bootstrap(chain):
            b0 = engine.propose(chain, list(pending_txs), proposer_kp)
            assert b0 is not None
            engine.gather_prepares(b0, keypairs[:3])
            engine.gather_commits(b0, keypairs[:3])
            ok0, reason0 = chain.add_block(b0)
            assert ok0, reason0
            pending_txs.clear()
            proposer_addr = engine.select_proposer(chain)
            proposer_kp = next(kp for kp in keypairs if kp.address == proposer_addr)
        mu_tx = make_model_update(
            proposer_kp, r, rec.extra["model_hash"], {"acc": rec.global_acc})
        block = engine.propose(chain, pending_txs + [mu_tx], proposer_kp)
        assert block is not None
        engine.gather_prepares(block, keypairs[:3])
        engine.gather_commits(block, keypairs[:3])
        ok, reason = chain.add_block(block)
        assert ok, reason

    assert chain.height == 3
    assert len(chain.credits) == 6
    assert len(chain.model_updates) == 2
    assert all(c["owner"] != keypairs[3].address for c in chain.credits.values())
