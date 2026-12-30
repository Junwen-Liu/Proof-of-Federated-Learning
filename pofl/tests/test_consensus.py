import pytest

from pofl.chain import Blockchain
from pofl.chain.transactions import make_data
from pofl.consensus.pbft import PBFT
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.consensus.pos import ProofOfStake
from pofl.consensus.pow import ProofOfWork
from pofl.crypto import KeyPair, sha256


@pytest.fixture
def keypairs():
    return [KeyPair() for _ in range(4)]


# ------------------------------- PoW ---------------------------------- #
def test_pow_propose_and_validate():
    kp = KeyPair()
    engine = ProofOfWork(difficulty_bits=12)
    chain = Blockchain(consensus_validator=engine.validate)
    block = engine.propose(chain, [make_data(kp, "h", 10)], kp)
    assert block is not None
    assert int(block.block_hash, 16) < engine.target
    ok, reason = chain.add_block(block)
    assert ok, reason


def test_pow_rejects_insufficient_difficulty():
    kp = KeyPair()
    weak = ProofOfWork(difficulty_bits=8)
    strong = ProofOfWork(difficulty_bits=30)
    chain = Blockchain()
    block = weak.propose(chain, [], kp)
    assert not strong.validate(block, chain)


# ------------------------------- PoS ---------------------------------- #
def test_pos_deterministic_election_and_validation(keypairs):
    stakes = {kp.address: 100.0 for kp in keypairs}
    engine = ProofOfStake(stakes)
    chain = Blockchain(consensus_validator=engine.validate)
    elected = engine.elect(chain.head.block_hash, 1)
    assert elected == engine.elect(chain.head.block_hash, 1)
    proposer = next(kp for kp in keypairs if kp.address == elected)
    block = engine.propose(chain, [], proposer)
    assert block is not None
    ok, reason = chain.add_block(block)
    assert ok, reason
    # a non-elected node cannot propose at the current height
    next_elected = engine.elect(chain.head.block_hash, chain.height + 1)
    loser = next(kp for kp in keypairs if kp.address != next_elected)
    assert engine.propose(chain, [], loser) is None


def test_pos_stake_weighting():
    kps = [KeyPair() for _ in range(2)]
    stakes = {kps[0].address: 1000.0, kps[1].address: 1.0}
    engine = ProofOfStake(stakes)
    wins = sum(engine.elect(sha256(str(i).encode()), i) == kps[0].address
               for i in range(200))
    assert wins > 150  # heavy staker wins overwhelmingly


# ------------------------------- PBFT --------------------------------- #
def test_pbft_requires_quorum(keypairs):
    addrs = [kp.address for kp in keypairs]
    engine = PBFT(addrs, {kp.address: kp.public_pem for kp in keypairs})
    chain = Blockchain(consensus_validator=engine.validate)
    leader = next(kp for kp in keypairs
                  if kp.address == engine.leader(1))
    block = engine.propose(chain, [], leader)
    # without commit signatures: rejected
    assert not engine.validate(block, chain)
    # with fewer than quorum: rejected (f=1, quorum=3)
    engine.gather_commits(block, keypairs[:2])
    assert not engine.validate(block, chain)
    # with quorum: accepted
    engine.gather_commits(block, keypairs[:3])
    ok, reason = chain.add_block(block)
    assert ok, reason


def test_pbft_rejects_wrong_leader(keypairs):
    addrs = [kp.address for kp in keypairs]
    engine = PBFT(addrs, {kp.address: kp.public_pem for kp in keypairs})
    chain = Blockchain()
    wrong = next(kp for kp in keypairs if kp.address != engine.leader(1))
    assert engine.propose(chain, [], wrong) is None


# ------------------------------- PoFL --------------------------------- #
def make_pofl(keypairs, verifier=None):
    return ProofOfFederatedLearning(
        [kp.address for kp in keypairs],
        {kp.address: kp.public_pem for kp in keypairs},
        proof_verifier=verifier)


def register_credit(chain, engine, keypairs, owner, score=1.0):
    """Put a credit on chain via a bootstrap block."""
    from pofl.chain.block import Block
    tx = engine.make_credit_tx(owner, proof_root=sha256(b"root"),
                               workload={"steps": 100, "score": score})
    block = Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                  proposer=owner.address, transactions=[tx],
                  consensus={"type": "pofl-bootstrap", "commit_sigs": {}})
    block.sign(owner)
    saved = chain.consensus_validator
    chain.consensus_validator = None
    ok, reason = chain.add_block(block)
    chain.consensus_validator = saved
    assert ok, reason
    return tx


def test_pofl_full_cycle(keypairs):
    engine = make_pofl(keypairs)
    chain = Blockchain(consensus_validator=engine.validate)
    for kp in keypairs:
        register_credit(chain, engine, keypairs, kp)
    proposer_addr = engine.select_proposer(chain)
    assert proposer_addr is not None
    proposer = next(kp for kp in keypairs if kp.address == proposer_addr)
    block = engine.propose(chain, [make_data(proposer, "rec", 5)], proposer)
    assert block is not None
    engine.gather_commits(block, keypairs)
    ok, reason = chain.add_block(block)
    assert ok, reason
    # spent credit is gone: same credit cannot be used again
    assert block.consensus["credit_id"] in chain.spent_credits


def test_pofl_bootstrap_requires_credit_registration(keypairs):
    engine = make_pofl(keypairs)
    chain = Blockchain(consensus_validator=engine.validate)
    assert engine.is_bootstrap(chain)
    proposer_addr = engine.select_proposer(chain)
    proposer = next(kp for kp in keypairs if kp.address == proposer_addr)
    # bootstrap block without any credit registration is refused
    assert engine.propose(chain, [make_data(proposer, "x", 1)], proposer) is None
    # bootstrap block registering a credit passes end-to-end
    credit = engine.make_credit_tx(proposer, sha256(b"work"),
                                   {"steps": 10, "score": 1.0})
    block = engine.propose(chain, [credit], proposer)
    assert block is not None and block.consensus.get("bootstrap") is True
    engine.gather_commits(block, keypairs)
    ok, reason = chain.add_block(block)
    assert ok, reason
    assert not engine.is_bootstrap(chain)  # credits now exist


def test_pofl_rejects_uncredited_proposer(keypairs):
    engine = make_pofl(keypairs)
    chain = Blockchain(consensus_validator=engine.validate)
    register_credit(chain, engine, keypairs, keypairs[0])
    # keypairs[1] has no credit -> cannot propose
    assert engine.propose(chain, [], keypairs[1]) is None


def test_pofl_rejects_forged_credit(keypairs):
    """Credit verifier (spot-check replay stand-in) rejects bad proofs."""
    engine = make_pofl(keypairs,
                       verifier=lambda payload: payload["proof_root"]
                       != sha256(b"forged"))
    good = engine.make_credit_tx(keypairs[0], sha256(b"honest"),
                                 {"steps": 10, "score": 1.0})
    bad = engine.make_credit_tx(keypairs[0], sha256(b"forged"),
                                {"steps": 10, "score": 1.0})
    assert engine.validate_credit_tx(good)
    assert not engine.validate_credit_tx(bad)


def test_pofl_finality_requires_quorum(keypairs):
    engine = make_pofl(keypairs)
    chain = Blockchain(consensus_validator=engine.validate)
    for kp in keypairs:
        register_credit(chain, engine, keypairs, kp)
    proposer_addr = engine.select_proposer(chain)
    proposer = next(kp for kp in keypairs if kp.address == proposer_addr)
    block = engine.propose(chain, [], proposer)
    engine.gather_commits(block, keypairs[:2])  # below quorum (3 of 4)
    ok, _ = chain.add_block(block)
    assert not ok


# --------------------------- lottery baseline -------------------------- #
def test_pofl_lottery_baseline_uwr():
    """Lottery discards N-1 of N training quanta -> UWR ~ 1/N; chain valid."""
    from pofl.sim import ConsensusSimulator

    def stub_train(keypair, seed=0):
        return (seed % 7) / 7.0, 1.0, 0.01  # score, 1 J, 10 ms

    sim = ConsensusSimulator(n_nodes=4, seed=0)
    res = sim.run_pofl_lottery(3, 5, 64, miner_train=stub_train)
    s = res.summary()
    assert s["blocks"] == 3
    assert abs(s["uwr"] - 0.25) < 0.05          # 1/N with tiny overhead
    # every block was won by a signed proposer and chained correctly
    assert s["total_txs"] == 15


def test_pofl_pacemaker_fallback(keypairs):
    """If the elected proposer is down, attempt k>0 lets another
    credit-holder propose; validators accept the bounded fallback."""
    engine = make_pofl(keypairs)
    chain = Blockchain(consensus_validator=engine.validate)
    for kp in keypairs:
        register_credit(chain, engine, keypairs, kp)
    elected = engine.select_proposer(chain)                 # attempt 0
    fallback = engine.select_proposer(chain, attempt=1)
    assert fallback != elected                              # different node
    # elected node cannot propose with attempt=1, fallback can
    fb_kp = next(kp for kp in keypairs if kp.address == fallback)
    el_kp = next(kp for kp in keypairs if kp.address == elected)
    assert engine.propose(chain, [], el_kp, attempt=1) is None
    block = engine.propose(chain, [], fb_kp, attempt=1)
    assert block is not None and block.consensus["attempt"] == 1
    engine.gather_commits(block, keypairs)
    ok, reason = chain.add_block(block)
    assert ok, reason
    # unbounded attempt claims are rejected
    block2 = engine.propose(chain, [], fb_kp, attempt=1)
    if block2 is not None:
        block2.consensus["attempt"] = 99
        block2.sign(fb_kp)
        engine.gather_commits(block2, keypairs)
        ok, _ = chain.add_block(block2)
        assert not ok


def test_quorum_intersection_all_sizes():
    for n in (4, 5, 6, 7, 8, 16, 32, 128):
        vals = [f"v{i}" for i in range(n)]
        pbft = PBFT(vals)
        pofl = ProofOfFederatedLearning(vals)
        f = (n - 1) // 3
        expected = n - f
        assert pbft.quorum == expected
        assert pofl.quorum == expected
        assert 2 * expected - n >= f + 1


def test_pofl_committee_attestation_and_two_phase(keypairs):
    addrs = [kp.address for kp in keypairs]
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}
    engine = ProofOfFederatedLearning(
        addrs, pubkeys, require_attestations=True, require_two_phase=True)
    chain = Blockchain(consensus_validator=engine.validate)
    root = sha256(b"real-trace")
    workload = {"steps": 40, "score": 1.0}

    # unattested credit rejected
    tx_empty = engine.make_credit_tx(keypairs[0], root, workload)
    assert not engine.validate_credit_tx(tx_empty)

    # self-only attestation rejected
    self_sig = engine.attest_credit(keypairs[0], root, workload, keypairs[0].address)
    tx_self = engine.make_credit_tx(
        keypairs[0], root, workload, verifier_sigs={keypairs[0].address: self_sig})
    assert not engine.validate_credit_tx(tx_self)

    # single peer attestation (1 < f+1=2) rejected
    s1 = engine.attest_credit(keypairs[1], root, workload, keypairs[0].address)
    tx_one = engine.make_credit_tx(
        keypairs[0], root, workload, verifier_sigs={keypairs[1].address: s1})
    assert not engine.validate_credit_tx(tx_one)

    # f+1=2 valid non-owner verifier attestations accepted
    s2 = engine.attest_credit(keypairs[2], root, workload, keypairs[0].address)
    tx_good = engine.make_credit_tx(
        keypairs[0], root, workload,
        verifier_sigs={keypairs[1].address: s1, keypairs[2].address: s2})
    assert engine.validate_credit_tx(tx_good)

    # bootstrap block requires 2-phase prepare_sigs AND commit_sigs without altering block_hash
    boot_addr = engine.select_proposer(chain)
    boot_kp = next(kp for kp in keypairs if kp.address == boot_addr)
    b_sig1 = engine.attest_credit(keypairs[0], root, workload, boot_kp.address)
    b_sig2 = engine.attest_credit(keypairs[1], root, workload, boot_kp.address)
    b_sig3 = engine.attest_credit(keypairs[2], root, workload, boot_kp.address)
    sigs = {kp.address: s for kp, s in zip(keypairs[:3], (b_sig1, b_sig2, b_sig3))
            if kp.address != boot_kp.address}
    if len(sigs) < 2:
        sigs[keypairs[3].address] = engine.attest_credit(
            keypairs[3], root, workload, boot_kp.address)
    boot_credit = engine.make_credit_tx(boot_kp, root, workload, verifier_sigs=sigs)
    block = engine.propose(chain, [boot_credit], boot_kp)
    h_before = block.block_hash
    engine.gather_commits(block, keypairs[:3])
    assert block.block_hash == h_before
    assert not engine.validate(block, chain)  # missing prepare_sigs
    engine.gather_prepares(block, keypairs[:3])
    assert block.block_hash == h_before
    ok, reason = chain.add_block(block)
    assert ok, reason


def test_energy_meter_cpu_only_excludes_gpu_and_sim_summary_identities():
    from pofl.metrics import EnergyMeter
    from pofl.sim import BlockRecord, SimResult

    with EnergyMeter(measure_gpu=False) as m:
        _ = sum(i * i for i in range(5000))
    assert m.report.gpu_energy_j == 0.0
    assert m.report.gpu_provenance == "none"

    sr = SimResult(
        engine="pofl",
        n_nodes=4,
        blocks=[
            BlockRecord(
                height=1, latency_s=0.1, n_txs=10, payload_bytes=64,
                proposer_energy_j=0.5, network_energy_j=10.5,
                validation_energy_j=0.5, useful_energy_j=100.0,
                bft_energy_j=1.0, spot_check_energy_j=9.5),
            BlockRecord(
                height=2, latency_s=0.1, n_txs=10, payload_bytes=64,
                proposer_energy_j=0.5, network_energy_j=10.5,
                validation_energy_j=0.5, useful_energy_j=100.0,
                bft_energy_j=1.0, spot_check_energy_j=9.5),
        ],
        setup={"bootstrap_energy_j": 2.0, "bootstrap_time_s": 0.05},
    ).summary()
    assert abs(sr["marginal_network_energy_j"]
               - (sr["consensus_only_energy_j"] + sr["verification_energy_j"])) < 1e-12
    assert abs(sr["total_network_energy_j"]
               - (sr["marginal_network_energy_j"] + sr["bootstrap_energy_j"])) < 1e-12
    assert abs(sr["full_lifecycle_energy_j"]
               - (sr["total_network_energy_j"] + sr["useful_energy_j"])) < 1e-12
    assert abs(sr["uwr"] - sr["useful_energy_j"] / sr["full_lifecycle_energy_j"]) < 1e-12


def test_pofl_bootstrap_strictly_forbids_data_and_non_credit_txs(keypairs):
    from pofl.chain.block import Block

    engine = make_pofl(keypairs)
    chain = Blockchain(consensus_validator=engine.validate)
    proposer_addr = engine.select_proposer(chain)
    proposer = next(kp for kp in keypairs if kp.address == proposer_addr)
    credit = engine.make_credit_tx(proposer, sha256(b"work-strict"),
                                   {"steps": 10, "score": 1.0})
    data_tx = make_data(proposer, "data-not-allowed-in-bootstrap", 64)
    block = engine.propose(chain, [credit, data_tx], proposer)
    assert block is not None
    assert len(block.transactions) == 1
    assert all(t.tx_type == "CREDIT" for t in block.transactions)

    # Manually crafted spend-free bootstrap block carrying TX_DATA must be rejected
    bad_block = Block(
        index=chain.height + 1, prev_hash=chain.head.block_hash,
        proposer=proposer.address, transactions=[credit, data_tx],
        consensus={"type": "pofl", "bootstrap": True, "attempt": 0,
                   "prepare_sigs": {}, "commit_sigs": {}},
    ).sign(proposer)
    engine.gather_prepares(bad_block, keypairs[:3])
    engine.gather_commits(bad_block, keypairs[:3])
    ok, _ = chain.add_block(bad_block)
    assert not ok


def test_vote_store_reload_preserves_prepare_lock_commit_anti_equivocation(tmp_path):
    from pofl.node import VoteStore

    vs_path = str(tmp_path / "persisted.votes.json")
    vs1 = VoteStore(vs_path)
    bh_a, bh_b = sha256(b"a"), sha256(b"b")
    assert vs1.record_prepare(4, 0, bh_a)
    assert vs1.record_lock(4, 0, bh_a)
    assert vs1.record_commit(4, 0, bh_a)

    vs2 = VoteStore(vs_path)
    assert not vs2.can_prepare(4, 0, bh_b)
    assert not vs2.can_prepare(4, 1, bh_b)
    assert not vs2.can_commit(4, 1, bh_b)
    assert vs2.can_commit(4, 0, bh_a)
