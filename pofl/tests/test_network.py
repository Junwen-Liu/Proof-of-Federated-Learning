"""End-to-end networked test: 4 validator processes-worth of nodes on
localhost exchange real TCP messages and finalize blocks (PoS and PoFL)."""
import asyncio
import json
import os
import socket
import sys

import pytest

from pofl.chain.block import Block
from pofl.chain.transactions import make_data, make_model_update
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.consensus.pos import ProofOfStake
from pofl.crypto import KeyPair, sha256
from pofl.node import ValidatorNode


def _alloc_ports(n: int = 4) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    for _ in range(n):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    return ports


def build_nodes(engine_factory, n=4, base_port=None):
    keypairs = [KeyPair() for _ in range(n)]
    ports = ([base_port + i for i in range(n)]
             if base_port is not None else _alloc_ports(n))
    addrs = [("127.0.0.1", p) for p in ports]
    nodes = []
    for i, kp in enumerate(keypairs):
        peers = [a for j, a in enumerate(addrs) if j != i]
        engine = engine_factory(keypairs)
        node = ValidatorNode(f"node{i}", kp, "127.0.0.1", ports[i],
                             peers, engine, block_interval=0.2)
        nodes.append(node)
    return keypairs, nodes


async def run_cluster(nodes, keypairs, duration=6.0, submit_credits=False):
    for node in nodes:
        await node.start()
    await asyncio.sleep(0.3)
    if submit_credits:
        for node in nodes:
            engine = node.engine
            tx = engine.make_credit_tx(
                node.keypair, proof_root=sha256(node.node_id.encode()),
                workload={"steps": 50, "score": 1.0})
            await node.submit_tx(tx)
        await asyncio.sleep(0.5)
    # patient submits access-control + data transactions at node 0
    for i in range(10):
        await nodes[0].submit_tx(make_data(keypairs[0], f"record{i}", 128))
        await asyncio.sleep(0.05)
    await asyncio.sleep(duration)
    await asyncio.gather(*(node.stop() for node in nodes))


def test_pos_cluster_converges():
    def factory(keypairs):
        return ProofOfStake({kp.address: 100.0 for kp in keypairs})

    keypairs, nodes = build_nodes(factory)
    asyncio.run(run_cluster(nodes, keypairs, duration=4.0))
    heights = [n.chain.height for n in nodes]
    assert max(heights) >= 1, f"no blocks produced: {heights}"
    # all nodes agree on the common prefix
    h = min(heights)
    tips = {n.chain.blocks[h].block_hash for n in nodes}
    assert len(tips) == 1, "nodes diverged"


def test_pofl_cluster_converges():
    shared_pubkeys = {}

    def factory(keypairs):
        for kp in keypairs:
            shared_pubkeys[kp.address] = kp.public_pem
        return ProofOfFederatedLearning(
            [kp.address for kp in keypairs], shared_pubkeys,
            proof_verifier=lambda p: True)  # replay checked in test_fl

    keypairs, nodes = build_nodes(factory)
    asyncio.run(run_cluster(nodes, keypairs, duration=6.0,
                            submit_credits=True))
    heights = [n.chain.height for n in nodes]
    assert max(heights) >= 1, f"no blocks: {heights}"
    h = min(heights)
    tips = {n.chain.blocks[h].block_hash for n in nodes}
    assert len(tips) == 1, "nodes diverged"
    # every non-genesis pofl block spent a credit
    ref = max(nodes, key=lambda n: n.chain.height).chain
    for b in ref.blocks[1:]:
        if b.consensus.get("type") == "pofl" \
                and not b.consensus.get("bootstrap"):
            assert b.consensus["credit_id"] in ref.spent_credits


def test_pofl_two_phase_attested_zero_duplicate_txs():
    keypairs = [KeyPair() for _ in range(4)]
    addrs = [kp.address for kp in keypairs]
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}

    def factory(_kps):
        return ProofOfFederatedLearning(
            addrs, dict(pubkeys),
            require_attestations=True, require_two_phase=True)

    ports = _alloc_ports(4)
    nodes = [
        ValidatorNode(
            f"node{i}", kp, "127.0.0.1", ports[i],
            [("127.0.0.1", ports[j]) for j in range(4) if j != i],
            factory(keypairs), block_interval=0.2)
        for i, kp in enumerate(keypairs)
    ]

    async def run():
        for node in nodes:
            await node.start()
        await asyncio.sleep(0.3)
        for i, node in enumerate(nodes):
            root = sha256(f"attested-{i}".encode())
            workload = {"steps": 50, "score": 1.0}
            peers = [kp for j, kp in enumerate(keypairs) if j != i]
            sigs = {p.address: ProofOfFederatedLearning.attest_credit(
                p, root, workload, node.keypair.address) for p in peers[:2]}
            tx = node.engine.make_credit_tx(
                node.keypair, proof_root=root, workload=workload,
                verifier_sigs=sigs)
            await node.submit_tx(tx)
        await asyncio.sleep(0.5)
        for i in range(10):
            await nodes[0].submit_tx(make_data(keypairs[0], f"rec-{i}", 128))
            await asyncio.sleep(0.04)
        await nodes[0].submit_tx(
            make_model_update(keypairs[0], 1, sha256(b"global"), {"acc": 0.7}))
        await asyncio.sleep(5.0)
        await asyncio.gather(*(node.stop() for node in nodes))

    asyncio.run(run())
    heights = [n.chain.height for n in nodes]
    assert min(heights) >= 2, f"insufficient progress: {heights}"
    h = min(heights)
    assert len({n.chain.blocks[h].block_hash for n in nodes}) == 1
    ref = max(nodes, key=lambda n: n.chain.height).chain
    data_txs = [tx for b in ref.blocks[1:] for tx in b.transactions
                if tx.tx_type == "DATA"]
    assert len(data_txs) == len({tx.tx_id for tx in data_txs}) == 10
    assert len(ref.model_updates) == 1
    for b in ref.blocks[1:]:
        assert len(b.consensus.get("prepare_sigs", {})) >= 3
        assert len(b.consensus.get("commit_sigs", {})) >= 3


def test_vote_store_blocks_equivocation_and_persists(tmp_path):
    keypairs = [KeyPair() for _ in range(4)]
    addrs = [kp.address for kp in keypairs]
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}
    chain_path = str(tmp_path / "v1.jsonl")
    engine = ProofOfFederatedLearning(addrs, dict(pubkeys), require_two_phase=True)
    vs_ports = _alloc_ports(2)
    node = ValidatorNode("v1", keypairs[1], "127.0.0.1", vs_ports[0], [],
                         engine, storage_path=chain_path)
    p0 = keypairs[0]
    c0 = engine.make_credit_tx(p0, sha256(b"c0"), {"steps": 10, "score": 1.0})
    c1 = engine.make_credit_tx(p0, sha256(b"c1"), {"steps": 10, "score": 1.0})
    prop = engine.select_proposer(node.chain, attempt=0)
    prop_kp = next(kp for kp in keypairs if kp.address == prop)
    b1 = engine.propose(node.chain, [c0], prop_kp, attempt=0)
    b2 = engine.propose(node.chain, [c0, c1], prop_kp, attempt=0)
    assert b1 is not None and b2 is not None and b1.block_hash != b2.block_hash

    asyncio.run(node._on_propose({"block": b1.to_dict()}))
    assert node.stats["votes_cast"] == 1
    # conflicting block at same (height, attempt) must not earn a prepare vote
    asyncio.run(node._on_propose({"block": b2.to_dict()}))
    assert node.stats["votes_cast"] == 1

    # persisted lock survives restart
    reloaded = ValidatorNode(
        "v1", keypairs[1], "127.0.0.1", vs_ports[1], [],
        ProofOfFederatedLearning(addrs, dict(pubkeys), require_two_phase=True),
        storage_path=chain_path)
    assert not reloaded.vote_store.can_prepare(1, 0, b2.block_hash)
    asyncio.run(reloaded._on_propose({"block": b2.to_dict()}))
    assert reloaded.stats["votes_cast"] == 0

    # once locked by a prepare_cert, conflicting block at attempt 1 is also blocked
    assert reloaded.vote_store.record_lock(1, 0, b1.block_hash)
    fb = reloaded.engine.select_proposer(reloaded.chain, attempt=1)
    fb_kp = next(kp for kp in keypairs if kp.address == fb)
    b3 = reloaded.engine.propose(reloaded.chain, [c0], fb_kp, attempt=1)
    assert b3 is not None and b3.block_hash != b1.block_hash
    assert not reloaded.vote_store.can_prepare(1, 1, b3.block_hash)


def test_run_node_key_isolation(tmp_path):
    scripts_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_node

    keys_dir = str(tmp_path / "keys")
    node_ids = ["n0", "n1", "n2", "n3"]
    reg = run_node.generate_cluster_keys(node_ids, keys_dir=keys_dir)
    pub_json = open(os.path.join(keys_dir, "pubkeys.json"), encoding="utf-8").read()
    assert "PRIVATE KEY" not in pub_json
    for peer_id in ("n1", "n2", "n3"):
        os.remove(os.path.join(keys_dir, f"{peer_id}.pem"))
    my_key, pubkeys = run_node.load_node_identity("n0", node_ids, keys_dir=keys_dir)
    assert my_key.address == reg["n0"]["address"]
    assert len(pubkeys) == 4
    engine = run_node.build_engine("pofl", pubkeys)
    assert engine.require_attestations is True
    assert engine.require_two_phase is True
    assert engine.proof_verifier is None


def test_pofl_real_fl_attested_cluster(tmp_path):
    from pofl.fl.data import iid_partition, load_synthetic
    from pofl.fl.models import make_model
    from pofl.fl.proof import (encode_canary_bundle, forge_trace, traced_train,
                               verify_canary_bundle)

    keypairs = [KeyPair() for _ in range(4)]
    addrs = [kp.address for kp in keypairs]
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}

    canary_ds = load_synthetic(n=64, num_classes=4, in_channels=3, size=28, seed=99)
    full_ds = load_synthetic(n=128, num_classes=4, in_channels=3, size=28, seed=7)
    shards = iid_partition(full_ds, 4, seed=11)
    mf = lambda: make_model("medcnn", in_channels=3, num_classes=4, seed=0)

    def verifier(msg: dict) -> bool:
        return verify_canary_bundle(
            msg.get("proof_bundle", {}),
            model_factory=mf,
            canary_dataset=canary_ds,
            expected_root=msg.get("proof_root"),
            n_challenges=2,
            tolerance=1e-4,
            device="cpu",
        ).ok

    ports = _alloc_ports(4)
    nodes = [
        ValidatorNode(
            f"node{i}", kp, "127.0.0.1", ports[i],
            [("127.0.0.1", ports[j]) for j in range(4) if j != i],
            ProofOfFederatedLearning(
                addrs, dict(pubkeys),
                require_attestations=True, require_two_phase=True),
            block_interval=0.2,
            storage_path=str(tmp_path / f"chain{i}.jsonl"),
            canary_verifier=verifier,
            event_log_path=str(tmp_path / f"node{i}.events.jsonl"),
        )
        for i, kp in enumerate(keypairs)
    ]

    async def run():
        for node in nodes:
            await node.start()
        await asyncio.sleep(0.3)

        first_trace = None
        for i, node in enumerate(nodes):
            _, trace = traced_train(
                mf(), shards[i], steps=8, checkpoint_every=2, lr=0.01,
                batch_size=16, seed=10 + i,
                prev_block_hash=node.chain.head.block_hash,
                canary_dataset=canary_ds, canary_every_segments=2)
            if first_trace is None:
                first_trace = trace
            root = trace.root()
            workload = {"steps": 4, "score": 1.0}
            sigs = await node.request_credit_attestation(
                root, workload, encode_canary_bundle(trace), timeout=10.0)
            assert len(sigs) >= 2, f"node{i} got only {len(sigs)} attests"
            await node.submit_tx(node.engine.make_credit_tx(
                node.keypair, proof_root=root, workload=workload,
                verifier_sigs=sigs))
            await node.submit_tx(make_model_update(
                node.keypair, 1, sha256(f"w-{i}".encode()), {"steps": 4}))

        # Forged trace must receive zero peer attestations over P2P
        forged = forge_trace(first_trace, mode="lazy")
        forged_sigs = await nodes[0].request_credit_attestation(
            forged.root(), {"steps": 4, "score": 1.0},
            encode_canary_bundle(forged), timeout=1.2)
        assert len(forged_sigs) == 0

        for k in range(6):
            await nodes[0].submit_tx(make_data(keypairs[0], f"med-{k}", 64))
        await asyncio.sleep(0.4)  # ensure every validator mempool holds all 6 DATA txs
        _, trace_extra = traced_train(
            mf(), shards[0], steps=8, checkpoint_every=2, lr=0.01,
            batch_size=16, seed=99,
            prev_block_hash=nodes[0].chain.head.block_hash,
            canary_dataset=canary_ds, canary_every_segments=2)
        sigs_extra = await nodes[0].request_credit_attestation(
            trace_extra.root(), {"steps": 4, "score": 1.0},
            encode_canary_bundle(trace_extra), timeout=10.0)
        assert len(sigs_extra) >= 2
        await nodes[0].submit_tx(nodes[0].engine.make_credit_tx(
            nodes[0].keypair, proof_root=trace_extra.root(),
            workload={"steps": 4, "score": 1.0}, verifier_sigs=sigs_extra))
        await asyncio.sleep(3.5)
        await asyncio.gather(*(node.stop() for node in nodes))

    asyncio.run(run())
    heights = [n.chain.height for n in nodes]
    assert min(heights) >= 2, f"insufficient progress: {heights}"
    h = min(heights)
    assert len({n.chain.blocks[h].block_hash for n in nodes}) == 1
    ref = max(nodes, key=lambda n: n.chain.height).chain
    assert len(ref.credits) == 5
    assert len(ref.model_updates) == 4
    data_txs = [tx for b in ref.blocks[1:] for tx in b.transactions
                if tx.tx_type == "DATA"]
    assert len(data_txs) == len({tx.tx_id for tx in data_txs}) == 6
    events0 = (tmp_path / "node0.events.jsonl").read_text(encoding="utf-8")
    assert "STARTED" in events0
    assert "CREDIT_ATTESTED" in events0
    assert "BLOCK_FINALIZED" in events0


def test_blockchain_reload_and_invalid_credit_drop(tmp_path):
    keypairs = [KeyPair() for _ in range(4)]
    addrs = [kp.address for kp in keypairs]
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}
    engine = ProofOfFederatedLearning(
        addrs, dict(pubkeys), require_attestations=True, require_two_phase=True)
    chain_path = tmp_path / "chain0.jsonl"
    node = ValidatorNode("node0", keypairs[0], "127.0.0.1", _alloc_ports(1)[0],
                         [], engine, storage_path=str(chain_path),
                         event_log_path=str(tmp_path / "node0.events.jsonl"))

    root = sha256(b"r1")
    workload = {"steps": 4, "score": 1.0}
    sigs = {kp.address: ProofOfFederatedLearning.attest_credit(
        kp, root, workload, keypairs[0].address) for kp in keypairs[1:3]}
    c_ok = engine.make_credit_tx(keypairs[0], proof_root=root, workload=workload,
                                 verifier_sigs=sigs)
    # Build block 1 with all 4 votes manually and persist + simulate truncated write
    prop = engine.select_proposer(node.chain, attempt=0)
    prop_kp = next(kp for kp in keypairs if kp.address == prop)
    b1 = engine.propose(node.chain, [c_ok], prop_kp, attempt=0)
    assert b1 is not None
    engine.gather_prepares(b1, keypairs)
    engine.gather_commits(b1, keypairs)
    assert node.chain.add_block(b1)[0]
    with open(chain_path, "a", encoding="utf-8") as f:
        f.write('{"index": 2, "truncated": true')

    reloaded = ValidatorNode(
        "node0", keypairs[0], "127.0.0.1", _alloc_ports(1)[0], [],
        ProofOfFederatedLearning(
            addrs, dict(pubkeys), require_attestations=True, require_two_phase=True),
        storage_path=str(chain_path),
        event_log_path=str(tmp_path / "node0.events.jsonl"))
    assert reloaded.chain.height == 1
    assert c_ok.tx_id in reloaded.chain.confirmed_tx_ids
    assert len(reloaded.chain.credits) == 1

    # Unattested credit received via _on_tx must be dropped, not queued
    bad_credit = engine.make_credit_tx(keypairs[1], proof_root=sha256(b"bad"),
                                       workload=workload, verifier_sigs={})
    asyncio.run(reloaded._on_tx({"type": "tx", "tx": bad_credit.to_dict()}))
    assert len(reloaded.mempool) == 0
    assert "CREDIT_REJECTED" in (tmp_path / "node0.events.jsonl").read_text(encoding="utf-8")


def test_bft_locked_block_recovers_after_commit_timeout(tmp_path):
    keypairs = [KeyPair() for _ in range(4)]
    addrs = [kp.address for kp in keypairs]
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}
    ports = _alloc_ports(4)
    nodes = [
        ValidatorNode(
            f"n{i}", kp, "127.0.0.1", ports[i],
            [],
            ProofOfFederatedLearning(
                addrs, dict(pubkeys),
                require_attestations=True, require_two_phase=True),
            storage_path=str(tmp_path / f"c{i}.jsonl"),
        )
        for i, kp in enumerate(keypairs)
    ]
    n0 = nodes[0]
    root = sha256(b"c-lock")
    workload = {"steps": 4, "score": 1.0}
    sigs = {kp.address: ProofOfFederatedLearning.attest_credit(
        kp, root, workload, keypairs[0].address) for kp in keypairs[1:3]}
    c0 = n0.engine.make_credit_tx(keypairs[0], proof_root=root,
                                  workload=workload, verifier_sigs=sigs)
    prop = n0.engine.select_proposer(n0.chain, attempt=0)
    prop_kp = next(kp for kp in keypairs if kp.address == prop)
    b1 = n0.engine.propose(n0.chain, [c0], prop_kp, attempt=0)
    assert b1 is not None
    n0.engine.gather_prepares(b1, keypairs[:3])

    async def drive():
        # Node 0 receives prepare_cert and locks b1 (proposer stalled before commit cert)
        await n0._on_prepare_cert({"block": b1.to_dict()})
        assert not n0.vote_store.can_prepare(1, 0, sha256(b"other"))
        assert 1 in n0._locked_certs
        comm_payload = n0.engine.commit_payload(b1)
        for kp in keypairs[1:3]:
            await n0._on_commit_vote({
                "block_hash": b1.block_hash,
                "addr": kp.address,
                "pubkey": kp.public_pem,
                "sig": kp.sign_obj(comm_payload),
            })

    asyncio.run(drive())
    assert n0.chain.height == 1
    assert 1 not in n0._locked_certs


def test_pofl_pacemaker_emergency_bootstrap_when_sole_holder_crashes():
    from pofl.chain import Blockchain

    keypairs = [KeyPair() for _ in range(4)]
    addrs = sorted(kp.address for kp in keypairs)
    by_addr = {kp.address: kp for kp in keypairs}
    pubkeys = {kp.address: kp.public_pem for kp in keypairs}
    engine = ProofOfFederatedLearning(
        addrs, dict(pubkeys), require_attestations=True, require_two_phase=True)
    chain = Blockchain(consensus_validator=engine.validate)

    def mk_credit(owner_kp, tag):
        root = sha256(tag.encode())
        wl = {"steps": 4, "score": 1.0}
        peers = [kp for kp in keypairs if kp.address != owner_kp.address]
        sigs = {p.address: engine.attest_credit(p, root, wl, owner_kp.address)
                for p in peers[:2]}
        return engine.make_credit_tx(owner_kp, root, wl, verifier_sigs=sigs)

    # Bootstrap block 1 gives ONLY addrs[0] an unspent credit
    c0 = mk_credit(by_addr[addrs[0]], "c0")
    p0_addr = engine.select_proposer(chain, attempt=0)
    b1 = engine.propose(chain, [c0], by_addr[p0_addr], attempt=0)
    assert b1 is not None
    engine.gather_prepares(b1, keypairs[:3])
    engine.gather_commits(b1, keypairs[:3])
    assert chain.add_block(b1)[0]

    # Sole credit holder addrs[0] crashes: attempt=0 stays addrs[0], attempt=1 rotates cleanly
    assert engine.select_proposer(chain, attempt=0) == addrs[0]
    fb_addr = engine.select_proposer(chain, attempt=1)
    assert fb_addr != addrs[0]
    fb_kp = by_addr[fb_addr]

    # Empty DATA-only tx cannot form an emergency bootstrap block
    assert engine.propose(chain, [make_data(fb_kp, "d1", 16)], fb_kp, attempt=1) is None

    # Carrying a newly attested credit with queued DATA at attempt=1 admits ONLY the credit
    # in the emergency bootstrap block; DATA awaits the follow-up normal block.
    c_new = mk_credit(fb_kp, "cnew")
    d1 = make_data(fb_kp, "d1", 16)
    b2 = engine.propose(chain, [c_new, d1], fb_kp, attempt=1)
    assert b2 is not None and b2.consensus.get("bootstrap") is True
    assert [t.tx_type for t in b2.transactions] == ["CREDIT"]
    engine.gather_prepares(b2, [kp for kp in keypairs if kp.address != addrs[0]])
    engine.gather_commits(b2, [kp for kp in keypairs if kp.address != addrs[0]])
    assert chain.add_block(b2)[0]
    assert chain.height == 2
    assert len(chain.spent_credits) == 0

    attempt3 = 0 if engine.select_proposer(chain, attempt=0) == fb_kp.address else 1
    b3 = engine.propose(chain, [d1], fb_kp, attempt=attempt3)
    assert b3 is not None and not b3.consensus.get("bootstrap")
    engine.gather_prepares(b3, [kp for kp in keypairs if kp.address != addrs[0]])
    engine.gather_commits(b3, [kp for kp in keypairs if kp.address != addrs[0]])
    assert chain.add_block(b3)[0]
    assert chain.height == 3
    assert len(chain.spent_credits) == 1
