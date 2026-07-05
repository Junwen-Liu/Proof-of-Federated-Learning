"""End-to-end networked test: 4 validator processes-worth of nodes on
localhost exchange real TCP messages and finalize blocks (PoS and PoFL)."""
import asyncio
import os

import pytest

from pofl.chain.transactions import make_data
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.consensus.pos import ProofOfStake
from pofl.crypto import KeyPair, sha256
from pofl.node import ValidatorNode

BASE_PORT = 40000 + (os.getpid() % 2000) * 10  # avoid cross-run collisions


def build_nodes(engine_factory, n=4, base_port=BASE_PORT):
    keypairs = [KeyPair() for _ in range(n)]
    addrs = [(("127.0.0.1"), base_port + i) for i in range(n)]
    nodes = []
    for i, kp in enumerate(keypairs):
        peers = [a for j, a in enumerate(addrs) if j != i]
        engine = engine_factory(keypairs)
        node = ValidatorNode(f"node{i}", kp, "127.0.0.1", base_port + i,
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

    keypairs, nodes = build_nodes(factory, base_port=BASE_PORT)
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

    keypairs, nodes = build_nodes(factory, base_port=BASE_PORT + 10)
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
