#!/usr/bin/env python3
"""Launch one validator node from a cluster config.

    python scripts/run_node.py --config configs/local_sim.yaml --node-id hospital-0
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os

import yaml

from pofl.consensus.pbft import PBFT
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.consensus.pos import ProofOfStake
from pofl.consensus.pow import ProofOfWork
from pofl.crypto import KeyPair
from pofl.node import ValidatorNode

KEYS_DIR = "keys"


def load_or_create_key(node_id: str) -> KeyPair:
    os.makedirs(KEYS_DIR, exist_ok=True)
    path = os.path.join(KEYS_DIR, f"{node_id}.pem")
    if os.path.exists(path):
        with open(path) as f:
            return KeyPair.from_private_pem(f.read())
    kp = KeyPair()
    with open(path, "w") as f:
        f.write(kp.private_pem())
    os.chmod(path, 0o600)
    return kp


def build_engine(kind: str, node_ids: list[str], keys: dict[str, KeyPair]):
    addrs = sorted(keys[n].address for n in node_ids)
    pubkeys = {keys[n].address: keys[n].public_pem for n in node_ids}
    if kind == "pow":
        return ProofOfWork(difficulty_bits=18)
    if kind == "pos":
        return ProofOfStake({a: 100.0 for a in addrs})
    if kind == "pbft":
        return PBFT(addrs, pubkeys)
    if kind == "pofl":
        return ProofOfFederatedLearning(addrs, pubkeys,
                                        proof_verifier=lambda p: True)
    raise ValueError(kind)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--node-id", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--submit-credits", type=int, default=0,
                    help="submit N stub compute-credit txs after startup "
                         "(cluster bootstrap; stands in for FL workload)")
    ap.add_argument("--run-seconds", type=float, default=0,
                    help="exit automatically after this long (0 = forever)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    nodes_cfg = cfg["cluster"]["nodes"]
    node_ids = [n["id"] for n in nodes_cfg]
    # NOTE: for multi-host deployment, distribute the keys/ directory to all
    # hosts first (all validators must know each other's addresses).
    keys = {nid: load_or_create_key(nid) for nid in node_ids}

    me = next(n for n in nodes_cfg if n["id"] == args.node_id)
    peers = [(n["host"], n["port"]) for n in nodes_cfg
             if n["id"] != args.node_id]
    engine = build_engine(cfg["cluster"]["consensus"], node_ids, keys)
    node = ValidatorNode(
        args.node_id, keys[args.node_id], me["host"], me["port"], peers,
        engine, block_interval=cfg["cluster"].get("block_interval", 1.0),
        storage_path=f"chains/{args.node_id}.jsonl")
    await node.start()
    print(f"[{args.node_id}] running at {me['host']}:{me['port']} "
          f"consensus={engine.name}; Ctrl-C to stop", flush=True)
    if args.submit_credits > 0 and hasattr(engine, "make_credit_tx"):
        await asyncio.sleep(2.0)  # let peers come up
        from pofl.crypto import sha256
        for i in range(args.submit_credits):
            tx = engine.make_credit_tx(
                keys[args.node_id],
                proof_root=sha256(f"{args.node_id}:{i}".encode()),
                workload={"steps": 100, "m_variants": 2, "k_folds": 3,
                          "score": 1.0})
            await node.submit_tx(tx)
        print(f"[{args.node_id}] submitted {args.submit_credits} credits",
              flush=True)
    import time as _time
    t0 = _time.monotonic()
    try:
        while True:
            await asyncio.sleep(5)
            print(f"[{args.node_id}] height={node.chain.height} "
                  f"mempool={len(node.mempool)} stats={node.stats}",
                  flush=True)
            if args.run_seconds and _time.monotonic() - t0 > args.run_seconds:
                break
        await node.stop()
    except (KeyboardInterrupt, asyncio.CancelledError):
        await node.stop()


if __name__ == "__main__":
    asyncio.run(main())
