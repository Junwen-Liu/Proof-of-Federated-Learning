#!/usr/bin/env python3
"""Launch one validator node from a cluster config.

    python scripts/run_node.py --config configs/local_sim.yaml --node-id hospital-0
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import secrets
import threading

import yaml

from pofl.chain.transactions import make_model_update
from pofl.consensus.pbft import PBFT
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.consensus.pos import ProofOfStake
from pofl.consensus.pow import ProofOfWork
from pofl.crypto import KeyPair
from pofl.node import ValidatorNode

KEYS_DIR = "keys"
PUBKEYS_FILE = "pubkeys.json"


def _load_or_create_private_key(node_id: str, keys_dir: str = KEYS_DIR) -> KeyPair:
    os.makedirs(keys_dir, exist_ok=True)
    path = os.path.join(keys_dir, f"{node_id}.pem")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return KeyPair.from_private_pem(f.read())
    kp = KeyPair()
    with open(path, "w", encoding="utf-8") as f:
        f.write(kp.private_pem())
    os.chmod(path, 0o600)
    return kp


def generate_cluster_keys(node_ids: list[str],
                          keys_dir: str = KEYS_DIR) -> dict[str, dict[str, str]]:
    """Generate per-node private PEMs and a separate public-only registry."""
    os.makedirs(keys_dir, exist_ok=True)
    registry: dict[str, dict[str, str]] = {}
    for nid in node_ids:
        kp = _load_or_create_private_key(nid, keys_dir)
        registry[nid] = {"address": kp.address, "public_pem": kp.public_pem}
    reg_path = os.path.join(keys_dir, PUBKEYS_FILE)
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    return registry


def load_node_identity(node_id: str, node_ids: list[str],
                       keys_dir: str = KEYS_DIR) -> tuple[KeyPair, dict[str, str]]:
    """Load ONLY this node's private key and the public peer registry."""
    priv_path = os.path.join(keys_dir, f"{node_id}.pem")
    reg_path = os.path.join(keys_dir, PUBKEYS_FILE)
    if not os.path.exists(priv_path):
        raise FileNotFoundError(
            f"Missing local private key {priv_path}; run with --keygen first.")
    if not os.path.exists(reg_path):
        raise FileNotFoundError(
            f"Missing public key registry {reg_path}; run with --keygen first.")
    with open(priv_path, encoding="utf-8") as f:
        my_key = KeyPair.from_private_pem(f.read())
    with open(reg_path, encoding="utf-8") as f:
        registry = json.load(f)
    pubkeys = {registry[nid]["address"]: registry[nid]["public_pem"]
               for nid in node_ids}
    return my_key, pubkeys


def build_engine(kind: str, pubkeys: dict[str, str],
                 *, allow_stub_credits: bool = False):
    addrs = sorted(pubkeys)
    if kind == "pow":
        return ProofOfWork(difficulty_bits=18)
    if kind == "pos":
        return ProofOfStake({a: 100.0 for a in addrs})
    if kind == "pbft":
        return PBFT(addrs, pubkeys, require_two_phase=True)
    if kind == "pofl":
        return ProofOfFederatedLearning(
            addrs, pubkeys,
            require_attestations=not allow_stub_credits,
            require_two_phase=True)
    raise ValueError(kind)


def _load_npz_dataset(path: str):
    import numpy as np
    from pofl.fl.data import ArrayDataset

    raw = np.load(path)
    for img_k, lbl_k in (("images", "labels"),
                         ("train_images", "train_labels"),
                         ("val_images", "val_labels"),
                         ("test_images", "test_labels")):
        if img_k in raw and lbl_k in raw:
            return ArrayDataset(raw[img_k], raw[lbl_k])
    raise KeyError(f"No recognized image/label arrays in {path}: {list(raw.keys())}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--node-id")
    ap.add_argument("--keygen", action="store_true",
                    help="generate per-node private PEMs and keys/pubkeys.json")
    ap.add_argument("--keys-dir", default=KEYS_DIR)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--allow-stub-credits", action="store_true",
                    help="opt-in smoke flag disabling committee attestation checks")
    ap.add_argument("--submit-credits", type=int, default=0,
                    help="submit N stub compute-credit txs after startup "
                         "(requires --allow-stub-credits)")
    ap.add_argument("--fl-credits", type=int, default=0,
                    help="run real FL traced training and request peer attestations")
    ap.add_argument("--data", default="synthetic",
                    help="path to local FL .npz shard or 'synthetic'")
    ap.add_argument("--canary-data", default=None,
                    help="path to shared public canary .npz dataset")
    ap.add_argument("--model", default="medcnn", choices=["medcnn", "resnet18"])
    ap.add_argument("--num-classes", type=int, default=9)
    ap.add_argument("--fl-steps", type=int, default=16)
    ap.add_argument("--fl-checkpoint-every", type=int, default=4)
    ap.add_argument("--canary-every-segments", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--event-log", default=None,
                    help="optional JSONL file for lifecycle and attestation telemetry")
    ap.add_argument("--storage-dir", default="chains",
                    help="directory for per-node chain JSONL and .votes.json")
    ap.add_argument("--verify-tolerance", type=float, default=1e-4,
                    help="replay verification weight tolerance")
    ap.add_argument("--fl-interval", type=float, default=0.0,
                    help="seconds to wait between FL credit rounds")
    ap.add_argument("--fl-round-offset", type=int, default=0,
                    help="starting offset added to FL credit round indices")
    ap.add_argument("--run-seconds", type=float, default=0,
                    help="exit automatically after this long (0 = forever)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    nodes_cfg = cfg["cluster"]["nodes"]
    node_ids = [n["id"] for n in nodes_cfg]
    if args.keygen:
        reg = generate_cluster_keys(node_ids, keys_dir=args.keys_dir)
        print(f"Generated keys and {os.path.join(args.keys_dir, PUBKEYS_FILE)} "
              f"for {len(reg)} nodes.")
        if not args.node_id:
            return
    if not args.node_id:
        ap.error("--node-id is required unless --keygen is passed")
    if args.submit_credits > 0 and not args.allow_stub_credits:
        ap.error("--submit-credits requires explicit --allow-stub-credits")
    if args.fl_credits > 0 and not args.canary_data:
        ap.error("--fl-credits requires --canary-data")
    if args.fl_credits > 0:
        if args.fl_steps <= 0 or args.fl_checkpoint_every <= 0:
            ap.error("--fl-steps and --fl-checkpoint-every must be > 0 when --fl-credits > 0")
        if args.canary_every_segments < 2:
            ap.error("--canary-every-segments must be >= 2 when --fl-credits > 0 so private segments exist")
        n_seg_total = max(1, (args.fl_steps + args.fl_checkpoint_every - 1) // args.fl_checkpoint_every)
        had_can = False
        n_priv = n_can = 0
        for si in range(n_seg_total):
            is_can = ((si + 1) % args.canary_every_segments == 0 or (si == n_seg_total - 1 and not had_can))
            if is_can:
                had_can = True
                n_can += 1
            else:
                n_priv += 1
        if n_priv < 1 or n_can < 1:
            ap.error(
                f"Invalid segment cadence for --fl-credits > 0: got {n_priv} private and {n_can} canary "
                f"segments (adjust --fl-steps/--fl-checkpoint-every/--canary-every-segments)"
            )

    canary_ds = _load_npz_dataset(args.canary_data) if args.canary_data else None
    local_ds = None
    if args.fl_credits > 0:
        if args.data == "synthetic":
            from pofl.fl.data import load_synthetic
            img_size = int(canary_ds.images.shape[-1])
            in_ch = int(canary_ds.images.shape[1])
            local_ds = load_synthetic(n=256, num_classes=args.num_classes,
                                      in_channels=in_ch, size=img_size,
                                      seed=abs(hash(args.node_id)) % 10000)
        else:
            local_ds = _load_npz_dataset(args.data)

    my_key, pubkeys = load_node_identity(args.node_id, node_ids,
                                         keys_dir=args.keys_dir)
    torch_lock = threading.Lock()

    canary_verifier = None
    if canary_ds is not None:
        from pofl.fl.models import make_model
        from pofl.fl.proof import verify_canary_bundle

        in_channels = int(canary_ds.images.shape[1])
        high_res = int(canary_ds.images.shape[-1]) >= 128

        def _model_factory():
            return make_model(args.model, in_channels=in_channels,
                              num_classes=args.num_classes, seed=0,
                              high_res=high_res)

        def canary_verifier(msg: dict) -> tuple[bool, dict]:
            nonce_v = secrets.token_hex(16)
            with torch_lock:
                res = verify_canary_bundle(
                    msg.get("proof_bundle", {}),
                    model_factory=_model_factory,
                    canary_dataset=canary_ds,
                    expected_root=msg.get("proof_root"),
                    n_challenges=2,
                    tolerance=args.verify_tolerance,
                    challenge_nonce=nonce_v,
                    verifier_id=my_key.address,
                    device=args.device,
                )
            return res.ok, {
                "max_diffs": [float(d) for d in res.max_diffs],
                "checked": list(res.checked_segments),
                "reason": res.reason,
                "challenge_nonce": nonce_v,
                "verifier_id": my_key.address,
                "verifier_node": args.node_id,
            }

    me = next(n for n in nodes_cfg if n["id"] == args.node_id)
    peers = [(n["host"], n["port"]) for n in nodes_cfg
             if n["id"] != args.node_id]
    engine = build_engine(cfg["cluster"]["consensus"], pubkeys,
                          allow_stub_credits=args.allow_stub_credits)
    node = ValidatorNode(
        args.node_id, my_key, me["host"], me["port"], peers,
        engine, block_interval=cfg["cluster"].get("block_interval", 1.0),
        storage_path=os.path.join(args.storage_dir, f"{args.node_id}.jsonl"),
        canary_verifier=canary_verifier,
        event_log_path=args.event_log)
    await node.start()
    print(f"[{args.node_id}] running at {me['host']}:{me['port']} "
          f"consensus={engine.name}; Ctrl-C to stop", flush=True)
    if args.submit_credits > 0 and hasattr(engine, "make_credit_tx"):
        await asyncio.sleep(2.0)  # let peers come up
        from pofl.crypto import sha256
        for i in range(args.submit_credits):
            tx = engine.make_credit_tx(
                my_key,
                proof_root=sha256(f"{args.node_id}:{i}".encode()),
                workload={"steps": 100, "m_variants": 2, "k_folds": 3,
                          "score": 1.0})
            await node.submit_tx(tx)
        print(f"[{args.node_id}] submitted {args.submit_credits} stub credits",
              flush=True)
    fl_task = None
    if args.fl_credits > 0 and hasattr(engine, "make_credit_tx"):
        from pofl.fl.models import make_model
        from pofl.fl.proof import (encode_canary_bundle, flat_state,
                                   state_hash, traced_train)

        async def _produce_fl_credits():
            await asyncio.sleep(2.0)  # let peers come up
            in_channels = int(local_ds.images.shape[1])
            high_res = int(local_ds.images.shape[-1]) >= 128
            loop = asyncio.get_running_loop()
            node_seed = sum(ord(c) for c in args.node_id)
            local_model = make_model(
                args.model, in_channels=in_channels,
                num_classes=args.num_classes, seed=node_seed,
                high_res=high_res)
            req_q = getattr(engine, "verifier_quorum", None)
            if req_q is None:
                req_q = (getattr(engine, "f", 0) + 1) if len(node_ids) > 1 else 0
            for i in range(1, args.fl_credits + 1):
                if not node._running:
                    return
                r_idx = args.fl_round_offset + i
                prev_hash = node.chain.head.block_hash
                seed = node_seed * 1000 + r_idx

                def _train_once(s=seed, ph=prev_hash, m=local_model):
                    with torch_lock:
                        return traced_train(
                            m, local_ds, steps=args.fl_steps,
                            checkpoint_every=args.fl_checkpoint_every,
                            lr=0.01, batch_size=32, seed=s, device=args.device,
                            prev_block_hash=ph, canary_dataset=canary_ds,
                            canary_every_segments=args.canary_every_segments)

                trained_model, trace = await loop.run_in_executor(None, _train_once)
                local_model = trained_model
                proof_root = trace.root()
                bundle = encode_canary_bundle(trace)
                workload = {
                    "steps": args.fl_steps,
                    "m_variants": 1,
                    "k_folds": 1,
                    "dataset_size": len(local_ds),
                    "score": 1.0,
                    "model": args.model,
                }
                sigs: dict[str, str] = {}
                for _attempt in range(3):
                    if not node._running:
                        return
                    sigs = await node.request_credit_attestation(
                        proof_root, workload, bundle, timeout=15.0)
                    if len(sigs) >= req_q:
                        break
                    await asyncio.sleep(2.0)
                if len(sigs) < req_q:
                    logging.warning(
                        "[%s] skipped credit round=%d: %d/%d attestations",
                        args.node_id, r_idx, len(sigs), req_q)
                else:
                    tx = engine.make_credit_tx(
                        my_key, proof_root=proof_root, workload=workload,
                        verifier_sigs=sigs)
                    await node.submit_tx(tx)
                    w_hash = state_hash(flat_state(trained_model))
                    up_tx = make_model_update(
                        my_key, r_idx, w_hash,
                        {"steps": args.fl_steps, "model": args.model,
                         "attests": len(sigs)},
                        credit_id=tx.payload["credit_id"],
                        proof_root=proof_root)
                    await node.submit_tx(up_tx)
                    print(f"[{args.node_id}] submitted FL credit round={r_idx} "
                          f"attests={len(sigs)} root={proof_root[:12]}", flush=True)
                if args.fl_interval > 0 and i < args.fl_credits and node._running:
                    await asyncio.sleep(args.fl_interval)

        fl_task = asyncio.create_task(_produce_fl_credits())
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
        if fl_task is not None and not fl_task.done():
            fl_task.cancel()
        await node.stop()
    except (KeyboardInterrupt, asyncio.CancelledError):
        if fl_task is not None and not fl_task.done():
            fl_task.cancel()
        await node.stop()


if __name__ == "__main__":
    asyncio.run(main())
