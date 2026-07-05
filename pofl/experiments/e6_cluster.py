"""E6: Physical heterogeneous cluster experiment
(x86 RTX 4090 workstation + 3x aarch64 DGX Spark GB10 over the LAN).

Roles (one script, runs on any node):
  bench    measure local training throughput tau_i (samples/s) -> JSON
  submit   open TCP to a validator and submit N data transactions
  analyze  collect per-node chain files, verify identical heads, compute
           real block latency / throughput / tx-confirmation latency
  alloc    compute gamma=0 vs gamma>0 allocations from measured taus and
           TIME the assigned workload on this node (real round time)
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_result


# ------------------------------- bench --------------------------------- #
def role_bench(args):
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.fl.models import make_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    npz = np.load(args.data)
    imgs = npz["train_images"][:8192]
    labels = npz["train_labels"][:8192].reshape(-1)
    x = torch.tensor(imgs.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0
    y = torch.tensor(labels, dtype=torch.long)

    model = make_model(args.model, 3, 9, seed=0).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    bs = 256
    # warmup
    for i in range(5):
        xb = x[i * bs:(i + 1) * bs].to(device)
        yb = y[i * bs:(i + 1) * bs].to(device)
        opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.monotonic()
    seen = 0
    i = 0
    while time.monotonic() - t0 < args.seconds:
        j = i % (len(x) // bs)
        xb = x[j * bs:(j + 1) * bs].to(device)
        yb = y[j * bs:(j + 1) * bs].to(device)
        opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        seen += bs
        i += 1
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.monotonic() - t0
    out = {"node": args.node_id, "device": device, "model": args.model,
           "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "",
           "samples_per_s": seen / dt, "batch_size": bs, "seconds": dt}
    print(json.dumps(out))


# ------------------------------- submit -------------------------------- #
def role_submit(args):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.chain.transactions import make_data
    from pofl.crypto import KeyPair, sha256

    async def run():
        kp = KeyPair()
        reader, writer = await asyncio.open_connection(args.host, args.port)
        t_start = time.time()
        for i in range(args.n):
            blob = f"record-{i}-" + "x" * args.payload
            tx = make_data(kp, sha256(blob.encode()), args.payload)
            writer.write((json.dumps({"type": "tx", "tx": tx.to_dict()})
                          + "\n").encode())
            if i % 50 == 0:
                await writer.drain()
            await asyncio.sleep(args.interval)
        await writer.drain()
        writer.close()
        print(json.dumps({"submitted": args.n, "t_start": t_start,
                          "t_end": time.time()}))
    asyncio.run(run())


# ------------------------------- analyze ------------------------------- #
def role_analyze(args):
    """Robust to two persistence artifacts of repeated runs on the same
    hosts: (a) chain files may contain appended blocks from earlier runs
    (keep the LAST occurrence of each height = most recent run); (b) a
    transaction may be included in two blocks during a sync race (the
    prototype has no already-confirmed check) -> count unique tx ids and
    first confirmation only."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.chain.block import Block

    chains = {}
    for path in glob.glob(os.path.join(args.chains_dir, "*.jsonl")):
        node = os.path.basename(path).replace(".jsonl", "")
        by_height = {}
        for line in open(path):
            b = json.loads(line)
            by_height[b["index"]] = b   # last occurrence wins
        chains[node] = [by_height[h] for h in sorted(by_height)]
    if not chains:
        print("no chain files"); return
    heights = {n: len(b) for n, b in chains.items()}
    min_h = min(heights.values())
    consistent = True
    divergences = []
    ref_node = max(chains, key=lambda n: heights[n])
    for i in range(min_h):
        ref = Block.from_dict(chains[ref_node][i]).block_hash
        for n, bl in chains.items():
            if Block.from_dict(bl[i]).block_hash != ref:
                consistent = False
                divergences.append({"height": bl[i]["index"], "node": n})
    ref = chains[ref_node]
    tx_lat, seen = [], set()
    dupes = 0
    for b in ref:
        for tx in b["transactions"]:
            if tx["tx_type"] != "DATA":
                continue
            body = json.dumps({"p": tx["payload"], "t": tx["timestamp"]},
                              sort_keys=True)
            if body in seen:
                dupes += 1
                continue
            seen.add(body)
            tx_lat.append(b["timestamp"] - tx["timestamp"])
    blk_ts = [b["timestamp"] for b in ref]
    blk_int = [b2 - b1 for b1, b2 in zip(blk_ts, blk_ts[1:])]
    n_txs = len(tx_lat)
    result = {
        "heights": heights, "consistent_prefix": consistent,
        "divergences": divergences[:5],
        "unique_data_txs": n_txs, "double_included_txs": dupes,
        "tx_confirm_latency_s": {
            "mean": sum(tx_lat) / max(len(tx_lat), 1),
            "p95": sorted(tx_lat)[int(0.95 * (len(tx_lat) - 1))]
            if tx_lat else None,
            "max": max(tx_lat) if tx_lat else None},
        "block_interval_s": {
            "mean": sum(blk_int) / max(len(blk_int), 1) if blk_int else None,
            "max": max(blk_int) if blk_int else None},
        "throughput_tps": n_txs / (blk_ts[-1] - blk_ts[0])
        if len(blk_ts) > 1 and n_txs else None,
    }
    print(json.dumps(result, indent=2))
    save_result("e6_cluster_consensus", {"analysis": result})


# ------------------------------- alloc --------------------------------- #
def role_alloc(args):
    """Given measured taus (JSON file node->samples/s), compute allocations
    and TIME the assigned work locally (m_i variants x K folds, 1 epoch on
    a fixed shard)."""
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.fl.allocation import NodeSpec, allocate_variants
    from pofl.fl.data import ArrayDataset
    from pofl.fl.models import make_model
    from pofl.fl.variants import generate_variants
    from pofl.fl.kfold import kfold_validate_variants

    taus = json.load(open(args.taus))
    nodes = [NodeSpec(n, 1.0, 1.0, throughput=t) for n, t in
             sorted(taus.items())]
    alloc = allocate_variants(nodes, m0=args.m0, alpha=0.5, beta=0.5,
                              gamma=args.gamma, m_max=32)
    m_i = alloc[args.node_id]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    npz = np.load(args.data)
    ds = ArrayDataset(npz["train_images"][:4000], npz["train_labels"][:4000])
    base = make_model(args.model, 3, 9, seed=0)
    t0 = time.monotonic()
    variants = generate_variants(base, m=m_i, seed=0)
    kfold_validate_variants(variants, ds, k=3, epochs=1, lr=0.01,
                            device=device, seed=0, batch_size=128)
    dt = time.monotonic() - t0
    print(json.dumps({"node": args.node_id, "gamma": args.gamma,
                      "m_i": m_i, "work_time_s": dt, "device": device,
                      "alloc": alloc}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True,
                    choices=["bench", "submit", "analyze", "alloc"])
    ap.add_argument("--node-id", default="unknown")
    ap.add_argument("--data", default="data/pathmnist.npz")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=48800)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--payload", type=int, default=256)
    ap.add_argument("--interval", type=float, default=0.005)
    ap.add_argument("--chains-dir", default="chains_collected")
    ap.add_argument("--taus", default="results/e6_taus.json")
    ap.add_argument("--m0", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--model", default="medcnn")
    args = ap.parse_args()
    globals()[f"role_{args.role}"](args)


if __name__ == "__main__":
    main()
