"""E6: Physical heterogeneous cluster experiment
(x86 NVIDIA RTX PRO 4000 Blackwell workstation running CPU fallback under PyTorch 2.4.0 + 3x aarch64 DGX Spark GB10 over the LAN).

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
from datetime import datetime, timezone
import glob
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import audit_cluster_chains_and_events, save_result


# ------------------------------- bench --------------------------------- #
def role_bench(args):
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.fl.models import make_model

    device = (args.device if args.device != "auto"
              else ("cuda" if torch.cuda.is_available() else "cpu"))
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
        sub_fh = None
        if args.out_submits:
            os.makedirs(os.path.dirname(args.out_submits) or ".", exist_ok=True)
            sub_fh = open(args.out_submits, "w", encoding="utf-8")
        t_start = time.time()
        try:
            for i in range(args.n):
                blob = f"record-{i}-" + "x" * args.payload
                tx = make_data(kp, sha256(blob.encode()), args.payload)
                if sub_fh is not None:
                    sub_fh.write(json.dumps({
                        "tx_id": tx.tx_id,
                        "submit_ts_utc": datetime.now(timezone.utc).isoformat(),
                        "submit_epoch": time.time(),
                        "mono": round(time.monotonic(), 6),
                    }) + "\n")
                writer.write((json.dumps({"type": "tx", "tx": tx.to_dict()})
                              + "\n").encode())
                if i % 50 == 0:
                    await writer.drain()
                    if sub_fh is not None:
                        sub_fh.flush()
                await asyncio.sleep(args.interval)
            await writer.drain()
        finally:
            if sub_fh is not None:
                sub_fh.close()
            writer.close()
        print(json.dumps({"submitted": args.n, "t_start": t_start,
                          "t_end": time.time(), "out_submits": args.out_submits}))
    asyncio.run(run())


# ------------------------------- analyze ------------------------------- #
def _pct(vals: list[float], q: float):
    if not vals:
        return None
    s = sorted(vals)
    return s[int(q * (len(s) - 1))]


def _lat_summary(vals: list[float]) -> dict:
    if not vals:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    return {
        "mean": statistics.fmean(vals),
        "p50": _pct(vals, 0.50),
        "p95": _pct(vals, 0.95),
        "max": max(vals),
    }


def _load_verifier_registry(pubkeys_file: str | None):
    if not pubkeys_file or not os.path.exists(pubkeys_file):
        return None, {}
    from pofl.consensus.pofl import ProofOfFederatedLearning

    raw = json.load(open(pubkeys_file, encoding="utf-8"))
    pubkeys = {v["address"]: v["public_pem"] for v in raw.values()}
    addr_to_node = {v["address"]: nid for nid, v in raw.items()}
    engine = ProofOfFederatedLearning(
        sorted(pubkeys), pubkeys,
        require_attestations=True, require_two_phase=True)
    return engine, addr_to_node


def _validate_strict_e6_result(result: dict, exp_set: set[str]) -> None:
    heights = result.get("heights") or {}
    fhashes = result.get("final_hashes") or {}
    ev_nodes = set(result.get("event_log_nodes") or [])
    if set(heights.keys()) != exp_set or not all(isinstance(h, int) and h > 0 for h in heights.values()):
        raise ValueError(f"E6 heights mismatch for expected nodes {sorted(exp_set)}: {heights}")
    if set(fhashes.keys()) != exp_set or len(set(fhashes.values())) != 1 or not all(fhashes.values()):
        raise ValueError(f"E6 final_hashes mismatch/divergence for expected nodes {sorted(exp_set)}: {fhashes}")
    if ev_nodes != exp_set:
        raise ValueError(f"E6 event_log_nodes mismatch {sorted(ev_nodes)} != {sorted(exp_set)}")
    if not (result.get("consistent_prefix") is True and result.get("identical_all_heights") is True and result.get("canonical_body_equal") is True):
        raise ValueError("E6 chains did not reach identical all-height canonical convergence")
    if result.get("bootstrap_data_txs") != 0 or result.get("double_included_txs") != 0 or not (result.get("unique_data_txs", 0) > 0):
        raise ValueError(f"E6 transaction accounting failed: unique={result.get('unique_data_txs')}, dupes={result.get('double_included_txs')}, boot_data={result.get('bootstrap_data_txs')}")
    client_lat = result.get("client_observed_confirm_latency_s")
    if not isinstance(client_lat, dict) or client_lat.get("matched_txs") != result["unique_data_txs"] or client_lat.get("mean") is None:
        raise ValueError(f"E6 missing or incomplete client_observed_confirm_latency_s: {client_lat}")
    if "workstation" in exp_set:
        ws_span = result.get("workstation_window_span_s")
        if ws_span is None or ws_span <= 0:
            raise ValueError(f"E6 missing workstation_window_span_s: {ws_span}")
    if not (result.get("credit_txs_total", 0) > 0 and result.get("credit_txs_valid_attested") == result.get("credit_txs_total")):
        raise ValueError("E6 credit attestations missing or invalid")
    if not (result.get("model_update_txs_total", 0) > 0 and result.get("model_updates_linked_to_credits") == result.get("model_update_txs_total")):
        raise ValueError("E6 model updates not fully linked to attested credits")
    if not (result.get("two_phase_blocks_total", 0) > 0 and result.get("two_phase_blocks_verified") == result.get("two_phase_blocks_total")):
        raise ValueError("E6 two-phase BFT signatures incomplete or unverified")
    if not (result.get("challenge_diversity", {}).get("roots_with_multiple_distinct_subsets", 0) > 0):
        raise ValueError("E6 challenge subset diversity is zero")


def role_analyze(args):
    """Analyze collected per-node chains, 2-phase BFT certs, P2P FL credits,
    client-observed commit latency, and cross-host replay precision."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.chain.block import Block
    from pofl.chain.transactions import Transaction
    from pofl.crypto import verify_obj_signature

    chains = {}
    for path in sorted(glob.glob(os.path.join(args.chains_dir, "*.jsonl"))):
        node = os.path.basename(path).replace(".jsonl", "")
        by_height = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                b = json.loads(line)
                by_height[b["index"]] = b
        chains[node] = [by_height[h] for h in sorted(by_height)]
    if not chains:
        raise FileNotFoundError(f"No chain files found in {args.chains_dir}")

    exp_set: set[str] | None = None
    if args.expected_nodes:
        expected = [n.strip() for n in args.expected_nodes.split(",") if n.strip()]
        if not expected:
            raise ValueError("--expected-nodes must specify at least one node ID")
        exp_set = set(expected)
        missing_c = [n for n in expected if not chains.get(n)]
        if missing_c:
            raise FileNotFoundError(
                f"Missing or empty chain files for expected nodes in {args.chains_dir}: {missing_c}"
            )
        extra_c = sorted(set(chains.keys()) - exp_set)
        if extra_c:
            raise ValueError(f"Unexpected chain files in {args.chains_dir}: {extra_c}")
        if not args.events_dir or not os.path.isdir(args.events_dir):
            raise FileNotFoundError(
                f"Missing --events-dir required by --expected-nodes: {args.events_dir}"
            )
        ev_paths = sorted(glob.glob(os.path.join(args.events_dir, "*.jsonl")))
        ev_names = {os.path.basename(p) for p in ev_paths}
        missing_ev = [
            n for n in expected
            if f"events_{n}.jsonl" not in ev_names
            or not os.path.exists(os.path.join(args.events_dir, f"events_{n}.jsonl"))
            or os.path.getsize(os.path.join(args.events_dir, f"events_{n}.jsonl")) == 0
        ]
        if missing_ev:
            raise FileNotFoundError(
                f"Missing or empty event logs for expected nodes in {args.events_dir}: {missing_ev}"
            )
        if (
            not args.pubkeys_file
            or not os.path.exists(args.pubkeys_file)
            or os.path.getsize(args.pubkeys_file) == 0
        ):
            raise FileNotFoundError(
                f"Missing or empty --pubkeys-file required by --expected-nodes: {args.pubkeys_file}"
            )
        with open(args.pubkeys_file, encoding="utf-8") as f:
            raw_pk = json.load(f)
        missing_pk = sorted(exp_set - set(raw_pk.keys()))
        if missing_pk:
            raise ValueError(f"Missing expected nodes in {args.pubkeys_file}: {missing_pk}")
        if (
            not args.submits_file
            or not os.path.exists(args.submits_file)
            or os.path.getsize(args.submits_file) == 0
        ):
            raise FileNotFoundError(
                f"Missing or empty --submits-file required by --expected-nodes: {args.submits_file}"
            )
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
    identical_all = consistent and len(set(heights.values())) == 1
    final_hashes = {
        n: Block.from_dict(bl[-1]).block_hash if bl else None
        for n, bl in sorted(chains.items())
    }

    engine, addr_to_node = _load_verifier_registry(args.pubkeys_file)
    ref = chains[ref_node]
    tx_lat, seen_data = [], set()
    data_tx_height: dict[str, int] = {}
    dupes = 0
    credit_txs_total = 0
    credit_txs_valid_attested = 0
    credits_by_node: dict[str, int] = {}
    min_sigs: int | None = None
    model_update_txs_total = 0
    model_updates_by_node: dict[str, int] = {}
    two_phase_total = 0
    two_phase_verified = 0

    for b in ref:
        if b["index"] >= 1:
            two_phase_total += 1
            if engine is not None:
                blk = Block.from_dict(b)
                ok_p = engine._count_valid_sigs(
                    engine.prepare_payload(blk),
                    blk.consensus.get("prepare_sigs")) >= engine.quorum
                ok_c = engine._count_valid_sigs(
                    engine.commit_payload(blk),
                    blk.consensus.get("commit_sigs")) >= engine.quorum
                if ok_p and ok_c:
                    two_phase_verified += 1
        for tx_d in b["transactions"]:
            ttype = tx_d["tx_type"]
            if ttype == "DATA":
                tid = Transaction.from_dict(tx_d).tx_id
                if tid in seen_data:
                    dupes += 1
                    continue
                seen_data.add(tid)
                tx_lat.append(b["timestamp"] - tx_d["timestamp"])
                data_tx_height[tid] = b["index"]
            elif ttype == "CREDIT":
                credit_txs_total += 1
                lbl = addr_to_node.get(tx_d["sender"], tx_d["sender"][:12])
                credits_by_node[lbl] = credits_by_node.get(lbl, 0) + 1
                vsigs = tx_d.get("payload", {}).get("verifier_sigs", {})
                if engine is not None:
                    tx_obj = Transaction.from_dict(tx_d)
                    if engine.validate_credit_tx(tx_obj):
                        credit_txs_valid_attested += 1
                    p_c = tx_d["payload"]
                    att_pay = engine.credit_attestation_payload(
                        p_c["proof_root"], p_c["workload"], tx_d["sender"])
                    n_valid = sum(
                        1 for a, s in vsigs.items()
                        if a != tx_d["sender"] and a in engine.pubkeys
                        and verify_obj_signature(engine.pubkeys[a], att_pay, s)
                    )
                else:
                    n_valid = len(vsigs)
                min_sigs = n_valid if min_sigs is None else min(min_sigs, n_valid)
            elif ttype == "MODEL_UPDATE":
                model_update_txs_total += 1
                lbl = addr_to_node.get(tx_d["sender"], tx_d["sender"][:12])
                model_updates_by_node[lbl] = model_updates_by_node.get(lbl, 0) + 1

    ws_height_utc: dict[int, float] = {}
    s1_height_utc: dict[int, float] = {}
    replay_diffs: list[float] = []
    rejected_count = 0
    if args.events_dir and os.path.isdir(args.events_dir):
        for ep in sorted(glob.glob(os.path.join(args.events_dir, "*.jsonl"))):
            with open(ep, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ev = json.loads(line)
                    etype = ev.get("event")
                    if etype == "BLOCK_FINALIZED" and ev.get("node_id") == "workstation":
                        h_ev = int(ev["height"])
                        ws_height_utc.setdefault(
                            h_ev, datetime.fromisoformat(ev["ts_utc"]).timestamp())
                    elif etype == "BLOCK_FINALIZED" and ev.get("node_id") == "spark-1":
                        h_ev = int(ev["height"])
                        s1_height_utc.setdefault(
                            h_ev, datetime.fromisoformat(ev["ts_utc"]).timestamp())
                    elif etype == "CREDIT_ATTESTED":
                        for v in ev.get("max_diffs", []):
                            replay_diffs.append(float(v))
                    elif etype == "CREDIT_REJECTED":
                        rejected_count += 1

    client_lat: list[float] = []
    if args.submits_file and os.path.exists(args.submits_file) and ws_height_utc:
        with open(args.submits_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                h_tx = data_tx_height.get(rec["tx_id"])
                if h_tx is not None and h_tx in ws_height_utc:
                    sub_t = (datetime.fromisoformat(rec["submit_ts_utc"]).timestamp()
                             if "submit_ts_utc" in rec else float(rec["submit_epoch"]))
                    client_lat.append(ws_height_utc[h_tx] - sub_t)

    forensic = audit_cluster_chains_and_events(
        chains, args.chains_dir, args.events_dir,
        engine=engine, addr_to_node=addr_to_node)
    all_acc = forensic["replay_breakdown"]["all"]["accepted"]
    all_rej = forensic["replay_breakdown"]["all"]["rejected"]

    blk_ts = [b["timestamp"] for b in ref]
    blk_int = [b2 - b1 for b1, b2 in zip(blk_ts, blk_ts[1:])]
    n_txs = len(tx_lat)
    ws_span_s = (
        ws_height_utc[max(ws_height_utc)] - ws_height_utc[min(ws_height_utc)]
        if len(ws_height_utc) >= 2 else None
    )
    shared_hs = sorted(set(ws_height_utc) & set(s1_height_utc))
    clock_offset_s = (
        round(min(ws_height_utc[h] - s1_height_utc[h] for h in shared_hs[:5]), 3)
        if shared_hs else None
    )
    result = {
        "heights": heights,
        "consistent_prefix": consistent,
        "identical_all_heights": identical_all,
        "canonical_body_equal": forensic["canonical_body_equal"],
        "raw_jsonl_bytes_equal": forensic["raw_jsonl_bytes_equal"],
        "commit_signer_sets_differ_heights": forensic["commit_signer_sets_differ_heights"],
        "commit_signer_order_differ_heights": forensic["commit_signer_order_differ_heights"],
        "final_hashes": final_hashes,
        "divergences": divergences[:5],
        "unique_data_txs": n_txs,
        "double_included_txs": dupes,
        "normal_spend_blocks": forensic["normal_spend_blocks"],
        "bootstrap_credit_only_blocks": forensic["bootstrap_credit_only_blocks"],
        "bootstrap_data_txs": forensic["bootstrap_data_txs"],
        "credit_spends_total": forensic["credit_spends_total"],
        "credit_txs_total": credit_txs_total,
        "credit_txs_valid_attested": (
            credit_txs_valid_attested if engine is not None else None),
        "credits_by_node": credits_by_node,
        "min_verifier_sigs_per_credit": min_sigs,
        "model_update_txs_total": model_update_txs_total,
        "model_updates_linked_to_credits": forensic["model_updates_linked_to_credits"],
        "distinct_model_hashes": forensic["distinct_model_hashes"],
        "model_updates_by_node": model_updates_by_node,
        "two_phase_blocks_total": two_phase_total,
        "two_phase_blocks_verified": (
            two_phase_verified if engine is not None else None),
        "tx_confirm_latency_s": _lat_summary(tx_lat),
        "client_observed_confirm_latency_s": (
            {**_lat_summary(client_lat), "matched_txs": len(client_lat),
             "clock_source": "local_workstation_utc"}
            if client_lat else None),
        "cross_host_replay_max_diffs": {
            "count": all_acc["segments"],
            "max": all_acc["max"],
            "p95": all_acc["p95"],
            "mean": all_acc["mean"],
            "rejected_count": all_rej["events"],
            "rejected_diffs": all_rej["diffs"],
        } if (all_acc["segments"] or all_rej["events"] or args.events_dir) else None,
        "replay_breakdown": forensic["replay_breakdown"],
        "challenge_diversity": forensic["challenge_diversity"],
        "event_log_nodes": forensic["event_log_nodes"],
        "block_interval_s": {
            "mean": sum(blk_int) / max(len(blk_int), 1) if blk_int else None,
            "max": max(blk_int) if blk_int else None},
        "throughput_tps": n_txs / (blk_ts[-1] - blk_ts[0])
        if len(blk_ts) > 1 and n_txs else None,
        "workstation_window_span_s": ws_span_s,
        "workstation_window_tps": (n_txs / ws_span_s) if (ws_span_s and n_txs) else None,
        "workstation_vs_spark1_min_finalization_offset_s": clock_offset_s,
        "workstation_vs_spark1_offset_method": (
            "min_same_height_finalization_delta_first5_shared_heights"
            if clock_offset_s is not None else None),
    }
    if exp_set is not None:
        _validate_strict_e6_result(result, exp_set)
    print(json.dumps(result, indent=2))
    save_result(args.output_name, {"analysis": result})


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
                              gamma=args.gamma, m_max=32, preserve_total=True)
    m_i = alloc[args.node_id]
    device = (args.device if args.device != "auto"
              else ("cuda" if torch.cuda.is_available() else "cpu"))
    npz = np.load(args.data)
    ds = ArrayDataset(npz["train_images"][:4000], npz["train_labels"][:4000])
    base = make_model(args.model, 3, 9, seed=0)
    t0 = time.monotonic()
    variants = generate_variants(base, m=m_i, seed=0)
    kfold_validate_variants(variants, ds, k=3, epochs=1, lr=0.01,
                            device=device, seed=0, batch_size=128,
                            max_samples=1500)
    dt = time.monotonic() - t0
    out = {"node": args.node_id, "gamma": args.gamma,
           "m_i": m_i, "work_time_s": dt, "device": device,
           "alloc": alloc}
    if args.output_file:
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(json.dumps(out))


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
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out-submits", default=None)
    ap.add_argument("--output-name", default="e6_cluster_consensus")
    ap.add_argument("--events-dir", default=None)
    ap.add_argument("--submits-file", default=None)
    ap.add_argument("--pubkeys-file", default=None)
    ap.add_argument("--output-file", default=None)
    ap.add_argument("--expected-nodes", default=None,
                    help="Comma-separated node IDs required in chains-dir, events-dir, and pubkeys-file; enforces strict official E6 validation before saving")
    args = ap.parse_args()
    globals()[f"role_{args.role}"](args)


if __name__ == "__main__":
    main()
