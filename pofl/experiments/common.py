"""Shared experiment utilities: result IO, hardware snapshot, seeding."""
from __future__ import annotations

import json
import os
import platform
import sys
import time

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import psutil

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
LOCKED_RESULTS_DIR = os.path.realpath(os.path.join(RESULTS_DIR, "l40_sprint"))


def get_results_dir() -> str:
    """Resolve active output/input results directory (POFL_RESULTS_DIR overrideable)."""
    env_dir = os.environ.get("POFL_RESULTS_DIR", "").strip()
    if env_dir:
        if os.path.isabs(env_dir):
            return env_dir
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", env_dir))
    return RESULTS_DIR


def hardware_snapshot() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": psutil.cpu_count(),
        "mem_total_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        from pofl.metrics import rapl_available
        info["rapl"] = rapl_available()
    except ImportError:
        pass
    return info


def save_result(name: str, payload: dict) -> str:
    path = os.path.join(get_results_dir(), f"{name}.json")
    resolved = os.path.realpath(path)
    if (
        os.environ.get("POFL_ALLOW_LOCKED_WRITE") != "1"
        and (resolved == LOCKED_RESULTS_DIR or resolved.startswith(LOCKED_RESULTS_DIR + os.sep))
    ):
        raise RuntimeError(
            f"Refusing to overwrite locked sprint artifact {resolved}; "
            "set POFL_RESULTS_DIR=results/fresh (or POFL_ALLOW_LOCKED_WRITE=1 to override)."
        )
    payload = {"experiment": name, "timestamp": time.time(),
               "hardware": hardware_snapshot(), **payload}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[saved] {path}")
    return path


def load_result(name: str) -> dict:
    with open(os.path.join(get_results_dir(), f"{name}.json")) as f:
        return json.load(f)


def load_fl_datasets(dataset: str, data_dir: str = "data", size: int = 28,
                     max_train: int = 0, max_test: int = 0,
                     n_canary: int = 256):
    """Load train, held-out canary (from val), and test splits cleanly."""
    from torch.utils.data import Subset
    from pofl.fl.data import dataset_info, load_medmnist, load_synthetic

    if dataset == "synthetic":
        train = load_synthetic(max_train or 2000, seed=0)
        canary = load_synthetic(n_canary, seed=42)
        test = load_synthetic(max_test or 500, seed=9)
        return train, canary, test, 3, 9

    train = load_medmnist(dataset, "train", root=data_dir, size=size)
    val = load_medmnist(dataset, "val", root=data_dir, size=size)
    test = load_medmnist(dataset, "test", root=data_dir, size=size)
    chans, classes = dataset_info(dataset)
    canary = Subset(val, list(range(min(n_canary, len(val)))))
    if max_train > 0 and len(train) > max_train:
        train = Subset(train, list(range(max_train)))
    if max_test > 0 and len(test) > max_test:
        test = Subset(test, list(range(max_test)))
    return train, canary, test, chans, classes


class ChainCoupler:
    """Real PoFL Blockchain + 2-phase BFT + (f+1) attestation sink for FL."""

    def __init__(self, hospitals: list):
        from pofl.chain import Blockchain
        from pofl.chain.transactions import make_model_update
        from pofl.consensus.pofl import ProofOfFederatedLearning
        from pofl.crypto import KeyPair

        self.hospitals = hospitals
        self.keypairs = []
        for h in hospitals:
            if h.keypair is None:
                h.keypair = KeyPair()
            self.keypairs.append(h.keypair)
        self.by_addr = {kp.address: kp for kp in self.keypairs}
        addrs = [kp.address for kp in self.keypairs]
        pubkeys = {kp.address: kp.public_pem for kp in self.keypairs}
        self.engine = ProofOfFederatedLearning(
            addrs, pubkeys, require_attestations=True, require_two_phase=True)
        self.chain = Blockchain(consensus_validator=self.engine.validate)
        self._pending_txs = []
        self.chain_time_s = 0.0
        self.chain_energy_j = 0.0
        self._make_model_update = make_model_update

    def prev_block_hash(self) -> str:
        return self.chain.head.block_hash

    def sink(self, hospital, _trace, proof_root: str, workload: dict) -> None:
        kp = hospital.keypair
        req_q = max(1, self.engine.f + 1) if len(self.keypairs) > 1 else 0
        peers = [p for p in self.keypairs if p.address != kp.address]
        sigs = {
            p.address: self.engine.attest_credit(
                p, proof_root, workload, kp.address)
            for p in peers[:req_q]
        }
        tx = self.engine.make_credit_tx(
            kp, proof_root=proof_root, workload=workload, verifier_sigs=sigs)
        self._pending_txs.append(tx)

    def commit_round(self, round_num: int, model_hash_hex: str,
                     metrics: dict) -> bool:
        from pofl.metrics import EnergyMeter

        txs = list(self._pending_txs)
        self._pending_txs.clear()
        if not txs:
            return False
        with EnergyMeter(measure_gpu=False) as m:
            if self.engine.is_bootstrap(self.chain):
                b_addr = self.engine.select_proposer(self.chain)
                if b_addr is None:
                    return False
                b_kp = self.by_addr[b_addr]
                boot_blk = self.engine.propose(self.chain, txs, b_kp)
                if boot_blk is None:
                    return False
                self.engine.gather_prepares(boot_blk, self.keypairs)
                self.engine.gather_commits(boot_blk, self.keypairs)
                ok, reason = self.chain.add_block(boot_blk)
                assert ok, reason
                txs = []
            prop_addr = self.engine.select_proposer(self.chain)
            if prop_addr is None:
                return False
            prop_kp = self.by_addr[prop_addr]
            txs = list(txs) + [self._make_model_update(
                prop_kp, round_num, model_hash_hex, metrics)]
            block = self.engine.propose(self.chain, txs, prop_kp)
            if block is None:
                return False
            self.engine.gather_prepares(block, self.keypairs)
            self.engine.gather_commits(block, self.keypairs)
            ok, reason = self.chain.add_block(block)
            assert ok, reason
        self.chain_time_s += m.report.wall_time_s
        self.chain_energy_j += m.report.total_energy_j
        return True


def _pct_val(vals: list[float], q: float):
    if not vals:
        return None
    s = sorted(vals)
    return s[int(q * (len(s) - 1))]


def audit_cluster_chains_and_events(
    chains: dict[str, list[dict]],
    chains_dir: str,
    events_dir: str | None = None,
    engine=None,
    addr_to_node: dict[str, str] | None = None,
) -> dict:
    """Shared forensic analyzer across all node chains and verifier event logs."""
    import glob
    import hashlib
    import statistics
    from pofl.chain.block import Block
    from pofl.chain.transactions import Transaction

    addr_to_node = addr_to_node or {}
    heights = {n: len(bl) for n, bl in chains.items()}
    min_h = min(heights.values())
    ref_node = "workstation" if "workstation" in chains else max(chains, key=lambda n: heights[n])
    if len(chains[ref_node]) < max(heights.values()):
        ref_node_full = max(chains, key=lambda n: heights[n])
    else:
        ref_node_full = ref_node

    consistent_prefix = True
    canonical_body_equal = True
    commit_signer_sets_differ_heights = 0
    commit_signer_order_differ_heights = 0
    divergences = []
    for i in range(min_h):
        ref_b = chains[ref_node_full][i]
        ref_blk = Block.from_dict(ref_b)
        ref_hash = ref_blk.block_hash
        ref_body = (ref_blk.header(), ref_b["transactions"])
        commit_sets = set()
        commit_seqs = set()
        for n, bl in chains.items():
            cur_b = bl[i]
            cur_blk = Block.from_dict(cur_b)
            if cur_blk.block_hash != ref_hash:
                consistent_prefix = False
                divergences.append({"height": cur_b["index"], "node": n, "kind": "hash"})
            cur_body = (cur_blk.header(), cur_b["transactions"])
            if cur_body != ref_body:
                canonical_body_equal = False
                divergences.append({"height": cur_b["index"], "node": n, "kind": "body"})
            sig_keys = list(cur_b.get("consensus", {}).get("commit_sigs", {}).keys())
            commit_sets.add(frozenset(sig_keys))
            commit_seqs.add(tuple(sig_keys))
        if len(commit_sets) > 1:
            commit_signer_sets_differ_heights += 1
        if len(commit_seqs) > 1:
            commit_signer_order_differ_heights += 1

    raw_hashes = {}
    for p in sorted(glob.glob(os.path.join(chains_dir, "*.jsonl"))):
        with open(p, "rb") as f:
            raw_hashes[os.path.basename(p)] = hashlib.sha256(f.read()).hexdigest()
    raw_jsonl_bytes_equal = len(set(raw_hashes.values())) == 1 and len(set(heights.values())) == 1

    bootstrap_non_credit_txs = 0
    for bl in chains.values():
        for b in bl:
            if b["index"] >= 1 and b.get("consensus", {}).get("bootstrap") is True:
                for t in b["transactions"]:
                    if t["tx_type"] != "CREDIT":
                        bootstrap_non_credit_txs += 1

    ref = [b for b in chains[ref_node_full] if b["index"] >= 1]
    normal_spend_blocks = sum(1 for b in ref if not b.get("consensus", {}).get("bootstrap"))
    bootstrap_credit_only_blocks = sum(
        1 for b in ref
        if b.get("consensus", {}).get("bootstrap") is True
        and all(t["tx_type"] == "CREDIT" for t in b["transactions"])
    )
    credit_spends_total = sum(
        1 for b in ref for t in b["transactions"] if t["tx_type"] == "CREDIT_SPEND"
    )
    credit_map: dict[str, str] = {}
    for b in ref:
        for t in b["transactions"]:
            if t["tx_type"] == "CREDIT":
                credit_map[t["payload"]["credit_id"]] = t["payload"]["proof_root"]

    model_updates_total = 0
    model_updates_linked = 0
    model_hashes = set()
    for b in ref:
        for t in b["transactions"]:
            if t["tx_type"] == "MODEL_UPDATE":
                model_updates_total += 1
                p = t["payload"]
                model_hashes.add(p.get("model_hash", ""))
                cid = p.get("credit_id", "")
                proot = p.get("proof_root", "")
                if cid and cid in credit_map and proot == credit_map[cid]:
                    model_updates_linked += 1

    # Audit verifier replay & challenge diversity across ALL host event files
    buckets = {
        kind: {
            status: {"events": 0, "diffs": []}
            for status in ("accepted", "rejected")
        }
        for kind in ("cpu_gpu_mixed", "gpu_gpu_same_arch", "all")
    }
    nonces: set[str] = set()
    root_subsets: dict[str, set[tuple[int, ...]]] = {}
    all_subsets: set[tuple[int, ...]] = set()
    verifier_events = 0
    event_log_nodes: set[str] = set()

    if events_dir and os.path.isdir(events_dir):
        for ep in sorted(glob.glob(os.path.join(events_dir, "*.jsonl"))):
            base_ev = os.path.basename(ep)
            fn_node = base_ev[len("events_"):] if base_ev.startswith("events_") else base_ev
            if fn_node.endswith(".jsonl"):
                fn_node = fn_node[:-len(".jsonl")]
            with open(ep, encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    ev = json.loads(line)
                    event_log_nodes.add(fn_node)
                    etype = ev.get("event")
                    is_acc = etype == "CREDIT_ATTESTED" and ev.get("role") == "verifier"
                    is_rej = etype == "CREDIT_REJECTED" and (
                        "max_diffs" in ev or "verifier_node" in ev
                    )
                    if not (is_acc or is_rej):
                        continue
                    verifier_events += 1
                    status = "accepted" if is_acc else "rejected"
                    vnode = ev.get("verifier_node") or fn_node
                    onode = addr_to_node.get(ev.get("owner", ""), "unknown")
                    kind = (
                        "cpu_gpu_mixed"
                        if ("workstation" in (vnode, onode) and vnode != onode)
                        else "gpu_gpu_same_arch"
                    )
                    diffs = [float(x) for x in ev.get("max_diffs", [])]
                    for bname in (kind, "all"):
                        buckets[bname][status]["events"] += 1
                        buckets[bname][status]["diffs"].extend(diffs)
                    nonce = ev.get("challenge_nonce")
                    if nonce:
                        nonces.add(str(nonce))
                    checked = tuple(sorted(int(s) for s in ev.get("checked", [])))
                    pr = ev.get("proof_root", "")
                    if checked and pr:
                        root_subsets.setdefault(pr, set()).add(checked)
                        all_subsets.add(checked)

    def _summarize_bucket(b: dict, include_diffs: bool = False) -> dict:
        ds = b["diffs"]
        out = {
            "events": b["events"],
            "segments": len(ds),
            "mean": statistics.fmean(ds) if ds else None,
            "p95": _pct_val(ds, 0.95),
            "max": max(ds) if ds else None,
        }
        if include_diffs:
            out["diffs"] = ds
        return out

    replay_breakdown = {
        kind: {
            "accepted": _summarize_bucket(buckets[kind]["accepted"], include_diffs=False),
            "rejected": _summarize_bucket(buckets[kind]["rejected"], include_diffs=True),
        }
        for kind in ("cpu_gpu_mixed", "gpu_gpu_same_arch", "all")
    }

    return {
        "ref_node_full": ref_node_full,
        "canonical_body_equal": canonical_body_equal,
        "raw_jsonl_bytes_equal": raw_jsonl_bytes_equal,
        "commit_signer_sets_differ_heights": commit_signer_sets_differ_heights,
        "commit_signer_order_differ_heights": commit_signer_order_differ_heights,
        "consistent_prefix": consistent_prefix,
        "divergences": divergences[:10],
        "normal_spend_blocks": normal_spend_blocks,
        "bootstrap_credit_only_blocks": bootstrap_credit_only_blocks,
        "bootstrap_data_txs": bootstrap_non_credit_txs,
        "credit_spends_total": credit_spends_total,
        "model_updates_total": model_updates_total,
        "model_updates_linked_to_credits": model_updates_linked,
        "distinct_model_hashes": len(model_hashes),
        "challenge_diversity": {
            "verifier_replay_events": verifier_events,
            "unique_challenge_nonces": len(nonces),
            "distinct_proof_roots_checked": len(root_subsets),
            "roots_with_multiple_distinct_subsets": sum(
                1 for s in root_subsets.values() if len(s) >= 2
            ),
            "committed_proof_roots_count": len(set(credit_map.values())),
            "committed_roots_with_multiple_distinct_subsets": sum(
                1 for r in set(credit_map.values()) if len(root_subsets.get(r, set())) >= 2
            ),
            "distinct_checked_subsets_observed": [list(t) for t in sorted(all_subsets)],
        },
        "replay_breakdown": replay_breakdown,
        "event_log_nodes": sorted(event_log_nodes),
    }
