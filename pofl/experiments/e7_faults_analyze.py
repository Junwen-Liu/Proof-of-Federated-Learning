"""E7 analysis: liveness through an f=1 crash, cold restart from H16, and H17 quorum rejoin (plus chain-sync catch-up telemetry when a peer lags).

Inputs (modern): --chains-dir, --events-dir, --meta-json, --pubkeys-file.
Legacy fallback: chains_fault/*.jsonl, results/logs/e7-{kill,restart}.log.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import audit_cluster_chains_and_events, save_result


def load_chain(path: str) -> list[dict]:
    by_height = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                b = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_height[b["index"]] = b
    return [by_height[h] for h in sorted(by_height)]


def _parse_utc(ts_str: str) -> float:
    return datetime.fromisoformat(ts_str).timestamp()


def _load_kill_restart(args) -> tuple[float, float]:
    if args.meta_json and os.path.exists(args.meta_json):
        meta = json.load(open(args.meta_json, encoding="utf-8"))
        kill_ts = float(
            meta["kill_epoch"] if "kill_epoch" in meta
            else _parse_utc(meta["kill_ts_utc"]))
        restart_ts = float(
            meta["restart_epoch"] if "restart_epoch" in meta
            else _parse_utc(meta["restart_ts_utc"]))
        return kill_ts, restart_ts
    m = re.search(r"KILLED (\d+)", open("results/logs/e7-kill.log").read())
    kill_ts = int(m.group(1))
    m = re.search(r"RESTARTED (\d+)",
                  open("results/logs/e7-restart.log").read())
    restart_ts = int(m.group(1))
    return float(kill_ts), float(restart_ts)


def _find_spark3_events(events_dir: str | None) -> str | None:
    if not events_dir or not os.path.isdir(events_dir):
        return None
    for pat in ("*spark-3*.jsonl", "*spark3*.jsonl"):
        matches = sorted(glob.glob(os.path.join(events_dir, pat)))
        if matches:
            return matches[0]
    return None


def _validate_strict_e7_result(result: dict, exp_set: set[str]) -> None:
    fheights = result.get("final_heights") or {}
    fhashes = result.get("final_hashes") or {}
    ev_nodes = set(result.get("event_log_nodes") or [])
    if set(fheights.keys()) != exp_set or not all(isinstance(h, int) and h > 0 for h in fheights.values()):
        raise ValueError(f"E7 final_heights mismatch for expected nodes {sorted(exp_set)}: {fheights}")
    if set(fhashes.keys()) != exp_set or len(set(fhashes.values())) != 1 or not all(fhashes.values()):
        raise ValueError(f"E7 final_hashes mismatch/divergence for expected nodes {sorted(exp_set)}: {fhashes}")
    if ev_nodes != exp_set:
        raise ValueError(f"E7 event_log_nodes mismatch {sorted(ev_nodes)} != {sorted(exp_set)}")
    if not (result.get("consistent_prefix") is True and result.get("identical_all_heights") is True and result.get("canonical_body_equal") is True):
        raise ValueError("E7 chains did not reach identical all-height canonical convergence")
    if result.get("bootstrap_data_txs") != 0 or result.get("double_included_txs") != 0 or not (result.get("unique_data_txs", 0) > 0):
        raise ValueError(f"E7 transaction accounting failed: unique={result.get('unique_data_txs')}, dupes={result.get('double_included_txs')}, boot_data={result.get('bootstrap_data_txs')}")
    if not (result.get("credit_txs_total", 0) > 0 and result.get("credit_txs_valid_attested") == result.get("credit_txs_total")):
        raise ValueError("E7 credit attestations missing or invalid")
    if not (result.get("model_update_txs_total", 0) > 0 and result.get("model_updates_linked_to_credits") == result.get("model_update_txs_total")):
        raise ValueError("E7 model updates not fully linked to attested credits")
    if not (result.get("two_phase_blocks_total", 0) > 0 and result.get("two_phase_blocks_verified") == result.get("two_phase_blocks_total")):
        raise ValueError("E7 two-phase BFT signatures incomplete or unverified")
    if not (result.get("challenge_diversity", {}).get("roots_with_multiple_distinct_subsets", 0) > 0):
        raise ValueError("E7 challenge subset diversity is zero")
    fin_ph = result.get("finalization_phases")
    if not isinstance(fin_ph, dict) or fin_ph.get("restarted_at_finalized_height") is None or not ((fin_ph.get("after_recovery") or {}).get("blocks", 0) > 0):
        raise ValueError(f"E7 finalization_phases incomplete: {fin_ph}")
    rec = result.get("recovery") or {}
    if (
        rec.get("spark1_finalized_height_at_restart") is None
        or rec.get("reloaded_height_on_restart") is None
        or rec.get("caught_up") is not True
        or rec.get("caught_up_height", -1) < rec.get("catchup_target_height", 0)
        or rec.get("target_all_certs_include_spark3") is not True
    ):
        raise ValueError(f"E7 recovery telemetry/convergence incomplete: {rec}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains-dir", default="chains_fault")
    ap.add_argument("--events-dir", default=None)
    ap.add_argument("--meta-json", default=None)
    ap.add_argument("--pubkeys-file", default=None)
    ap.add_argument("--output-name", default="e7_faults")
    ap.add_argument("--expected-nodes", default=None,
                    help="Comma-separated node IDs required in chains-dir and events-dir")
    args = ap.parse_args()

    exp_set: set[str] | None = None
    if args.expected_nodes:
        expected = [n.strip() for n in args.expected_nodes.split(",") if n.strip()]
        if not expected:
            raise ValueError("--expected-nodes must specify at least one node ID")
        exp_set = set(expected)
        if not args.meta_json or not os.path.exists(args.meta_json) or os.path.getsize(args.meta_json) == 0:
            raise FileNotFoundError(
                f"Missing or empty --meta-json required by --expected-nodes: {args.meta_json}"
            )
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

    kill_ts, restart_ts = _load_kill_restart(args)
    chains = {os.path.basename(p)[:-6]: load_chain(p)
              for p in sorted(glob.glob(os.path.join(args.chains_dir, "*.jsonl")))}
    if not chains:
        raise FileNotFoundError(f"No chain files found in {args.chains_dir}")
    if exp_set is not None:
        missing_c = [n for n in expected if not chains.get(n)]
        if missing_c:
            raise FileNotFoundError(
                f"Missing or empty chain files for expected nodes in {args.chains_dir}: {missing_c}"
            )
        extra_c = sorted(set(chains.keys()) - exp_set)
        if extra_c:
            raise ValueError(f"Unexpected chain files in {args.chains_dir}: {extra_c}")
    ref_name = "workstation" if "workstation" in chains else max(
        chains, key=lambda n: len(chains[n]))
    ref = chains[ref_name]
    blk = [(b["index"], b["timestamp"]) for b in ref]

    def cadence(t0: float, t1: float) -> dict:
        phase_blocks = [b for b in ref if t0 <= b["timestamp"] < t1]
        ts = [b["timestamp"] for b in phase_blocks]
        c_tx = sum(1 for b in phase_blocks for t in b["transactions"]
                   if t["tx_type"] == "CREDIT")
        m_tx = sum(1 for b in phase_blocks for t in b["transactions"]
                   if t["tx_type"] == "MODEL_UPDATE")
        d_tx = sum(1 for b in phase_blocks for t in b["transactions"]
                   if t["tx_type"] == "DATA")
        if len(ts) < 2:
            return {
                "blocks": len(ts), "mean_interval_s": None,
                "max_interval_s": None,
                "credit_txs": c_tx, "model_update_txs": m_tx, "data_txs": d_tx,
            }
        ivs = [b - a for a, b in zip(ts, ts[1:])]
        return {
            "blocks": len(ts),
            "mean_interval_s": sum(ivs) / len(ivs),
            "max_interval_s": max(ivs),
            "credit_txs": c_tx, "model_update_txs": m_tx, "data_txs": d_tx,
        }

    start = blk[0][1]
    end = blk[-1][1]
    phases = {
        "healthy_before": cadence(start, kill_ts),
        "during_outage": cadence(kill_ts, restart_ts),
        "after_recovery": cadence(restart_ts, end + 1.0),
    }

    header_proposal_height = max(
        (i for i, t in blk if t <= restart_ts), default=0)
    catchup_target_height = header_proposal_height
    s1_t0 = None
    s1_fin_at_restart = None
    timeline_spark1 = None
    finalization_phases = None
    if args.events_dir:
        s1p = os.path.join(args.events_dir, "events_spark-1.jsonl")
        if os.path.exists(s1p):
            s1_pts: list[tuple[float, int]] = []
            with open(s1p, encoding="utf-8") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    sev = json.loads(raw)
                    if sev.get("event") == "BLOCK_FINALIZED" and "height" in sev:
                        s1_pts.append((_parse_utc(sev["ts_utc"]), int(sev["height"])))
            if s1_pts:
                s1_pts.sort(key=lambda z: z[1])
                s1_t0 = s1_pts[0][0]
                s1_fin_at_restart = max(
                    (h for ep, h in s1_pts if ep <= restart_ts), default=0)
                catchup_target_height = max(
                    header_proposal_height, s1_fin_at_restart + 1)

                def _fin_phase(cond) -> dict:
                    eps = [ep for ep, _h in s1_pts if cond(ep)]
                    ivs = [b - a for a, b in zip(eps, eps[1:])]
                    return {
                        "blocks": len(eps),
                        "mean_interval_s": (sum(ivs) / len(ivs)) if ivs else None,
                        "max_interval_s": max(ivs) if ivs else None,
                    }

                pre_eps = [ep for ep, _h in s1_pts if ep < kill_ts]
                post_eps = [ep for ep, _h in s1_pts if ep >= restart_ts]
                finalization_phases = {
                    "clock_source": "spark-1_utc",
                    "healthy_before": _fin_phase(lambda ep: ep < kill_ts),
                    "during_outage": _fin_phase(lambda ep: kill_ts <= ep < restart_ts),
                    "after_recovery": _fin_phase(lambda ep: ep >= restart_ts),
                    "finalization_pause_s": (
                        round(post_eps[0] - pre_eps[-1], 4) if pre_eps and post_eps else None
                    ),
                    "restarted_at_finalized_height": s1_fin_at_restart,
                }
                timeline_spark1 = {
                    "clock_source": "spark-1_utc_relative_to_H1",
                    "kill_offset_s": round(kill_ts - s1_t0, 4),
                    "restart_offset_s": round(restart_ts - s1_t0, 4),
                    "finalized_points": [
                        [round(ep - s1_t0, 4), h] for ep, h in s1_pts
                    ],
                }

    recovery = {}
    s3_events_path = _find_spark3_events(args.events_dir)
    if s3_events_path is not None:
        events = []
        with open(s3_events_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ev = json.loads(line)
                    ev["_epoch"] = _parse_utc(ev["ts_utc"])
                    events.append(ev)
        restart_started = next(
            (ev for ev in events
             if ev.get("event") == "STARTED" and ev["_epoch"] >= kill_ts),
            None,
        )
        pre_heights = [
            int(ev["height"]) for ev in events
            if ev.get("event") in ("BLOCK_FINALIZED", "STARTED")
            and ev["_epoch"] < kill_ts and "height" in ev
        ]
        caught_ev = None
        sync_ev = None
        if restart_started is not None:
            idx0 = events.index(restart_started)
            for ev in events[idx0 + 1:]:
                if ev.get("event") == "SYNC_CAUGHT_UP":
                    sync_ev = ev
                    break
            for ev in events[idx0 + 1:]:
                if ev.get("event") == "SYNC_CAUGHT_UP" and int(ev.get("height", -1)) >= catchup_target_height:
                    caught_ev = ev
                    break
            if caught_ev is None:
                for ev in events[idx0 + 1:]:
                    if ev.get("event") in ("SYNC_CAUGHT_UP", "BLOCK_FINALIZED") and int(ev.get("height", -1)) >= catchup_target_height:
                        caught_ev = ev
                        break

        recovery = {
            "telemetry_source": os.path.basename(s3_events_path),
            "header_proposal_height_at_restart": header_proposal_height,
            "spark1_finalized_height_at_restart": s1_fin_at_restart,
            "catchup_target_height": catchup_target_height,
            "catchup_target_definition": (
                f"first_post_restart_block_finalized_after_rejoin_H{catchup_target_height}"
            ),
            "pre_crash_height": max(pre_heights) if pre_heights else None,
            "reloaded_height_on_restart": (
                int(restart_started["height"]) if restart_started else None),
            "sync_caught_up_height": int(sync_ev["height"]) if sync_ev else None,
            "started_to_sync_s": (
                round(float(sync_ev["mono"]) - float(restart_started["mono"]), 4)
                if (restart_started and sync_ev) else None),
            "caught_up": caught_ev is not None,
            "caught_up_height": (
                int(caught_ev["height"]) if caught_ev else None),
            "caught_up_event": caught_ev.get("event") if caught_ev else None,
            "catchup_latency_s": (
                round(float(caught_ev["mono"]) - float(restart_started["mono"]), 4)
                if (restart_started and caught_ev) else None),
            "restart_epoch_to_caught_up_s": (
                round(float(caught_ev["_epoch"]) - restart_ts, 4)
                if caught_ev else None),
            "kill_offset_s1_s": round(kill_ts - s1_t0, 3) if s1_t0 else None,
            "restart_offset_s1_s": round(restart_ts - s1_t0, 3) if s1_t0 else None,
            "outage_duration_s": round(restart_ts - kill_ts, 3),
        }
    else:
        log = open("results/logs/e7-spark3-node.log").read().splitlines()
        heights = []
        for line in log:
            m = re.search(r"height=(\d+)", line)
            if m:
                heights.append(int(m.group(1)))
        tail = []
        for h in reversed(heights):
            tail.append(h)
            if h == 0:
                break
        tail.reverse()
        recovery = {
            "header_proposal_height_at_restart": header_proposal_height,
            "spark1_finalized_height_at_restart": s1_fin_at_restart,
            "catchup_target_height": catchup_target_height,
            "catchup_target_definition": (
                f"first_post_restart_block_finalized_after_rejoin_H{catchup_target_height}"
            ),
            "spark3_heights_after_restart": tail[:20],
            "caught_up": bool(tail) and max(tail) >= catchup_target_height,
            "status_interval_s": 5,
            "catchup_within_s": (len(tail) and
                                 next((i * 5 for i, h in enumerate(tail)
                                       if h >= catchup_target_height), None)),
        }

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.chain.block import Block
    from pofl.chain.transactions import Transaction
    from pofl.consensus.pofl import ProofOfFederatedLearning

    min_h = min(len(c) for c in chains.values())
    consistent = all(
        len({Block.from_dict(c[i]).block_hash for c in chains.values()}) == 1
        for i in range(min_h))
    final_hashes = {
        n: Block.from_dict(c[-1]).block_hash if c else None
        for n, c in sorted(chains.items())
    }

    seen_data, dupes = set(), 0
    credit_txs_total = 0
    credit_txs_valid_attested = 0
    model_update_txs_total = 0
    two_phase_total = 0
    two_phase_verified = 0
    engine = None
    addr_to_node = {}
    h17_all_certs_include_spark3 = None
    if args.pubkeys_file and os.path.exists(args.pubkeys_file):
        raw_reg = json.load(open(args.pubkeys_file, encoding="utf-8"))
        pubkeys = {v["address"]: v["public_pem"] for v in raw_reg.values()}
        addr_to_node = {v["address"]: nid for nid, v in raw_reg.items()}
        engine = ProofOfFederatedLearning(
            sorted(pubkeys), pubkeys,
            require_attestations=True, require_two_phase=True)
        if "spark-3" in raw_reg and catchup_target_height >= 1:
            s3_addr = raw_reg["spark-3"]["address"]
            target_idx = catchup_target_height - 1
            h17_all_certs_include_spark3 = bool(chains) and all(
                len(c) > target_idx
                and s3_addr in c[target_idx].get("consensus", {}).get("commit_sigs", {})
                for c in chains.values()
            )
    recovery["h17_all_certs_include_spark3"] = h17_all_certs_include_spark3
    recovery["target_all_certs_include_spark3"] = h17_all_certs_include_spark3

    ref_full = max(chains.values(), key=len)
    for b in ref_full:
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
            if tx_d["tx_type"] == "DATA":
                tid = Transaction.from_dict(tx_d).tx_id
                if tid in seen_data:
                    dupes += 1
                else:
                    seen_data.add(tid)
            elif tx_d["tx_type"] == "CREDIT":
                credit_txs_total += 1
                if engine is not None and engine.validate_credit_tx(Transaction.from_dict(tx_d)):
                    credit_txs_valid_attested += 1
            elif tx_d["tx_type"] == "MODEL_UPDATE":
                model_update_txs_total += 1

    forensic = audit_cluster_chains_and_events(
        chains, args.chains_dir, args.events_dir,
        engine=engine, addr_to_node=addr_to_node)
    all_acc = forensic["replay_breakdown"]["all"]["accepted"]
    all_rej = forensic["replay_breakdown"]["all"]["rejected"]

    result = {
        "phases": phases,
        "finalization_phases": finalization_phases,
        "recovery": recovery,
        "final_heights": {n: len(chains[n]) for n in sorted(chains)},
        "final_hashes": final_hashes,
        "consistent_prefix": consistent,
        "identical_all_heights": consistent and len({len(c) for c in chains.values()}) == 1,
        "canonical_body_equal": forensic["canonical_body_equal"],
        "raw_jsonl_bytes_equal": forensic["raw_jsonl_bytes_equal"],
        "commit_signer_sets_differ_heights": forensic["commit_signer_sets_differ_heights"],
        "commit_signer_order_differ_heights": forensic["commit_signer_order_differ_heights"],
        "unique_data_txs": len(seen_data),
        "double_included_txs": dupes,
        "normal_spend_blocks": forensic["normal_spend_blocks"],
        "bootstrap_credit_only_blocks": forensic["bootstrap_credit_only_blocks"],
        "bootstrap_data_txs": forensic["bootstrap_data_txs"],
        "credit_spends_total": forensic["credit_spends_total"],
        "credit_txs_total": credit_txs_total,
        "credit_txs_valid_attested": (
            credit_txs_valid_attested if engine is not None else None),
        "model_update_txs_total": model_update_txs_total,
        "model_updates_linked_to_credits": forensic["model_updates_linked_to_credits"],
        "distinct_model_hashes": forensic["distinct_model_hashes"],
        "two_phase_blocks_total": two_phase_total,
        "two_phase_blocks_verified": (
            two_phase_verified if engine is not None else None),
        "cross_host_replay_max_diff": all_acc["max"],
        "cross_host_replay_mean_diff": all_acc["mean"],
        "cross_host_replay_rejected_count": all_rej["events"],
        "cross_host_replay_rejected_diffs": all_rej["diffs"],
        "replay_breakdown": forensic["replay_breakdown"],
        "challenge_diversity": forensic["challenge_diversity"],
        "event_log_nodes": forensic["event_log_nodes"],
        "kill_ts": kill_ts,
        "restart_ts": restart_ts,
        "timeline_spark1": timeline_spark1,
    }
    if exp_set is not None:
        _validate_strict_e7_result(result, exp_set)
    print(json.dumps(result, indent=2))
    save_result(args.output_name, {"analysis": result})


if __name__ == "__main__":
    main()
