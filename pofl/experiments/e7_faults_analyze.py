"""E7 analysis: liveness through an f=1 crash and recovery via chain sync.

Inputs: chains_fault/*.jsonl (per-node, last-occurrence per height),
kill/restart timestamps from results/logs/e7-{kill,restart}.log, and
spark-3's node.log height timeline.

Usage: python experiments/e7_faults_analyze.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

sys.path.insert(0, "experiments")
from common import save_result


def load_chain(path):
    by_height = {}
    for line in open(path):
        b = json.loads(line)
        by_height[b["index"]] = b
    return [by_height[h] for h in sorted(by_height)]


def main():
    kill_ts = restart_ts = None
    m = re.search(r"KILLED (\d+)", open("results/logs/e7-kill.log").read())
    kill_ts = int(m.group(1))
    m = re.search(r"RESTARTED (\d+)",
                  open("results/logs/e7-restart.log").read())
    restart_ts = int(m.group(1))

    chains = {os.path.basename(p)[:-6]: load_chain(p)
              for p in glob.glob("chains_fault/*.jsonl")}
    ref = chains["workstation"]
    blk = [(b["index"], b["timestamp"]) for b in ref]

    # liveness: block cadence before / during / after the outage
    def cadence(t0, t1):
        ts = [t for _, t in blk if t0 <= t < t1]
        if len(ts) < 2:
            return {"blocks": len(ts), "mean_interval_s": None}
        ivs = [b - a for a, b in zip(ts, ts[1:])]
        return {"blocks": len(ts),
                "mean_interval_s": sum(ivs) / len(ivs),
                "max_interval_s": max(ivs)}

    start = blk[0][1]
    end = blk[-1][1]
    phases = {
        "healthy_before": cadence(start, kill_ts),
        "during_outage": cadence(kill_ts, restart_ts),
        "after_recovery": cadence(restart_ts, end + 1),
    }

    # spark-3 recovery: height timeline from its node.log after restart
    recovery = {}
    ws_height_at_restart = max(i for i, t in blk if t <= restart_ts)
    log = open("results/logs/e7-spark3-node.log").read().splitlines()
    heights = []
    for line in log:
        m = re.search(r"height=(\d+)", line)
        if m:
            heights.append(int(m.group(1)))
    # after restart the log continues with fresh heights starting at 0
    # find the tail run that starts back at 0 and climbs
    tail = []
    for h in reversed(heights):
        tail.append(h)
        if h == 0:
            break
    tail.reverse()
    recovery = {
        "workstation_height_at_restart": ws_height_at_restart,
        "spark3_heights_after_restart": tail[:20],
        "caught_up": bool(tail) and max(tail) >= ws_height_at_restart,
        "status_interval_s": 5,
        "catchup_within_s": (len(tail) and
                             next((i * 5 for i, h in enumerate(tail)
                                   if h >= ws_height_at_restart), None)),
    }

    # consistency across survivors at end
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from pofl.chain.block import Block
    min_h = min(len(c) for c in chains.values())
    consistent = all(
        len({Block.from_dict(c[i]).block_hash
             for c in chains.values()}) == 1
        for i in range(min_h))

    result = {"phases": phases, "recovery": recovery,
              "final_heights": {n: len(c) for n, c in chains.items()},
              "consistent_prefix": consistent,
              "kill_ts": kill_ts, "restart_ts": restart_ts}
    print(json.dumps(result, indent=2))
    save_result("e7_faults", {"analysis": result})


if __name__ == "__main__":
    main()
