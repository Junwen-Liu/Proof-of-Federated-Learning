"""E5: Scalability — validators 4->128 (full: 4,8,16,32,64,128; --quick: 4,8), payload scaling; PBFT vs PoFL
finality cost.

Usage: python experiments/e5_scalability.py [--quick]
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "experiments")
from common import save_result

from pofl.metrics import measure_gpu_idle_power
from pofl.sim import ConsensusSimulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_blocks = 5 if args.quick else 20
    node_counts = [4, 8] if args.quick else [4, 8, 16, 32, 64, 128]

    results = {"nodes_sweep": {}, "payload_sweep": {}}
    for n in node_counts:
        sim = ConsensusSimulator(n_nodes=n, seed=0)
        entry = {}
        entry["pbft"] = sim.run_pbft(n_blocks, 50, 1024).summary()
        entry["pofl"] = sim.run_pofl(n_blocks, 50, 1024).summary()
        entry["pos"] = sim.run_pos(n_blocks, 50, 1024).summary()
        results["nodes_sweep"][f"n{n}"] = entry
        print(f"n={n}: pbft={entry['pbft']['mean_block_latency_s']:.3f}s "
              f"pofl={entry['pofl']['mean_block_latency_s']:.3f}s")

    payloads = [1024, 16384] if args.quick else [1024, 16384, 65536]
    for p in payloads:
        sim = ConsensusSimulator(n_nodes=8, seed=0)
        entry = {"pofl": sim.run_pofl(n_blocks, 50, p).summary(),
                 "pbft": sim.run_pbft(n_blocks, 50, p).summary()}
        results["payload_sweep"][f"p{p}"] = entry
        print(f"payload={p}: pofl tps={entry['pofl']['throughput_tps']:.0f}")

    save_result("e5_scalability" + ("_quick" if args.quick else ""),
                {"results": results,
                 "measurement_mode": "simulated_2phase_crypto_bookkeeping",
                 "gpu_idle_w": measure_gpu_idle_power(0.5),
                 "config": {"n_blocks": n_blocks}})


if __name__ == "__main__":
    main()
