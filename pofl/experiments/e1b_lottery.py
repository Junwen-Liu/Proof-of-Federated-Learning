"""E1b: metering vs lottery — the thesis, measured directly.

Both arms perform the SAME training quantum per participant (identical
traced-training workload); the lottery discards N-1 of N quanta per block
(Qu-style accuracy competition), metering banks all N as credits. Sweep N
to show lottery waste grows with participation while metering is flat.

Usage: python experiments/e1b_lottery.py [--quick]
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "experiments")
from common import save_result

from pofl.sim import ConsensusSimulator, _default_miner_train
from e1_consensus import make_fl_credit_maker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    n_blocks = 4 if args.quick else 20
    node_counts = [4] if args.quick else [4, 8, 16]

    results = {}
    for n in node_counts:
        sim = ConsensusSimulator(n_nodes=n, seed=0)
        lot = sim.run_pofl_lottery(
            n_blocks, 50, 4096,
            miner_train=_default_miner_train(args.device)).summary()
        met = sim.run_pofl(
            n_blocks, 50, 4096,
            credit_maker=make_fl_credit_maker(args.device)).summary()
        results[f"n{n}"] = {"lottery": lot, "metered": met}
        print(f"n={n}: lottery uwr={lot['uwr']:.3f} "
              f"e/tx={lot['energy_per_tx_j']:.3f}J "
              f"lat={lot['mean_block_latency_s']:.2f}s | "
              f"metered uwr={met['uwr']:.3f} "
              f"e/tx={met['energy_per_tx_j']:.4f}J "
              f"lat={met['mean_block_latency_s']:.3f}s")
    save_result("e1b_lottery" + ("_quick" if args.quick else ""),
                {"comparison": results,
                 "config": {"n_blocks": n_blocks, "txs_per_block": 50,
                            "payload_bytes": 4096,
                            "quantum": "traced_train 30 steps synthetic"}})


if __name__ == "__main__":
    main()
