"""E1b: metering vs lottery — executed-quantum accounting comparison.

Both arms execute the SAME per-quantum PathMNIST traced-training workload
(100 steps) in sequential simulator loops; per block, the lottery arm loops
sequentially over all N participants and discards (N-1)/N (20N = 80/160/320
quanta over 20 blocks for N=4/8/16), calling fl_train_fn (metering training
plus evaluate() scoring just as E1 PBFT+FL does) and modeling parallel latency
as max(train_wall) + commit. Metered FLB pre-registers 20 round-robin credits
(1 credit/block over 20 blocks; credit_maker meters training only) in bootstrap
and meters post-credit 2-phase BFT finality; multi-site FL credit production
runs sequentially in-process in E2 and concurrently across hosts in E6/E7.

Usage: python experiments/e1b_lottery.py [--quick]
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "experiments")
from common import save_result

from pofl.metrics import measure_gpu_idle_power
from pofl.sim import ConsensusSimulator
from e1_consensus import build_fl_workloads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dataset", default="pathmnist",
                    choices=["pathmnist", "organamnist", "synthetic"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default="medcnn")
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()
    n_blocks = 4 if args.quick else 20
    steps = 40 if args.quick else args.steps
    node_counts = [4] if args.quick else [4, 8, 16]

    credit_maker, miner_train, spot_fn = build_fl_workloads(
        device=args.device, steps=steps, dataset_flag=args.dataset,
        data_dir=args.data_dir, model_name=args.model)

    results = {}
    for n in node_counts:
        sim = ConsensusSimulator(n_nodes=n, seed=0)
        lot = sim.run_pofl_lottery(
            n_blocks, 50, 4096, miner_train=miner_train).summary()
        spot_cost_j, spot_meta = spot_fn(n)
        met = sim.run_pofl(
            n_blocks, 50, 4096, credit_maker=credit_maker,
            spot_check_cost_j=spot_cost_j,
            spot_check_meta=spot_meta).summary()
        results[f"n{n}"] = {"lottery": lot, "metered": met}
        print(f"n={n}: lottery uwr={lot['uwr']:.3f} "
              f"e/tx={lot['energy_per_tx_j']:.3f}J "
              f"lat={lot['mean_block_latency_s']:.2f}s | "
              f"metered uwr={met['uwr']:.3f} "
              f"e/tx={met['energy_per_tx_j']:.4f}J "
              f"lat={met['mean_block_latency_s']:.3f}s")
    save_result("e1b_lottery" + ("_quick" if args.quick else ""),
                {"comparison": results,
                 "gpu_idle_w": measure_gpu_idle_power(0.5),
                 "config": {"n_blocks": n_blocks, "txs_per_block": 50,
                            "payload_bytes": 4096,
                            "dataset": args.dataset, "model": args.model,
                            "steps": steps, "canary_every_segments": 2,
                            "quantum": f"traced_train {steps} steps {args.dataset} (canary_every_segments=2)"}})


if __name__ == "__main__":
    main()
