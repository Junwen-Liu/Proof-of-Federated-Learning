"""E1: Consensus comparison — PoFL vs PoW/PoS/PBFT.

Identical transaction workloads through identical chain code; only the
consensus layer varies. See docs/EXPERIMENT_DESIGN.md.

Usage:
    python experiments/e1_consensus.py [--quick]
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "experiments")
from common import save_result

from pofl.sim import ConsensusSimulator
from pofl.metrics.recorder import psi_t, psi_energy, weighted_f


def make_fl_credit_maker(device: str = "cpu", steps: int = 30):
    """Real traced FL training as the credit source (useful work)."""
    from pofl.fl.data import load_synthetic
    from pofl.fl.models import make_model
    from pofl.fl.proof import traced_train
    from pofl.consensus.pofl import ProofOfFederatedLearning
    from pofl.metrics import EnergyMeter

    ds = load_synthetic(n=400, seed=1)

    def credit_maker(keypair):
        with EnergyMeter() as m:
            model = make_model(seed=hash(keypair.address) % 10_000)
            _, trace = traced_train(model, ds, steps=steps,
                                    checkpoint_every=10, lr=0.01,
                                    batch_size=32, seed=3, device=device)
        tx = ProofOfFederatedLearning.make_credit_tx(
            keypair, proof_root=trace.root(),
            workload={"steps": steps, "m_variants": 1, "k_folds": 0,
                      "score": 1.0})
        return tx, m.report.total_energy_j

    return credit_maker


def run(n_nodes: int, n_blocks: int, txs_per_block: int,
        payload_bytes: int, pow_bits: int, device: str,
        real_fl_credits: bool) -> dict:
    sim = ConsensusSimulator(n_nodes=n_nodes, seed=0)
    out = {}
    print(f"-- payload={payload_bytes}B nodes={n_nodes} blocks={n_blocks}")
    out["pow"] = sim.run_pow(n_blocks, txs_per_block, payload_bytes,
                             difficulty_bits=pow_bits).summary()
    print(f"   pow done: {out['pow']['mean_block_latency_s']:.3f}s/blk")
    out["pos"] = sim.run_pos(n_blocks, txs_per_block, payload_bytes).summary()
    print(f"   pos done: {out['pos']['mean_block_latency_s']:.3f}s/blk")
    out["pbft"] = sim.run_pbft(n_blocks, txs_per_block,
                               payload_bytes).summary()
    print(f"   pbft done: {out['pbft']['mean_block_latency_s']:.3f}s/blk")
    credit_maker = make_fl_credit_maker(device) if real_fl_credits else None
    out["pofl"] = sim.run_pofl(n_blocks, txs_per_block, payload_bytes,
                               credit_maker=credit_maker).summary()
    print(f"   pofl done: {out['pofl']['mean_block_latency_s']:.3f}s/blk")

    # proposal metrics psi_t / psi_e and weighted f(x) across engines
    engines = ["pow", "pos", "pbft", "pofl"]
    t_avg = sum(out[e]["mean_block_latency_s"] for e in engines) / 4
    e_avg = sum(out[e]["total_network_energy_j"] for e in engines) / 4
    for e in engines:
        s = out[e]
        s["psi_t"] = psi_t(s["mean_block_latency_s"], t_avg)
        s["psi_energy"] = psi_energy(s["total_network_energy_j"], e_avg)
        # memory efficiency approximated by energy_per_tx ordering; the
        # DRAM component is already inside total energy — use dram share
        s["f_weighted"] = weighted_f(s["psi_t"], s["psi_energy"],
                                     s["psi_energy"], 0.5, 0.3, 0.2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    n_blocks = 5 if args.quick else 30
    conditions = ([(4, 128, 16)] if args.quick else
                  [(4, 128, 20), (4, 4096, 20), (4, 65536, 20),
                   (8, 4096, 20), (16, 4096, 20)])
    results = {}
    for n_nodes, payload, pow_bits in conditions:
        key = f"n{n_nodes}_p{payload}"
        results[key] = run(n_nodes, n_blocks, txs_per_block=50,
                           payload_bytes=payload, pow_bits=pow_bits,
                           device=args.device, real_fl_credits=True)
    # PoW difficulty sweep (energy scales exponentially; PoFL is flat)
    if not args.quick:
        sweep = {}
        sim = ConsensusSimulator(n_nodes=4, seed=0)
        for bits in [14, 16, 18, 20, 22]:
            sweep[f"bits{bits}"] = sim.run_pow(
                10, 50, 4096, difficulty_bits=bits).summary()
            print(f"   pow bits={bits}: "
                  f"{sweep[f'bits{bits}']['mean_block_latency_s']:.3f}s/blk")
        results["pow_difficulty_sweep"] = sweep
    save_result("e1_consensus" + ("_quick" if args.quick else ""),
                {"conditions": results,
                 "config": {"n_blocks": n_blocks, "txs_per_block": 50}})


if __name__ == "__main__":
    main()
