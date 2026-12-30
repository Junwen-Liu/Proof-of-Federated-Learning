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

from pofl.metrics import EnergyMeter, measure_gpu_idle_power
from pofl.metrics.recorder import psi_energy, psi_t, weighted_f
from pofl.sim import ConsensusSimulator


def _load_e1_datasets(dataset_flag: str, data_dir: str):
    from pofl.fl.data import dataset_info, load_medmnist, load_synthetic
    from torch.utils.data import Subset

    in_ch, num_classes = dataset_info(dataset_flag)
    if dataset_flag == "synthetic":
        train_ds = load_synthetic(n=400, num_classes=num_classes,
                                  in_channels=in_ch, size=28, seed=1)
        val_ds = load_synthetic(n=200, num_classes=num_classes,
                                in_channels=in_ch, size=28, seed=99)
    else:
        full_train = load_medmnist(dataset_flag, split="train",
                                   root=data_dir, size=28)
        train_ds = Subset(full_train, list(range(min(2000, len(full_train)))))
        full_val = load_medmnist(dataset_flag, split="val",
                                 root=data_dir, size=28)
        val_ds = Subset(full_val, list(range(min(256, len(full_val)))))
    canary_ds = Subset(val_ds, list(range(min(64, len(val_ds)))))
    return train_ds, val_ds, canary_ds, in_ch, num_classes


def _cuda_sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def build_fl_workloads(device: str = "cpu", steps: int = 100,
                       dataset_flag: str = "synthetic",
                       data_dir: str = "data",
                       model_name: str = "medcnn"):
    """Real canary-anchored FL credit maker, matched FL trainer, and verifier energy."""
    from pofl.consensus.pofl import ProofOfFederatedLearning
    from pofl.fl.kfold import evaluate
    from pofl.fl.models import make_model
    from pofl.fl.proof import traced_train, verify_trace_canary

    train_ds, val_ds, canary_ds, in_ch, num_classes = _load_e1_datasets(
        dataset_flag, data_dir)

    # Un-measured warmup so cold CUDA/kernel startup does not skew metered runs.
    _wm = make_model(model_name, in_channels=in_ch,
                     num_classes=num_classes, seed=0)
    _, _wt = traced_train(
        _wm, train_ds, steps=20, checkpoint_every=10,
        lr=0.01, batch_size=32, seed=0, device=device,
        canary_dataset=canary_ds, canary_every_segments=2)
    _wres = verify_trace_canary(
        lambda: make_model(model_name, in_channels=in_ch,
                           num_classes=num_classes, seed=0),
        canary_ds, _wt, _wt.root(),
        n_challenges=1, tolerance=1e-4, device=device,
        require_private_progress=True)
    assert _wres.ok, _wres.reason
    _cuda_sync(device)
    use_gpu = device.startswith("cuda")

    def credit_maker(keypair):
        seed = int(keypair.address[:8], 16) % 10_000
        _cuda_sync(device)
        with EnergyMeter(measure_gpu=use_gpu) as m:
            model = make_model(model_name, in_channels=in_ch,
                               num_classes=num_classes, seed=seed)
            _, trace = traced_train(
                model, train_ds, steps=steps, checkpoint_every=10,
                lr=0.01, batch_size=32, seed=3, device=device,
                canary_dataset=canary_ds, canary_every_segments=2)
            _cuda_sync(device)
        tx = ProofOfFederatedLearning.make_credit_tx(
            keypair, proof_root=trace.root(),
            workload={"steps": steps, "m_variants": 1, "k_folds": 0,
                      "canary_every_segments": 2,
                      "score": 1.0, "dataset": dataset_flag})
        return tx, m.report.total_energy_j

    def fl_train_fn(keypair, seed: int = 0):
        m_seed = int(keypair.address[:8], 16) % 10_000
        _cuda_sync(device)
        with EnergyMeter(measure_gpu=use_gpu) as m:
            model = make_model(model_name, in_channels=in_ch,
                               num_classes=num_classes, seed=m_seed)
            model, _ = traced_train(
                model, train_ds, steps=steps, checkpoint_every=10,
                lr=0.01, batch_size=32, seed=seed, device=device,
                canary_dataset=canary_ds, canary_every_segments=2)
            score = evaluate(model, val_ds, device=device)
            _cuda_sync(device)
        return score, m.report.total_energy_j, m.report.wall_time_s

    def spot_check_cost_for_nodes(n_nodes: int) -> tuple[float, dict]:
        sample_model = make_model(model_name, in_channels=in_ch,
                                  num_classes=num_classes, seed=0)
        _, sample_trace = traced_train(
            sample_model, train_ds, steps=steps, checkpoint_every=10,
            lr=0.01, batch_size=32, seed=7, device=device,
            canary_dataset=canary_ds, canary_every_segments=2)
        f = (n_nodes - 1) // 3
        factory = lambda: make_model(model_name, in_channels=in_ch,
                                     num_classes=num_classes, seed=0)
        res_warm = verify_trace_canary(
            factory, canary_ds, sample_trace, sample_trace.root(),
            n_challenges=1, tolerance=1e-4, device=device,
            require_private_progress=True)
        assert res_warm.ok, res_warm.reason
        _cuda_sync(device)
        reps = 5
        with EnergyMeter(measure_gpu=use_gpu) as m_ver:
            for _ in range(reps):
                res = verify_trace_canary(
                    factory, canary_ds, sample_trace, sample_trace.root(),
                    n_challenges=1, tolerance=1e-4, device=device,
                    require_private_progress=True)
                assert res.ok, res.reason
            _cuda_sync(device)
        n_seg = max(1, len(sample_trace.checkpoints) - 1)
        single_verifier_j = m_ver.report.total_energy_j / reps
        meta = {
            "spot_check_per_verifier_j": single_verifier_j,
            "spot_check_rho": 1.0 / n_seg,
            "spot_check_n_challenges": 1,
            "spot_check_n_segments": n_seg,
            "spot_check_repeats": reps,
            "spot_check_nvml_samples": m_ver.report.samples,
            "spot_check_gpu_provenance": m_ver.report.gpu_provenance,
        }
        return single_verifier_j * (f + 1), meta

    return credit_maker, fl_train_fn, spot_check_cost_for_nodes


def make_fl_credit_maker(device: str = "cpu", steps: int = 100,
                         dataset_flag: str = "synthetic",
                         data_dir: str = "data",
                         model_name: str = "medcnn"):
    credit_maker, _, _ = build_fl_workloads(
        device=device, steps=steps, dataset_flag=dataset_flag,
        data_dir=data_dir, model_name=model_name)
    return credit_maker


def run(n_nodes: int, n_blocks: int, txs_per_block: int,
        payload_bytes: int, pow_bits: int, device: str,
        real_fl_credits: bool, dataset_flag: str = "synthetic",
        data_dir: str = "data", model_name: str = "medcnn",
        steps: int = 100) -> dict:
    sim = ConsensusSimulator(n_nodes=n_nodes, seed=0)
    out = {}
    print(f"-- payload={payload_bytes}B nodes={n_nodes} blocks={n_blocks} "
          f"ds={dataset_flag}")
    out["pow"] = sim.run_pow(n_blocks, txs_per_block, payload_bytes,
                             difficulty_bits=pow_bits).summary()
    print(f"   pow done: {out['pow']['mean_block_latency_s']:.3f}s/blk")
    out["pos"] = sim.run_pos(n_blocks, txs_per_block, payload_bytes).summary()
    print(f"   pos done: {out['pos']['mean_block_latency_s']:.3f}s/blk")
    out["pbft"] = sim.run_pbft(n_blocks, txs_per_block,
                               payload_bytes).summary()
    print(f"   pbft done: {out['pbft']['mean_block_latency_s']:.3f}s/blk")

    if real_fl_credits:
        credit_maker, fl_train_fn, spot_fn = build_fl_workloads(
            device=device, steps=steps, dataset_flag=dataset_flag,
            data_dir=data_dir, model_name=model_name)
        spot_cost_j, spot_meta = spot_fn(n_nodes)
        out["pbft_fl"] = sim.run_pbft_plus_fl(
            n_blocks, txs_per_block, payload_bytes,
            fl_train_fn=fl_train_fn).summary()
        print(f"   pbft_fl done: uwr={out['pbft_fl']['uwr']:.3f}")
    else:
        credit_maker = None
        spot_cost_j = 0.0
        spot_meta = None
    out["pofl"] = sim.run_pofl(
        n_blocks, txs_per_block, payload_bytes,
        credit_maker=credit_maker, spot_check_cost_j=spot_cost_j,
        spot_check_meta=spot_meta).summary()
    print(f"   pofl done: {out['pofl']['mean_block_latency_s']:.3f}s/blk "
          f"(uwr={out['pofl']['uwr']:.3f})")
    out["freerider_test"] = sim.run_freerider_benchmark(
        n_blocks=max(4, min(n_blocks, 12)))

    # proposal metrics psi_t / psi_e and weighted f(x) across core engines
    engines = [e for e in ("pow", "pos", "pbft", "pbft_fl", "pofl") if e in out]
    t_avg = sum(out[e]["mean_block_latency_s"] for e in engines) / len(engines)
    e_avg = sum(out[e]["total_network_energy_j"] for e in engines) / len(engines)
    for e in engines:
        s = out[e]
        s["psi_t"] = psi_t(s["mean_block_latency_s"], t_avg)
        s["psi_energy"] = psi_energy(s["total_network_energy_j"], e_avg)
        s["f_weighted"] = weighted_f(s["psi_t"], s["psi_energy"],
                                     s["psi_energy"], 0.5, 0.3, 0.2)
    return out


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

    n_blocks = 5 if args.quick else 30
    steps = 40 if args.quick else args.steps
    conditions = ([(4, 128, 16)] if args.quick else
                  [(4, 128, 20), (4, 4096, 20), (4, 65536, 20),
                   (8, 4096, 20), (16, 4096, 20)])
    results = {}
    for n_nodes, payload, pow_bits in conditions:
        key = f"n{n_nodes}_p{payload}"
        results[key] = run(
            n_nodes, n_blocks, txs_per_block=50, payload_bytes=payload,
            pow_bits=pow_bits, device=args.device, real_fl_credits=True,
            dataset_flag=args.dataset, data_dir=args.data_dir,
            model_name=args.model, steps=steps)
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
                 "gpu_idle_w": measure_gpu_idle_power(0.5),
                 "config": {"n_blocks": n_blocks, "txs_per_block": 50,
                            "dataset": args.dataset, "model": args.model,
                            "steps": steps, "canary_every_segments": 2}})


if __name__ == "__main__":
    main()
