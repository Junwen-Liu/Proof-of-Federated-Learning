"""E2: FL quality — chain-integrated PoFL (canary-anchored) vs plain FedAvg
vs matched-compute local-only and centralized baselines.

Usage:
    python experiments/e2_fl_quality.py [--quick] [--dataset pathmnist]
                                        [--model medcnn] [--size 28]
                                        [--seeds 5] [--device cuda]
"""
from __future__ import annotations

import argparse
import math
import sys

sys.path.insert(0, "experiments")
from common import ChainCoupler, load_fl_datasets, save_result

import numpy as np
import torch

from pofl.fl.data import dirichlet_partition
from pofl.fl.federation import build_federation
from pofl.fl.kfold import evaluate
from pofl.fl.models import make_model
from pofl.fl.proof import traced_train
from pofl.metrics import EnergyMeter, measure_gpu_idle_power


def run_arm(arm: str, train, canary, test, chans: int, classes: int,
            rounds: int, seed: int, device: str, model_name: str = "medcnn",
            beta: float = 0.5, n_hospitals: int = 4,
            local_steps: int = 40) -> dict:
    """Returns accuracy curve + timing/energy/chain breakdown for one arm."""
    high_res = int(test[0][0].shape[-1]) >= 128
    lr = 0.02
    batch_size = 64
    common = dict(model_name=model_name, in_channels=chans,
                  num_classes=classes, device=device, seed=seed,
                  local_steps=local_steps, checkpoint_every=10, lr=lr,
                  batch_size=batch_size, k_folds=3, kfold_epochs=1, m0=2)

    if arm == "centralized":
        with EnergyMeter() as m:
            model = make_model(model_name, chans, classes, seed=seed,
                               high_res=high_res)
            accs = []
            for r in range(rounds):
                model, _ = traced_train(
                    model, train, steps=local_steps * n_hospitals,
                    checkpoint_every=local_steps * n_hospitals, lr=lr,
                    batch_size=batch_size, seed=seed + r, device=device)
                accs.append(evaluate(model, test, device=device))
        return {"acc_curve": accs, "final_acc": accs[-1],
                "wall_time_s": m.report.wall_time_s,
                "energy_j": m.report.total_energy_j,
                "cpu_energy_j": m.report.cpu_energy_j,
                "gpu_energy_j": m.report.gpu_energy_j,
                "dram_energy_j": m.report.dram_energy_j}

    if arm == "local_only":
        parts = dirichlet_partition(train, n_hospitals, beta=beta, seed=seed)
        with EnergyMeter() as m:
            local_curves = []
            for hid, p in enumerate(parts):
                model = make_model(model_name, chans, classes, seed=seed,
                                   high_res=high_res)
                curve = []
                for r in range(rounds):
                    model, _ = traced_train(
                        model, p, steps=local_steps, checkpoint_every=local_steps,
                        lr=lr, batch_size=batch_size, seed=seed + hid * 100 + r,
                        device=device)
                    curve.append(evaluate(model, test, device=device))
                local_curves.append(curve)
        mean_curve = np.mean(local_curves, axis=0).tolist()
        local_finals = [c[-1] for c in local_curves]
        return {"acc_curve": mean_curve,
                "final_acc": float(np.mean(local_finals)),
                "final_acc_per_hospital": local_finals,
                "wall_time_s": m.report.wall_time_s,
                "energy_j": m.report.total_energy_j}

    if arm == "fedavg_plain":
        fed = build_federation(
            train, test, n_hospitals=n_hospitals, partition="dirichlet",
            beta=beta, use_variants=False, verification_mode="off",
            verify_rate=0.0, **common)
        with EnergyMeter() as m:
            fed.run(rounds, log=lambda s: print(f"     [{arm}] {s}"))
        return {
            "acc_curve": [r.global_acc for r in fed.history],
            "final_acc": fed.history[-1].global_acc,
            "wall_time_s": m.report.wall_time_s,
            "energy_j": m.report.total_energy_j,
            "train_energy_j": sum(r.train_energy_j for r in fed.history),
            "chain_energy_j": 0.0,
            "train_time_s": sum(r.extra["train_time_s"] for r in fed.history),
            "verify_time_s": 0.0,
            "chain_time_s": 0.0,
            "round_times_s": [r.wall_time_s for r in fed.history],
        }

    if arm in ("pofl_canary_chain", "pofl_variants_chain"):
        use_variants = (arm == "pofl_variants_chain")
        fed = build_federation(
            train, test, n_hospitals=n_hospitals, partition="dirichlet",
            beta=beta, use_variants=use_variants,
            kfold_max_samples=1500 if use_variants else 0,
            verification_mode="canary_anchored",
            canary_dataset=canary, canary_every_segments=2, verify_rate=1.0,
            **common)
        coupler = ChainCoupler(fed.hospitals)
        fed.credit_sink = coupler.sink
        fed.prev_block_hash_fn = coupler.prev_block_hash
        with EnergyMeter() as m:
            for r in range(rounds):
                rec = fed.run_round(r)
                coupler.commit_round(
                    r, rec.extra["model_hash"], {"acc": rec.global_acc})
                print(f"     [{arm}] round {r}: acc={rec.global_acc:.4f} "
                      f"height={coupler.chain.height}")
        return {
            "acc_curve": [r.global_acc for r in fed.history],
            "final_acc": fed.history[-1].global_acc,
            "wall_time_s": m.report.wall_time_s,
            "energy_j": m.report.total_energy_j,
            "train_energy_j": sum(r.train_energy_j for r in fed.history),
            "verify_energy_j": sum(r.chain_energy_j for r in fed.history),
            "chain_energy_j": coupler.chain_energy_j,
            "train_time_s": sum(r.extra["train_time_s"] for r in fed.history),
            "verify_time_s": sum(r.extra["verify_time_s"] for r in fed.history),
            "chain_time_s": coupler.chain_time_s,
            "round_times_s": [r.wall_time_s for r in fed.history],
            "chain_stats": {
                "height": coupler.chain.height,
                "credits": len(coupler.chain.credits),
                "spent_credits": len(coupler.chain.spent_credits),
                "model_updates": len(coupler.chain.model_updates),
            },
        }
    raise ValueError(arm)


def _summarize(runs: list[dict]) -> dict:
    accs = [float(r["final_acc"]) for r in runs]
    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
    ci95 = 1.96 * std_acc / math.sqrt(len(accs)) if len(accs) > 1 else 0.0
    return {
        "n_seeds": len(runs),
        "final_acc_mean": mean_acc,
        "final_acc_std": std_acc,
        "final_acc_ci95": ci95,
        "wall_time_s_mean": float(np.mean([r["wall_time_s"] for r in runs])),
        "energy_j_mean": float(np.mean([r["energy_j"] for r in runs])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", default="pathmnist")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default="medcnn", choices=["medcnn", "resnet18"])
    ap.add_argument("--size", type=int, default=28, choices=[28, 64])
    ap.add_argument("--max-train", type=int, default=0,
                    help="0 uses the full training split")
    ap.add_argument("--max-test", type=int, default=0,
                    help="0 uses the full test split")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--hospitals", type=int, default=4)
    ap.add_argument("--local-steps", type=int, default=50)
    args = ap.parse_args()

    rounds = 3 if args.quick else args.rounds
    seeds = 1 if args.quick else args.seeds
    max_tr = 1200 if args.quick else args.max_train
    max_te = 400 if args.quick else args.max_test

    train, canary, test, chans, classes = load_fl_datasets(
        args.dataset, data_dir=args.data_dir, size=args.size,
        max_train=max_tr, max_test=max_te, n_canary=256)
    print(f"dataset={args.dataset}@{args.size} model={args.model} "
          f"train={len(train)} canary={len(canary)} test={len(test)}")

    results, summary = {}, {}
    for arm in ["pofl_canary_chain", "pofl_variants_chain",
                "fedavg_plain", "local_only", "centralized"]:
        results[arm] = []
        for seed in range(seeds):
            print(f"== arm={arm} seed={seed}")
            results[arm].append(run_arm(
                arm, train, canary, test, chans, classes, rounds, seed,
                args.device, model_name=args.model,
                n_hospitals=args.hospitals, local_steps=args.local_steps))
        summary[arm] = _summarize(results[arm])

    tag = (f"_{args.dataset}_{args.model}_{args.size}_h{args.hospitals}"
           if not args.quick else "_quick")
    save_result("e2_fl_quality" + tag,
                {"arms": results,
                 "summary": summary,
                 "gpu_idle_w": measure_gpu_idle_power(0.5),
                 "config": {"dataset": args.dataset, "model": args.model,
                            "size": args.size, "train_samples": len(train),
                            "canary_samples": len(canary),
                            "test_samples": len(test), "rounds": rounds,
                            "seeds": seeds, "beta": 0.5,
                            "hospitals": args.hospitals,
                            "local_steps": args.local_steps}})


if __name__ == "__main__":
    main()