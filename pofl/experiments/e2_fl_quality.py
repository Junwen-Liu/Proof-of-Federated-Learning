"""E2: FL quality — chain-integrated PoFL-FL vs plain FedAvg vs local-only
vs centralized. Does consensus coupling hurt learning? (It must not.)

Usage:
    python experiments/e2_fl_quality.py [--quick] [--dataset pathmnist]
                                        [--seeds 3] [--device cuda]
"""
from __future__ import annotations

import argparse
import copy
import sys

sys.path.insert(0, "experiments")
from common import save_result

import torch

from pofl.fl.data import (dataset_info, dirichlet_partition, load_medmnist,
                          load_synthetic)
from pofl.fl.federation import Federation, HospitalNode, build_federation
from pofl.fl.kfold import evaluate, train_epochs
from pofl.fl.models import make_model
from pofl.metrics import EnergyMeter


def load_data(dataset: str, quick: bool, max_train: int = 20000,
              max_test: int = 4000):
    if dataset == "synthetic":
        train, test = load_synthetic(2000, seed=0), load_synthetic(500, seed=9)
        chans, classes = 3, 9
    else:
        train = load_medmnist(dataset, "train")
        test = load_medmnist(dataset, "test")
        chans, classes = dataset_info(dataset)
    if quick:
        max_train, max_test = 4000, 1000
    from torch.utils.data import Subset
    if len(train) > max_train:  # documented subsample for round-count parity
        train = Subset(train, range(max_train))
    if len(test) > max_test:
        test = Subset(test, range(max_test))
    return train, test, chans, classes


def run_arm(arm: str, train, test, chans, classes, rounds: int, seed: int,
            device: str, beta: float = 0.5, n_hospitals: int = 4) -> dict:
    """Returns accuracy curve + energy/time for one arm."""
    common = dict(model_name="medcnn", in_channels=chans,
                  num_classes=classes, device=device, seed=seed,
                  local_steps=40, checkpoint_every=10, lr=0.02,
                  batch_size=64, k_folds=3, kfold_epochs=1, m0=2)

    if arm == "centralized":
        with EnergyMeter() as m:
            model = make_model("medcnn", chans, classes, seed=seed)
            accs = []
            for r in range(rounds):
                model = train_epochs(model, train, epochs=1, lr=0.02,
                                     batch_size=64, device=device,
                                     seed=seed + r)
                accs.append(evaluate(model, test, device=device))
        return {"acc_curve": accs, "wall_time_s": m.report.wall_time_s,
                "energy_j": m.report.total_energy_j}

    if arm == "local_only":
        parts = dirichlet_partition(train, n_hospitals, beta=beta, seed=seed)
        with EnergyMeter() as m:
            local_accs = []
            for p in parts:
                model = make_model("medcnn", chans, classes, seed=seed)
                for r in range(rounds):
                    model = train_epochs(model, p, epochs=1, lr=0.02,
                                         batch_size=64, device=device,
                                         seed=seed + r)
                local_accs.append(evaluate(model, test, device=device))
        return {"final_acc_mean": sum(local_accs) / len(local_accs),
                "final_acc_per_hospital": local_accs,
                "wall_time_s": m.report.wall_time_s,
                "energy_j": m.report.total_energy_j}

    # federated arms
    fed_kwargs = dict(common)
    if arm == "fedavg_plain":
        fed_kwargs.update(use_variants=False, verify_rate=0.0)
    elif arm == "pofl_full":
        fed_kwargs.update(use_variants=True, verify_rate=0.2)
    else:
        raise ValueError(arm)
    fed = build_federation(train, test, n_hospitals=n_hospitals,
                           partition="dirichlet", beta=beta, **fed_kwargs)
    with EnergyMeter() as m:
        fed.run(rounds, log=lambda s: print(f"     [{arm}] {s}"))
    return {
        "acc_curve": [r.global_acc for r in fed.history],
        "wall_time_s": m.report.wall_time_s,
        "energy_j": m.report.total_energy_j,
        "train_energy_j": sum(r.train_energy_j for r in fed.history),
        "chain_energy_j": sum(r.chain_energy_j for r in fed.history),
        "round_times_s": [r.wall_time_s for r in fed.history],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", default="pathmnist")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--hospitals", type=int, default=4)
    args = ap.parse_args()
    rounds = 3 if args.quick else args.rounds
    seeds = 1 if args.quick else args.seeds

    train, test, chans, classes = load_data(args.dataset, args.quick)
    print(f"dataset={args.dataset} train={len(train)} test={len(test)}")

    results = {}
    for arm in ["pofl_full", "fedavg_plain", "local_only", "centralized"]:
        results[arm] = []
        for seed in range(seeds):
            print(f"== arm={arm} seed={seed}")
            results[arm].append(run_arm(arm, train, test, chans, classes,
                                        rounds, seed, args.device,
                                        n_hospitals=args.hospitals))
    tag = f"_{args.dataset}_h{args.hospitals}" if not args.quick else "_quick"
    save_result("e2_fl_quality" + tag,
                {"arms": results,
                 "config": {"dataset": args.dataset, "rounds": rounds,
                            "seeds": seeds, "beta": 0.5,
                            "hospitals": args.hospitals}})


if __name__ == "__main__":
    main()
