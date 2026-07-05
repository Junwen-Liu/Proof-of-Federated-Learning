"""E8: proof-layer cost vs model scale (compute-dominated regime).

Measures, for MedCNN@28px and ResNet-18@64px on PathMNIST:
  - traced-training cost (time/energy for a fixed step quantum)
  - trace/commitment size (checkpoint bytes held off-chain; on-chain root
    is constant 32 B regardless of model)
  - spot-check verification cost per challenged segment
  - verify/train cost ratio at rho=0.1 (the practicality headline)

Usage: python experiments/e8_resnet.py [--quick]
"""
from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, "experiments")
from common import save_result

import numpy as np
import torch

from pofl.fl.data import ArrayDataset
from pofl.fl.models import make_model
from pofl.fl.proof import traced_train, verify_trace, flat_state
from pofl.metrics import EnergyMeter


def load_npz(path, n):
    npz = np.load(path)
    return ArrayDataset(npz["train_images"][:n], npz["train_labels"][:n])


def measure(model_name, dataset, in_ch, n_cls, steps, cp_every, bs, device):
    factory = lambda: make_model(model_name, in_ch, n_cls, seed=0)
    model = factory()
    n_params = sum(p.numel() for p in model.parameters())
    with EnergyMeter() as m_train:
        trained, trace = traced_train(model, dataset, steps=steps,
                                      checkpoint_every=cp_every, lr=0.01,
                                      batch_size=bs, seed=7, device=device)
    state_bytes = sum(v.numel() * v.element_size()
                      for v in flat_state(trained).values())
    n_cp = len(trace.checkpoints)
    # verify one random segment (rho = 1/n_segments), timed
    with EnergyMeter() as m_verify:
        res = verify_trace(factory, dataset, trace, trace.root(),
                           n_challenges=1, challenge_seed=3, device=device)
    assert res.ok, res.reason
    return {
        "model": model_name, "params_m": n_params / 1e6,
        "steps": steps, "batch_size": bs,
        "train_wall_s": m_train.report.wall_time_s,
        "train_energy_j": m_train.report.total_energy_j,
        "checkpoints": n_cp,
        "checkpoint_mb": state_bytes / 1e6,
        "trace_offchain_mb": n_cp * state_bytes / 1e6,
        "onchain_commitment_b": 32,
        "verify_1seg_wall_s": m_verify.report.wall_time_s,
        "verify_1seg_energy_j": m_verify.report.total_energy_j,
        "verify_over_train_at_rho01":
            (m_verify.report.wall_time_s * max(1, int(0.1 * (n_cp - 1))))
            / max(m_train.report.wall_time_s, 1e-9),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    n_data = 2000 if args.quick else 6000
    steps = 20 if args.quick else 100
    cp = 5 if args.quick else 10

    ds28 = load_npz("data/pathmnist.npz", n_data)
    ds64 = load_npz("data/pathmnist_64.npz", n_data)

    out = {}
    for label, (name, ds, bs) in {
            "medcnn_28": ("medcnn", ds28, 64),
            "resnet18_64": ("resnet18", ds64, 64)}.items():
        print(f"== {label}")
        out[label] = measure(name, ds, 3, 9, steps, cp, bs, args.device)
        r = out[label]
        print(f"   {r['params_m']:.2f}M params | train {r['train_wall_s']:.1f}s"
              f" | cp {r['checkpoint_mb']:.1f}MB"
              f" | verify/seg {r['verify_1seg_wall_s']:.2f}s"
              f" | verify/train@rho0.1 {r['verify_over_train_at_rho01']:.3f}")
    save_result("e8_proof_scale" + ("_quick" if args.quick else ""),
                {"models": out,
                 "config": {"steps": steps, "checkpoint_every": cp,
                            "n_data": n_data, "device": args.device}})


if __name__ == "__main__":
    main()
