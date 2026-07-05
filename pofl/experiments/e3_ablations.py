"""E3: Ablations — each design knob isolated.

  a. variants m0 in {1(off), 2, 4, 8}
  b. K folds in {3, 5}
  c. allocation: original Eq.1 (gamma=0) vs heterogeneity-aware (gamma>0)
  d. spot-check rate rho in {0.05..1.0} vs forged-proof detection
  e. signature scheme Ed25519 vs RSA-2048
  f. non-IID severity: IID, Dir(5), Dir(0.5), Dir(0.1)

Usage: python experiments/e3_ablations.py [--quick] [--only a,b,...]
"""
from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, "experiments")
from common import save_result

import numpy as np
import torch

from pofl.crypto import KeyPair, canonical_json, verify_obj_signature
from pofl.fl.allocation import NodeSpec, allocate_variants
from pofl.fl.data import load_synthetic, load_medmnist, dataset_info
from pofl.fl.federation import build_federation
from pofl.fl.models import make_model
from pofl.fl.proof import forge_trace, traced_train, verify_trace
from pofl.metrics import EnergyMeter


def get_data(dataset, quick, max_train: int = 20000, max_test: int = 4000):
    if dataset == "synthetic":
        return (load_synthetic(2000, seed=0), load_synthetic(500, seed=9),
                3, 9)
    train, test = load_medmnist(dataset, "train"), load_medmnist(dataset, "test")
    ch, cl = dataset_info(dataset)
    if quick:
        max_train, max_test = 4000, 1000
    from torch.utils.data import Subset
    if len(train) > max_train:  # documented subsample, matches E2
        train = Subset(train, range(max_train))
    if len(test) > max_test:
        test = Subset(test, range(max_test))
    return train, test, ch, cl


def fed_run(train, test, ch, cl, rounds, device, seed=0, **kw):
    base = dict(model_name="medcnn", in_channels=ch, num_classes=cl,
                device=device, m0=2, k_folds=3, kfold_epochs=1,
                local_steps=30, checkpoint_every=10, lr=0.02, batch_size=64,
                verify_rate=0.2, seed=seed)
    base.update(kw)
    beta = base.pop("beta", 0.5)
    partition = base.pop("partition", "dirichlet")
    fed = build_federation(train, test, n_hospitals=4, partition=partition,
                           beta=beta, **base)
    with EnergyMeter() as m:
        fed.run(rounds)
    return {"acc_curve": [r.global_acc for r in fed.history],
            "final_acc": fed.history[-1].global_acc,
            "wall_time_s": m.report.wall_time_s,
            "energy_j": m.report.total_energy_j}


# ------------------------------ a & b ---------------------------------- #
def ablation_variants_folds(train, test, ch, cl, rounds, device):
    out = {}
    for m0 in [1, 2, 4, 8]:
        out[f"m{m0}"] = fed_run(train, test, ch, cl, rounds, device,
                                m0=m0, use_variants=m0 > 1)
        print(f"   m0={m0}: acc={out[f'm{m0}']['final_acc']:.4f} "
              f"time={out[f'm{m0}']['wall_time_s']:.1f}s")
    for k in [3, 5]:
        out[f"k{k}"] = fed_run(train, test, ch, cl, rounds, device,
                               k_folds=k, m0=2)
        print(f"   k={k}: acc={out[f'k{k}']['final_acc']:.4f}")
    return out


# ------------------------------ c -------------------------------------- #
def ablation_allocation():
    """Straggler analysis: heterogeneous throughput, gamma on/off.
    Round time = max_i (work_i / tau_i); work proportional to m_i."""
    nodes = [NodeSpec("ws-4090", 1.0, 1.0, throughput=4.0),
             NodeSpec("spark-1", 1.0, 1.0, throughput=1.0),
             NodeSpec("spark-2", 1.0, 1.0, throughput=1.0),
             NodeSpec("spark-3", 1.0, 1.0, throughput=1.0)]
    out = {}
    for gamma in [0.0, 0.25, 0.5]:
        alloc = allocate_variants(nodes, m0=8, alpha=0.4, beta=0.4,
                                  gamma=gamma, m_max=32)
        round_time = max(alloc[n.node_id] / n.throughput for n in nodes)
        total_work = sum(alloc.values())
        out[f"gamma{gamma}"] = {"alloc": alloc,
                                "round_time_units": round_time,
                                "total_work_units": total_work,
                                "efficiency": total_work / (round_time * 7.0)}
        print(f"   gamma={gamma}: alloc={alloc} round_time={round_time:.2f}")
    return out


# ------------------------------ d -------------------------------------- #
def ablation_spot_check(device, quick):
    """Detection probability & cost vs verification rate rho."""
    ds = load_synthetic(600, seed=2)
    n_segments = 10
    model = make_model(seed=0)
    _, honest = traced_train(model, ds, steps=50, checkpoint_every=5,
                             lr=0.02, batch_size=32, seed=4, device=device)
    trials = 5 if quick else 20
    out = {}
    for rho in [0.05, 0.1, 0.2, 0.5, 1.0]:
        n_chal = max(1, int(rho * n_segments))
        detected = 0
        t0 = time.monotonic()
        for trial in range(trials):
            forged = forge_trace(honest, "fake_end" if trial % 2 else "lazy")
            res = verify_trace(lambda: make_model(seed=0), ds, forged,
                               forged.root(), n_challenges=n_chal,
                               challenge_seed=trial, device=device)
            detected += (not res.ok)
        cost_s = (time.monotonic() - t0) / trials
        # analytic detection prob for k bad of n segments, c challenges
        out[f"rho{rho}"] = {"n_challenges": n_chal,
                            "empirical_detection": detected / trials,
                            "verify_cost_s": cost_s}
        print(f"   rho={rho}: detect={detected}/{trials} "
              f"cost={cost_s * 1000:.0f}ms")
    return out


# ------------------------------ e -------------------------------------- #
def ablation_signatures(n_ops: int = 200):
    payload = {"round": 1, "model_hash": "a" * 64,
               "metrics": {"acc": [0.9] * 10}}
    out = {}
    for scheme in ["ed25519", "rsa"]:
        kp = KeyPair(scheme)
        with EnergyMeter() as m_sign:
            sigs = [kp.sign_obj({**payload, "i": i}) for i in range(n_ops)]
        with EnergyMeter() as m_verify:
            ok = all(verify_obj_signature(kp.public_pem,
                                          {**payload, "i": i}, s)
                     for i, s in enumerate(sigs))
        assert ok
        out[scheme] = {
            "sign_ms_per_op": m_sign.report.wall_time_s / n_ops * 1000,
            "verify_ms_per_op": m_verify.report.wall_time_s / n_ops * 1000,
            "sig_bytes": len(bytes.fromhex(sigs[0])),
            "sign_energy_mj_per_op": m_sign.report.total_energy_j
            / n_ops * 1000,
        }
        print(f"   {scheme}: sign={out[scheme]['sign_ms_per_op']:.3f}ms "
              f"verify={out[scheme]['verify_ms_per_op']:.3f}ms "
              f"sig={out[scheme]['sig_bytes']}B")
    return out


# ------------------------------ f -------------------------------------- #
def ablation_noniid(train, test, ch, cl, rounds, device, seeds=3):
    import numpy as np
    out = {}
    for name, kw in [("iid", {"partition": "iid"}),
                     ("dir5", {"beta": 5.0}),
                     ("dir05", {"beta": 0.5}),
                     ("dir01", {"beta": 0.1})]:
        runs = [fed_run(train, test, ch, cl, rounds, device, seed=s, **kw)
                for s in range(seeds)]
        accs = [r["final_acc"] for r in runs]
        out[name] = {"runs": runs,
                     "final_acc_mean": float(np.mean(accs)),
                     "final_acc_std": float(np.std(accs))}
        print(f"   {name}: acc={out[name]['final_acc_mean']:.4f}"
              f"+/-{out[name]['final_acc_std']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", default="pathmnist")
    ap.add_argument("--only", default="a,c,d,e,f")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    rounds = 2 if args.quick else 10
    which = set(args.only.split(","))

    results = {}
    needs_data = which & {"a", "f"}
    if needs_data:
        train, test, ch, cl = get_data(
            "synthetic" if args.quick else args.dataset, args.quick)
    if "a" in which:
        print("== E3-a/b: variants & folds")
        results["variants_folds"] = ablation_variants_folds(
            train, test, ch, cl, rounds, args.device)
    if "c" in which:
        print("== E3-c: allocation formula")
        results["allocation"] = ablation_allocation()
    if "d" in which:
        print("== E3-d: spot-check rate")
        results["spot_check"] = ablation_spot_check(args.device, args.quick)
    if "e" in which:
        print("== E3-e: signature schemes")
        results["signatures"] = ablation_signatures()
    if "f" in which:
        print("== E3-f: non-IID severity")
        results["noniid"] = ablation_noniid(train, test, ch, cl, rounds,
                                            args.device)
    suffix = "_quick" if args.quick else (
        "" if args.only == "a,c,d,e,f" else "_" + args.only.replace(",", ""))
    save_result("e3_ablations" + suffix,
                {"ablations": results, "config": {"rounds": rounds}})


if __name__ == "__main__":
    main()
