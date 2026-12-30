"""E3: Ablations — each design knob isolated with multi-seed CIs & canary proofs.

  a/b. variants m0 in {1(off), 2, 4, 8}, K folds in {3, 5}
  c.   allocation: Eq. (2) (gamma=0) vs heterogeneity-aware (gamma>0), fixed budget
  d.   spot-check rate rho vs partial-forgery k_forged + analytic Eq.4
  e.   signature scheme Ed25519 vs RSA-2048
  f.   non-IID severity: IID, Dir(5), Dir(0.5), Dir(0.1)

Usage: python experiments/e3_ablations.py [--quick] [--only a,c,d,e,f]
"""
from __future__ import annotations

import argparse
import math
import sys
import time

sys.path.insert(0, "experiments")
from common import load_fl_datasets, save_result

import numpy as np
import torch

from pofl.crypto import KeyPair, verify_obj_signature
from pofl.fl.allocation import NodeSpec, allocate_variants, effective_weights
from pofl.fl.data import load_synthetic
from pofl.fl.federation import build_federation
from pofl.fl.models import make_model
from pofl.fl.proof import forge_trace, traced_train, verify_trace
from pofl.metrics import EnergyMeter, measure_gpu_idle_power


def _agg_stats(runs: list[dict]) -> dict:
    accs = [float(r["final_acc"]) for r in runs]
    mean = float(np.mean(accs))
    std = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(accs)) if len(accs) > 1 else 0.0
    return {
        "n_seeds": len(runs),
        "final_acc_mean": mean,
        "final_acc_std": std,
        "final_acc_ci95": ci95,
        "wall_time_s_mean": float(np.mean([r["wall_time_s"] for r in runs])),
        "energy_j_mean": float(np.mean([r["energy_j"] for r in runs])),
    }


def fed_run(train, canary, test, ch: int, cl: int, rounds: int,
            device: str, seed: int = 0, **kw) -> dict:
    base = dict(model_name="medcnn", in_channels=ch, num_classes=cl,
                device=device, m0=2, k_folds=3, kfold_epochs=1,
                local_steps=30, checkpoint_every=10, lr=0.02, batch_size=64,
                verification_mode="canary_anchored", canary_dataset=canary,
                canary_every_segments=2, verify_rate=0.5, seed=seed)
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
def ablation_variants_folds(train, canary, test, ch: int, cl: int,
                            rounds: int, device: str, seeds: int) -> dict:
    out = {}
    for m0 in [1, 2, 4, 8]:
        runs = [fed_run(train, canary, test, ch, cl, rounds, device, seed=s,
                        m0=m0, use_variants=(m0 > 1))
                for s in range(seeds)]
        stats = _agg_stats(runs)
        out[f"m{m0}"] = {"runs": runs, **stats}
        print(f"   m0={m0}: acc={stats['final_acc_mean']:.4f}"
              f"+/-{stats['final_acc_std']:.4f} "
              f"time={stats['wall_time_s_mean']:.1f}s")
    for k in [3, 5]:
        runs = [fed_run(train, canary, test, ch, cl, rounds, device, seed=s,
                        k_folds=k, m0=2, use_variants=True)
                for s in range(seeds)]
        stats = _agg_stats(runs)
        out[f"k{k}"] = {"runs": runs, **stats}
        print(f"   k={k}: acc={stats['final_acc_mean']:.4f}"
              f"+/-{stats['final_acc_std']:.4f}")
    return out


# ------------------------------ c -------------------------------------- #
def ablation_allocation() -> dict:
    """Straggler analysis under FIXED work budget (preserve_total=True)."""
    nodes = [NodeSpec("ws-4090", 1.0, 1.0, throughput=4.0),
             NodeSpec("spark-1", 1.0, 1.0, throughput=1.0),
             NodeSpec("spark-2", 1.0, 1.0, throughput=1.0),
             NodeSpec("spark-3", 1.0, 1.0, throughput=1.0)]
    out = {}
    for gamma in [0.0, 0.25, 0.5]:
        a_w, b_w, g_w = effective_weights(0.4, 0.4, gamma)
        alloc = allocate_variants(nodes, m0=8, alpha=0.4, beta=0.4,
                                  gamma=gamma, m_max=32, preserve_total=True)
        round_time = max(alloc[n.node_id] / n.throughput for n in nodes)
        total_work = sum(alloc.values())
        out[f"gamma{gamma}"] = {
            "alloc": alloc,
            "effective_weights": {"alpha": a_w, "beta": b_w, "gamma": g_w},
            "round_time_units": round_time,
            "total_work_units": total_work,
            "efficiency": total_work / (round_time * 7.0),
        }
        print(f"   gamma={gamma}: alloc={alloc} total={total_work} "
              f"round_time={round_time:.2f}")
    return out


# ------------------------------ d -------------------------------------- #
def ablation_spot_check(device: str, quick: bool) -> dict:
    """Partial-forgery detection probability & verify-only cost vs Eq.4."""
    ds = load_synthetic(600, seed=2)
    n_segments = 10
    model = make_model(seed=0)
    _, honest = traced_train(model, ds, steps=50, checkpoint_every=5,
                             lr=0.02, batch_size=32, seed=4, device=device)
    trials = 5 if quick else 20
    k_values = [1, 2, 5, 10]
    rhos = [0.1, 0.2, 0.3, 0.5, 1.0]
    out: dict = {"partial_forgery_grid": {}}

    for k_forged in k_values:
        forged = forge_trace(honest, mode="partial", k_forged=k_forged)
        forged_root = forged.root()
        for rho in rhos:
            n_chal = max(1, min(n_segments, round(rho * n_segments)))
            detected = 0
            verify_elapsed = 0.0
            for trial in range(trials):
                t0 = time.monotonic()
                res = verify_trace(
                    lambda: make_model(seed=0), ds, forged, forged_root,
                    n_challenges=n_chal, challenge_seed=trial, device=device)
                verify_elapsed += time.monotonic() - t0
                detected += (not res.ok)
            miss = (math.comb(n_segments - k_forged, n_chal)
                    if (n_segments - k_forged) >= n_chal else 0)
            analytic = 1.0 - miss / math.comb(n_segments, n_chal)
            entry = {
                "k_forged": k_forged,
                "rho": rho,
                "n_challenges": n_chal,
                "n_segments": n_segments,
                "empirical_detection": detected / trials,
                "analytic_detection_eq4": analytic,
                "verify_cost_s": verify_elapsed / trials,
            }
            out["partial_forgery_grid"][f"k{k_forged}_rho{rho}"] = entry
            if k_forged == 1:
                out[f"rho{rho}"] = entry
                print(f"   k={k_forged} rho={rho}: "
                      f"emp={entry['empirical_detection']:.2f} "
                      f"eq4={analytic:.2f} "
                      f"cost={entry['verify_cost_s'] * 1000:.1f}ms")
    return out


# ------------------------------ e -------------------------------------- #
def ablation_signatures(n_ops: int = 200) -> dict:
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
def ablation_noniid(train, canary, test, ch: int, cl: int, rounds: int,
                    device: str, seeds: int = 5) -> dict:
    out = {}
    for name, kw in [("iid", {"partition": "iid"}),
                     ("dir5", {"beta": 5.0}),
                     ("dir05", {"beta": 0.5}),
                     ("dir01", {"beta": 0.1})]:
        runs = [fed_run(train, canary, test, ch, cl, rounds, device, seed=s, **kw)
                for s in range(seeds)]
        stats = _agg_stats(runs)
        out[name] = {"runs": runs, **stats}
        print(f"   {name}: acc={stats['final_acc_mean']:.4f}"
              f"+/-{stats['final_acc_std']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", default="pathmnist")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--max-train", type=int, default=20000)
    ap.add_argument("--max-test", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--only", default="a,c,d,e,f")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    rounds = 2 if args.quick else args.rounds
    seeds = 1 if args.quick else args.seeds
    which = set(args.only.split(","))

    results = {}
    if which & {"a", "f"}:
        ds_flag = "synthetic" if args.quick else args.dataset
        max_tr = 1200 if args.quick else args.max_train
        max_te = 400 if args.quick else args.max_test
        train, canary, test, ch, cl = load_fl_datasets(
            ds_flag, data_dir=args.data_dir, size=28,
            max_train=max_tr, max_test=max_te, n_canary=256)
    if "a" in which:
        print("== E3-a/b: variants & folds")
        results["variants_folds"] = ablation_variants_folds(
            train, canary, test, ch, cl, rounds, args.device, seeds=seeds)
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
        results["noniid"] = ablation_noniid(
            train, canary, test, ch, cl, rounds, args.device, seeds=seeds)
    suffix = "_quick" if args.quick else (
        "" if args.only == "a,c,d,e,f" else "_" + args.only.replace(",", ""))
    save_result("e3_ablations" + suffix,
                {"ablations": results,
                 "gpu_idle_w": measure_gpu_idle_power(0.5),
                 "config": {"rounds": rounds, "seeds": seeds,
                            "dataset": "synthetic" if args.quick else args.dataset}})


if __name__ == "__main__":
    main()