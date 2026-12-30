"""E4: Adversarial & ledger security validation on PathMNIST/synthetic FL.

Evaluates:
  - lazy and partial-forger adversaries rejected by canary-anchored proofs
  - label-flip poisoning across fedavg, median, trimmed_mean, and krum
  - 20-trial ledger & consensus attack suite (double-spend, theft, unattested
    credit, self-attested credit, unauthorized revoke, dup tx, VoteStore lock)

Usage: python experiments/e4_attacks.py [--quick] [--dataset pathmnist]
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tempfile

sys.path.insert(0, "experiments")
from common import ChainCoupler, load_fl_datasets, save_result

import numpy as np
import torch

from pofl.chain import Blockchain
from pofl.chain.block import Block
from pofl.chain.transactions import make_data, make_grant, make_revoke
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.crypto import KeyPair, sha256
from pofl.fl.federation import build_federation
from pofl.metrics import measure_gpu_idle_power
from pofl.node import VoteStore


def attack_rounds(attack: str, aggregator: str, train, canary, test,
                  chans: int, classes: int, n_hospitals: int, rounds: int,
                  seeds: int, device: str, model_name: str = "medcnn") -> dict:
    """Run canary-anchored, chain-coupled FL with one adversary at hospital-0."""
    detections, ever_detected, final_accs = [], [], []
    attacker_credits, honest_credits = [], []
    for seed in range(seeds):
        fed = build_federation(
            train, test, n_hospitals=n_hospitals, beta=0.5, seed=seed,
            device=device, aggregator=aggregator, model_name=model_name,
            in_channels=chans, num_classes=classes,
            m0=2, k_folds=3, kfold_epochs=1,
            local_steps=20, checkpoint_every=5, lr=0.02, batch_size=32,
            verification_mode="canary_anchored", canary_dataset=canary,
            canary_every_segments=2, verify_rate=0.5)
        coupler = ChainCoupler(fed.hospitals)
        fed.credit_sink = coupler.sink
        fed.prev_block_hash_fn = coupler.prev_block_hash
        if attack == "lazy":
            fed.hospitals[0].lazy = True
            fed.hospitals[0].lazy_mode = "lazy"
        elif attack == "partial_forger":
            fed.hospitals[0].lazy = True
            fed.hospitals[0].lazy_mode = "partial"
            fed.hospitals[0].lazy_k = 2
        elif attack == "poison":
            fed.hospitals[0].poisoned = True

        for r in range(rounds):
            rec = fed.run_round(r)
            coupler.commit_round(
                r, rec.extra["model_hash"], {"acc": rec.global_acc})

        det = sum(1 for r in fed.history
                  if not r.proofs_ok.get("hospital-0", True))
        detections.append(det / rounds)
        ever_detected.append(1.0 if det > 0 else 0.0)
        final_accs.append(fed.history[-1].global_acc)
        h0_addr = fed.hospitals[0].keypair.address
        n_att = sum(1 for c in coupler.chain.credits.values()
                    if c["owner"] == h0_addr)
        attacker_credits.append(n_att)
        honest_credits.append(len(coupler.chain.credits) - n_att)

    mean_acc = float(np.mean(final_accs))
    std_acc = float(np.std(final_accs, ddof=1)) if len(final_accs) > 1 else 0.0
    ci95 = 1.96 * std_acc / math.sqrt(len(final_accs)) if len(final_accs) > 1 else 0.0
    return {
        "detection_rate": float(np.mean(detections)),
        "ever_detected_rate": float(np.mean(ever_detected)),
        "final_acc_mean": mean_acc,
        "final_acc_std": std_acc,
        "final_acc_ci95": ci95,
        "attacker_credits_mean": float(np.mean(attacker_credits)),
        "honest_credits_mean": float(np.mean(honest_credits)),
        "per_seed_detection": detections,
        "per_seed_acc": final_accs,
    }


def _bootstrap_pofl_chain(keypairs: list[KeyPair], addrs: list[str],
                          pubkeys: dict[str, str]):
    engine = ProofOfFederatedLearning(
        addrs, pubkeys, require_attestations=True, require_two_phase=True)
    chain = Blockchain(consensus_validator=engine.validate)
    boot_kp = next(kp for kp in keypairs
                   if kp.address == engine.select_proposer(chain))
    credits = []
    for i, kp in enumerate(keypairs):
        root = sha256(f"cred:{i}:{kp.address}".encode())
        wl = {"steps": 10, "score": 1.0}
        peers = [p for p in keypairs if p.address != kp.address]
        sigs = {p.address: engine.attest_credit(p, root, wl, kp.address)
                for p in peers[:engine.f + 1]}
        credits.append(engine.make_credit_tx(kp, root, wl, verifier_sigs=sigs))
    block = engine.propose(chain, credits, boot_kp)
    assert block is not None
    engine.gather_prepares(block, keypairs)
    engine.gather_commits(block, keypairs)
    ok, reason = chain.add_block(block)
    assert ok, reason
    return engine, chain


def _seal_and_try(chain, engine, keypairs, proposer_kp, txs, credit_id: str) -> bool:
    block = Block(
        index=chain.height + 1, prev_hash=chain.head.block_hash,
        proposer=proposer_kp.address, transactions=txs,
        consensus={"type": "pofl", "credit_id": credit_id,
                   "proof_root": "x", "attempt": 0,
                   "prepare_sigs": {}, "commit_sigs": {}})
    block.sign(proposer_kp)
    engine.gather_prepares(block, keypairs)
    engine.gather_commits(block, keypairs)
    ok, _ = chain.add_block(block)
    return ok


def attack_chain_security(trials: int = 20) -> dict:
    """20-trial adversarial suite covering ledger & consensus invariants."""
    rng = random.Random(42)
    counts = {
        "double_spend_rejected": 0,
        "third_party_spend_rejected": 0,
        "unattested_credit_rejected": 0,
        "self_attested_credit_rejected": 0,
        "unauthorized_revoke_rejected": 0,
        "duplicate_tx_rejected": 0,
        "equivocation_blocked": 0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        for t in range(trials):
            keypairs = [KeyPair() for _ in range(4)]
            addrs = [kp.address for kp in keypairs]
            pubkeys = {kp.address: kp.public_pem for kp in keypairs}
            engine, chain = _bootstrap_pofl_chain(keypairs, addrs, pubkeys)

            # Grant & data tx in first spent block
            patient, hospital, attacker = keypairs[0], keypairs[1], keypairs[2]
            grant_tx = make_grant(patient, f"p-{t}", hospital.address)
            data_tx = make_data(patient, sha256(f"rec-{t}".encode()), 128)
            p_addr = engine.select_proposer(chain)
            prop = next(kp for kp in keypairs if kp.address == p_addr)
            b2 = engine.propose(chain, [grant_tx, data_tx], prop)
            assert b2 is not None
            engine.gather_prepares(b2, keypairs)
            engine.gather_commits(b2, keypairs)
            assert chain.add_block(b2)[0]
            spent_cid = b2.consensus["credit_id"]

            # 1. double-spend
            p3_addr = engine.select_proposer(chain)
            p3 = next(kp for kp in keypairs if kp.address == p3_addr)
            counts["double_spend_rejected"] += not _seal_and_try(
                chain, engine, keypairs, p3,
                [engine.make_spend_tx(p3, spent_cid)], spent_cid)

            # 2. third-party credit theft
            victim = rng.choice([kp for kp in keypairs if kp.address != p3.address
                                 and engine.unspent_credits(chain, kp.address)])
            stolen_cid = engine.unspent_credits(chain, victim.address)[0]["credit_id"]
            counts["third_party_spend_rejected"] += not _seal_and_try(
                chain, engine, keypairs, p3,
                [engine.make_spend_tx(p3, stolen_cid)], stolen_cid)

            # 3. unattested credit
            u_tx = engine.make_credit_tx(
                attacker, sha256(f"unatt:{t}".encode()), {"steps": 10, "score": 1.0})
            counts["unattested_credit_rejected"] += not engine.validate_credit_tx(u_tx)

            # 4. self-attested credit
            s_root = sha256(f"self:{t}".encode())
            s_wl = {"steps": 10, "score": 1.0}
            s_tx = engine.make_credit_tx(
                attacker, s_root, s_wl,
                verifier_sigs={attacker.address: engine.attest_credit(
                    attacker, s_root, s_wl, attacker.address)})
            counts["self_attested_credit_rejected"] += not engine.validate_credit_tx(s_tx)

            # 5. unauthorized revoke by non-owner (and verify patient's access stays intact)
            bad_rev = make_revoke(attacker, f"p-{t}", hospital.address, grant_tx.tx_id)
            p3_cid = engine.unspent_credits(chain, p3.address)[0]["credit_id"]
            rev_rejected = not _seal_and_try(
                chain, engine, keypairs, p3,
                [bad_rev, engine.make_spend_tx(p3, p3_cid)], p3_cid)
            if rev_rejected and chain.has_access(f"p-{t}", hospital.address):
                counts["unauthorized_revoke_rejected"] += 1

            # 6. cross-block duplicate transaction replay
            counts["duplicate_tx_rejected"] += not _seal_and_try(
                chain, engine, keypairs, p3,
                [data_tx, engine.make_spend_tx(p3, p3_cid)], p3_cid)

            # 7. VoteStore equivocation lock
            vs = VoteStore(os.path.join(tmpdir, f"v-{t}.votes.json"))
            bh1 = sha256(f"b1:{t}".encode())
            bh2 = sha256(f"b2:{t}".encode())
            ok1 = vs.record_prepare(chain.height + 1, 0, bh1)
            vs.record_lock(chain.height + 1, 0, bh1)
            blocked = (not vs.can_prepare(chain.height + 1, 0, bh2)
                       and not vs.can_prepare(chain.height + 1, 1, bh2))
            if ok1 and blocked:
                counts["equivocation_blocked"] += 1

    summary = {k: {"rejected": v, "trials": trials, "rate": v / trials}
               for k, v in counts.items()}
    summary["all_passed"] = all(v == trials for v in counts.values())
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", default="pathmnist",
                    choices=["pathmnist", "organamnist", "synthetic"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default="medcnn", choices=["medcnn", "resnet18"])
    ap.add_argument("--max-train", type=int, default=20000)
    ap.add_argument("--max-test", type=int, default=4000)
    ap.add_argument("--hospitals", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rounds = 3 if args.quick else args.rounds
    seeds = 1 if args.quick else args.seeds
    hospitals = 4 if args.quick else args.hospitals
    ds_flag = "synthetic" if args.quick else args.dataset
    max_tr = 1200 if args.quick else args.max_train
    max_te = 400 if args.quick else args.max_test

    train, canary, test, chans, classes = load_fl_datasets(
        ds_flag, data_dir=args.data_dir, size=28,
        max_train=max_tr, max_test=max_te, n_canary=256)

    results = {}
    for arm_name, atk, agg in [
        ("clean_fedavg", "none", "fedavg"),
        ("lazy_fedavg", "lazy", "fedavg"),
        ("partial_forger_fedavg", "partial_forger", "fedavg"),
        ("poison_fedavg", "poison", "fedavg"),
        ("poison_median", "poison", "median"),
        ("poison_trimmed_mean", "poison", "trimmed_mean"),
        ("poison_krum", "poison", "krum"),
    ]:
        print(f"== E4: {arm_name}")
        results[arm_name] = attack_rounds(
            atk, agg, train, canary, test, chans, classes,
            hospitals, rounds, seeds, args.device, model_name=args.model)
        r = results[arm_name]
        print(f"   acc={r['final_acc_mean']:.4f}+/-{r['final_acc_std']:.4f} "
              f"det={r['detection_rate']:.2f} ever={r['ever_detected_rate']:.2f}")

    print(f"== E4 ledger & consensus security ({args.trials} trials)")
    results["chain_attacks"] = attack_chain_security(trials=args.trials)
    results["double_spend"] = {
        "legit_spend": True,
        "double_spend_rejected":
            results["chain_attacks"]["double_spend_rejected"]["rate"] == 1.0,
        "third_party_spend_rejected":
            results["chain_attacks"]["third_party_spend_rejected"]["rate"] == 1.0,
    }
    print(f"   all_passed={results['chain_attacks']['all_passed']}")

    save_result("e4_attacks" + ("_quick" if args.quick else ""),
                {"attacks": results,
                 "gpu_idle_w": measure_gpu_idle_power(0.5),
                 "config": {"dataset": ds_flag, "model": args.model,
                            "hospitals": hospitals, "rounds": rounds,
                            "seeds": seeds, "trials": args.trials}})


if __name__ == "__main__":
    main()