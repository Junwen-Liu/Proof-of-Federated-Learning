"""E4: Adversarial validation — forged proofs, lazy trainers, label-flip
poisoning, credit double-spend.

Usage: python experiments/e4_attacks.py [--quick]
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "experiments")
from common import save_result

import torch

from pofl.chain import Blockchain
from pofl.chain.transactions import Transaction, TX_CREDIT, TX_CREDIT_SPEND
from pofl.consensus.pofl import ProofOfFederatedLearning
from pofl.crypto import KeyPair, sha256
from pofl.fl.data import load_synthetic
from pofl.fl.federation import build_federation


FED_KW = dict(model_name="medcnn", in_channels=3, num_classes=9,
              m0=2, k_folds=3, kfold_epochs=1, local_steps=20,
              checkpoint_every=5, lr=0.02, batch_size=32)


def attack_rounds(attack: str, aggregator: str, rounds: int, seeds: int,
                  device: str) -> dict:
    """Run federation with one adversary; measure detection + accuracy."""
    detections, final_accs = [], []
    for seed in range(seeds):
        train = load_synthetic(1200, seed=seed)
        test = load_synthetic(400, seed=seed + 90)
        fed = build_federation(train, test, n_hospitals=4, beta=0.5,
                               seed=seed, device=device,
                               aggregator=aggregator, verify_rate=0.3,
                               **FED_KW)
        if attack == "lazy":
            fed.hospitals[0].lazy = True
        elif attack == "poison":
            fed.hospitals[0].poisoned = True
        fed.run(rounds)
        det = sum(1 for r in fed.history
                  if not r.proofs_ok.get("hospital-0", True))
        detections.append(det / rounds)
        final_accs.append(fed.history[-1].global_acc)
    return {"detection_rate": sum(detections) / len(detections),
            "final_acc_mean": sum(final_accs) / len(final_accs),
            "per_seed_detection": detections,
            "per_seed_acc": final_accs}


def attack_double_spend() -> dict:
    """Chain-level: a spent credit must be unusable, ever again."""
    keypairs = [KeyPair() for _ in range(4)]
    engine = ProofOfFederatedLearning(
        [kp.address for kp in keypairs],
        {kp.address: kp.public_pem for kp in keypairs})
    chain = Blockchain(consensus_validator=engine.validate)
    # bootstrap credits for everyone
    boot_kp = next(kp for kp in keypairs
                   if kp.address == engine.select_proposer(chain))
    credits = [engine.make_credit_tx(kp, sha256(kp.address.encode()),
                                     {"steps": 10, "score": 1.0})
               for kp in keypairs]
    block = engine.propose(chain, credits, boot_kp)
    engine.gather_commits(block, keypairs)
    ok, _ = chain.add_block(block)
    assert ok
    # legitimate spend
    attempts = {"legit_spend": False, "double_spend_rejected": False,
                "third_party_spend_rejected": False}
    proposer = next(kp for kp in keypairs
                    if kp.address == engine.select_proposer(chain))
    block2 = engine.propose(chain, [], proposer)
    engine.gather_commits(block2, keypairs)
    ok, _ = chain.add_block(block2)
    attempts["legit_spend"] = ok
    spent_id = block2.consensus["credit_id"]
    # replay the same credit in a fresh block (double spend)
    proposer3 = next(kp for kp in keypairs
                     if kp.address == engine.select_proposer(chain))
    from pofl.chain.block import Block
    replay = Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                   proposer=proposer3.address,
                   transactions=[ProofOfFederatedLearning.make_spend_tx(
                       proposer3, spent_id)],
                   consensus={"type": "pofl", "credit_id": spent_id,
                              "proof_root": "x", "commit_sigs": {}})
    replay.sign(proposer3)
    engine.gather_commits(replay, keypairs)
    ok, _ = chain.add_block(replay)
    attempts["double_spend_rejected"] = not ok
    # a node spending someone ELSE's unspent credit
    victim = next(kp for kp in keypairs if kp.address != proposer3.address
                  and engine.unspent_credits(chain, kp.address))
    stolen_id = engine.unspent_credits(chain, victim.address)[0]["credit_id"]
    theft = Block(index=chain.height + 1, prev_hash=chain.head.block_hash,
                  proposer=proposer3.address,
                  transactions=[ProofOfFederatedLearning.make_spend_tx(
                      proposer3, stolen_id)],
                  consensus={"type": "pofl", "credit_id": stolen_id,
                             "proof_root": "x", "commit_sigs": {}})
    theft.sign(proposer3)
    engine.gather_commits(theft, keypairs)
    ok, _ = chain.add_block(theft)
    attempts["third_party_spend_rejected"] = not ok
    return attempts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    rounds = 3 if args.quick else 10
    seeds = 2 if args.quick else 5

    results = {}
    print("== E4-1/2: forged-trace (lazy) adversary, fedavg")
    results["lazy_fedavg"] = attack_rounds("lazy", "fedavg", rounds, seeds,
                                           args.device)
    print(f"   detection={results['lazy_fedavg']['detection_rate']:.2f}")
    print("== E4-3: label-flip poisoning, fedavg vs median")
    results["poison_fedavg"] = attack_rounds("poison", "fedavg", rounds,
                                             seeds, args.device)
    results["poison_median"] = attack_rounds("poison", "median", rounds,
                                             seeds, args.device)
    results["clean_fedavg"] = attack_rounds("none", "fedavg", rounds, seeds,
                                            args.device)
    for k in ["clean_fedavg", "poison_fedavg", "poison_median"]:
        print(f"   {k}: acc={results[k]['final_acc_mean']:.4f}")
    print("== E4-4: credit double-spend & theft")
    results["double_spend"] = attack_double_spend()
    print(f"   {results['double_spend']}")
    save_result("e4_attacks" + ("_quick" if args.quick else ""),
                {"attacks": results,
                 "config": {"rounds": rounds, "seeds": seeds}})


if __name__ == "__main__":
    main()
