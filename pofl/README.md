# FLB-Chain: Proof-of-Federated-Learning Blockchain for Cross-Silo Data Sharing

A from-scratch consortium blockchain whose consensus is *metered by
verified federated-learning work* instead of hash grinding, with
owner-centric on-chain data authorization. Cross-hospital medical record
sharing is the running case study; the design applies to any cross-silo
consortium.

See `../REPRODUCE.md` for the claim-to-command reproduction guide and
`../docs/EXPERIMENT_DESIGN.md` for the experiment protocol; design
rationale and novelty positioning are presented in the accompanying
technical report.

## Architecture

```
src/pofl/
  crypto.py        Ed25519/RSA identities, SHA-256, Merkle trees
  chain/           blocks, chain state machine, mempool, medical tx types
                   (GRANT/REVOKE/ACCESS_LOG/MODEL_UPDATE/CREDIT/CREDIT_SPEND)
  consensus/       engines: pow, pos, pbft (baselines), pofl (ours:
                   credit-metered election + committee finality + bootstrap)
  fl/              medical-image FL: MedMNIST data + Dirichlet non-IID,
                   Algorithm 1 (variant generation), Algorithm 2 (K-fold
                   selection), Eq.1(+gamma) allocation, FedAvg/robust
                   aggregation, replay-verifiable training proofs,
                   federation orchestrator
  net/ + node.py   asyncio TCP p2p + full validator node
  metrics/         RAPL/NVML/model energy measurement, psi/f(x)/UWR metrics
  sim.py           controlled N-validator simulator for benchmarks
experiments/       e1..e5 (consensus compare, FL quality, ablations,
                   attacks, scalability) + plotting
configs/           local_sim.yaml (this workstation), cluster_spark.yaml
                   (4090 + 3x DGX Spark over 200GbE)
scripts/           run_node.py, launch_local_cluster.sh, deploy_spark.sh
```

## Quick start

```bash
# from the repo root (pujiang_implementation/)
.venv/bin/python -m pytest pofl/tests -q            # full validation suite
cd pofl
../.venv/bin/python experiments/e1_consensus.py --quick
../.venv/bin/python experiments/e2_fl_quality.py --quick --dataset synthetic
bash scripts/launch_local_cluster.sh                # live 4-node cluster
```

## Deploying on the DGX Spark cluster

1. `ssh-copy-id junwen@<spark-ip>` for each Spark node.
2. Fill the `FILL_ME_IN` hosts in `configs/cluster_spark.yaml`.
3. `bash scripts/deploy_spark.sh` (rsyncs code, installs, starts validators)
4. Start the workstation validator as printed by the script.
