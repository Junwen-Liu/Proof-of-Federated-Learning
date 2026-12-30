# `pofl` Package Guide

Core implementation, tests, and experiment harnesses for **FLB-Chain**.
For claim-to-command traceability, environment tiers, and release scope, see
[`../REPRODUCE.md`](../REPRODUCE.md) and
[`../docs/EXPERIMENT_DESIGN.md`](../docs/EXPERIMENT_DESIGN.md).

## Package layout

```
src/pofl/
  crypto.py        Ed25519/RSA identities, SHA-256, Merkle trees
  chain/           blocks, chain state machine, mempool, 7 tx types
                   (DATA/GRANT/REVOKE/ACCESS_LOG/MODEL_UPDATE/CREDIT/CREDIT_SPEND)
  consensus/       pow, pos, pbft (baselines), pofl (ours: credit-metered
                   election + 2-phase BFT finality + credit-only bootstrap)
  fl/              MedMNIST + Dirichlet non-IID, variants + K-fold selection,
                   Eq. (2) (+gamma) iso-work allocation (targets round(sum(raw)) in [N*m_min, N*m_max]; fixed N*m0 on equal-size shards), FedAvg/Median/Trimmed/Krum,
                   proof.py (traced SGD + nonce-seeded canary replay), federation.py
  net/ + node.py   asyncio TCP P2P + durable VoteStore validator node
  metrics/         CPU (RAPL/253W model), GPU (NVML), DRAM (0.375 W/GB model)
  sim.py           controlled N-validator simulator
experiments/       e1..e8 + e6_cluster + e7_faults_analyze + plots.py
configs/           local_sim.yaml, example cluster templates (RFC 5737 TEST-NET)
scripts/           run_node.py, launch_local_cluster.sh, deploy_spark.sh,
                   run_cluster_e6_e7.py, run_fault_experiment.sh
results/l40_sprint/  17 sanitized locked JSONs (including cluster_probe.json)
```

## Quick commands (run from `pofl/`)

```bash
PYTHONPATH=src ../.venv/bin/python -m pytest tests -q
../.venv/bin/python experiments/e1_consensus.py --quick
../.venv/bin/python experiments/e2_fl_quality.py --quick --dataset synthetic
bash scripts/launch_local_cluster.sh      # local 4-node stub-credit smoke cluster
```

See [`../README.md`](../README.md) "Running a live cluster" for per-host
keygen (`run_node.py --keygen`), safe key deployment (`scripts/deploy_spark.sh`),
and physical real-FL E6/E7 execution (`scripts/run_cluster_e6_e7.py`).
