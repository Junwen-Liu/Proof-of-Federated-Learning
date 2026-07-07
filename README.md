# FLB-Chain

**A replay-verifiable Proof-of-Federated-Learning consensus for cross-silo
data sharing** — complete, runnable implementation and experimental
evaluation.

> Blockchain wastes compute; cross-silo federated learning needs compute.
> FLB-Chain recycles the training work a consortium already wants to
> perform into the security budget of the ledger that governs their shared
> data, and makes that work *computationally unforgeable* by committing
> training traces to Merkle roots that verifiers audit through randomized
> replay. Cross-hospital medical record sharing is the running case study;
> the design applies to any cross-silo consortium (banks, manufacturers,
> research institutions).

**→ To reproduce the paper's results, see [`REPRODUCE.md`](REPRODUCE.md)**
(claim-to-command map, environment tiers, and a `make smoke` fast path).
No GPU or cluster is required to verify most claims.

## Highlights

| Claim | Evidence |
|---|---|
| PBFT-class performance, ~870× less consensus energy/tx than PoW | E1: 13 ms blocks, ~3,800 tx/s at 4 validators (`pofl/results/e1_consensus.json`) |
| Useful-work ratio ≈ 1 (PoW/PoS/PBFT: 0) | E1/UWR metric; the only heavy compute anywhere is model training |
| Chain integration does not hurt learning | E2: 0.663 vs 0.650 final accuracy vs plain FedAvg on PathMNIST; verification ≈ 1% of training energy |
| Effort fraud is detected | E4: lazy/forged-trace adversaries caught in 100% of rounds; credit double-spends & theft rejected |
| Runs on real heterogeneous hardware | E6: 4 physical validators (x86 RTX 4090 + 3× aarch64 DGX Spark GB10) finalize byte-identical chains; 500/500 txs confirmed, 2.04 s mean latency; measured 2.7× GPU throughput gap |

Full experiment design: `docs/EXPERIMENT_DESIGN.md`. Design rationale
and novelty positioning against prior PoFL/PoDL/PoL work are presented
in the accompanying technical report, which is maintained separately
and is not part of this repository.

## Repository layout

```
pofl/                     the system
  src/pofl/
    crypto.py             Ed25519/RSA identities, SHA-256, Merkle trees
    chain/                blocks, chain state machine, mempool, medical
                          transaction types (GRANT/REVOKE/ACCESS_LOG/
                          MODEL_UPDATE/CREDIT/CREDIT_SPEND)
    consensus/            four interchangeable engines behind one interface:
                          pow.py, pos.py, pbft.py (baselines),
                          pofl.py (ours: credit-metered election +
                          BFT finality + bootstrap rule)
    fl/                   medical-image FL: MedMNIST loading + Dirichlet
                          non-IID partitioning, variant generation
                          (mutation/crossover), K-fold selection,
                          demand/heterogeneity-aware allocation,
                          FedAvg + robust aggregation (median/trimmed/Krum),
                          proof.py (replay-verifiable training traces),
                          federation.py (chain-coupled FL rounds)
    net/ + node.py        asyncio TCP p2p, full validator node with tx
                          gossip, commit-vote finality, chain-sync catch-up
    metrics/              RAPL/NVML/model energy measurement (provenance-
                          tagged), ψ/f(x)/UWR metrics
    sim.py                controlled N-validator simulator (honest crypto +
                          training work, abstracted transport)
  experiments/            e1..e5 harnesses, e6_cluster.py (physical cluster
                          roles: bench/submit/analyze/alloc), plots.py
  tests/                  48-test suite (crypto, chain, consensus accept &
                          reject paths, FL, proofs, networked convergence)
  configs/                local_sim.yaml, cluster_spark.yaml,
                          cluster_gen/ (per-node topology views)
  scripts/                run_node.py, launch_local_cluster.sh,
                          deploy_spark.sh
  results/                all experiment outputs (JSON, committed)
docs/                     EXPERIMENT_DESIGN.md (E1-E8 protocol)
```

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install medmnist cryptography psutil numpy pyyaml pytest \
                      matplotlib pandas scikit-learn pynvml
.venv/bin/pip install -e pofl/

# validate everything (48 tests, ~30 s)
cd pofl && ../.venv/bin/python -m pytest tests -q

# quick experiment smoke runs (~5 min total)
../.venv/bin/python experiments/e1_consensus.py --quick
../.venv/bin/python experiments/e2_fl_quality.py --quick --dataset synthetic
../.venv/bin/python experiments/e4_attacks.py --quick

# full battery (hours; PathMNIST downloads automatically)
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # deterministic CUDA replay
../.venv/bin/python experiments/e1_consensus.py
../.venv/bin/python experiments/e2_fl_quality.py --dataset pathmnist --rounds 20 --seeds 3
../.venv/bin/python experiments/e3_ablations.py --dataset pathmnist
../.venv/bin/python experiments/e4_attacks.py
../.venv/bin/python experiments/e5_scalability.py
../.venv/bin/python experiments/plots.py          # figures -> results/figs/
```

Or use the Makefile from the repo root: `make test`, `make smoke`,
`make figures`, `make e1` ... `make e8`, `make cluster-analysis`.

## Running a live cluster

**Local (one machine, 4 processes):**
```bash
cd pofl && bash scripts/launch_local_cluster.sh
```

**Physical heterogeneous cluster** (as used for E6 — workstation +
3× DGX Spark):

1. Provision passwordless SSH to each node and fill hosts in
   `pofl/configs/cluster_spark.yaml`.
2. `bash pofl/scripts/deploy_spark.sh` rsyncs code, creates venvs, and
   installs dependencies on the remote nodes (aarch64 PyPI torch wheels
   ship with CUDA and run on GB10).
3. Generate per-node topology configs if your network is asymmetric
   (see `pofl/configs/cluster_gen/*.yaml` for the E6 example: LAN +
   QSFP fabric + SSH reverse tunnels through a WSL2 NAT).
4. On each node:
   `python scripts/run_node.py --config <its-config> --node-id <id> --submit-credits 8`
5. Submit workload / analyze:
   `python experiments/e6_cluster.py --role submit ...` then
   `--role analyze --chains-dir <collected chains>`.

Validator keys are generated as per-node PEM files under `pofl/keys/`
(git-ignored — never commit private keys; distribute them to nodes
yourself before launch).

## Regenerating figures

```bash
# publication-quality figures from the committed results JSON
cd pofl && ../.venv/bin/python experiments/plots.py
```

## Honest-measurement notes

- Energy values carry provenance (`rapl` / `nvml` / `model`); on the WSL2
  workstation CPU/DRAM use documented utilization models (RAPL
  unavailable), GPU uses NVML counters.
- PoW "network energy" models all N miners grinding concurrently
  (losers discard work) as N × the winner's measured grind.
- E1/E3/E5 emulate message transport in-process so engines differ by
  exactly one variable; E6 provides the real-network complement.
- Known prototype limitation: block proposal does not yet deduplicate
  already-confirmed transactions (24 double-inclusions observed during a
  sync race in E6; figures use unique-transaction accounting).

## License

**A license must be added before external review.** Without a `LICENSE`
file the repository is legally "all rights reserved," which prevents
reviewers from running the code. A permissive license (MIT or Apache-2.0)
is recommended for a research artifact; the final choice should be
cleared against the corresponding author's institutional IP policy
(Shanghai United Imaging Healthcare).
