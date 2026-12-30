# FLB-Chain

**A replay-verifiable Proof-of-Federated-Learning consensus for cross-silo
data sharing** — complete, runnable implementation and experimental
evaluation.

> Blockchain wastes compute; cross-silo federated learning needs compute.
> FLB-Chain recycles the training work a consortium already wants to
> perform into the security budget of the ledger that governs their shared
> data, and makes that work *probabilistically replay-auditable* (at the
> configured spot-check rate $\rho$ and tolerance $\delta=10^{-4}$ over
> canary-anchored or full-replay traces, rather than a zero-knowledge
> cryptographic unforgeability proof) by committing training traces to
> Merkle roots that verifiers audit through randomized replay. Cross-hospital
> medical record sharing is the running case study; the design applies to
> any cross-silo consortium (banks, manufacturers, research institutions).

**→ To reproduce the paper's results, see [`REPRODUCE.md`](REPRODUCE.md)**
(claim-to-command map, environment tiers, and a `make smoke` fast path).
No GPU or cluster is required to verify most claims.

## Highlights

| Claim | Evidence |
|---|---|
| PBFT-class latency; $149.6\times$ / $522.8\times$ lower BFT crypto energy/tx than 20/22-bit PoW | E1 (`spark1` GB10): 15.70 ms blocks, 2.94 mJ/tx BFT crypto, 0.0935 J/tx total overhead (`pofl/results/l40_sprint/e1_consensus.json`) |
| Full-lifecycle UWR 0.776 ($N{=}4$) to 0.517 ($N{=}16$) vs $1/N$ lottery PoFL ($3.1\times$–$8.3\times$) | E1b equal-quantum lottery comparison (`pofl/results/l40_sprint/e1b_lottery.json`); 0.773 at 100-step E1 $N{=}4$ |
| Comparable 5-seed accuracy across 4 MedMNIST configurations (overlapping Student-$t$ CIs) | E2 on 7× L40 (`cri-l40`, 5 seeds, `pofl/results/l40_sprint/e2_fl_quality_*.json`) |
| Effort fraud & ledger attacks detected | E4: 100% lazy detection; pre-hardening 46.7% (`35/75`) / current 100% partial-forger rejection; 20/20 ledger invariants (`pofl/results/l40_sprint/e4_attacks.json`) |
| Real 4-node heterogeneous convergence & crash recovery | E6 & E7 (x86 workstation CPU + 3× GB10 CUDA): 31/31 E6 (`6990619e`, 400/400 DATA, 3.56 tx/s client window) & 54/54 E7 (`7410a0b3`, 49.41 s `spark-3` outage, 50.61 s `spark-1` pause, +0.49 s cross-host `spark-1` / +0.919 s `spark-3` restart / 0.288 s `STARTED` rejoin) (`pofl/results/l40_sprint/e{6,7}_*.json`) |

Full experiment design: `docs/EXPERIMENT_DESIGN.md`. Design rationale
and novelty positioning against prior PoFL/PoDL/PoL work are presented
in the accompanying technical report, which is maintained separately
and is not part of this repository.

## Repository layout

```
pofl/                     the system
  src/pofl/
    crypto.py             Ed25519/RSA identities, SHA-256, Merkle trees
    chain/                blocks, chain state machine, mempool, 7 transaction
                          types (DATA/GRANT/REVOKE/ACCESS_LOG/MODEL_UPDATE/
                          CREDIT/CREDIT_SPEND)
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
  tests/                  70-test suite (crypto, chain, consensus accept &
                          reject paths, FL, proofs, networked convergence)
  configs/                local_sim.yaml, cluster_spark.yaml,
                          cluster_gen/ (per-node topology views)
  scripts/                run_node.py, run_cluster_e6_e7.py,
                          deploy_spark.sh
  results/l40_sprint/     sanitized sprint outputs (17 JSON files; raw
                          cluster_logs/ retained in offline audit archive)
docs/                     EXPERIMENT_DESIGN.md (E1-E8 protocol)
```

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install medmnist cryptography psutil numpy pyyaml pytest \
                      matplotlib pandas scikit-learn pynvml
.venv/bin/pip install -e pofl/

# validate everything (70 tests, ~108 s CPU)
cd pofl && ../.venv/bin/python -m pytest tests -q

# offline quick smoke runs (~5 min total; synthetic data + POFL_RESULTS_DIR=results/smoke)
POFL_RESULTS_DIR=results/smoke ../.venv/bin/python experiments/e1_consensus.py --quick --dataset synthetic
POFL_RESULTS_DIR=results/smoke ../.venv/bin/python experiments/e2_fl_quality.py --quick --dataset synthetic
POFL_RESULTS_DIR=results/smoke ../.venv/bin/python experiments/e4_attacks.py --quick
../.venv/bin/python experiments/plots.py --quick --results-dir results/smoke --out-dir results/smoke/figs

# full battery (hours; auto-creates pofl/data/ and downloads MedMNIST;
# use --device cpu on CPU-only machines; locked E1/E1b used --device cuda on spark1;
# fresh runs can isolate outputs with POFL_RESULTS_DIR=results/fresh)
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # deterministic CUDA replay
export POFL_RESULTS_DIR=results/fresh
../.venv/bin/python experiments/e1_consensus.py --device cuda --dataset pathmnist
../.venv/bin/python experiments/e1b_lottery.py --device cuda --dataset pathmnist
../.venv/bin/python experiments/e2_fl_quality.py --dataset pathmnist --rounds 20 --seeds 5 --local-steps 50
../.venv/bin/python experiments/e3_ablations.py --dataset pathmnist --only a,c,d,e
../.venv/bin/python experiments/e3_ablations.py --dataset pathmnist --only f
../.venv/bin/python experiments/e4_attacks.py --dataset pathmnist
../.venv/bin/python experiments/e5_scalability.py
../.venv/bin/python experiments/e8_resnet.py
../.venv/bin/python experiments/plots.py          # all 13 figures from 17 locked JSONs -> paper figures/ or results/figs/
../.venv/bin/python experiments/plots.py --results-dir results/fresh --out-dir results/fresh/figs   # plot fresh runs instead
```

Or use the Makefile from the repo root: `make test`, `make smoke`,
`make figures`, `make e1` ... `make e8`, `make cluster-analysis`.

## Running a live cluster

**Local 4-node stub-credit smoke cluster (one machine, 4 processes):**
```bash
cd pofl && bash scripts/launch_local_cluster.sh
```
(`launch_local_cluster.sh` initializes `keys/` via `--keygen` first and
passes `--allow-stub-credits --submit-credits 4` for single-host testing.)

**Physical heterogeneous cluster** (real FL E6/E7 across workstation +
3× DGX Spark; configs in `pofl/configs/cluster_spark.yaml` and
`pofl/configs/cluster_gen/*.yaml` use RFC 5737 `192.0.2.x` / `198.51.100.x`
documentation templates that you override for your site):

1. Configure SSH aliases (`spark1`, `spark2`, `spark3`, or
   `POFL_SPARK{1,2,3}_SSH` / `POFL_SPARK{1,2,3}_IP`) and optional
   `POFL_CX7_MAP_JSON` + `POFL_PATHMNIST_PATH`, or pass a custom site YAML via
   `--config` replacing the RFC 5737 template entries in
   `pofl/configs/cluster_spark.yaml`.
2. Bootstrap remote hosts once (`.sparkvenv`, packages, `pubkeys.json`, and
   per-host private key) via `bash pofl/scripts/deploy_spark.sh` (which syncs to
   `~/pofl-deploy` and creates `.sparkvenv`), or ensure
   `~/pofl-deploy/.sparkvenv/bin/python` is already provisioned before
   `--phase all`.
3. Run physical real-FL E6 (steady convergence + iso-work allocation) and E7
   (`f=1` crash/recovery); by default `run_cluster_e6_e7.py` isolates staging
   under `pofl/cluster_live/` and writes outputs under
   `pofl/results/live_cluster/` (refusing to overwrite locked
   `results/l40_sprint/` or historical `cluster_v2/`). `--phase deploy` and
   `--phase probe` stage per-host resolved configs, shards, and `canary.npz`
   (printing runnable per-host `run_node.py` commands) and are required before
   E6/E7:
   ```bash
   cd pofl && PYTHONPATH=src ../.venv/bin/python scripts/run_cluster_e6_e7.py --phase all --config configs/cluster_spark.yaml
   ```
   (Or run only E7 via `bash pofl/scripts/run_fault_experiment.sh` after
   deploy+probe; analyze collected logs via `python experiments/e6_cluster.py --role analyze ...`.)
4. For manual opt-in stub-credit node testing only (never real FL):
   `PYTHONPATH=src python scripts/run_node.py --config configs/local_sim.yaml --node-id hospital-0 --keys-dir keys --allow-stub-credits --submit-credits 8`

Validator keys live under `pofl/keys/` (git-ignored — never commit private
PEM files or sync peer private keys across hosts).

## Regenerating figures

```bash
# all 13 publication figures (including Fig. 13) from the 17 sanitized JSONs
cd pofl && ../.venv/bin/python experiments/plots.py
```

## Honest-measurement notes

- `EnergyReport` records `cpu_provenance` (`rapl` where Intel RAPL
  sysfs counters are exposed, else the `253 W` utilization `model`) and
  `gpu_provenance` (`nvml` via 50 Hz NVML polling, else `none`), while
  DRAM energy is unconditionally estimated via `0.375 W/GB * peak_rss_gb
  * wall_time_s`. In the locked sprint artifacts, pure-CPU E5 and CPU
  consensus steps in E1/E1b ran with `measure_gpu=False` (`none`), E8
  persists per-backbone `gpu_provenance="nvml"`, E1/E1b persist only
  consensus-loop summaries alongside scalar NVML training/replay joules +
  `gpu_idle_w`, E2/E3 store `hardware.rapl=false` + `gpu_idle_w` +
  cumulative joules, E4 stores only `hardware.rapl=false` + idle
  `gpu_idle_w` calibration (`92.435 W`, no cumulative joules), and
  E6/E7/`gpu_idle_baseline` carry no `EnergyReport` workload provenance.
- PoW "network energy" models all N miners grinding concurrently
  (losers discard work) as N × the winner's measured grind.
- E1/E3/E5 emulate message transport in-process so engines differ by
  exactly one variable; E6 provides the real-network complement.
- Known prototype behavior: raw block `.jsonl` dumps across hosts carry valid $q{=}3$ commit certificates that can differ in signer sets (observed at 18 of 31 E6 and 27 of 54 E7 heights; ordered signer sequences differ at 19 of 31 E6 and 27 of 54 E7 heights, with E6 H1 sharing the same three signers in different arrival orders), while canonical headers, block hashes, and unique transaction sets match identically (`0` duplicates in E6/E7).

## Funding

This work was sponsored by the Shanghai Pujiang Programme under Grant
23PJD053.

## License

Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)
and [`NOTICE`](NOTICE)). Apache-2.0 is a permissive, OSI-approved license
that allows free reuse with attribution and includes an explicit patent
grant, which is appropriate for a novel consensus protocol.
