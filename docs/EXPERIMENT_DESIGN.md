# Experiment Design: FLB-Chain vs Baseline Consensus + FL

This is the protocol companion to `REPRODUCE.md` (which gives the exact
commands and the claim-to-figure map). All experiments run from
`pofl/experiments/`; results are committed to `pofl/results/*.json` and
figures render to `pofl/results/figs/` (or the paper workspace when
present). Every run records config, hardware info, and energy provenance
(`rapl`/`nvml`/`model`).

The evaluation uses **cross-hospital medical record sharing as a running
case study** of the general cross-silo consortium setting; MedMNIST
(PathMNIST, OrganAMNIST) is a representative federated imaging workload,
not a proxy for real hospital deployment (see the paper's discussion of
scope).

## E1 — Consensus comparison

Engines: **FLB (ours)** vs **PoW** (difficulty 14–22 bits), **PoS**,
**PBFT**. Identical transaction workloads through the same chain code;
only the consensus layer differs (single-variable design). Factors:
payload {128 B, 4 KB, 64 KB}; 50 tx/block; 30 blocks; validators {4, 8,
16}. Metrics: block latency (mean, p95), throughput, network energy per
block/tx, and the **useful-work ratio (UWR)**. PoW network energy is
modeled as N × the winner's grind (all miners work concurrently; losers
discard) — a documented approximation that understates real-network waste.

## E1b — Metering vs. lottery (the central comparison)

A lottery-style Proof-of-Federated-Learning baseline (the structure of
prior PoFL) implemented in the same harness: for every block all N miners
perform the **identical** training quantum as one FLB credit, the best
score wins, and the losers' work is discarded. Swept over N ∈ {4, 8, 16}.
Result: lottery UWR = exactly 1/N; FLB metering ≥ 0.996 — a ~10³× gap at
equal training work.

## E2 — FL quality: does chain coupling hurt learning?

Datasets: PathMNIST (primary), OrganAMNIST (second modality).
Dirichlet(β=0.5) non-IID; up to 8 sites; 3 seeds. Arms: FLB-integrated FL
(variants + K-fold + traced training + verification), plain FedAvg,
local-only, centralized. Metrics: accuracy vs round, verification/chain
overhead (target: ~1% of training energy).

## E3 — Ablations (each knob isolated)

| Ablation | Arms |
|---|---|
| a. variants m0 | 1 (off), 2, 4, 8 |
| b. K folds | 3, 5 |
| c. allocation | γ = 0 (original Eq. 1) vs γ > 0 (throughput term) |
| d. spot-check rate ρ | 0.05, 0.1, 0.2, 0.5, 1.0 (vs forgery detection) |
| e. signature scheme | Ed25519 vs RSA-2048 |
| f. non-IID severity | IID, Dir(5), Dir(0.5), Dir(0.1); 3 seeds |

## E4 — Adversarial validation

One adversary among four sites, 10 rounds × 5 seeds: forged proof
(`fake_end`), lazy trainer (`lazy`), label-flip poisoning, credit
double-spend/theft. Metrics: detection rate; chain safety; interaction
with robust aggregation.

## E5 — Scalability

Validators 4 → 8 → 16 → 32 → 64 → 128 (single-host simulation, honest
crypto): block latency for PBFT/FLB/PoS; plus payload scaling.

## E6 — Physical heterogeneous cluster

4 real validators (x86 RTX 4090 workstation + 3× aarch64 DGX Spark GB10)
over a mixed Wi-Fi / 200 GbE-fabric / SSH-tunnel topology. Metrics:
transaction confirmation latency, chain consistency (byte-identical
heads), and the compute-dominated γ-allocation result (end-to-end τ
calibration; ResNet-18 round-time speedup).

## E7 — Fault tolerance on the physical cluster

Controlled crash injection: SIGKILL one validator mid-run, restart it,
measure block cadence through the outage (pacemaker liveness) and
chain-sync catch-up time. Raw per-node dumps committed to
`pofl/chains_fault/` so the analysis is reproducible without the cluster.

## E8 — Proof-layer cost at model scale

MedCNN@28px vs ResNet-18@64px: on-chain commitment size (constant 32 B),
off-chain trace size, and spot-check verification cost as a fraction of
training time.

## Statistical practice

- ≥ 3 seeds for FL experiments (accuracy reported as mean ± std).
- Consensus benchmarks: 30 blocks per condition, mean/p95.
- All raw JSON committed; a single script (`plots.py`) renders figures.
