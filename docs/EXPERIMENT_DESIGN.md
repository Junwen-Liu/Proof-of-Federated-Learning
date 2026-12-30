# Experiment Design: FLB-Chain vs. Baseline Consensus + FL

This protocol companion documents the **locked sprint evaluation** under
`pofl/results/l40_sprint/` (17 sanitized JSONs; see [`../REPRODUCE.md`](../REPRODUCE.md)
for the claim-to-command map and environment tiers). All experiment
scripts run from `pofl/` (`experiments/*.py`, `scripts/run_cluster_e6_e7.py`).
Fresh experiment runs save JSONs into isolated directories (e.g.,
`POFL_RESULTS_DIR=results/fresh` or `results/smoke`) and render figures via
`plots.py --results-dir results/fresh --out-dir results/fresh/figs` (or
`--quick --results-dir results/smoke --out-dir results/smoke/figs`), while
live physical cluster runs stage under `pofl/cluster_live/` and write to
`pofl/results/live_cluster/`, keeping the 17 locked sprint JSONs under
`pofl/results/l40_sprint/` and historical `pofl/cluster_v2/` protected;
pre-sprint top-level `pofl/results/*.json` and legacy `pofl/chains_fault/`
(height-276 stub run) on `main` are archived historical artifacts and are
not the submitted sprint results. Every run uses hardware-aware energy
meters (`cpu_provenance`: `rapl`/`model`; `gpu_provenance`: `nvml`/`none`;
unconditional linear DRAM residency model `0.375 W/GB`). Within the
17 locked JSONs, only four files persist `EnergyReport` provenance keys in
JSON (`e1_consensus.json`, `e1b_lottery.json`, and pure-CPU
`e5_scalability.json` simulation summaries persist
`cpu_provenances=["model"]`/`gpu_provenances=["none"]`; `e8_proof_scale.json`
persists per-backbone `gpu_provenance="nvml"`), while E1/E1b roll NVML GPU
training/replay joules into `useful_energy_j`/`spot_check_cost_j_per_credit`
plus `gpu_idle_w`, E2 and E3 (`acde`, `f`) record `gpu_idle_w` + `hardware.rapl=false` +
cumulative joules, E4 records only `hardware.rapl=false` + idle `gpu_idle_w`
(`92.435 W`) calibration (no cumulative joules), and E6/E7/`cluster_probe`/`gpu_idle_baseline`
omit `EnergyReport` workload provenance.

Cross-hospital medical record sharing is the running case study; MedMNIST
v2 (`PathMNIST`, `OrganAMNIST`) serves as a reproducible federated imaging
benchmark rather than a substitute for clinical deployment validation.

## E1 — Consensus Comparison (`spark1` GB10 CUDA + NVML)

- **Engines**: **FLB (ours)** vs. **PoW** (difficulty sweep 14–22 bits),
  **PoS**, **PBFT**, and **PBFT+FL (unverified)**. All share the same chain
  and block validation state machine over in-process message dispatch.
- **Configuration**: payload $\in \{128\,\mathrm{B}, 4\,\mathrm{KB}, 64\,\mathrm{KB}\}$;
  50 tx/block; 30 blocks; $N \in \{4, 8, 16\}$ validators; 100-step PathMNIST
  traced credits (checkpoint every 10 steps, canary cadence 2, $\rho=0.10$)
  preceded by untimed CUDA warmup and synchronized kernel boundaries around
  `EnergyMeter(measure_gpu=True)`.
- **Consensus isolation**: pure-CPU consensus steps (PoW SHA-256 grinding,
  PoS/PBFT/FLB signing/verification) run under `EnergyMeter(measure_gpu=False)`.
- **Accounting note**: E1 UWR measures executed training quanta relative to
  total lifecycle energy ($E_{\mathrm{train}} / (E_{\mathrm{train}} +
  E_{\mathrm{overhead}})$); `credit_maker` re-instantiates each site's
  seeded 100-step quantum (metering traced training only) rather than running
  multi-round evolving FL (sequentially in E2, concurrently across hosts in
  E6/E7), while `pbft_fl` calls `fl_train_fn` (metering training plus
  256-sample `evaluate()`, whose first 64 samples overlap the canary set). PoW
  network energy multiplies single-miner grind by $N$ competing miners.
- **Locked sprint highlights**: at $N{=}4, 4\,\mathrm{KB}$, FLB delivers
  `15.70 ms` blocks and `2.94 mJ/tx` BFT crypto ($149.6\times$ / $522.8\times$
  below 20/22-bit PoW), `0.0935 J/tx` total overhead, `UWR = 0.773`, and
  `0.0%` free-rider proposal share in the separate 12-block eligibility check
  (vs. `25.0%` for PBFT/PoS).

## E1b — Metering vs. Lottery at Identical Training Quanta (`spark1`)

- **Setup**: both arms run identical 100-step PathMNIST quanta per block
  for $N \in \{4, 8, 16\}$ validators over 20 blocks.
- **Asymmetry & concurrency disclosure**: `fl_train_fn` (lottery) measures
  traced training plus `evaluate()` scoring over a 256-sample validation subset
  whose first 64 samples overlap the canary set in the locked harness (affecting
  winner accuracy scores rather than per-quantum energy). The simulator runs all
  $N$ participants sequentially in a blocking loop (executing $20N = 80/160/320$
  quanta over 20 blocks and discarding $(N-1)/N$), models parallel block wall
  time via `max(train_wall)` (training+scoring) + commit overhead, and estimates
  useful winner energy as `train_j / N`. FLB's metered `credit_maker` measures
  traced training only, and `run_pofl` pre-registers and attests $20$ round-robin
  credits ($1$ credit/block, total verification energy $= 20\times$ single-credit
  $(f+1)$-peer replay calibration at $\rho=0.10$) in bootstrap before metering
  post-credit 2-phase BFT propose/validate latency (bootstrap + verification
  energy are charged in total overhead and UWR). E2 likewise loops per site
  sequentially in-process, whereas real multi-host concurrency runs in E6/E7.
- **Locked sprint highlights**: FLB achieves full-lifecycle executed-quantum
  UWR `0.776` ($N{=}4$), `0.680` ($N{=}8$), `0.517` ($N{=}16$) vs. `1/N`
  lottery UWR (`0.250`, `0.125`, `0.062`)—a $3.1\times$–$8.3\times$ improvement,
  $9.6\times$–$15.6\times$ lower overhead/tx, and $10.6\times$–$32.6\times$
  lower block latency.

## E2 — Federated Learning Quality (`cri-l40`, 5 Seeds, 20 Rounds)

- **Configurations** (full splits): `PathMNIST@28 MedCNN H=4`,
  `OrganAMNIST@28 MedCNN H=4`, `PathMNIST@28 MedCNN H=8`, and
  `PathMNIST@64 ResNet-18 H=4`; Dirichlet($\beta=0.5$); 5 seeds; 20 rounds;
  `--local-steps 50` (`pofl_canary_chain`: 30 private + 20 public canary steps,
  `fedavg_plain`: 50 private steps).
- **Arms**: `pofl_canary_chain`, `pofl_variants_chain` (variant generation +
  $K$-fold + replay), `fedavg_plain`, `local_only`, and `centralized`.
- **Historical note**: locked L40 JSONs capture the prior `ChainCoupler`
  revision (height 20, 19 spends, aggregate `MODEL_UPDATE`s under default
  GPU-enabled commit polling); current code issues an upfront bootstrap block
  (height 21, 20 spends, `measure_gpu=False`). Across all 4 configurations,
  paired Student-$t$ ($df=4$) 95% CIs for `pofl_canary_chain` minus
  `fedavg_plain` cross zero (`-0.080 ± 0.183` to `+0.105 ± 0.108`), whereas
  paired gains of `pofl_canary_chain` over `local_only` span `+18.8` to `+25.8`
  pp (`[+0.140, +0.376]`, `[+0.161, +0.216]`, `[+0.105, +0.289]`,
  `[+0.059, +0.341]`, all excluding zero).

## E3 — Ablations (`cri-l40`)

- **a. Variants $m_0$**: $\{1, 2, 4, 8\}$ (PathMNIST@28, 12 rounds, 5 seeds).
- **b. Fold count $K$**: $\{3, 5\}$ (PathMNIST@28, 12 rounds, 5 seeds).
- **c. Iso-work allocation**: $\gamma \in \{0.0, 0.25, 0.5\}$ with `preserve_total=True`
  ($m_{\mathrm{total}}=32$; cuts 4-node straggler time $8.0 \to 7.0$ work units).
- **d. Spot-check detection & replay cost**: $k_{\mathrm{forged}} \in \{1, 2, 5, 10\}$
  $\times \rho \in \{0.1, 0.2, 0.3, 0.5, 1.0\}$ over 20 seeds on a 10-segment
  trace (`fig_e3_spotcheck` right panel plots pure replay cost at $k=1$).
- **e. Signature scheme**: Ed25519 vs. RSA-2048 over 200 model-update-shaped
  JSON payloads (default `EnergyMeter`).
- **f. Non-IID skew**: IID, Dir($5$), Dir($0.5$), Dir($0.1$), 5 seeds (`PathMNIST@28`).

## E4 — Adversarial Training & Ledger Security (`cri-l40`)

- **$N=8$ real PathMNIST**, 15 rounds $\times$ 5 seeds, $\rho=0.5$, paired
  with a 20-trial ledger security harness across 7 invariants (double-spend,
  third-party theft, unattested credit, self-attested credit, unauthorized revoke,
  duplicate tx replay, `VoteStore` equivocation).
- **Historical vs. current detector**: locked `e4_attacks.json` evaluated the
  pre-hardening existential private-progress predicate (`100%` lazy detection,
  `46.7%` [`35/75`] partial-forger round detection, `100%` [`5/5`] ever-detected);
  current `verify_trace_canary` enforces universal private-segment progress
  and rejects trailing private-segment freezes deterministically (`100%`).

## E5 — Scalability (`cri-l40` CPU-Isolated Crypto)

- Validators $N \in \{4, 8, 16, 32, 64, 128\}$ (20 blocks $\times$ 50 txs,
  1 KB) and payload sweep $\{1, 16, 64\}\,\mathrm{KB}$ at $N=8$ using honest
  Ed25519 signing/verification (`0.0 J` GPU across PBFT, PoS, FLB).

## E6 — Physical 4-Node Heterogeneous Cluster

- **Hardware**: x86 i9-14900K CPU workstation + 3$\times$ aarch64 DGX Spark
  GB10 CUDA nodes connected over 200 GbE CX7 mesh and SSH tunnels.
- **Locked sprint results**: `31/31` hash-identical and canonical-body-equal
  blocks (`6990619e`, 24 normal + 7 `CREDIT`-only bootstrap; commit signer
  sets differ at 18 heights and ordered sequences at 19 heights including
  H1 order-only), `400/400` unique `DATA`, `24/24` peer-attested `CREDIT`s and
  linked `MODEL_UPDATE`s, `66` nonce-seeded replay events (`30` mixed CPU$\leftrightarrow$CUDA
  $\le 9.03\times 10^{-5}$; `36` same-arch CUDA $= 0.0$), and single-clock
  workstation window throughput `3.56 tx/s` (`400` txs / `112.27 s`; event-derived
  min 5-height finalization offset $+16.737\mathrm{\,s}$ vs. `spark-1`), plus
  physical iso-work MedCNN round-time reduction (`10.11 -> 9.13 s`, `-9.7%`).

## E7 — Live Validator Crash, Cold Restart & Quorum Rejoin

- **Execution**: `SIGKILL` `spark-3` mid-run (`49.41 s` single-host outage on
  `spark-3` UTC), restart cold, collect all 4 chains & event streams (`54/54`
  hash-identical blocks `7410a0b3`, `300/300` unique `DATA`, `34/34` linked
  `MODEL_UPDATE`s, `102` replay events including 1 borderline CPU rejection at
  `1.064e-4 > 1e-4` masked by CUDA peers).
- **Recovery & offline plot support**: single-host `spark-1` UTC finalized
  height remained `16` at restart across a `50.61 s` pause (`H16 -> H17`),
  and `spark-3` reloaded H16 on cold restart and rejoined H17 commit certificates
  directly as a `peer` via `BLOCK_FINALIZED` in `0.288 s` from `STARTED` (`0`
  `SYNC_CAUGHT_UP` events and `0` `role=sync` blocks on `spark-3`, while
  `node.py` also implements chain-sync catch-up when a lagging peer falls behind;
  `+0.919 s` from `spark-3` restart epoch; cross-host `spark-1` H17 delta
  `+0.49 s` and `spark-2` header proposal lead `4.10 s` are subject to uncalibrated
  clock alignment). Sanitized `timeline_spark1` is embedded in
  `results/l40_sprint/e7_faults_real_fl.json` so `fig_e7_fault.pdf` renders
  without mounting raw offline `cluster_logs/e7/`.

## E8 — Proof-Layer Scaling Across Model Backbones (`cri-l40` L40 CUDA)

- **Architectures**: `MedCNN@28`, `ResNet-18@64`, `ResNet-50@224`, and
  `ViT-B/16+LoRA@224` (`100` SGD steps, checkpoint every `10`, $\rho=0.10$;
  $224\mathrm{\,px}$ inputs use bilinear upsampling from `PathMNIST@64`,
  `weights=None`, isolated `EnergyMeter` contexts without explicit pre-loop
  warmup).
- **Locked sprint results**: on-chain Merkle commitment stays constant at
  `32 B`; trainable-only ViT-B/16 LoRA (`884,736` LoRA adapters + `6,921`
  trainable head params = `891,657` params) shrinks uncompressed checkpoint
  storage **$26.4\times$** vs. ResNet-50 (`3.57 MB` vs. `94.32 MB`) with
  `12.7%` 1-segment replay wall-time ratio at $\rho=0.10$.
