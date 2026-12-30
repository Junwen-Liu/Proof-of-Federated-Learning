# Reproducing FLB-Chain

This guide lets a reviewer **run the code, regenerate every number and
figure in the paper, and verify each claim** with minimal friction. It is
organized so you can reproduce as much or as little as your hardware
allows.

- **No GPU?** The consensus experiments (E1, E1b, E4, E5) and every
  *analysis* step run on CPU. See [Environment tiers](#environment-tiers).
- **No cluster?** You do **not** need our 4-node cluster: the 17 sanitized
  sprint result JSONs under `pofl/results/l40_sprint/` are tracked on the
  release branch, and **all 13 paper figures** (including Fig. 13,
  rendered from the sanitized `timeline_spark1` points embedded in
  `e7_faults_real_fl.json`) regenerate locally via `experiments/plots.py`
  (raw physical `cluster_logs/` chains, node events, and `cluster_v2/runs/`
  submit timestamps are gitignored due to size and retained in an offline audit
  archive; analyzers re-derive `e6`/`e7` JSONs cleanly when those dumps
  are mounted). See [Reproducing the cluster experiments](#reproducing-the-cluster-experiments-e6-e7-without-a-cluster).
- **In a hurry?** Run `make smoke` for a ~5-minute end-to-end sanity pass.

---

## 1. Setup

```bash
git clone -b sprint-202612-arxiv-tpds https://github.com/Junwen-Liu/Proof-of-Federated-Learning.git
cd Proof-of-Federated-Learning
python3 -m venv .venv                 # Python 3.12 tested
# install PyTorch first (see pofl/requirements.txt header for your platform):
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r pofl/requirements.txt
.venv/bin/pip install -e pofl/
```

Verify the install and correctness of the whole system (70 tests, ~108 s,
CPU-only):

```bash
cd pofl && ../.venv/bin/python -m pytest tests -q
```

Datasets (MedMNIST: PathMNIST, OrganAMNIST) download automatically on
first use into `pofl/data/`.

For **deterministic GPU replay** (needed only for the FL experiments E2,
E3, E8 on CUDA), export before running:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

---

## 2. Environment tiers

| Tier | Hardware | Reproduces |
|---|---|---|
| **A. CPU-only laptop** | any x86/arm CPU | tests (70/70); E1, E1b, E4 (`--device cpu`); E5 (CPU by default); E6/E7 offline re-analysis when cluster dumps are mounted; all 13 figures from `results/l40_sprint/*.json` |
| **B. Single GPU workstation / server** | + CUDA GPU (7× NVIDIA L40 `cri-l40` for E2/E3/E4/E5/E8; GB10 `spark1` for E1/E1b) | full FL & scaling experiments (E2, E3, E8, E1/E1b `--device cuda`) at full scale |
| **C. Heterogeneous cluster** | workstation + 3 DGX Spark (GB10) | additionally *live* E6/E7 physical runs (not needed to verify their numbers — see below) |

Single-machine experiments (E1, E1b, E2, E3, E4, E5, E8) support a
`--quick` mode (a few minutes, reduced scale) for a fast smoke check,
writing `results/*_quick.json`. The live cluster orchestrator
(`scripts/run_cluster_e6_e7.py`) does **not** expose `--quick`; for a fast
local multi-process smoke test, run `bash scripts/launch_local_cluster.sh`.

---

## 3. Claim-to-command traceability

Each paper artifact below lists the **command** that produces its data and
the **committed result file** it reads. Figures are rendered from the
committed JSON by `experiments/plots.py` into `pofl/results/figs/`. Run
commands from the `pofl/` directory with `../.venv/bin/python`.

| Paper artifact | Headline claim | Command (full) | Result file |
|---|---|---|---|
| **Table IV–V**, **Fig. 3–4** | PBFT-class latency (15.70 ms); 2.94 mJ/tx BFT crypto ($149.6\times$ / $522.8\times$ < PoW); executed-quantum UWR 0.773 | `python experiments/e1_consensus.py --device cuda --dataset pathmnist` | `results/l40_sprint/e1_consensus.json` |
| **Fig. 5** | lottery UWR = 1/N vs metering 0.776→0.517 ($3.1\times$–$8.3\times$) | `python experiments/e1b_lottery.py --device cuda --dataset pathmnist` | `results/l40_sprint/e1b_lottery.json` |
| **Fig. 6** | FLB tracks PBFT ($-2.2\%$ to $+12.4\%$) up to 128 validators | `python experiments/e5_scalability.py` | `results/l40_sprint/e5_scalability.json` |
| **Table VI**, **Fig. 7** | 5-seed accuracy comparable to plain FedAvg (Student-$t$ CIs) | `python experiments/e2_fl_quality.py --dataset pathmnist --rounds 20 --seeds 5 --local-steps 50` | `results/l40_sprint/e2_fl_quality_*.json` |
| (E2 OrganAMNIST) | OrganAMNIST@28 (5 seeds) | `python experiments/e2_fl_quality.py --dataset organamnist --rounds 20 --seeds 5 --local-steps 50` | `results/l40_sprint/e2_fl_quality_organamnist_medcnn_28_h4.json` |
| (E2 $H{=}8$) | PathMNIST@28 $H{=}8$ (5 seeds) | `python experiments/e2_fl_quality.py --dataset pathmnist --hospitals 8 --rounds 20 --seeds 5 --local-steps 50` | `results/l40_sprint/e2_fl_quality_pathmnist_medcnn_28_h8.json` |
| (E2 ResNet-18@64) | PathMNIST@64 ResNet-18 (5 seeds) | `python experiments/e2_fl_quality.py --dataset pathmnist --model resnet18 --size 64 --rounds 20 --seeds 5 --local-steps 50` | `results/l40_sprint/e2_fl_quality_pathmnist_resnet18_64_h4.json` |
| **Fig. 8–10**, **Table VII** | variant/fold, iso-work allocation, $k{=}1$ spot-check cost, Ed25519 vs RSA | `python experiments/e3_ablations.py --dataset pathmnist --only a,c,d,e` | `results/l40_sprint/e3_ablations_acde.json` |
| **Fig. 11** | Non-IID skew (IID, Dir(5), Dir(0.5), Dir(0.1), 5 seeds) | `python experiments/e3_ablations.py --dataset pathmnist --only f` | `results/l40_sprint/e3_ablations_f.json` |
| **Fig. 12**, **§VI-E (E4)** | lazy 100%; pre-hardening partial 46.7% (`35/75`) / current 100%; 20/20 ledger | `python experiments/e4_attacks.py --dataset pathmnist` | `results/l40_sprint/e4_attacks.json` |
| **Table VIII**, **Fig. 14** | uncompressed tensor footprints across MedCNN..ViT-B/16 LoRA (`26.4×` vs ResNet-50) | `python experiments/e8_resnet.py` | `results/l40_sprint/e8_proof_scale.json` |
| **§VI-F (E6)** | 31/31 hash-identical blocks (`6990619e`); 400/400 DATA; 3.56 tx/s client window | `python scripts/run_cluster_e6_e7.py --phase e6` | `results/l40_sprint/e6_cluster_real_fl.json` |
| **Fig. 13**, **§VI-F (E7)** | 54/54 blocks (`7410a0b3`); 49.41 s `spark-3` outage; 50.61 s `spark-1` pause; 0.288/0.919 s rejoin | `python scripts/run_cluster_e6_e7.py --phase e7` | `results/l40_sprint/e7_faults_real_fl.json` |

Notes on reproduction vs. locked sprint data:
- For CPU-only hosts, replace `--device cuda` with `--device cpu` on E1/E1b
  (E2/E3/E4/E8 auto-select `cuda` if available else `cpu`).
- **Locked vs. fresh plotting**: `experiments/plots.py` reads the 17 tracked
  JSONs in `results/l40_sprint/` by default; use `POFL_RESULTS_DIR=results/fresh`
  when running new full experiments (or `results/smoke` for `--quick` runs via
  `make smoke`), and render them with
  `python experiments/plots.py --results-dir results/fresh --out-dir results/fresh/figs`
  (or `python experiments/plots.py --quick --results-dir results/smoke --out-dir results/smoke/figs` / `make figures-fresh`). Combined default `e3_ablations.py` saves
  `e3_ablations.json`, which overrides older split files in `plots.py` whenever
  its timestamp is newer. Pre-sprint JSONs directly under `pofl/results/` and
  legacy `pofl/chains_fault/` (H=276 stub run) are archived baseline artifacts
  and not the submitted results.
- **Benchmark & historical boundaries**: E1/E1b UWR reports executed training
  quanta (repeated owner-seeded quanta; both E1 `pbft_fl` and E1b lottery call
  `fl_train_fn`, metering training plus `evaluate()` over a 256-sample
  subset whose first 64 samples overlap the canary set—affecting winner
  scores, not per-quantum energy—and in E1b the simulator loops all $N$
  validators sequentially to execute $20N$ lottery quanta while modeling parallel
  latency via `max(train_wall)` + commit overhead and useful energy via
  `train_j / N`, whereas metered `credit_maker` meters training only and
  `run_pofl` pre-registers $20$ round-robin credits at $1$/block before
  measuring post-credit 2-phase BFT finality; E2 likewise loops per-site
  sequentially in-process while physical concurrency runs in E6/E7);
  locked E2 and E4 JSONs reflect the
  historical pre-hardening `ChainCoupler` (height 20/19 spends, default
  GPU-enabled polling) and existential partial-progress check (`35/75`), whereas
  current code issues an upfront bootstrap block (`measure_gpu=False`) and
  deterministically rejects trailing private-segment freezes (`100%`).

Regenerate **all 13** figures directly from the 17 tracked JSONs (zero
cluster dumps required, including Fig. 13):

```bash
cd pofl && ../.venv/bin/python experiments/plots.py
# Or from freshly re-run results under pofl/results/fresh/:
cd pofl && ../.venv/bin/python experiments/plots.py --results-dir results/fresh --out-dir results/fresh/figs
# Or quick smoke subset under pofl/results/smoke/:
cd pofl && ../.venv/bin/python experiments/plots.py --quick --results-dir results/smoke --out-dir results/smoke/figs
```

The consensus protocol (E1–E5) is defined in `docs/EXPERIMENT_DESIGN.md`.

---

## 4. One-command paths (Makefile)

From the repo root:

```bash
make test             # 70-test suite (~108 s, CPU)
make smoke            # quick versions of E1..E8 (~5 min) + quick figures in pofl/results/smoke/
make figures          # regenerate all 13 paper figures from the 17 locked JSONs
make figures-fresh    # render figures from pofl/results/fresh/*.json -> pofl/results/fresh/figs/
make e1               # full E1 (pass DEVICE=cpu on CPU-only hosts; targets e1,e1b,e2,e2-all,e3,e3f,e4,e5,e8)
make cluster-analysis # re-derive E6/E7 JSONs when offline cluster_logs/ audit dumps are mounted
```

---

## 5. Reproducing the cluster experiments (E6, E7) without a cluster

The physical-cluster runs are the only experiments needing special
hardware, but **you do not need it to verify their results.** All 13 paper
figures (including Fig. 13 from `e7_faults_real_fl.json['analysis']['timeline_spark1']`)
render directly from the 17 tracked JSONs. When the gitignored offline
audit archive (`pofl/results/l40_sprint/cluster_logs/` and
`pofl/cluster_v2/runs/e6/submits.jsonl`) is mounted as **read-only inputs**,
re-run the offline analyzers into an isolated output directory
(`POFL_RESULTS_DIR=results/fresh`, never overwriting locked
`results/l40_sprint/*.json`):

```bash
cd pofl
POFL_RESULTS_DIR=results/fresh ../.venv/bin/python experiments/e6_cluster.py --role analyze --chains-dir results/l40_sprint/cluster_logs/e6/chains --events-dir results/l40_sprint/cluster_logs/e6/events --pubkeys-file results/l40_sprint/cluster_logs/e6/pubkeys.json --submits-file cluster_v2/runs/e6/submits.jsonl --expected-nodes workstation,spark-1,spark-2,spark-3 --output-name e6_cluster_real_fl
POFL_RESULTS_DIR=results/fresh ../.venv/bin/python experiments/e7_faults_analyze.py --chains-dir results/l40_sprint/cluster_logs/e7/chains --events-dir results/l40_sprint/cluster_logs/e7/events --meta-json results/l40_sprint/cluster_logs/e7/e7_meta.json --pubkeys-file results/l40_sprint/cluster_logs/e7/pubkeys.json --expected-nodes workstation,spark-1,spark-2,spark-3 --output-name e7_faults_real_fl
```

Passing `--expected-nodes workstation,spark-1,spark-2,spark-3` enforces strict
4-node chain/event/registry completeness and convergence/recovery gates before
saving official results; omit `--expected-nodes` when running exploratory
analysis over partial logs.

To run the *live* experiments on your own hardware, see
`README.md` → "Running a live cluster" and
`scripts/{launch_local_cluster.sh, deploy_spark.sh, run_fault_experiment.sh}`.
A 4-process **local** cluster (single machine) also works via
`scripts/launch_local_cluster.sh`.

---

## 6. Determinism, seeds, and expected variance

- Fixed seeds make standalone single-trace/consensus primitive checks
  repeatable in control logic (wall-clock latency and measured joules still
  vary with host load and thermal state). However, in `ChainCoupler`-coupled
  experiments (E2, E4), fresh per-run validator Ed25519 keys and wall-clock
  block timestamps change `prev_block_hash`, which feeds `proof.py`'s offline
  canary challenge derivation (`derive_challenge_seed`) from round 2 onward
  even under identical training seeds and `CUBLAS_WORKSPACE_CONFIG=:4096:8`;
  mean ± sample std and paired Student-$t$ confidence intervals over 5 seeds
  summarize this expected variation.
- Across differing GPU/CPU stacks, cross-engine energy/latency ratios remain
  informative while absolute joules reflect platform wattage and provenance.

## 7. Energy-measurement provenance

`EnergyReport` records `cpu_provenance` (`rapl` where Intel RAPL
`/sys/class/powercap/intel-rapl*` counters are exposed, else `model` using
the documented `253 W` Wattch-style CPU utilization model) and
`gpu_provenance` (`nvml` via 50 Hz NVML polling, else `none`). DRAM energy is
**always** estimated via the linear resident-memory model (`0.375 W/GB *
peak_rss_gb * wall_time_s`, with no separate DRAM counter field). `make smoke` runs all quick experiments offline on synthetic/small splits (`--dataset synthetic` / `--synthetic`) and initializes any missing `pofl/data/` folder automatically when full MedMNIST downloads run. With the 17 locked sprint JSONs on `cri-l40` and `spark1`, RAPL sysfs was absent
(`rapl: false`), so CPU and DRAM used the documented models: pure-CPU E5 and
CPU consensus steps in E1/E1b ran with `measure_gpu=False` (`none`), E8 persists
per-backbone `gpu_provenance="nvml"`, E1/E1b record consensus-loop summaries
plus NVML-polled training/replay joules and `gpu_idle_w`, E2 and E3 store
`gpu_idle_w` + cumulative joules without per-workload tags, E4 stores only
`hardware.rapl=false` + idle `gpu_idle_w` (`92.435 W`) calibration (no
cumulative joules), and E6/E7/probe/idle JSONs omit workload `EnergyReport`
provenance. Conclusions rest on cross-engine ratios rather than platform absolutes.

## 8. Troubleshooting

- **`No module named torch`** — install PyTorch first (see
  `pofl/requirements.txt` header), then the rest.
- **CUDA determinism error** mentioning CuBLAS — export
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` before FL experiments.
- **Slow / stalled PyTorch download** — the pytorch.org CDN can be slow on
  some networks; a mirror (e.g. a PyPI mirror for aarch64) is faster.
- **No NVIDIA GPU** — everything still runs; GPU energy is simply absent
  (`nvml` provenance becomes `none`) and FL experiments run on CPU.
- **`pofl/keys/` / PEM files** — generated per node at first launch; never
  committed. Not needed for any single-machine experiment.

## 9. Repository map

See `README.md` for the full architecture map and `docs/EXPERIMENT_DESIGN.md`
for the consensus/experiment protocol.
