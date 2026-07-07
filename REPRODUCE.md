# Reproducing FLB-Chain

This guide lets a reviewer **run the code, regenerate every number and
figure in the paper, and verify each claim** with minimal friction. It is
organized so you can reproduce as much or as little as your hardware
allows.

- **No GPU?** The consensus experiments (E1, E1b, E4, E5) and every
  *analysis* step run on CPU. See [Environment tiers](#environment-tiers).
- **No cluster?** You do **not** need our 4-node cluster: the raw
  block-chain dumps and node logs from the physical runs (E6, E7) are
  committed, so you can re-run the *analysis* and reproduce those numbers
  locally. See [Reproducing the cluster experiments](#reproducing-the-cluster-experiments-e6-e7-without-a-cluster).
- **In a hurry?** Run `make smoke` for a ~5-minute end-to-end sanity pass.

---

## 1. Setup

```bash
git clone https://github.com/Junwen-Liu/Proof-of-Federated-Learning.git
cd Proof-of-Federated-Learning
python3 -m venv .venv                 # Python 3.12 tested
# install PyTorch first (see pofl/requirements.txt header for your platform):
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r pofl/requirements.txt
.venv/bin/pip install -e pofl/
```

Verify the install and correctness of the whole system (48 tests, ~30 s,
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
| **A. CPU-only laptop** | any x86/arm CPU | tests; E1, E1b, E4, E5 (full); all **analysis** of E6/E7 from committed dumps; all figures from committed JSON |
| **B. Single GPU workstation** | + one CUDA GPU (we used RTX 4090) | additionally E2, E3, E8 (the FL training experiments) at full scale |
| **C. Heterogeneous cluster** | workstation + 3 DGX Spark (GB10) | additionally *live* E6/E7 physical runs (not needed to verify their numbers — see below) |

Every experiment has a `--quick` mode (a few minutes, reduced scale) for a
fast smoke check, and a full mode that reproduces the paper numbers.

---

## 3. Claim-to-command traceability

Each paper artifact below lists the **command** that produces its data and
the **committed result file** it reads. Figures are rendered from the
committed JSON by `experiments/plots.py` into `pofl/results/figs/`. Run
commands from the `pofl/` directory with `../.venv/bin/python`.

| Paper artifact | Headline claim | Command (full) | Result file |
|---|---|---|---|
| **Table IV**, **Fig. 3**, **Fig. 4** | PBFT-class latency; ~870× less energy/tx than PoW; flat-vs-exponential difficulty | `python experiments/e1_consensus.py` | `results/e1_consensus.json` |
| **Fig. 5** | lottery UWR = 1/N vs metering ≥ 0.996 (~10³× gap) | `python experiments/e1b_lottery.py` | `results/e1b_lottery.json` |
| **Fig. 6** | FLB within 10% of PBFT up to 128 validators | `python experiments/e5_scalability.py` | `results/e5_scalability.json` |
| **Fig. 7** | chain-integrated FL ≈ plain FedAvg; ~1% verification overhead | `python experiments/e2_fl_quality.py --dataset pathmnist --rounds 20 --seeds 3` | `results/e2_fl_quality.json` |
| (E2 generalization) | second dataset; 8 sites | `... --dataset organamnist ...` / `... --hospitals 8` | `results/e2_fl_quality_organamnist_h4.json`, `..._pathmnist_h8.json` |
| **Fig. 8, 9**, **Table V** | spot-check detection/cost; γ allocation; Ed25519 vs RSA | `python experiments/e3_ablations.py --dataset pathmnist` | `results/e3_ablations.json` |
| **Fig. 10** | non-IID severity (3 seeds) | `python experiments/e3_ablations.py --dataset pathmnist --only f` | `results/e3_ablations_f.json` |
| (E4, in-text) | lazy/forged 100% detected; double-spend rejected | `python experiments/e4_attacks.py` | `results/e4_attacks.json` |
| **Table VI** | proof-layer cost at model scale (MedCNN vs ResNet-18) | `python experiments/e8_resnet.py` | `results/e8_proof_scale.json` |
| **§VI-F (E6)** | byte-identical chains; 2.04 s mean confirm; 1.83× γ speedup | physical cluster (see §5) | `results/e6_cluster_consensus.json`, `results/e6_resnet_gamma.json` |
| **Fig. 11, §VI-G (E7)** | liveness through crash; 105 s catch-up | physical cluster (see §5) | `results/e7_faults.json` + `chains_fault/*.jsonl` |

Regenerate **all** figures from the committed results:

```bash
cd pofl && ../.venv/bin/python experiments/plots.py   # -> results/figs/*.pdf
```

The consensus protocol (E1–E5) is defined in `docs/EXPERIMENT_DESIGN.md`.

---

## 4. One-command paths (Makefile)

From the repo root:

```bash
make test      # 48-test suite (~30 s, CPU)
make smoke     # quick versions of E1..E8 (~5 min) + figures
make figures   # regenerate all paper figures from committed JSON
make e1        # full E1 ... (targets e1,e1b,e2,e3,e4,e5,e8)
make cluster-analysis   # re-derive E6/E7 numbers from committed dumps (no cluster)
```

---

## 5. Reproducing the cluster experiments (E6, E7) without a cluster

The physical-cluster runs are the only experiments needing special
hardware, but **you do not need it to verify their results.** The raw
per-node blockchain dumps (`pofl/chains_fault/*.jsonl`) and the collected
run metadata are committed. Re-run the analyzers:

```bash
cd pofl
# E7 fault-tolerance timeline, catch-up, byte-identical-chain check:
../.venv/bin/python experiments/e7_faults_analyze.py       # -> results/e7_faults.json
# E6 consensus-under-real-networking metrics:
../.venv/bin/python experiments/e6_cluster.py --role analyze --chains-dir chains_fault
```

To run the *live* experiments on your own hardware, see
`README.md` → "Running a live cluster" and
`scripts/{launch_local_cluster.sh, deploy_spark.sh, run_fault_experiment.sh}`.
A 4-process **local** cluster (single machine) also works via
`scripts/launch_local_cluster.sh`.

---

## 6. Determinism, seeds, and expected variance

- All experiments use fixed seeds; consensus/crypto results are exactly
  reproducible. FL accuracy is deterministic on the **same device** with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`; across different GPUs/CPUs, expect
  small variation (a few tenths of a percent), which is why FL numbers are
  reported as mean ± std over 3 seeds.
- The **cross-engine ratios** that carry our claims (e.g. energy_per_tx of
  PoW vs FLB) are robust to platform differences; absolute joules depend on
  your CPU/GPU and energy-measurement provenance (see next).

## 7. Energy-measurement provenance

Each measured joule is tagged `rapl` (Intel RAPL counters), `nvml` (GPU
NVML polling), or `model` (documented architectural fallback used only
where counters are unavailable, e.g. RAPL under WSL2). On a machine with
RAPL exposed you will get counter-based CPU/DRAM energy automatically; the
conclusions rest on ratios, not absolute values.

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
