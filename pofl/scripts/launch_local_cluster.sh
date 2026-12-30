#!/usr/bin/env bash
# Launch a local 4-node stub-credit smoke cluster on one machine.
# Initializes keys/pubkeys.json + per-node PEMs via --keygen first and passes
# explicit --allow-stub-credits --submit-credits 4 for single-host testing.
# For real FL credit production across hosts, use scripts/run_cluster_e6_e7.py.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
CONFIG=${1:-configs/local_sim.yaml}
RUN_SECONDS=${RUN_SECONDS:-30}

mkdir -p logs chains keys
PYTHONPATH=src $PY scripts/run_node.py --config "$CONFIG" --keygen --keys-dir keys

PIDS=()
for i in 0 1 2 3; do
  PYTHONPATH=src $PY scripts/run_node.py \
     --config "$CONFIG" --node-id "hospital-$i" --keys-dir keys \
     --allow-stub-credits --submit-credits 4 --run-seconds "$RUN_SECONDS" \
     > "logs/hospital-$i.log" 2>&1 &
  PIDS+=($!)
done
echo "local stub-credit smoke cluster up: PIDs ${PIDS[*]} (run_seconds=$RUN_SECONDS; logs/ for output)"
