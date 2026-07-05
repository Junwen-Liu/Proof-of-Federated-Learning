#!/usr/bin/env bash
# Launch a 4-node PoFL cluster as processes on this workstation.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
CONFIG=${1:-configs/local_sim.yaml}

mkdir -p logs chains
PIDS=()
for i in 0 1 2 3; do
  $PY scripts/run_node.py --config "$CONFIG" --node-id "hospital-$i" \
     > "logs/hospital-$i.log" 2>&1 &
  PIDS+=($!)
done
echo "cluster up: PIDs ${PIDS[*]} (logs/ for output; kill ${PIDS[*]} to stop)"
