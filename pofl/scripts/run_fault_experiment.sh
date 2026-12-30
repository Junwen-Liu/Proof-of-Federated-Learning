#!/usr/bin/env bash
# Wrapper for E7 (f=1 live validator SIGKILL crash, cold restart & recovery).
# Requires prior site deployment and probe state in isolated cluster_live/
# directories; pass --bootstrap to run deploy + probe before E7 automatically.
#
# Configure site targets via --config <cluster.yaml> OR environment variables:
#   export POFL_SPARK1_SSH=<user@spark1-or-alias>   # or POFL_SPARK1_IP + POFL_SSH_USER
#   export POFL_SPARK2_SSH=<user@spark2-or-alias>   # or POFL_SPARK2_IP + POFL_SSH_USER
#   export POFL_SPARK3_SSH=<user@spark3-or-alias>   # or POFL_SPARK3_IP + POFL_SSH_USER
#   export POFL_PATHMNIST_PATH=/path/to/pathmnist.npz
#   # Optional custom remote paths or CX7 peer map:
#   # export POFL_REMOTE_DIR=~/pofl-deploy
#   # export POFL_REMOTE_PY=~/pofl-deploy/.sparkvenv/bin/python
#   # export POFL_CX7_MAP_JSON='{"spark-1":{"spark-2":"...","spark-3":"..."},...}'
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
command -v "$PY" >/dev/null 2>&1 || PY=python3

BOOTSTRAP=0
PASS_ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--bootstrap" ]; then
    BOOTSTRAP=1
  else
    PASS_ARGS+=("$arg")
  fi
done

if [ "$BOOTSTRAP" -eq 1 ]; then
  PYTHONPATH=src "$PY" scripts/run_cluster_e6_e7.py --phase deploy "${PASS_ARGS[@]}"
  PYTHONPATH=src "$PY" scripts/run_cluster_e6_e7.py --phase probe "${PASS_ARGS[@]}"
fi

PYTHONPATH=src "$PY" scripts/run_cluster_e6_e7.py --phase e7 "${PASS_ARGS[@]}"
