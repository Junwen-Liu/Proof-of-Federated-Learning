#!/usr/bin/env bash
# Deploy the pofl code, dataset (if present locally), per-host private key,
# and shared pubkeys.json to remote Spark hosts.
# Never syncs other validators' private PEMs or local cluster/archive dumps.
set -euo pipefail
CALLER_PWD="$PWD"
cd "$(dirname "$0")/.."
POFL_DIR="$PWD"
CONFIG=${1:-configs/cluster_spark.yaml}
if [ ! -f "$CONFIG" ] && [ -f "$CALLER_PWD/$CONFIG" ]; then
  CONFIG="$CALLER_PWD/$CONFIG"
fi
REMOTE_DIR="${REMOTE_DIR:-${POFL_REMOTE_DIR:-}}"
[ -n "$REMOTE_DIR" ] || REMOTE_DIR='~/pofl-deploy'
REMOTE_PY_BIN="${REMOTE_PY_BIN:-${POFL_REMOTE_PY:-${POFL_REMOTE_PYTHON:-}}}"
[ -n "$REMOTE_PY_BIN" ] || REMOTE_PY_BIN="${REMOTE_DIR}/.sparkvenv/bin/python"
PY_LOCAL=${PY_LOCAL:-../.venv/bin/python}
if ! command -v "$PY_LOCAL" >/dev/null 2>&1; then
  if [ -x "$CALLER_PWD/$PY_LOCAL" ]; then
    PY_LOCAL="$CALLER_PWD/$PY_LOCAL"
  else
    PY_LOCAL=python3
  fi
fi

HOSTS=$(PYTHONPATH=src "$PY_LOCAL" scripts/run_cluster_e6_e7.py --config "$CONFIG" --print-targets)
if [ -z "$HOSTS" ]; then
  echo "No deployable site hosts configured in $CONFIG (replace RFC 5737 TEST-NET addresses or set POFL_SPARK*_SSH / POFL_SPARK*_IP)."
  exit 1
fi

PYTHONPATH=src "$PY_LOCAL" scripts/run_node.py --config "$CONFIG" --keygen --keys-dir keys
LOCAL_PATHMNIST=${POFL_PATHMNIST_PATH:-data/pathmnist.npz}
R_DIR_EXP="${REMOTE_DIR/#\~/\$HOME}"
R_PY_EXP="${REMOTE_PY_BIN/#\~/\$HOME}"
case "$REMOTE_DIR" in
  "~/"*) R_SCP_DIR="${REMOTE_DIR#\~/}" ;;
  *) R_SCP_DIR="$REMOTE_DIR" ;;
esac
PIP_TORCH_IDX=${PYTORCH_INDEX_URL:+--index-url $PYTORCH_INDEX_URL}

while read -r TARGET NODE_ID <&3; do
  [ -n "$TARGET" ] || continue
  echo "== deploying $NODE_ID to $TARGET (remote=$REMOTE_DIR)"
  ssh -n "$TARGET" "mkdir -p \"$R_DIR_EXP/keys\" \"$R_DIR_EXP/data\" \"$R_DIR_EXP/pofl\" && chmod 700 \"$R_DIR_EXP/keys\""
  rsync -az --exclude .venv --exclude .sparkvenv --exclude results --exclude logs --exclude chains \
      --exclude keys --exclude cluster_v2 --exclude cluster_live --exclude data \
      ./ "$TARGET:$R_SCP_DIR/pofl/"
  scp -q keys/pubkeys.json "$TARGET:$R_SCP_DIR/keys/pubkeys.json"
  scp -q "keys/${NODE_ID}.pem" "$TARGET:$R_SCP_DIR/keys/${NODE_ID}.pem"
  if [ -f "$LOCAL_PATHMNIST" ]; then
    scp -q "$LOCAL_PATHMNIST" "$TARGET:$R_SCP_DIR/data/pathmnist.npz"
  else
    echo "   note: local $LOCAL_PATHMNIST not found; ensure $REMOTE_DIR/data/pathmnist.npz exists on $TARGET (or set POFL_PATHMNIST_PATH)."
  fi
  ssh -n "$TARGET" "chmod 600 \"$R_DIR_EXP/keys/${NODE_ID}.pem\" && cd \"$R_DIR_EXP/pofl\" && \
      (python3 -m venv \"$R_DIR_EXP/.sparkvenv\" 2>/dev/null || true) && \
      \"$R_PY_EXP\" -m pip install -q -r requirements.txt && \
      \"$R_PY_EXP\" -m pip install -q -e . && \
      \"$R_PY_EXP\" -m pip install -q torch torchvision $PIP_TORCH_IDX"
  echo "   bootstrapped environment & keys on $TARGET (venv + code + keys/pubkeys.json + keys/${NODE_ID}.pem)."
done 3<<< "$HOSTS"
echo "Bootstrap complete. Next run:"
if [ "$POFL_DIR" = "$CALLER_PWD" ]; then
  echo "  PYTHONPATH=src $PY_LOCAL scripts/run_cluster_e6_e7.py --phase all --config $CONFIG"
elif [ "$POFL_DIR" = "$CALLER_PWD/pofl" ]; then
  echo "  cd pofl && PYTHONPATH=src $PY_LOCAL scripts/run_cluster_e6_e7.py --phase all --config $CONFIG"
else
  echo "  cd \"$POFL_DIR\" && PYTHONPATH=src $PY_LOCAL scripts/run_cluster_e6_e7.py --phase all --config $CONFIG"
fi
echo "(Deploy + probe stage per-host configs, shards, and canary.npz; post-probe prints exact manual run_node.py launch commands.)"
