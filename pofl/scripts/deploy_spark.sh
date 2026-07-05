#!/usr/bin/env bash
# Deploy the pofl package + config + keys to the DGX Spark nodes and start
# validators there. Prerequisite: passwordless SSH (ssh-copy-id) to each
# spark host listed in configs/cluster_spark.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:-configs/cluster_spark.yaml}
REMOTE_DIR=${REMOTE_DIR:-~/pofl-deploy}

HOSTS=$(python3 - "$CONFIG" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
for n in cfg["cluster"]["nodes"]:
    if n.get("ssh_user") and n["host"] != "FILL_ME_IN":
        print(f'{n["ssh_user"]}@{n["host"]} {n["id"]}')
EOF
)
if [ -z "$HOSTS" ]; then
  echo "No deployable hosts. Fill in spark IPs in $CONFIG and set up ssh keys."
  exit 1
fi

# generate all keys locally first so every validator knows every address
python3 - "$CONFIG" <<'EOF'
import sys, yaml, os
sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from run_node import load_or_create_key
cfg = yaml.safe_load(open(sys.argv[1]))
for n in cfg["cluster"]["nodes"]:
    load_or_create_key(n["id"])
print("keys ready:", os.listdir("keys"))
EOF

while read -r TARGET NODE_ID; do
  echo "== deploying $NODE_ID to $TARGET"
  ssh "$TARGET" "mkdir -p $REMOTE_DIR"
  rsync -az --exclude .venv --exclude results --exclude logs --exclude chains \
      ./ "$TARGET:$REMOTE_DIR/"
  ssh "$TARGET" "cd $REMOTE_DIR && \
      (python3 -m venv .sparkvenv 2>/dev/null || true) && \
      .sparkvenv/bin/pip install -q -e . && \
      .sparkvenv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu126 && \
      nohup .sparkvenv/bin/python scripts/run_node.py \
        --config $(basename "$CONFIG" | sed 's|^|configs/|') \
        --node-id $NODE_ID > node.log 2>&1 & \
      echo started"
done <<< "$HOSTS"
echo "deployment complete; start the workstation node with:"
echo "  ../.venv/bin/python scripts/run_node.py --config $CONFIG --node-id workstation"
