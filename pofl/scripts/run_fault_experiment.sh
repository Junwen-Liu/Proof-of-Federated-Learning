#!/usr/bin/env bash
# E7: consensus fault injection on the physical cluster.
#   t=0     launch all 4 validators (300 s window), steady tx stream
#   t=90    SIGKILL spark-3's validator      (f=1 crash fault)
#   t=180   restart spark-3                  (recovery / chain-sync)
#   t=300   collect chains + logs, analyze
# Run from pofl/: bash scripts/run_fault_experiment.sh
set -euo pipefail
PY=../.venv/bin/python
RUN_S=300
S2=junwen@192.168.31.195
S3=junwen@192.168.31.196
JUMP="ssh -J junwen@192.168.31.195 junwen@192.168.2.1"

echo "== tunnels (rebuild with keepalive)"
TPIDS=$(pgrep -f "ssh -f -N" || true); [ -n "$TPIDS" ] && kill $TPIDS || true
sleep 1
TUN="-f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3"
ssh $TUN -L 48801:192.168.2.1:48800 junwen@192.168.31.195
ssh $TUN -R 48810:127.0.0.1:48800 junwen@192.168.31.195
ssh $TUN -R 48810:127.0.0.1:48800 junwen@192.168.31.196
ssh $TUN -o ProxyJump=junwen@192.168.31.195 -R 48810:127.0.0.1:48800 junwen@192.168.2.1

echo "== clean"
ssh $S2 'pkill -f "sparkvenv/bin/python scripts/run_nod[e]" ; rm -rf ~/pofl-deploy/chains' || true
ssh $S3 'pkill -f "sparkvenv/bin/python scripts/run_nod[e]" ; rm -rf ~/pofl-deploy/chains' || true
$JUMP 'pkill -f "sparkvenv/bin/python scripts/run_nod[e]" ; rm -rf ~/pofl-deploy/chains' || true
PIDS=$(pgrep -f "[.]venv/bin/python scripts/run_node.py" || true)
[ -n "$PIDS" ] && kill $PIDS || true
rm -rf chains chains_fault; mkdir -p logs results/logs

echo "== launch validators (${RUN_S}s window)"
ssh $S2 "cd ~/pofl-deploy && (nohup .sparkvenv/bin/python scripts/run_node.py --config configs/cluster_gen/spark-2.yaml --node-id spark-2 --submit-credits 120 --run-seconds $RUN_S > node.log 2>&1 </dev/null &)"
ssh $S3 "cd ~/pofl-deploy && (nohup .sparkvenv/bin/python scripts/run_node.py --config configs/cluster_gen/spark-3.yaml --node-id spark-3 --submit-credits 120 --run-seconds $RUN_S > node.log 2>&1 </dev/null &)"
$JUMP "cd ~/pofl-deploy && (nohup .sparkvenv/bin/python scripts/run_node.py --config configs/cluster_gen/spark-1.yaml --node-id spark-1 --submit-credits 120 --run-seconds $RUN_S > node.log 2>&1 </dev/null &)"
(nohup $PY scripts/run_node.py --config configs/cluster_gen/workstation.yaml --node-id workstation --submit-credits 120 --run-seconds $RUN_S > logs/workstation-node.log 2>&1 </dev/null &)
sleep 10

echo "== steady tx stream (5 tx/s for 240 s) in background"
(nohup $PY experiments/e6_cluster.py --role submit --host 127.0.0.1 \
    --port 48800 --n 1200 --payload 256 --interval 0.2 \
    > logs/fault-submit.log 2>&1 </dev/null &)

echo "== t=90: killing spark-3 validator (crash fault, f=1)"
sleep 90
ssh $S3 'pkill -9 -f "sparkvenv/bin/python scripts/run_nod[e]" && echo KILLED $(date +%s)' \
    | tee results/logs/e7-kill.log

echo "== t=180: restarting spark-3 (recovery)"
sleep 90
ssh $S3 "cd ~/pofl-deploy && (nohup .sparkvenv/bin/python scripts/run_node.py --config configs/cluster_gen/spark-3.yaml --node-id spark-3 --run-seconds 130 >> node.log 2>&1 </dev/null &) ; echo RESTARTED \$(date +%s)" \
    | tee results/logs/e7-restart.log

echo "== waiting for window end"
sleep 130

echo "== collect"
mkdir -p chains_fault
cp chains/workstation.jsonl chains_fault/ 2>/dev/null || true
scp -q $S2:~/pofl-deploy/chains/spark-2.jsonl chains_fault/ || true
scp -q $S3:~/pofl-deploy/chains/spark-3.jsonl chains_fault/ || true
scp -q -o "ProxyJump junwen@192.168.31.195" junwen@192.168.2.1:~/pofl-deploy/chains/spark-1.jsonl chains_fault/ || true
ssh $S3 'cat ~/pofl-deploy/node.log' > results/logs/e7-spark3-node.log || true
echo "== done; chains in chains_fault/, spark-3 log in results/logs/e7-spark3-node.log"
