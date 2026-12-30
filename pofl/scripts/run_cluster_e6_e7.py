#!/usr/bin/env python3
"""Deploy, probe, and run real 4-node multi-host P2P FL cluster experiments
(E6 heterogeneous throughput/consensus + E7 f=1 crash fault, cold restart & recovery).

Nodes:
  - workstation (x86_64 Windows host, CPU fallback for sm_120 RTX PRO 4000)
  - spark-1 (aarch64 NVIDIA GB10 CUDA node)
  - spark-2 (aarch64 NVIDIA GB10 CUDA node)
  - spark-3 (aarch64 NVIDIA GB10 CUDA node)
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import time

import numpy as np
import yaml

POFL_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = POFL_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

LOCKED_SPRINT_DIR = (POFL_ROOT / "results" / "l40_sprint").resolve()
HISTORICAL_CLUSTER_DIRS = (
    (POFL_ROOT / "cluster_v2").resolve(),
    (POFL_ROOT / "chains_fault").resolve(),
)
DEFAULT_CLUSTER_DIR = POFL_ROOT / "cluster_live"
DEFAULT_OUTPUT_DIR = POFL_ROOT / "results" / "live_cluster"
CLUSTER_DIR = DEFAULT_CLUSTER_DIR
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
DEFAULT_REMOTE_DIR = "~/pofl-deploy"
REMOTE_DIR = os.environ.get("POFL_REMOTE_DIR", DEFAULT_REMOTE_DIR).strip() or DEFAULT_REMOTE_DIR
REMOTE_PY_BIN = (
    os.environ.get("POFL_REMOTE_PY")
    or os.environ.get("POFL_REMOTE_PYTHON")
    or f"{REMOTE_DIR}/.sparkvenv/bin/python"
).strip() or f"{REMOTE_DIR}/.sparkvenv/bin/python"
WORKSTATION_PY = sys.executable

_RFC5737_PREFIXES = ("192.0.2.", "198.51.100.", "203.0.113.")


def _assert_not_protected(path: Path, label: str = "output path") -> Path:
    resolved = path.resolve()
    for blocked in (LOCKED_SPRINT_DIR, *HISTORICAL_CLUSTER_DIRS):
        if resolved == blocked or blocked in resolved.parents:
            raise RuntimeError(
                f"Refusing to write {label} into protected historical artifact path: {resolved}"
            )
    return path


def _is_placeholder_host(host: str | None) -> bool:
    if not host:
        return True
    h = host.strip()
    if not h or h in ("0.0.0.0", "127.0.0.1", "localhost"):
        return True
    if h.startswith("<") or h.startswith(_RFC5737_PREFIXES):
        return True
    return False


def _resolve_ssh_lan(alias: str, env_key: str, default: str) -> str:
    val = os.environ.get(env_key)
    if val:
        return val
    try:
        out = subprocess.check_output(
            ["ssh", "-G", alias], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
        for line in out.splitlines():
            if line.lower().startswith("hostname "):
                return line.split(None, 1)[1].strip()
    except Exception:
        pass
    return default


_DEFAULT_CX7_LINKS = {
    "spark-1": {"spark-2": "198.51.100.12", "spark-3": "198.51.100.13"},
    "spark-2": {"spark-1": "198.51.100.21", "spark-3": "198.51.100.23"},
    "spark-3": {"spark-1": "198.51.100.31", "spark-2": "198.51.100.32"},
}


def resolve_spark_targets(
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    ssh_host_lookup: Callable[[str], str | None] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], str]:
    """Resolve Spark SSH targets, LAN IPs, CX7 map, and workstation LAN override."""
    env_map = os.environ if env is None else env
    cfg_nodes: dict[str, dict] = {}
    cfg_cx7 = None
    cfg_to_read = config_path if config_path is not None else (POFL_ROOT / "configs" / "cluster_spark.yaml")
    if cfg_to_read.exists():
        raw_cfg = yaml.safe_load(cfg_to_read.read_text(encoding="utf-8")) or {}
        for entry in (raw_cfg.get("cluster") or {}).get("nodes") or []:
            if isinstance(entry, dict) and entry.get("id"):
                cfg_nodes[str(entry["id"])] = entry
        if isinstance(raw_cfg.get("cx7_links"), dict):
            cfg_cx7 = raw_cfg["cx7_links"]

    global_ssh_user = (env_map.get("POFL_SSH_USER") or "").strip()
    defaults = {
        "spark-1": ("spark1", "POFL_SPARK1_SSH", "POFL_SPARK1_IP", "192.0.2.11"),
        "spark-2": ("spark2", "POFL_SPARK2_SSH", "POFL_SPARK2_IP", "192.0.2.12"),
        "spark-3": ("spark3", "POFL_SPARK3_SSH", "POFL_SPARK3_IP", "192.0.2.13"),
    }
    sparks: dict[str, dict[str, str]] = {}
    for nid, (def_ssh, ssh_env, ip_env, def_ip) in defaults.items():
        node_cfg = cfg_nodes.get(nid, {})
        node_user = str(node_cfg.get("ssh_user") or "").strip()
        if node_user == "<your-ssh-user>":
            node_user = ""
        ssh_user = global_ssh_user or node_user
        env_ip = (env_map.get(ip_env) or "").strip()
        cfg_host = str(node_cfg.get("host") or "").strip()
        env_ssh = (env_map.get(ssh_env) or "").strip()
        cfg_ssh = str(node_cfg.get("ssh_host") or "").strip()

        if env_ssh:
            ssh_target = env_ssh
        elif cfg_ssh:
            ssh_target = cfg_ssh
        elif env_ip:
            ssh_target = f"{ssh_user}@{env_ip}" if ssh_user else env_ip
        elif cfg_host and not _is_placeholder_host(cfg_host):
            ssh_target = f"{ssh_user}@{cfg_host}" if ssh_user else cfg_host
        else:
            ssh_target = def_ssh

        if env_ip:
            lan_ip = env_ip
        elif cfg_host and not _is_placeholder_host(cfg_host):
            lan_ip = cfg_host
        elif ssh_host_lookup is not None:
            looked = ssh_host_lookup(ssh_target)
            if looked:
                lan_ip = looked
            elif "@" in ssh_target or ssh_target != def_ssh:
                lan_ip = ssh_target.split("@", 1)[-1]
            else:
                lan_ip = cfg_host or def_ip
        elif "@" in ssh_target or (ssh_target != def_ssh and env is not None):
            lan_ip = ssh_target.split("@", 1)[-1]
        elif env is None:
            lan_ip = _resolve_ssh_lan(ssh_target, ip_env, cfg_host or def_ip)
        else:
            lan_ip = cfg_host or def_ip
        sparks[nid] = {"ssh": ssh_target, "lan": lan_ip}

    cx7_raw = env_map.get("POFL_CX7_MAP_JSON")
    cx7_links = json.loads(cx7_raw) if cx7_raw else (cfg_cx7 or {k: dict(v) for k, v in _DEFAULT_CX7_LINKS.items()})

    ws_cfg_host = str(cfg_nodes.get("workstation", {}).get("host", "") or "")
    ws_override = env_map.get("POFL_WS_LAN_IP") or ("" if _is_placeholder_host(ws_cfg_host) else ws_cfg_host)
    return sparks, cx7_links, ws_override


SPARKS, CX7_LINKS, _WS_LAN_OVERRIDE = resolve_spark_targets()


def format_deploy_targets(
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    ssh_host_lookup: Callable[[str], str | None] | None = None,
) -> list[tuple[str, str]]:
    """Return resolved (ssh_target, node_id) pairs for deployable Spark sites."""
    sparks, _, _ = resolve_spark_targets(config_path, env=env, ssh_host_lookup=ssh_host_lookup)
    default_aliases = {"spark-1": "spark1", "spark-2": "spark2", "spark-3": "spark3"}
    out: list[tuple[str, str]] = []
    for nid in ("spark-1", "spark-2", "spark-3"):
        info = sparks[nid]
        if info["ssh"] != default_aliases[nid] or not _is_placeholder_host(info["lan"]):
            out.append((info["ssh"], nid))
    return out


EXPECTED_NODES = ("workstation", "spark-1", "spark-2", "spark-3")


def _remote_shell_expr(raw: str) -> str:
    if raw == "~":
        return "$HOME"
    if raw.startswith("~/"):
        return "$HOME/" + raw[2:]
    return raw


def format_post_probe_manual_cmd(
    nid: str,
    remote_dir: str | None = None,
    remote_py_bin: str | None = None,
    verify_tolerance: float | None = None,
) -> str:
    """Return a runnable manual run_node.py launch command referencing staged probe/deploy files."""
    rdir = _remote_shell_expr(REMOTE_DIR if remote_dir is None else remote_dir)
    rpy = _remote_shell_expr(REMOTE_PY_BIN if remote_py_bin is None else remote_py_bin)
    tol_flag = f" --verify-tolerance {verify_tolerance}" if verify_tolerance is not None else ""
    return (
        f'PYTHONPATH="{rdir}/pofl/src" "{rpy}" "{rdir}/pofl/scripts/run_node.py" '
        f'--config "{rdir}/configs/{nid}.yaml" --node-id {nid} '
        f'--keys-dir "{rdir}/keys" --fl-credits 8 '
        f'--data "{rdir}/data/shard_{nid}.npz" --canary-data "{rdir}/data/canary.npz" '
        f'--fl-steps 32 --fl-checkpoint-every 4 --canary-every-segments 2{tol_flag} --device cuda'
    )

P2P_PORT = 48800
TUNNEL_PORT = 48810

DATA_CANDIDATES = [
    p for p in (
        Path(os.environ["POFL_PATHMNIST_PATH"]) if os.environ.get("POFL_PATHMNIST_PATH") else None,
        POFL_ROOT / "data" / "pathmnist.npz",
    ) if p is not None
]


def _find_pathmnist() -> Path:
    for p in DATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"pathmnist.npz not found in {DATA_CANDIDATES}; set POFL_PATHMNIST_PATH or place it under pofl/data/"
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _detect_local_lan_ip() -> str:
    if _WS_LAN_OVERRIDE:
        return _WS_LAN_OVERRIDE
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((SPARKS["spark-1"]["lan"], 22))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return os.environ.get("POFL_WS_LAN_IP", "192.0.2.10")


SSH_OPTS = [
    "-4",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=25",
    "-o", "GSSAPIAuthentication=no",
]


def ssh_run(ssh_host: str, script: str, timeout: int = 90,
            check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["ssh", "-T", *SSH_OPTS, ssh_host, "bash -s"]
    res = subprocess.run(
        cmd,
        input=script.replace("\r\n", "\n").encode("utf-8"),
        capture_output=True,
        timeout=timeout,
    )
    out = res.stdout.decode("utf-8", errors="replace")
    err = res.stderr.decode("utf-8", errors="replace")
    res_decoded = subprocess.CompletedProcess(res.args, res.returncode, out, err)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"ssh {ssh_host} failed rc={res.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        )
    return res_decoded


def scp_put_many(local_paths: list[Path], ssh_host: str, remote_dir: str,
                 timeout: int = 180) -> None:
    res = subprocess.run(
        ["scp", "-q", *SSH_OPTS, *(str(p) for p in local_paths),
         f"{ssh_host}:{remote_dir}"],
        capture_output=True, text=True, timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"scp put {local_paths} -> {ssh_host}:{remote_dir}: {res.stderr}")


def scp_put(local_path: Path, ssh_host: str, remote_path: str, timeout: int = 180) -> None:
    res = subprocess.run(
        ["scp", "-q", *SSH_OPTS, str(local_path), f"{ssh_host}:{remote_path}"],
        capture_output=True, text=True, timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(f"scp put {local_path} -> {ssh_host}:{remote_path}: {res.stderr}")


def scp_get(ssh_host: str, remote_path: str, local_path: Path, timeout: int = 90) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["scp", "-q", *SSH_OPTS, f"{ssh_host}:{remote_path}", str(local_path)],
        capture_output=True, text=True, timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(f"scp get {ssh_host}:{remote_path} -> {local_path}: {res.stderr}")


def _spark_map(fn):
    with ThreadPoolExecutor(max_workers=len(SPARKS)) as ex:
        futs = {nid: ex.submit(fn, nid, info) for nid, info in SPARKS.items()}
        return {nid: fut.result() for nid, fut in futs.items()}


def _stop_remote_node(
    nid: str,
    info: Mapping[str, str],
    run_name: str,
    *,
    require_running: bool = False,
) -> dict:
    """Stop one remote Spark node by deployment-scoped PID file + cmdline ownership check."""
    pid_rel = f"{REMOTE_DIR}/runs/{run_name}/node_{nid}.pid"
    run_tag = f"runs/{run_name}/chains"
    req_flag = "1" if require_running else "0"
    script = (
        f"set -e\n"
        f"R_DIR=$(eval echo {REMOTE_DIR})\n"
        f"PID_FILE=\"$R_DIR/runs/{run_name}/node_{nid}.pid\"\n"
        f"if [ ! -f \"$PID_FILE\" ]; then\n"
        f"  [ \"{req_flag}\" = \"1\" ] && {{ echo \"ERR:MISSING_PID:$PID_FILE\"; exit 1; }}\n"
        f"  echo 'NO_PID'; exit 0\n"
        f"fi\n"
        f"PID=$(tr -d '[:space:]' < \"$PID_FILE\")\n"
        f"case \"$PID\" in ''|*[!0-9]*) echo \"ERR:BAD_PID:$PID\"; exit 1 ;; esac\n"
        f"ARGS=$(ps -p \"$PID\" -o args= 2>/dev/null || true)\n"
        f"if [ -z \"$ARGS\" ]; then\n"
        f"  [ \"{req_flag}\" = \"1\" ] && {{ echo \"ERR:NOT_RUNNING:$PID\"; exit 1; }}\n"
        f"  echo \"ALREADY_EXITED:$PID\"; exit 0\n"
        f"fi\n"
        f"case \"$ARGS\" in\n"
        f"  *\"$R_DIR/pofl/scripts/run_node.py\"*\"--node-id {nid}\"*\"$R_DIR/{run_tag}\"*)\n"
        f"    kill -9 \"$PID\" || true\n"
        f"    for _ in 1 2 3 4 5 6 7 8 9 10; do\n"
        f"      kill -0 \"$PID\" 2>/dev/null || break\n"
        f"      sleep 0.2\n"
        f"    done\n"
        f"    if kill -0 \"$PID\" 2>/dev/null; then\n"
        f"      echo \"ERR:STILL_ALIVE:$PID\"; exit 1\n"
        f"    fi\n"
        f"    rm -f \"$PID_FILE\"\n"
        f"    date -u +\"KILLED_PID=$PID KILL_UTC=%Y-%m-%dT%H:%M:%S.%N+00:00 KILL_EPOCH=%s.%N\"\n"
        f"    ;;\n"
        f"  *)\n"
        f"    echo \"ERR:OWNERSHIP_MISMATCH:$PID:$ARGS\"; exit 1\n"
        f"    ;;\n"
        f"esac\n"
    )
    res = ssh_run(info["ssh"], script, timeout=45, check=False)
    out = res.stdout.strip()
    if res.returncode != 0 or "ERR:" in out:
        raise RuntimeError(
            f"Scoped stop failed for {nid} ({info['ssh']}, {pid_rel}): "
            f"rc={res.returncode} out={out!r} err={res.stderr.strip()!r}"
        )
    if require_running:
        tok_line = next((l for l in out.splitlines() if "KILL_EPOCH=" in l and "KILLED_PID=" in l), None)
        if tok_line is None:
            raise RuntimeError(f"Scoped SIGKILL did not verify target exit for {nid}: out={out!r}")
        toks = dict(tok.split("=", 1) for tok in tok_line.split())
        return {
            "killed_pid": int(toks["KILLED_PID"]),
            "kill_epoch": float(toks["KILL_EPOCH"]),
            "kill_utc": datetime.fromtimestamp(float(toks["KILL_EPOCH"]), tz=timezone.utc).isoformat(),
        }
    return {"status": out}


def _assert_no_active_runs(exclude_run: str | None = None) -> None:
    """Refuse deploy/probe/phase start if any tracked run_node.py process is active under REMOTE_DIR."""
    excl = f"\"$RUN_ROOT/{exclude_run.strip()}\"/node_*.pid" if exclude_run and exclude_run.strip() else ""

    def _chk(nid, info):
        script = (
            f"set -e\n"
            f"R_DIR=$(eval echo {REMOTE_DIR})\n"
            f"RUN_ROOT=\"$R_DIR/runs\"\n"
            f"[ -d \"$RUN_ROOT\" ] || exit 0\n"
            f"for pf in \"$RUN_ROOT\"/*/node_*.pid \"$RUN_ROOT\"/node_*.pid; do\n"
            f"  [ -f \"$pf\" ] || continue\n"
            + (f"  case \"$pf\" in {excl}) continue ;; esac\n" if excl else "")
            + f"  PID=$(tr -d '[:space:]' < \"$pf\")\n"
            f"  case \"$PID\" in ''|*[!0-9]*) echo \"ERR:BAD_PID:$pf:$PID\"; exit 1 ;; esac\n"
            f"  ARGS=$(ps -p \"$PID\" -o args= 2>/dev/null || true)\n"
            f"  if [ -z \"$ARGS\" ]; then continue; fi\n"
            f"  case \"$ARGS\" in\n"
            f"    *\"$R_DIR/pofl/scripts/run_node.py\"*\"$R_DIR/runs/\"*) echo \"ERR:ACTIVE_RUN:$pf:$PID\"; exit 1 ;;\n"
            f"  esac\n"
            f"done\n"
        )
        res = ssh_run(info["ssh"], script, timeout=45, check=False)
        if res.returncode != 0 or "ERR:" in res.stdout:
            raise RuntimeError(
                f"Active FLB-Chain run detected under {REMOTE_DIR} on {nid} ({info['ssh']}); "
                f"stop/finish it or pass a separate --remote-dir first. out={res.stdout.strip()!r}"
            )

    _spark_map(_chk)


def kill_all_remote_nodes(run_name: str) -> None:
    """Stop tracked run_node processes strictly scoped to REMOTE_DIR/runs/<run_name> and propagate errors."""
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError("run_name must be a non-empty run identifier for scoped cleanup")
    rn = run_name.strip()
    run_match = f"runs/{rn}/chains"

    def _k(nid, info):
        script = (
            f"set -e\n"
            f"R_DIR=$(eval echo {REMOTE_DIR})\n"
            f"RUN_DIR=\"$R_DIR/runs/{rn}\"\n"
            f"[ -d \"$RUN_DIR\" ] || exit 0\n"
            f"for pf in \"$RUN_DIR\"/node_*.pid; do\n"
            f"  [ -f \"$pf\" ] || continue\n"
            f"  PID=$(tr -d '[:space:]' < \"$pf\")\n"
            f"  case \"$PID\" in ''|*[!0-9]*) echo \"ERR:BAD_PID:$pf:$PID\"; exit 1 ;; esac\n"
            f"  ARGS=$(ps -p \"$PID\" -o args= 2>/dev/null || true)\n"
            f"  if [ -z \"$ARGS\" ]; then\n"
            f"    rm -f \"$pf\"; continue\n"
            f"  fi\n"
            f"  case \"$ARGS\" in\n"
            f"    *\"$R_DIR/pofl/scripts/run_node.py\"*\"$R_DIR/{run_match}\"*)\n"
            f"      kill -9 \"$PID\" || true\n"
            f"      for _ in 1 2 3 4 5 6 7 8 9 10; do\n"
            f"        kill -0 \"$PID\" 2>/dev/null || break\n"
            f"        sleep 0.2\n"
            f"      done\n"
            f"      if kill -0 \"$PID\" 2>/dev/null; then\n"
            f"        echo \"ERR:STILL_ALIVE:$pf:$PID\"; exit 1\n"
            f"      fi\n"
            f"      rm -f \"$pf\"\n"
            f"      ;;\n"
            f"    *)\n"
            f"      echo \"ERR:OWNERSHIP_MISMATCH:$pf:$PID:$ARGS\"; exit 1\n"
            f"      ;;\n"
            f"  esac\n"
            f"done\n"
        )
        res = ssh_run(info["ssh"], script, timeout=45, check=False)
        if res.returncode != 0 or "ERR:" in res.stdout:
            raise RuntimeError(
                f"Scoped remote cleanup failed for {nid} (run={rn}, {info['ssh']}): "
                f"rc={res.returncode} out={res.stdout.strip()!r} err={res.stderr.strip()!r}"
            )

    _spark_map(_k)


@contextmanager
def reverse_tunnels(enabled: bool):
    procs: list[subprocess.Popen] = []
    if not enabled:
        yield
        return
    try:
        for nid, info in SPARKS.items():
            p = subprocess.Popen(
                [
                    "ssh", "-4", "-N",
                    "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=25",
                    "-o", "GSSAPIAuthentication=no",
                    "-o", "ExitOnForwardFailure=yes",
                    "-o", "ServerAliveInterval=15",
                    "-o", "ServerAliveCountMax=3",
                    "-R", f"127.0.0.1:{TUNNEL_PORT}:127.0.0.1:{P2P_PORT}",
                    info["ssh"],
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            procs.append(p)

        def _wait_tun(nid, info):
            deadline = time.monotonic() + 45.0
            idx = list(SPARKS).index(nid)
            while time.monotonic() < deadline:
                if procs[idx].poll() is not None:
                    err = procs[idx].stderr.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Reverse SSH tunnel failed for {nid}: {err}")
                r = ssh_run(
                    info["ssh"],
                    f"ss -ltn | grep -q ':{TUNNEL_PORT} ' && echo TUN_OK || true",
                    timeout=45,
                    check=False,
                )
                if "TUN_OK" in r.stdout:
                    return True
                time.sleep(1.0)
            raise RuntimeError(f"Tunnel port {TUNNEL_PORT} not listening on {nid}")

        _spark_map(_wait_tun)
        print(f"[tunnels] 3 reverse SSH tunnels active -> 127.0.0.1:{TUNNEL_PORT}")
        yield
    finally:
        for p in procs:
            try:
                p.terminate()
                p.wait(timeout=3)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass


def _write_configs(use_reverse_tunnels: bool, use_cx7: bool) -> dict[str, Path]:
    cfg_dir = CLUSTER_DIR / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ws_lan = _detect_local_lan_ip()
    out_paths: dict[str, Path] = {}

    # workstation config: listen on 0.0.0.0, dial sparks via LAN
    ws_nodes = [
        {"id": "workstation", "host": "0.0.0.0", "port": P2P_PORT},
        {"id": "spark-1", "host": SPARKS["spark-1"]["lan"], "port": P2P_PORT},
        {"id": "spark-2", "host": SPARKS["spark-2"]["lan"], "port": P2P_PORT},
        {"id": "spark-3", "host": SPARKS["spark-3"]["lan"], "port": P2P_PORT},
    ]
    ws_path = cfg_dir / "workstation.yaml"
    ws_path.write_text(yaml.safe_dump({
        "cluster": {
            "name": "spark-cluster-v2",
            "consensus": "pofl",
            "block_interval": 1.0,
            "nodes": ws_nodes,
        }
    }), encoding="utf-8")
    out_paths["workstation"] = ws_path

    # spark configs
    for nid in ("spark-1", "spark-2", "spark-3"):
        ws_host = "127.0.0.1" if use_reverse_tunnels else ws_lan
        ws_port = TUNNEL_PORT if use_reverse_tunnels else P2P_PORT
        nodes_list = [{"id": "workstation", "host": ws_host, "port": ws_port}]
        for peer in ("spark-1", "spark-2", "spark-3"):
            if peer == nid:
                nodes_list.append({"id": peer, "host": "0.0.0.0", "port": P2P_PORT})
            else:
                peer_ip = (CX7_LINKS[nid][peer] if use_cx7
                           else SPARKS[peer]["lan"])
                nodes_list.append({"id": peer, "host": peer_ip, "port": P2P_PORT})
        p = cfg_dir / f"{nid}.yaml"
        p.write_text(yaml.safe_dump({
            "cluster": {
                "name": "spark-cluster-v2",
                "consensus": "pofl",
                "block_interval": 1.0,
                "nodes": nodes_list,
            }
        }), encoding="utf-8")
        out_paths[nid] = p
    return out_paths


# ========================================================================= #
# Phase 1: Deploy clean isolated REMOTE_DIR + split keys + private shards
# ========================================================================= #
def _preflight_spark(nid: str, info: Mapping[str, str]) -> None:
    chk = ssh_run(
        info["ssh"],
        f"test -x {REMOTE_PY_BIN} || {{ echo 'MISSING_VENV:{REMOTE_PY_BIN}'; exit 1; }}\n"
        f"{REMOTE_PY_BIN} -c 'import torch, cryptography, numpy, yaml; print(\"PREFLIGHT_OK\")'",
        timeout=45,
        check=False,
    )
    if chk.returncode != 0 or "PREFLIGHT_OK" not in chk.stdout:
        raise RuntimeError(
            f"Preflight failed on {nid} ({info['ssh']}): expected {REMOTE_PY_BIN} "
            f"(run pofl/scripts/deploy_spark.sh or pass --remote-py). "
            f"STDOUT={chk.stdout.strip()} STDERR={chk.stderr.strip()}"
        )


def phase_deploy() -> None:
    print("=== PHASE: DEPLOY ===")
    _assert_not_protected(CLUSTER_DIR, "cluster work directory")
    _assert_no_active_runs()
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("keys", "data", "configs", "runs", "logs"):
        (CLUSTER_DIR / sub).mkdir(parents=True, exist_ok=True)

    # 0. Preflight check on Spark hosts for REMOTE_PY_BIN & core deps
    _spark_map(_preflight_spark)

    # 1. Build clean source tarball (src, scripts, experiments)
    tar_path = CLUSTER_DIR / "pofl_sync.tar.gz"
    def _tar_filter(ti: tarfile.TarInfo):
        if "__pycache__" in ti.name or ti.name.endswith(".pyc"):
            return None
        return ti

    with tarfile.open(tar_path, "w:gz") as tf:
        for folder in ("src", "scripts", "experiments"):
            tf.add(POFL_ROOT / folder, arcname=folder, filter=_tar_filter)
    print(f"[deploy] packed {tar_path.name} ({tar_path.stat().st_size // 1024} KB)")

    # 2. Generate initial configs + split keys
    _write_configs(use_reverse_tunnels=True, use_cx7=True)
    keys_dir = CLUSTER_DIR / "keys"
    for old in keys_dir.glob("*"):
        old.unlink()
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    subprocess.run(
        [WORKSTATION_PY, str(POFL_ROOT / "scripts" / "run_node.py"),
         "--keygen", "--config", str(CLUSTER_DIR / "configs" / "workstation.yaml"),
         "--keys-dir", str(keys_dir)],
        env=env, check=True,
    )

    # 3. Partition pathmnist deterministically (or reuse verified cached shards)
    canary_path = CLUSTER_DIR / "data" / "canary.npz"
    node_order = ["workstation", "spark-1", "spark-2", "spark-3"]
    shard_content_shas: dict[str, str] = {}
    try:
        src_npz_path = _find_pathmnist()
        src_sha = _sha256_file(src_npz_path)
        print(f"[deploy] local pathmnist sha256={src_sha[:16]} ({src_npz_path})")
        npz = np.load(src_npz_path)
        val_imgs = npz["val_images"][:64]
        val_lbls = npz["val_labels"][:64]
        np.savez(canary_path, images=val_imgs, labels=val_lbls)
        canary_sha = _sha256_file(canary_path)

        from pofl.fl.data import ArrayDataset, dirichlet_partition
        train_ds = ArrayDataset(npz["train_images"], npz["train_labels"])
        shards = dirichlet_partition(train_ds, 4, beta=0.5, seed=42)
        for idx, nid in enumerate(node_order):
            sub_indices = shards[idx].indices
            sub_imgs = npz["train_images"][sub_indices]
            sub_lbls = npz["train_labels"][sub_indices]
            sp = CLUSTER_DIR / "data" / f"shard_{nid}.npz"
            np.savez(sp, images=sub_imgs, labels=sub_lbls)
            csha = hashlib.sha256(sub_imgs.tobytes() + sub_lbls.tobytes()).hexdigest()
            shard_content_shas[nid] = csha
            print(f"[deploy] shard_{nid}: n={len(sub_indices)} arr_sha={csha[:16]}")
    except FileNotFoundError:
        cached = [canary_path] + [CLUSTER_DIR / "data" / f"shard_{nid}.npz" for nid in node_order]
        if not all(p.exists() for p in cached):
            raise
        canary_sha = _sha256_file(canary_path)
        print(f"[deploy] reusing cached canary+shards under {CLUSTER_DIR / 'data'}")
        for nid in node_order:
            sp = CLUSTER_DIR / "data" / f"shard_{nid}.npz"
            d = np.load(sp)
            sub_imgs, sub_lbls = d["images"], d["labels"]
            csha = hashlib.sha256(sub_imgs.tobytes() + sub_lbls.tobytes()).hexdigest()
            shard_content_shas[nid] = csha
            print(f"[deploy] cached shard_{nid}: n={len(sub_lbls)} arr_sha={csha[:16]}")

    # 4. Provision each spark remotely in parallel (isolated keys + ONLY its shard)

    def _provision_spark(nid, info):
        ssh_host = info["ssh"]
        shard_local = CLUSTER_DIR / "data" / f"shard_{nid}.npz"
        shard_file_sha = _sha256_file(shard_local)
        ssh_run(
            ssh_host,
            f"mkdir -p {REMOTE_DIR}/pofl {REMOTE_DIR}/keys {REMOTE_DIR}/data "
            f"{REMOTE_DIR}/configs {REMOTE_DIR}/runs\n"
            f"rm -f {REMOTE_DIR}/keys/*\n",
            timeout=45,
        )
        scp_put_many([tar_path, canary_path, shard_local], ssh_host, f"{REMOTE_DIR}/")
        scp_put_many([keys_dir / "pubkeys.json", keys_dir / f"{nid}.pem"],
                     ssh_host, f"{REMOTE_DIR}/keys/")
        shard_script = (
            f"mv -f {REMOTE_DIR}/canary.npz {REMOTE_DIR}/data/canary.npz\n"
            f"mv -f {REMOTE_DIR}/shard_{nid}.npz {REMOTE_DIR}/data/shard_{nid}.npz\n"
            f"tar -xzf {REMOTE_DIR}/pofl_sync.tar.gz -C {REMOTE_DIR}/pofl\n"
            f"chmod 600 {REMOTE_DIR}/keys/{nid}.pem\n"
            f"PYTHONPATH={REMOTE_DIR}/pofl/src {REMOTE_PY_BIN} - <<'PYEOF'\n"
            f"import hashlib, os, numpy as np\n"
            f"d = np.load(os.path.expanduser('{REMOTE_DIR}/data/shard_{nid}.npz'))\n"
            f"imgs, lbls = d['images'], d['labels']\n"
            f"csha = hashlib.sha256(imgs.tobytes() + lbls.tobytes()).hexdigest()\n"
            f"print('SHARD_ARR_SHA', csha, len(lbls))\n"
            f"import pofl.node; print('IMPORT_OK')\n"
            f"PYEOF\n"
            f"ls -1 {REMOTE_DIR}/keys | sort | tr '\\n' ',' ; echo ''\n"
            f"sha256sum {REMOTE_DIR}/data/canary.npz {REMOTE_DIR}/data/shard_{nid}.npz\n"
        )
        verify = ssh_run(ssh_host, shard_script, timeout=90).stdout
        assert f"SHARD_ARR_SHA {shard_content_shas[nid]}" in verify, (
            f"Shard array hash mismatch on {nid}:\n{verify}"
        )
        assert canary_sha in verify, f"Canary sha mismatch on {nid}:\n{verify}"
        assert shard_file_sha in verify, f"Shard file sha mismatch on {nid}:\n{verify}"
        assert "IMPORT_OK" in verify
        key_line = [l for l in verify.splitlines() if "pubkeys.json" in l][-1]
        assert key_line.strip(",").split(",") == ["pubkeys.json", f"{nid}.pem"], (
            f"Key isolation check failed on {nid}: {verify}"
        )
        print(f"[deploy] {nid} verified: keys=[pubkeys.json, {nid}.pem], "
              f"canary+shard hashes match, import ok")

    _spark_map(_provision_spark)

    # Keep staging PEMs in gitignored workdir keys/ for signing audit only
    # (never copied cross-host). Verify local workstation key loads cleanly:
    ws_pub_check = subprocess.run(
        [WORKSTATION_PY, "-c",
         "import sys; sys.path.insert(0, r'scripts'); import run_node; "
         f"k, p = run_node.load_node_identity('workstation', {node_order!r}, keys_dir=r'{keys_dir}'); "
         "print('WS_ID_OK', k.address[:12], len(p))"],
        cwd=str(POFL_ROOT), env=env, capture_output=True, text=True, check=True,
    )
    print(f"[deploy] {ws_pub_check.stdout.strip()}")


# ========================================================================= #
# Phase 2: Network Mesh Probe + Cross-Architecture Canary Replay Probe
# ========================================================================= #
def _tcp_probe(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def phase_probe() -> dict:
    print("=== PHASE: PROBE ===")
    _assert_not_protected(CLUSTER_DIR, "cluster work directory")
    _assert_not_protected(OUTPUT_DIR, "cluster output directory")
    s1_ssh = SPARKS["spark-1"]["ssh"]
    s2_ssh = SPARKS["spark-2"]["ssh"]
    _assert_no_active_runs()
    ws_lan = _detect_local_lan_ip()
    print(f"[probe] detected workstation LAN IP: {ws_lan}")

    # Start temporary TCP servers on port 48800 on all 4 hosts (long enough for SSH handshake)
    srv_py = (
        f"import socket, time; s=socket.socket(); "
        f"s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
        f"s.bind(('0.0.0.0', {P2P_PORT})); s.listen(16); s.settimeout(45); "
        f"t0=time.time()\n"
        f"while time.time()-t0 < 40:\n"
        f"  try:\n"
        f"    c,_=s.accept(); c.close()\n"
        f"  except socket.timeout: break\n"
        f"s.close()"
    )
    ws_srv = subprocess.Popen([WORKSTATION_PY, "-c", srv_py])
    remote_srvs = {}
    remote_srv_script = f"python3 - <<'PYEOF'\n{srv_py}\nPYEOF\n"
    for nid, info in SPARKS.items():
        p = subprocess.Popen(
            ["ssh", "-T", *SSH_OPTS, info["ssh"], "bash -s"],
            stdin=subprocess.PIPE,
        )
        assert p.stdin is not None
        p.stdin.write(remote_srv_script.replace("\r\n", "\n").encode("utf-8"))
        p.stdin.close()
        remote_srvs[nid] = p

    # Poll workstation -> sparks LAN until all 3 listeners come up after SSH handshake
    ws_to_sparks = {}
    probe_deadline = time.monotonic() + 35.0
    while time.monotonic() < probe_deadline:
        ws_to_sparks = {
            nid: _tcp_probe(info["lan"], P2P_PORT)
            for nid, info in SPARKS.items()
        }
        if all(ws_to_sparks.values()):
            break
        time.sleep(1.0)
    print(f"[probe] workstation -> sparks LAN: {ws_to_sparks}")
    assert all(ws_to_sparks.values()), f"Workstation cannot reach sparks: {ws_to_sparks}"

    # Check sparks <-> sparks over CX7 links in parallel
    def _probe_cx7(nid, _info):
        peers = CX7_LINKS[nid]
        checks = "; ".join(
            f"python3 -c \"import socket; s=socket.create_connection(('{ip}', {P2P_PORT}), timeout=2.5); s.close(); print('OK:{nid}->{p}')\" || echo 'FAIL:{nid}->{p}'"
            for p, ip in peers.items()
        )
        return ssh_run(SPARKS[nid]["ssh"], checks, timeout=45, check=False).stdout

    cx7_outs = _spark_map(_probe_cx7)
    cx7_results: dict[str, bool] = {}
    for nid, peers in CX7_LINKS.items():
        for p in peers:
            cx7_results[f"{nid}->{p}"] = f"OK:{nid}->{p}" in cx7_outs[nid]
    print(f"[probe] spark CX7 mesh: {cx7_results}")
    use_cx7 = all(cx7_results.values())

    # Check spark1 -> workstation direct LAN
    direct_ws = "DIRECT_OK" in ssh_run(
        SPARKS["spark-1"]["ssh"],
        f"python3 -c \"import socket; s=socket.create_connection(('{ws_lan}', {P2P_PORT}), timeout=3.0); s.close(); print('DIRECT_OK')\" || echo DIRECT_FAIL",
        timeout=45, check=False,
    ).stdout
    print(f"[probe] spark-1 -> workstation ({ws_lan}:{P2P_PORT}) direct={direct_ws}")
    use_reverse_tunnels = not direct_ws

    ws_srv.wait(timeout=50)
    for p in remote_srvs.values():
        p.wait(timeout=50)

    # Write final configs and distribute ONLY each spark's own YAML in parallel
    cfg_paths = _write_configs(use_reverse_tunnels=use_reverse_tunnels, use_cx7=use_cx7)
    _spark_map(lambda nid, info: scp_put(cfg_paths[nid], info["ssh"], f"{REMOTE_DIR}/configs/{nid}.yaml"))

    # Cross-architecture canary replay probe (workstation CPU <-> spark-1/2 CUDA)
    probe_dir = CLUSTER_DIR / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    local_train_script = f"""
import json, numpy as np
from pofl.fl.data import ArrayDataset
from pofl.fl.models import make_model
from pofl.fl.proof import encode_canary_bundle, traced_train

def load_ds(p):
    r = np.load(p)
    return ArrayDataset(r['images'], r['labels'])

local_ds = load_ds(r'{CLUSTER_DIR / "data" / "shard_workstation.npz"}')
canary_ds = load_ds(r'{CLUSTER_DIR / "data" / "canary.npz"}')
mf = lambda: make_model('medcnn', in_channels=3, num_classes=9, seed=0)
_, tr = traced_train(mf(), local_ds, steps=8, checkpoint_every=2, lr=0.01,
                     batch_size=32, seed=77, device='cpu', prev_block_hash='probe0',
                     canary_dataset=canary_ds, canary_every_segments=2)
with open(r'{probe_dir / "ws_bundle.json"}', 'w') as f:
    json.dump(encode_canary_bundle(tr), f)
print('WS_TRAIN_OK', tr.root()[:12])
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    subprocess.run([WORKSTATION_PY, "-c", local_train_script], env=env, check=True)
    scp_put(probe_dir / "ws_bundle.json", s1_ssh, f"{REMOTE_DIR}/runs/ws_bundle.json")

    s1_script = f"""
PYTHONPATH={REMOTE_DIR}/pofl/src {REMOTE_PY_BIN} - <<'PYEOF'
import json, os, numpy as np
from pofl.fl.data import ArrayDataset
from pofl.fl.models import make_model
from pofl.fl.proof import encode_canary_bundle, traced_train, verify_canary_bundle

def load_ds(p):
    r = np.load(os.path.expanduser(p))
    return ArrayDataset(r['images'], r['labels'])

local_ds = load_ds('{REMOTE_DIR}/data/shard_spark-1.npz')
canary_ds = load_ds('{REMOTE_DIR}/data/canary.npz')
mf = lambda: make_model('medcnn', in_channels=3, num_classes=9, seed=0)

with open(os.path.expanduser('{REMOTE_DIR}/runs/ws_bundle.json')) as f:
    ws_b = json.load(f)
res_ws_on_s1 = verify_canary_bundle(ws_b, mf, canary_ds, expected_root=ws_b['root'],
                                    n_challenges=2, tolerance=1e-3, device='cuda')

_, tr_s1 = traced_train(mf(), local_ds, steps=8, checkpoint_every=2, lr=0.01,
                        batch_size=32, seed=88, device='cuda', prev_block_hash='probe1',
                        canary_dataset=canary_ds, canary_every_segments=2)
s1_b = encode_canary_bundle(tr_s1)
with open(os.path.expanduser('{REMOTE_DIR}/runs/s1_bundle.json'), 'w') as f:
    json.dump(s1_b, f)
print('RESULT_JSON', json.dumps({{'ok': res_ws_on_s1.ok, 'diffs': res_ws_on_s1.max_diffs, 'reason': res_ws_on_s1.reason}}))
PYEOF
"""
    s1_out = ssh_run(s1_ssh, s1_script, timeout=60).stdout
    ws_on_s1 = json.loads(
        next(l.split("RESULT_JSON ", 1)[1] for l in s1_out.splitlines() if "RESULT_JSON " in l)
    )
    scp_get(s1_ssh, f"{REMOTE_DIR}/runs/s1_bundle.json", probe_dir / "s1_bundle.json")
    scp_put(probe_dir / "s1_bundle.json", s2_ssh, f"{REMOTE_DIR}/runs/s1_bundle.json")

    s1_on_ws_script = f"""
import json, numpy as np
from pofl.fl.data import ArrayDataset
from pofl.fl.models import make_model
from pofl.fl.proof import verify_canary_bundle

def load_ds(p):
    r = np.load(p)
    return ArrayDataset(r['images'], r['labels'])

canary_ds = load_ds(r'{CLUSTER_DIR / "data" / "canary.npz"}')
mf = lambda: make_model('medcnn', in_channels=3, num_classes=9, seed=0)
with open(r'{probe_dir / "s1_bundle.json"}') as f:
    b = json.load(f)
res = verify_canary_bundle(b, mf, canary_ds, expected_root=b['root'],
                           n_challenges=2, tolerance=1e-3, device='cpu')
print(json.dumps({{'ok': res.ok, 'diffs': res.max_diffs, 'reason': res.reason}}))
"""
    r_ws = subprocess.run([WORKSTATION_PY, "-c", s1_on_ws_script], env=env,
                          capture_output=True, text=True, check=True)
    s1_on_ws = json.loads(r_ws.stdout.strip().splitlines()[-1])

    s2_out = ssh_run(s2_ssh, f"""
PYTHONPATH={REMOTE_DIR}/pofl/src {REMOTE_PY_BIN} - <<'PYEOF'
import json, os, numpy as np
from pofl.fl.data import ArrayDataset
from pofl.fl.models import make_model
from pofl.fl.proof import verify_canary_bundle

r = np.load(os.path.expanduser('{REMOTE_DIR}/data/canary.npz'))
canary_ds = ArrayDataset(r['images'], r['labels'])
mf = lambda: make_model('medcnn', in_channels=3, num_classes=9, seed=0)
with open(os.path.expanduser('{REMOTE_DIR}/runs/s1_bundle.json')) as f:
    b = json.load(f)
res = verify_canary_bundle(b, mf, canary_ds, expected_root=b['root'],
                           n_challenges=2, tolerance=1e-3, device='cuda')
print('RESULT_JSON', json.dumps({{'ok': res.ok, 'diffs': res.max_diffs, 'reason': res.reason}}))
PYEOF
""", timeout=45).stdout
    s1_on_s2 = json.loads(
        next(l.split("RESULT_JSON ", 1)[1] for l in s2_out.splitlines() if "RESULT_JSON " in l)
    )

    all_diffs = ws_on_s1["diffs"] + s1_on_ws["diffs"] + s1_on_s2["diffs"]
    max_cross_diff = max(all_diffs) if all_diffs else 999.0
    if max_cross_diff <= 1e-4:
        verify_tolerance = 1e-4
    elif max_cross_diff <= 1e-3:
        verify_tolerance = 1e-3
    else:
        raise RuntimeError(f"Cross-architecture replay max_diff {max_cross_diff} > 1e-3!")

    private_probe = CLUSTER_DIR / "probe_private.json"
    private_probe.parent.mkdir(parents=True, exist_ok=True)
    private_probe.write_text(
        json.dumps({"workstation_lan_ip": ws_lan}, indent=2), encoding="utf-8"
    )
    probe_summary = {
        "workstation_lan_ip": "redacted-lan-ip",
        "workstation_to_sparks_lan": ws_to_sparks,
        "spark_cx7_mesh": cx7_results,
        "use_cx7": use_cx7,
        "spark1_direct_to_workstation": direct_ws,
        "use_reverse_tunnels": use_reverse_tunnels,
        "cross_arch_replay": {
            "ws_cpu_to_spark1_cuda": ws_on_s1,
            "spark1_cuda_to_ws_cpu": s1_on_ws,
            "spark1_cuda_to_spark2_cuda": s1_on_s2,
            "max_diff_observed": max_cross_diff,
            "chosen_verify_tolerance": verify_tolerance,
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    probe_file = OUTPUT_DIR / "cluster_probe.json"
    probe_file.write_text(json.dumps(probe_summary, indent=2), encoding="utf-8")
    print(f"[probe] saved {probe_file}; max_diff={max_cross_diff:.3e}, chosen_tol={verify_tolerance}")
    for nid in SPARKS:
        print(f"[probe] runnable manual command ({nid}): {format_post_probe_manual_cmd(nid, verify_tolerance=verify_tolerance)}")
    return probe_summary


def _require_fresh_probe(output_dir: Path | None = None) -> dict:
    target_dir = _assert_not_protected(output_dir or OUTPUT_DIR, "cluster output directory")
    p = target_dir / "cluster_probe.json"
    if not p.exists():
        raise FileNotFoundError(
            f"Fresh cluster probe not found at {p}. "
            "Refusing to fall back to locked results/l40_sprint/cluster_probe.json; "
            "run --phase probe (or --phase all) first."
        )
    probe = json.loads(p.read_text(encoding="utf-8"))
    if (
        "use_reverse_tunnels" not in probe
        or "use_cx7" not in probe
        or "chosen_verify_tolerance" not in probe.get("cross_arch_replay", {})
    ):
        raise RuntimeError(f"Malformed or incomplete cluster probe at {p}; rerun --phase probe.")
    return probe


# ========================================================================= #
# Node Launch + Telemetry Collection Helpers
# ========================================================================= #
def _start_workstation_node(run_name: str, extra_args: list[str],
                            log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w", encoding="utf-8")
    cmd = [
        WORKSTATION_PY,
        str(POFL_ROOT / "scripts" / "run_node.py"),
        "--config", str(CLUSTER_DIR / "configs" / "workstation.yaml"),
        "--node-id", "workstation",
        "--keys-dir", str(CLUSTER_DIR / "keys"),
        "--data", str(CLUSTER_DIR / "data" / "shard_workstation.npz"),
        "--canary-data", str(CLUSTER_DIR / "data" / "canary.npz"),
        "--model", "medcnn",
        "--num-classes", "9",
        "--device", "cpu",
        "--storage-dir", str(CLUSTER_DIR / "runs" / run_name / "chains"),
        "--event-log", str(CLUSTER_DIR / "runs" / run_name / "events_workstation.jsonl"),
        *extra_args,
    ]
    return subprocess.Popen(cmd, cwd=str(POFL_ROOT), env=env,
                            stdout=log_fh, stderr=subprocess.STDOUT)


def _wait_local_port(port: int, timeout_s: float = 40.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _tcp_probe("127.0.0.1", port, timeout=1.0):
            return
        time.sleep(0.5)
    raise RuntimeError(f"workstation P2P port {port} not ready after {timeout_s}s")


def _start_spark_node(nid: str, run_name: str, extra_args_str: str) -> None:
    ssh_host = SPARKS[nid]["ssh"]
    cmd = (
        f"set -e\n"
        f"R_DIR=$(eval echo {REMOTE_DIR})\n"
        f"mkdir -p \"$R_DIR/runs/{run_name}/chains\"\n"
        f"nohup env PYTHONPATH=\"$R_DIR/pofl/src\" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 "
        f"{REMOTE_PY_BIN} \"$R_DIR/pofl/scripts/run_node.py\" "
        f"--config \"$R_DIR/configs/{nid}.yaml\" "
        f"--node-id {nid} "
        f"--keys-dir \"$R_DIR/keys\" "
        f"--data \"$R_DIR/data/shard_{nid}.npz\" "
        f"--canary-data \"$R_DIR/data/canary.npz\" "
        f"--model medcnn --num-classes 9 --device cuda "
        f"--storage-dir \"$R_DIR/runs/{run_name}/chains\" "
        f"--event-log \"$R_DIR/runs/{run_name}/events_{nid}.jsonl\" "
        f"{extra_args_str} "
        f"> \"$R_DIR/runs/{run_name}/node_{nid}.log\" 2>&1 < /dev/null &\n"
        f"PID=$!\n"
        f"echo \"$PID\" > \"$R_DIR/runs/{run_name}/node_{nid}.pid\"\n"
        f"sleep 0.3; kill -0 \"$PID\" && ps -p \"$PID\" -o pid=,args=\n"
    )
    out = ssh_run(ssh_host, cmd, timeout=45).stdout
    print(f"[{run_name}] started {nid}: {out.strip()}")


def _wait_remote_exit(run_name: str, max_wait_s: int = 120) -> None:
    deadline = time.monotonic() + max_wait_s
    run_tag = f"runs/{run_name}/chains"
    while time.monotonic() < deadline:
        def _chk(nid, info):
            script = (
                f"R_DIR=$(eval echo {REMOTE_DIR})\n"
                f"PID_FILE=\"$R_DIR/runs/{run_name}/node_{nid}.pid\"\n"
                f"[ -f \"$PID_FILE\" ] || exit 0\n"
                f"PID=$(tr -d '[:space:]' < \"$PID_FILE\")\n"
                f"case \"$PID\" in ''|*[!0-9]*) exit 0 ;; esac\n"
                f"ARGS=$(ps -p \"$PID\" -o args= 2>/dev/null || true)\n"
                f"case \"$ARGS\" in *\"$R_DIR/pofl/scripts/run_node.py\"*\"--node-id {nid}\"*\"$R_DIR/{run_tag}\"*) echo ALIVE ;; esac\n"
            )
            r = ssh_run(info["ssh"], script, timeout=45, check=False)
            return "ALIVE" in r.stdout
        res_map = _spark_map(_chk)
        alive = [nid for nid, flag in res_map.items() if flag]
        if not alive:
            return
        time.sleep(2.0)
    print(f"[{run_name}] warning: killing lingering remote nodes")
    kill_all_remote_nodes(run_name)


def _require_nonempty_file(path: Path, label: str) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty required artifact ({label}): {path}")


def _collect_artifacts(run_name: str,
                       expected_nodes: tuple[str, ...] = EXPECTED_NODES) -> tuple[Path, Path, Path]:
    _assert_not_protected(OUTPUT_DIR, "cluster output directory")
    dest = _assert_not_protected(
        OUTPUT_DIR / "cluster_logs" / run_name,
        f"{run_name} collected cluster logs",
    )
    chains_dir = dest / "chains"
    events_dir = dest / "events"
    logs_dir = dest / "logs"

    # Verify required local workstation & registry inputs BEFORE destructive cleanup
    ws_run = CLUSTER_DIR / "runs" / run_name
    ws_chain = ws_run / "chains" / "workstation.jsonl"
    ws_ev = ws_run / "events_workstation.jsonl"
    pub_src = CLUSTER_DIR / "keys" / "pubkeys.json"
    _require_nonempty_file(ws_chain, f"{run_name} workstation chain")
    _require_nonempty_file(ws_ev, f"{run_name} workstation events")
    _require_nonempty_file(pub_src, f"{run_name} public key registry")

    for d in (chains_dir, events_dir, logs_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ws_chain, chains_dir / "workstation.jsonl")
    shutil.copy2(ws_ev, events_dir / "events_workstation.jsonl")
    ws_log = CLUSTER_DIR / "logs" / f"{run_name}_workstation.log"
    if ws_log.exists():
        shutil.copy2(ws_log, logs_dir / "node_workstation.log")

    # Pull from each spark in parallel
    def _pull(nid, info):
        ssh_host = info["ssh"]
        scp_get(ssh_host, f"{REMOTE_DIR}/runs/{run_name}/chains/{nid}.jsonl",
                chains_dir / f"{nid}.jsonl", timeout=60)
        scp_get(ssh_host, f"{REMOTE_DIR}/runs/{run_name}/events_{nid}.jsonl",
                events_dir / f"events_{nid}.jsonl", timeout=60)
        scp_get(ssh_host, f"{REMOTE_DIR}/runs/{run_name}/node_{nid}.log",
                logs_dir / f"node_{nid}.log", timeout=60)

    _spark_map(_pull)
    shutil.copy2(pub_src, dest / "pubkeys.json")
    for nid in expected_nodes:
        _require_nonempty_file(chains_dir / f"{nid}.jsonl", f"{run_name}/{nid} chain")
        _require_nonempty_file(events_dir / f"events_{nid}.jsonl", f"{run_name}/{nid} events")
    return chains_dir, events_dir, logs_dir


def validate_e6_analysis(e6_out: dict, expected_nodes: tuple[str, ...] = EXPECTED_NODES) -> None:
    exp_set = set(expected_nodes)
    heights = e6_out.get("heights") or {}
    hashes = e6_out.get("final_hashes") or {}
    assert set(heights.keys()) == exp_set, f"E6 node mismatch: {sorted(heights)} != {sorted(exp_set)}"
    assert all(isinstance(h, int) and h > 0 for h in heights.values()), heights
    assert set(hashes.keys()) == exp_set, f"E6 final_hashes mismatch: {sorted(hashes)} != {sorted(exp_set)}"
    assert all(isinstance(v, str) and bool(v) for v in hashes.values()), hashes
    assert e6_out["consistent_prefix"] is True, e6_out
    assert e6_out["canonical_body_equal"] is True, e6_out
    assert e6_out["bootstrap_data_txs"] == 0, e6_out
    assert e6_out["identical_all_heights"] is True, e6_out
    assert len(set(hashes.values())) == 1, hashes
    assert e6_out["double_included_txs"] == 0, e6_out
    assert e6_out["unique_data_txs"] == 400, f"Expected 400 DATA txs, got {e6_out['unique_data_txs']}"
    client_lat = e6_out.get("client_observed_confirm_latency_s")
    assert isinstance(client_lat, dict) and client_lat.get("matched_txs") == e6_out["unique_data_txs"] and client_lat.get("mean") is not None, e6_out
    if "workstation" in exp_set:
        assert e6_out.get("workstation_window_span_s") is not None and e6_out["workstation_window_span_s"] > 0, e6_out
        if "spark-1" in exp_set:
            assert e6_out.get("workstation_vs_spark1_min_finalization_offset_s") is not None, e6_out
    if "event_log_nodes" in e6_out:
        assert set(e6_out["event_log_nodes"]) == exp_set, f"E6 event log mismatch: {e6_out['event_log_nodes']}"
    assert e6_out["credit_txs_valid_attested"] == e6_out["credit_txs_total"] >= 16, e6_out
    assert e6_out["model_updates_linked_to_credits"] == e6_out["model_update_txs_total"] >= 16, e6_out
    assert e6_out["challenge_diversity"]["roots_with_multiple_distinct_subsets"] > 0, e6_out
    assert e6_out["two_phase_blocks_verified"] == e6_out["two_phase_blocks_total"] > 0, e6_out


def validate_e7_analysis(e7_out: dict, expected_nodes: tuple[str, ...] = EXPECTED_NODES) -> None:
    exp_set = set(expected_nodes)
    fheights = e7_out.get("final_heights") or {}
    fhashes = e7_out.get("final_hashes") or {}
    assert set(fheights.keys()) == exp_set, f"E7 node mismatch: {sorted(fheights)} != {sorted(exp_set)}"
    assert all(isinstance(h, int) and h > 0 for h in fheights.values()), fheights
    assert set(fhashes.keys()) == exp_set, f"E7 final_hashes mismatch: {sorted(fhashes)} != {sorted(exp_set)}"
    assert all(isinstance(v, str) and bool(v) for v in fhashes.values()), fhashes
    e7_rec = e7_out["recovery"]
    assert e7_rec.get("spark1_finalized_height_at_restart") is not None, e7_rec
    assert e7_rec["reloaded_height_on_restart"] is not None, e7_rec
    assert e7_rec["caught_up"] is True, e7_rec
    assert e7_rec["caught_up_height"] >= e7_rec["catchup_target_height"], e7_rec
    assert e7_rec.get("target_all_certs_include_spark3", e7_rec.get("h17_all_certs_include_spark3")) is True, e7_rec
    assert e7_out["identical_all_heights"] is True, e7_out
    assert len(set(fhashes.values())) == 1, fhashes
    if "event_log_nodes" in e7_out:
        assert set(e7_out["event_log_nodes"]) == exp_set, f"E7 event log mismatch: {e7_out['event_log_nodes']}"
    fin_ph = e7_out.get("finalization_phases")
    assert fin_ph is not None and fin_ph.get("restarted_at_finalized_height") is not None and fin_ph["after_recovery"]["blocks"] > 0, fin_ph
    assert e7_out["phases"]["after_recovery"]["blocks"] > 0, e7_out
    assert e7_out["unique_data_txs"] >= 250, f"Expected >=250 DATA txs, got {e7_out['unique_data_txs']}"
    assert e7_out["consistent_prefix"] is True, e7_out
    assert e7_out["canonical_body_equal"] is True, e7_out
    assert e7_out["bootstrap_data_txs"] == 0, e7_out
    assert e7_out["double_included_txs"] == 0, e7_out
    assert e7_out["credit_txs_valid_attested"] == e7_out["credit_txs_total"] > 0, e7_out
    assert e7_out["model_updates_linked_to_credits"] == e7_out["model_update_txs_total"] > 0, e7_out
    assert e7_out["challenge_diversity"]["roots_with_multiple_distinct_subsets"] > 0, e7_out
    assert e7_out["two_phase_blocks_verified"] == e7_out["two_phase_blocks_total"] > 0, e7_out


# ========================================================================= #
# Phase 3: E6 (Bench + Alloc + Real 4-Node FL Consensus)
# ========================================================================= #
def phase_e6(skip_bench_alloc: bool = False) -> None:
    print("=== PHASE: E6 ===")
    _assert_not_protected(CLUSTER_DIR, "cluster work directory")
    _assert_not_protected(OUTPUT_DIR, "cluster output directory")
    _assert_no_active_runs(exclude_run="e6")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = _require_fresh_probe()
    tol = probe["cross_arch_replay"]["chosen_verify_tolerance"]
    use_tun = probe["use_reverse_tunnels"]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    env["POFL_RESULTS_DIR"] = str(OUTPUT_DIR.resolve())

    if not skip_bench_alloc:
        src_npz = str(_find_pathmnist())
        src_sha = _sha256_file(Path(src_npz))
        def _ensure_remote_pathmnist(nid, info):
            chk = ssh_run(
                info["ssh"],
                f"test -f {REMOTE_DIR}/data/pathmnist.npz && echo HAS_PATHMNIST || echo NEED_PATHMNIST",
                timeout=45,
                check=False,
            ).stdout
            if "HAS_PATHMNIST" not in chk:
                ssh_run(info["ssh"], f"mkdir -p {REMOTE_DIR}/data", timeout=45)
                scp_put(Path(src_npz), info["ssh"], f"{REMOTE_DIR}/data/pathmnist.npz", timeout=180)
                v = ssh_run(info["ssh"], f"sha256sum {REMOTE_DIR}/data/pathmnist.npz", timeout=45).stdout
                assert src_sha in v, f"Remote pathmnist checksum mismatch on {nid}"
        _spark_map(_ensure_remote_pathmnist)
        taus: dict[str, dict] = {}
        def _bench_spark(nid, info):
            out = ssh_run(
                info["ssh"],
                f"PYTHONPATH={REMOTE_DIR}/pofl/src {REMOTE_PY_BIN} {REMOTE_DIR}/pofl/experiments/e6_cluster.py "
                f"--role bench --node-id {nid} --data {REMOTE_DIR}/data/pathmnist.npz "
                f"--model medcnn --seconds 10 --device cuda",
                timeout=60,
            ).stdout
            return json.loads(out.strip().splitlines()[-1])

        with ThreadPoolExecutor(max_workers=4) as ex:
            ws_fut = ex.submit(
                subprocess.run,
                [WORKSTATION_PY, str(POFL_ROOT / "experiments" / "e6_cluster.py"),
                 "--role", "bench", "--node-id", "workstation",
                 "--data", src_npz, "--model", "medcnn", "--seconds", "10", "--device", "cpu"],
                cwd=str(POFL_ROOT), env=env, capture_output=True, text=True, check=True,
            )
            spark_futs = {nid: ex.submit(_bench_spark, nid, info) for nid, info in SPARKS.items()}
            taus["workstation"] = json.loads(ws_fut.result().stdout.strip().splitlines()[-1])
            for nid, fut in spark_futs.items():
                taus[nid] = fut.result()
        taus_map = {k: v["samples_per_s"] for k, v in taus.items()}
        taus_file = OUTPUT_DIR / "e6_taus.json"
        taus_file.write_text(json.dumps({"nodes": taus, "taus": taus_map}, indent=2),
                             encoding="utf-8")
        plain_taus = CLUSTER_DIR / "e6_taus_plain.json"
        plain_taus.write_text(json.dumps(taus_map, indent=2), encoding="utf-8")
        _spark_map(lambda nid, info: scp_put(plain_taus, info["ssh"], f"{REMOTE_DIR}/e6_taus_plain.json", timeout=60))
        print("[e6] measured taus (samples/s):", {k: round(v, 1) for k, v in taus_map.items()})

        # 2. Alloc iso-work comparison (gamma=0.0 vs gamma=0.5, parallel across hosts)
        alloc_results: dict[str, dict] = {}
        for gamma in (0.0, 0.5):
            gkey = f"gamma_{str(gamma).replace('.', '_')}"
            alloc_results[gkey] = {}
            def _alloc_spark(nid, info, gm=gamma):
                out = ssh_run(
                    info["ssh"],
                    f"PYTHONPATH={REMOTE_DIR}/pofl/src {REMOTE_PY_BIN} {REMOTE_DIR}/pofl/experiments/e6_cluster.py "
                    f"--role alloc --node-id {nid} --data {REMOTE_DIR}/data/pathmnist.npz "
                    f"--taus {REMOTE_DIR}/e6_taus_plain.json --m0 8 --gamma {gm} "
                    f"--model medcnn --device cuda",
                    timeout=120,
                ).stdout
                return json.loads(out.strip().splitlines()[-1])

            with ThreadPoolExecutor(max_workers=4) as ex:
                ws_fut = ex.submit(
                    subprocess.run,
                    [WORKSTATION_PY, str(POFL_ROOT / "experiments" / "e6_cluster.py"),
                     "--role", "alloc", "--node-id", "workstation", "--data", src_npz,
                     "--taus", str(plain_taus), "--m0", "8", "--gamma", str(gamma),
                     "--model", "medcnn", "--device", "cpu"],
                    cwd=str(POFL_ROOT), env=env, capture_output=True, text=True, check=True,
                )
                sf = {nid: ex.submit(_alloc_spark, nid, info) for nid, info in SPARKS.items()}
                alloc_results[gkey]["workstation"] = json.loads(ws_fut.result().stdout.strip().splitlines()[-1])
                for nid, fut in sf.items():
                    alloc_results[gkey][nid] = fut.result()
            max_t = max(v["work_time_s"] for v in alloc_results[gkey].values())
            times_str = {k: round(v["work_time_s"], 2) for k, v in alloc_results[gkey].items()}
            print(f"[e6-alloc] {gkey}: round_wall_max={max_t:.2f}s times={times_str}")
        (OUTPUT_DIR / "e6_cluster_alloc.json").write_text(
            json.dumps({"taus": taus_map, "alloc_runs": alloc_results}, indent=2),
            encoding="utf-8",
        )

    # 3. Refuse overlapping other runs, then clean ONLY E6 run dirs & launch 4 real P2P FL validator nodes
    _assert_no_active_runs(exclude_run="e6")
    kill_all_remote_nodes("e6")
    e6_local = CLUSTER_DIR / "runs" / "e6"
    if e6_local.exists():
        shutil.rmtree(e6_local)
    (e6_local / "chains").mkdir(parents=True, exist_ok=True)
    _spark_map(lambda nid, info: ssh_run(
        info["ssh"], f"rm -rf {REMOTE_DIR}/runs/e6 && mkdir -p {REMOTE_DIR}/runs/e6/chains", timeout=45))

    with reverse_tunnels(use_tun):
        remote_flags = (
            f"--fl-credits 6 --fl-interval 10 --fl-steps 32 --fl-checkpoint-every 4 "
            f"--canary-every-segments 2 --verify-tolerance {tol} --run-seconds 135"
        )
        _spark_map(lambda nid, _info: _start_spark_node(nid, "e6", remote_flags))
        ws_proc = _start_workstation_node(
            "e6",
            ["--fl-credits", "6", "--fl-interval", "10",
             "--fl-steps", "32", "--fl-checkpoint-every", "4",
             "--canary-every-segments", "2",
             "--verify-tolerance", str(tol), "--run-seconds", "130"],
            CLUSTER_DIR / "logs" / "e6_workstation.log",
        )

        time.sleep(5.0)
        _wait_local_port(P2P_PORT, timeout_s=45.0)
        time.sleep(5.0)
        submits_file = e6_local / "submits.jsonl"
        print("[e6] submitting 400 DATA txs...")
        subprocess.run(
            [WORKSTATION_PY, str(POFL_ROOT / "experiments" / "e6_cluster.py"),
             "--role", "submit", "--host", "127.0.0.1", "--port", str(P2P_PORT),
             "--n", "400", "--interval", "0.15", "--out-submits", str(submits_file)],
            cwd=str(POFL_ROOT), env=env, check=True,
        )
        ws_proc.wait(timeout=160)
        _wait_remote_exit("e6", max_wait_s=60)

    # Record optional SSH UTC probe delta ONLY into gitignored cluster workdir (never mutate locked E6 JSON)
    s1_utc_r = ssh_run(SPARKS["spark-1"]["ssh"], "date -u +%s.%N", timeout=45, check=False)
    ssh_utc_delta_s = None
    if s1_utc_r.returncode == 0 and s1_utc_r.stdout.strip():
        ssh_utc_delta_s = round(time.time() - float(s1_utc_r.stdout.strip()), 3)
        print(f"[e6] observed ssh_utc_probe_delta_s={ssh_utc_delta_s}")
        (CLUSTER_DIR / "runs" / "e6" / "ssh_clock_probe.json").write_text(
            json.dumps({"ssh_utc_probe_delta_s": ssh_utc_delta_s}, indent=2),
            encoding="utf-8",
        )

    chains_dir, events_dir, _ = _collect_artifacts("e6")
    subprocess.run(
        [WORKSTATION_PY, str(POFL_ROOT / "experiments" / "e6_cluster.py"),
         "--role", "analyze",
         "--chains-dir", str(chains_dir),
         "--events-dir", str(events_dir),
         "--submits-file", str(submits_file),
         "--pubkeys-file", str(CLUSTER_DIR / "keys" / "pubkeys.json"),
         "--expected-nodes", ",".join(EXPECTED_NODES),
         "--output-name", "e6_cluster_real_fl"],
        cwd=str(POFL_ROOT), env=env, check=True,
    )
    e6_path = OUTPUT_DIR / "e6_cluster_real_fl.json"
    e6_payload = json.loads(e6_path.read_text(encoding="utf-8"))
    e6_out = e6_payload["analysis"]
    validate_e6_analysis(e6_out)
    print("[e6] ALL E6 VERIFICATION GATES PASSED!")


# ========================================================================= #
# Phase 4: E7 (f=1 Crash Fault & Real FL Recovery)
# ========================================================================= #
def phase_e7() -> None:
    print("=== PHASE: E7 ===")
    _assert_not_protected(CLUSTER_DIR, "cluster work directory")
    _assert_not_protected(OUTPUT_DIR, "cluster output directory")
    _assert_no_active_runs(exclude_run="e7")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = _require_fresh_probe()
    tol = probe["cross_arch_replay"]["chosen_verify_tolerance"]
    use_tun = probe["use_reverse_tunnels"]
    s3_ssh = SPARKS["spark-3"]["ssh"]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    env["POFL_RESULTS_DIR"] = str(OUTPUT_DIR.resolve())

    _assert_no_active_runs(exclude_run="e7")
    kill_all_remote_nodes("e7")
    e7_local = CLUSTER_DIR / "runs" / "e7"
    if e7_local.exists():
        shutil.rmtree(e7_local)
    (e7_local / "chains").mkdir(parents=True, exist_ok=True)
    _spark_map(lambda nid, info: ssh_run(
        info["ssh"], f"rm -rf {REMOTE_DIR}/runs/e7 && mkdir -p {REMOTE_DIR}/runs/e7/chains", timeout=45))

    sub_proc = None
    with reverse_tunnels(use_tun):
        remote_flags = (
            f"--fl-credits 10 --fl-interval 12 --fl-steps 32 --fl-checkpoint-every 4 "
            f"--canary-every-segments 2 --verify-tolerance {tol} --run-seconds 210"
        )
        _spark_map(lambda nid, _info: _start_spark_node(nid, "e7", remote_flags))
        ws_proc = _start_workstation_node(
            "e7",
            ["--fl-credits", "10", "--fl-interval", "12",
             "--fl-steps", "32", "--fl-checkpoint-every", "4",
             "--canary-every-segments", "2",
             "--verify-tolerance", str(tol), "--run-seconds", "215"],
            CLUSTER_DIR / "logs" / "e7_workstation.log",
        )
        t_ws_start = time.monotonic()

        time.sleep(3.0)
        _wait_local_port(P2P_PORT, timeout_s=45.0)
        time.sleep(7.0)
        sub_log = open(CLUSTER_DIR / "logs" / "e7_submit.log", "w", encoding="utf-8")
        sub_proc = subprocess.Popen(
            [WORKSTATION_PY, str(POFL_ROOT / "experiments" / "e6_cluster.py"),
             "--role", "submit", "--host", "127.0.0.1", "--port", str(P2P_PORT),
             "--n", "300", "--interval", "0.50",
             "--out-submits", str(e7_local / "submits.jsonl")],
            cwd=str(POFL_ROOT), env=env, stdout=sub_log, stderr=subprocess.STDOUT,
        )
        print("[e7] steady DATA tx stream running; triggering SIGKILL SSH at t=42s...")
        time.sleep(max(1.0, 42.0 - (time.monotonic() - t_ws_start)))

        kill_info = _stop_remote_node("spark-3", SPARKS["spark-3"], "e7", require_running=True)
        kill_epoch = kill_info["kill_epoch"]
        kill_utc = kill_info["kill_utc"]
        print(f"[e7] SIGKILL spark-3 pid={kill_info['killed_pid']} exited at {kill_utc} (waiting 45s before restart SSH)")

        time.sleep(45.0)
        rem_secs = max(60, int(208.0 - (time.monotonic() - t_ws_start)))
        restart_flags = (
            f"--fl-credits 3 --fl-round-offset 20 --fl-interval 10 --fl-steps 32 "
            f"--fl-checkpoint-every 4 --canary-every-segments 2 "
            f"--verify-tolerance {tol} --run-seconds {rem_secs}"
        )
        cmd_restart = (
            f"set -e\n"
            f"R_DIR=$(eval echo {REMOTE_DIR})\n"
            f"cp \"$R_DIR/runs/e7/node_spark-3.log\" \"$R_DIR/runs/e7/node_spark-3.precrash.log\" 2>/dev/null || true\n"
            f"date -u +'RESTART_EPOCH=%s.%N'\n"
            f"nohup env PYTHONPATH=\"$R_DIR/pofl/src\" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 "
            f"{REMOTE_PY_BIN} \"$R_DIR/pofl/scripts/run_node.py\" "
            f"--config \"$R_DIR/configs/spark-3.yaml\" --node-id spark-3 "
            f"--keys-dir \"$R_DIR/keys\" "
            f"--data \"$R_DIR/data/shard_spark-3.npz\" "
            f"--canary-data \"$R_DIR/data/canary.npz\" "
            f"--model medcnn --num-classes 9 --device cuda "
            f"--storage-dir \"$R_DIR/runs/e7/chains\" "
            f"--event-log \"$R_DIR/runs/e7/events_spark-3.jsonl\" "
            f"{restart_flags} "
            f">> \"$R_DIR/runs/e7/node_spark-3.log\" 2>&1 < /dev/null &\n"
            f"PID=$!\n"
            f"echo \"$PID\" > \"$R_DIR/runs/e7/node_spark-3.pid\"\n"
            f"sleep 0.3; kill -0 \"$PID\" && ps -p \"$PID\" -o pid=,args=\n"
        )
        out_r = ssh_run(s3_ssh, cmd_restart, timeout=45).stdout
        r_epoch_line = next(l for l in out_r.splitlines() if "RESTART_EPOCH=" in l)
        restart_epoch = float(r_epoch_line.split("RESTART_EPOCH=", 1)[1].strip())
        restart_utc = datetime.fromtimestamp(restart_epoch, tz=timezone.utc).isoformat()
        print(f"[e7] restarted spark-3 at {restart_utc}: {out_r.strip().splitlines()[-1]}")

        sub_proc.wait(timeout=180)
        sub_log.close()
        if sub_proc.returncode != 0:
            raise RuntimeError(
                f"e7 submitter failed rc={sub_proc.returncode}: "
                + (CLUSTER_DIR / "logs" / "e7_submit.log").read_text(encoding="utf-8")
            )
        ws_proc.wait(timeout=210)
        _wait_remote_exit("e7", max_wait_s=90)

    chains_dir, events_dir, logs_dir = _collect_artifacts("e7")
    meta_file = OUTPUT_DIR / "cluster_logs" / "e7" / "e7_meta.json"
    meta_file.write_text(json.dumps({
        "kill_epoch": kill_epoch,
        "kill_ts_utc": kill_utc,
        "restart_epoch": restart_epoch,
        "restart_ts_utc": restart_utc,
    }, indent=2), encoding="utf-8")

    subprocess.run(
        [WORKSTATION_PY, str(POFL_ROOT / "experiments" / "e7_faults_analyze.py"),
         "--chains-dir", str(chains_dir),
         "--events-dir", str(events_dir),
         "--meta-json", str(meta_file),
         "--pubkeys-file", str(CLUSTER_DIR / "keys" / "pubkeys.json"),
         "--expected-nodes", ",".join(EXPECTED_NODES),
         "--output-name", "e7_faults_real_fl"],
        cwd=str(POFL_ROOT), env=env, check=True,
    )
    e7_out = json.loads((OUTPUT_DIR / "e7_faults_real_fl.json").read_text(encoding="utf-8"))["analysis"]
    validate_e7_analysis(e7_out)
    print("[e7] ALL E7 VERIFICATION GATES PASSED!")


def main():
    global CLUSTER_DIR, OUTPUT_DIR, REMOTE_DIR, REMOTE_PY_BIN, SPARKS, CX7_LINKS, _WS_LAN_OVERRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=["deploy", "probe", "e6", "e7", "all"])
    ap.add_argument("--skip-bench-alloc", action="store_true")
    ap.add_argument("--config", type=Path, default=None,
                    help="Cluster topology YAML (default: pofl/configs/cluster_spark.yaml)")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_CLUSTER_DIR,
                    help="Local cluster staging directory (default: pofl/cluster_live)")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                    help="Cluster result output directory (default: pofl/results/live_cluster)")
    ap.add_argument("--remote-dir", default=None,
                    help="Remote Spark deployment root (default: ~/pofl-deploy)")
    ap.add_argument("--remote-py", default=None,
                    help="Remote Spark Python executable (default: <remote-dir>/.sparkvenv/bin/python)")
    ap.add_argument("--print-targets", action="store_true",
                    help="Print deployable '<ssh_target> <node_id>' lines from --config/env and exit")
    args = ap.parse_args()
    cfg_p = (args.config if args.config.is_absolute() else (POFL_ROOT / args.config)) if args.config is not None else None
    if args.print_targets:
        for tgt, nid in format_deploy_targets(cfg_p):
            print(f"{tgt} {nid}")
        return
    CLUSTER_DIR = _assert_not_protected(
        args.work_dir if args.work_dir.is_absolute() else (POFL_ROOT / args.work_dir),
        "cluster work directory",
    )
    OUTPUT_DIR = _assert_not_protected(
        args.output_dir if args.output_dir.is_absolute() else (POFL_ROOT / args.output_dir),
        "cluster output directory",
    )
    if args.remote_dir:
        REMOTE_DIR = args.remote_dir
        REMOTE_PY_BIN = args.remote_py or f"{REMOTE_DIR}/.sparkvenv/bin/python"
    elif args.remote_py:
        REMOTE_PY_BIN = args.remote_py
    if cfg_p is not None:
        SPARKS, CX7_LINKS, _WS_LAN_OVERRIDE = resolve_spark_targets(cfg_p)
    if args.phase in ("deploy", "all"):
        phase_deploy()
    if args.phase in ("probe", "all"):
        phase_probe()
    if args.phase in ("e6", "all"):
        phase_e6(skip_bench_alloc=args.skip_bench_alloc)
    if args.phase in ("e7", "all"):
        phase_e7()


if __name__ == "__main__":
    main()
