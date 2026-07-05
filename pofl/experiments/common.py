"""Shared experiment utilities: result IO, hardware snapshot, seeding."""
from __future__ import annotations

import json
import os
import platform
import time

import psutil

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def hardware_snapshot() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": psutil.cpu_count(),
        "mem_total_gb": round(psutil.virtual_memory().total / 1e9, 1),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        from pofl.metrics import rapl_available
        info["rapl"] = rapl_available()
    except ImportError:
        pass
    return info


def save_result(name: str, payload: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = {"experiment": name, "timestamp": time.time(),
               "hardware": hardware_snapshot(), **payload}
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[saved] {path}")
    return path


def load_result(name: str) -> dict:
    with open(os.path.join(RESULTS_DIR, f"{name}.json")) as f:
        return json.load(f)
