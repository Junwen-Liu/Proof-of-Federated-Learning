"""Experiment metric recording: proposal metrics ψ_t/ψ_cpu/ψ_mem, f(x), UWR."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from .power import EnergyMeter, EnergyReport


@dataclass
class PhaseRecord:
    name: str
    energy: dict
    extra: dict = field(default_factory=dict)


class ExperimentRecorder:
    """Collects per-phase EnergyReports plus arbitrary scalars; writes JSON."""

    def __init__(self, experiment: str, config: dict[str, Any],
                 out_dir: str = "results"):
        self.experiment = experiment
        self.config = config
        self.out_dir = out_dir
        self.phases: list[PhaseRecord] = []
        self.scalars: dict[str, Any] = {}
        self.started_at = time.time()

    def measure(self, phase_name: str, **extra):
        recorder = self

        class _Ctx:
            def __enter__(self):
                self.meter = EnergyMeter().__enter__()
                return self.meter

            def __exit__(self, *exc):
                self.meter.__exit__(*exc)
                recorder.phases.append(PhaseRecord(
                    phase_name, self.meter.report.to_dict(), extra))
                return False

        return _Ctx()

    def scalar(self, key: str, value: Any) -> None:
        self.scalars[key] = value

    def totals(self) -> dict:
        keys = ["wall_time_s", "cpu_time_s", "cpu_energy_j", "gpu_energy_j",
                "dram_energy_j", "total_energy_j"]
        return {k: sum(p.energy.get(k, 0.0) for p in self.phases)
                for k in keys}

    def save(self) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(
            self.out_dir,
            f"{self.experiment}_{int(self.started_at)}.json")
        with open(path, "w") as f:
            json.dump({
                "experiment": self.experiment,
                "config": self.config,
                "started_at": self.started_at,
                "phases": [{"name": p.name, "energy": p.energy,
                            "extra": p.extra} for p in self.phases],
                "scalars": self.scalars,
                "totals": self.totals(),
            }, f, indent=2)
        return path


# ------------------- proposal metrics (Eq. 2 & Eq. 8) ------------------- #
def psi_t(t: float, t_avg: float) -> float:
    """Time-efficiency: inversely proportional to own time, ∝ average time."""
    return t_avg / max(t, 1e-12)


def psi_energy(e: float, e_avg: float) -> float:
    return e_avg / max(e, 1e-12)


def weighted_f(psi_time: float, psi_cpu: float, psi_mem: float,
               alpha: float = 0.5, beta: float = 0.3, mu: float = 0.2) -> float:
    """Proposal Eq. 8: f(x) = α·ψ_t + β·ψ_CPU + µ·ψ_mem, α+β+µ=1."""
    assert abs(alpha + beta + mu - 1.0) < 1e-9
    return alpha * psi_time + beta * psi_cpu + mu * psi_mem


def useful_work_ratio(useful_energy_j: float, total_energy_j: float) -> float:
    """UWR (docs/BRAINSTORM.md §3.7): fraction of consensus-related energy
    spent on computation that improves the model. PoW ≈ 0, PoFL → 1."""
    if total_energy_j <= 0:
        return 0.0
    return min(1.0, useful_energy_j / total_energy_j)
