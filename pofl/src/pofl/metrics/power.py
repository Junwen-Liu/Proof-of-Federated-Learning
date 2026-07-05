"""Energy & resource measurement.

Measurement hierarchy (best available wins, provenance is always recorded):
1. CPU/DRAM: Intel RAPL hardware counters (/sys/class/powercap/intel-rapl*).
2. GPU: NVML power.draw polling integrated over time (pynvml).
3. Fallback CPU model (proposal Eq.3, Wattch-style): P = kappa * P_max * util,
   energy integrated from per-process CPU time.
4. Fallback DRAM model (proposal Eq.5-7, TEEC-style): E = P_per_GB * resident_GB * t.

All energies in joules; provenance recorded as 'rapl', 'nvml', or 'model'.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from dataclasses import dataclass, field

import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML = True
except Exception:
    _NVML = False

_RAPL_GLOB = "/sys/class/powercap/intel-rapl:*/energy_uj"

# Model constants (documented in the report; used only when counters absent)
CPU_P_MAX_W = 253.0          # i9-13900K PL2; scaled by utilization share
CPU_KAPPA = 0.7              # activity factor (Wattch-style dynamic fraction)
DRAM_P_PER_GB_W = 0.375      # ~3 W per 8 GB DIMM, TEEC-style linear model


def _read_rapl() -> dict[str, int]:
    out = {}
    for path in glob.glob(_RAPL_GLOB):
        try:
            with open(path) as f:
                out[path] = int(f.read().strip())
        except OSError:
            pass
    return out


def rapl_available() -> bool:
    return bool(_read_rapl())


@dataclass
class EnergyReport:
    wall_time_s: float = 0.0
    cpu_time_s: float = 0.0
    cpu_energy_j: float = 0.0
    gpu_energy_j: float = 0.0
    dram_energy_j: float = 0.0
    peak_rss_mb: float = 0.0
    cpu_provenance: str = "model"
    gpu_provenance: str = "none"
    samples: int = 0

    @property
    def total_energy_j(self) -> float:
        return self.cpu_energy_j + self.gpu_energy_j + self.dram_energy_j

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["total_energy_j"] = self.total_energy_j
        return d


class EnergyMeter:
    """Context manager measuring wall time, CPU time, memory, and energy.

        with EnergyMeter() as m:
            work()
        print(m.report.to_dict())
    """

    def __init__(self, sample_interval: float = 0.1, gpu_index: int = 0):
        self.sample_interval = sample_interval
        self.gpu_index = gpu_index
        self.report = EnergyReport()
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu_j = 0.0
        self._peak_rss = 0.0
        self._samples = 0

    def _sampler(self):
        handle = None
        if _NVML:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            except Exception:
                handle = None
        last = time.monotonic()
        while not self._stop.wait(self.sample_interval):
            now = time.monotonic()
            dt, last = now - last, now
            self._samples += 1
            try:
                self._peak_rss = max(self._peak_rss,
                                     self._proc.memory_info().rss / 1e6)
            except psutil.Error:
                pass
            if handle is not None:
                try:
                    p_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                    self._gpu_j += (p_mw / 1000.0) * dt
                except Exception:
                    pass

    def __enter__(self) -> "EnergyMeter":
        self._t0 = time.monotonic()
        ct = self._proc.cpu_times()
        self._cpu0 = ct.user + ct.system
        self._rapl0 = _read_rapl()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sampler, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        r = self.report
        r.wall_time_s = time.monotonic() - self._t0
        ct = self._proc.cpu_times()
        r.cpu_time_s = (ct.user + ct.system) - self._cpu0
        r.peak_rss_mb = max(self._peak_rss,
                            self._proc.memory_info().rss / 1e6)
        r.samples = self._samples
        # CPU energy: RAPL if available, else utilization model (Eq. 3)
        rapl1 = _read_rapl()
        if self._rapl0 and rapl1:
            delta_uj = sum(max(0, rapl1[k] - self._rapl0.get(k, rapl1[k]))
                           for k in rapl1)
            r.cpu_energy_j = delta_uj / 1e6
            r.cpu_provenance = "rapl"
        else:
            ncores = psutil.cpu_count() or 1
            util_share = min(1.0, r.cpu_time_s / max(r.wall_time_s, 1e-9)
                             / ncores)
            r.cpu_energy_j = CPU_KAPPA * CPU_P_MAX_W * util_share * r.wall_time_s
            r.cpu_provenance = "model"
        # DRAM energy: linear-in-resident-set model (Eq. 5-7)
        r.dram_energy_j = DRAM_P_PER_GB_W * (r.peak_rss_mb / 1000.0) \
            * r.wall_time_s
        # GPU energy from NVML sampling
        r.gpu_energy_j = self._gpu_j
        r.gpu_provenance = "nvml" if (_NVML and self._samples) else "none"
        return False
