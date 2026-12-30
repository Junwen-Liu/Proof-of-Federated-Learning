"""Energy & resource measurement.

Measurement hierarchy (provenance always recorded in EnergyReport):
1. CPU: Intel RAPL hardware counters (/sys/class/powercap/intel-rapl*) when
   exposed ('rapl'), else Wattch-style utilization model ('model'):
   P = kappa * P_max * util integrated from per-process CPU time.
2. GPU: NVML power.draw polling integrated over time ('nvml', else 'none').
3. DRAM: unconditionally estimated via linear-in-resident-set model
   (TEEC-style): E = DRAM_P_PER_GB_W * (peak_rss_mb / 1000.0) * wall_time_s.

All energies in joules; EnergyReport records cpu_provenance ('rapl' or
'model') and gpu_provenance ('nvml' or 'none').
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


def _resolve_gpu_index(gpu_index: int | None = None) -> int:
    if gpu_index is not None:
        return int(gpu_index)
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        first = vis.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


class EnergyMeter:
    """Context manager measuring wall time, CPU time, memory, and energy.

        with EnergyMeter() as m:
            work()
        print(m.report.to_dict())
    """

    def __init__(self, sample_interval: float = 0.02,
                 gpu_index: int | None = None,
                 measure_gpu: bool = True):
        self.sample_interval = sample_interval
        self.gpu_index = _resolve_gpu_index(gpu_index)
        self.measure_gpu = measure_gpu
        self.report = EnergyReport()
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu_j = 0.0
        self._peak_rss = 0.0
        self._samples = 0
        self._gpu_handle = None
        self._last_sample_t = 0.0
        self._last_power_w: float | None = None
        self._lock = threading.Lock()

    def _read_gpu_power_w(self) -> float | None:
        if self._gpu_handle is None:
            return None
        try:
            return pynvml.nvmlDeviceGetPowerUsage(self._gpu_handle) / 1000.0
        except Exception:
            return None

    def _sample_once(self) -> None:
        with self._lock:
            now = time.monotonic()
            dt = max(0.0, now - self._last_sample_t)
            self._last_sample_t = now
            self._samples += 1
            try:
                self._peak_rss = max(
                    self._peak_rss, self._proc.memory_info().rss / 1e6)
            except psutil.Error:
                pass
            p_w = self._read_gpu_power_w()
            if p_w is not None:
                prev_w = self._last_power_w if self._last_power_w is not None else p_w
                self._gpu_j += 0.5 * (prev_w + p_w) * dt
                self._last_power_w = p_w

    def _sampler(self):
        while not self._stop.wait(self.sample_interval):
            self._sample_once()

    def __enter__(self) -> "EnergyMeter":
        self._t0 = time.monotonic()
        ct = self._proc.cpu_times()
        self._cpu0 = ct.user + ct.system
        self._rapl0 = _read_rapl()
        if _NVML and self.measure_gpu:
            try:
                self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(
                    self.gpu_index)
            except Exception:
                self._gpu_handle = None
        else:
            self._gpu_handle = None
        self._last_sample_t = self._t0
        self._last_power_w = self._read_gpu_power_w()
        if self._last_power_w is not None:
            self._samples = 1
        self._stop.clear()
        self._thread = threading.Thread(target=self._sampler, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._sample_once()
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
        r.gpu_provenance = "nvml" if (self._gpu_handle is not None and self._samples) else "none"
        return False


def measure_gpu_idle_power(seconds: float = 1.0,
                           gpu_index: int | None = None) -> float:
    """Measure average GPU idle power draw in Watts via NVML (0.0 if absent)."""
    if not _NVML:
        return 0.0
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(
            _resolve_gpu_index(gpu_index))
    except Exception:
        return 0.0
    readings: list[float] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        try:
            readings.append(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
        except Exception:
            break
        time.sleep(0.05)
    return sum(readings) / len(readings) if readings else 0.0
