"""Resource monitoring against the project's budget (GPU 8 GB, RAM 16 GB, 4 CPU cores).

When started with so101.sh the whole app runs in one systemd unit (cgroup) whose limits
are enforced by the kernel: MemoryMax=16G, CPUQuota=400%, CPUAffinity=0-3. GPU memory is
not a cgroup resource, so it is enforced in-process (PyTorch allocator cap) and measured
here with NVML for every process of the unit (CUDA and EGL rendering contexts).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import psutil

from .config import CPU_CORES, GPU_BUDGET_GB, RAM_BUDGET_GB

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # pragma: no cover - no NVIDIA driver
    pynvml, _NVML = None, None


def _cgroup_dir() -> Path | None:
    try:
        line = Path("/proc/self/cgroup").read_text().strip().splitlines()[0]
        rel = line.split("::", 1)[1]
        p = Path("/sys/fs/cgroup") / rel.lstrip("/")
        return p if (p / "memory.current").exists() else None
    except Exception:
        return None


CGROUP = _cgroup_dir()
IN_UNIT = CGROUP is not None and CGROUP.name.startswith("so101-lab")


def _read_int(p: Path) -> int | None:
    try:
        v = p.read_text().strip()
        return None if v == "max" else int(v)
    except Exception:
        return None


def our_pids() -> set[int]:
    if IN_UNIT:
        try:
            return {int(x) for x in (CGROUP / "cgroup.procs").read_text().split()}
        except Exception:
            pass
    me = psutil.Process()
    return {me.pid} | {c.pid for c in me.children(recursive=True)}


class Monitor:
    def __init__(self):
        self._last_cpu = None
        psutil.cpu_percent(percpu=True)

    def gpu(self, pids: set[int]) -> dict:
        if _NVML is None:
            return dict(available=False)
        mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML)
        util = pynvml.nvmlDeviceGetUtilizationRates(_NVML)
        used_ours = 0
        procs = []
        for fn in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
            try:
                for p in fn(_NVML):
                    if p.pid in pids and p.usedGpuMemory:
                        used_ours += p.usedGpuMemory
                        procs.append((p.pid, p.usedGpuMemory))
            except Exception:
                pass
        name = pynvml.nvmlDeviceGetName(_NVML)
        return dict(available=True, name=name if isinstance(name, str) else name.decode(),
                    total_gb=mem.total / 2**30, used_total_gb=mem.used / 2**30, used_ours_gb=used_ours / 2**30,
                    budget_gb=GPU_BUDGET_GB, util=util.gpu, n_procs=len({p for p, _ in procs}),
                    temp_c=pynvml.nvmlDeviceGetTemperature(_NVML, 0))

    def ram(self, pids: set[int]) -> dict:
        if IN_UNIT:
            cur = _read_int(CGROUP / "memory.current") or 0
            peak = _read_int(CGROUP / "memory.peak")
            limit = _read_int(CGROUP / "memory.max")
            return dict(used_gb=cur / 2**30, peak_gb=(peak or 0) / 2**30,
                        limit_gb=(limit / 2**30) if limit else None, budget_gb=RAM_BUDGET_GB, enforced=limit is not None)
        rss = 0
        for pid in pids:
            try:
                rss += psutil.Process(pid).memory_info().rss
            except Exception:
                pass
        return dict(used_gb=rss / 2**30, peak_gb=None, limit_gb=None, budget_gb=RAM_BUDGET_GB, enforced=False)

    def cpu(self) -> dict:
        per = psutil.cpu_percent(percpu=True)
        cores = {c: per[c] for c in CPU_CORES if c < len(per)}
        out = dict(cores=cores, allowed=CPU_CORES, quota_pct=None, used_pct=None)
        try:
            out["affinity"] = sorted(os.sched_getaffinity(0))
        except Exception:
            out["affinity"] = None
        if IN_UNIT:
            q = (CGROUP / "cpu.max").read_text().split()
            if q[0] != "max":
                out["quota_pct"] = 100.0 * int(q[0]) / int(q[1])
            usage = None
            for line in (CGROUP / "cpu.stat").read_text().splitlines():
                if line.startswith("usage_usec"):
                    usage = int(line.split()[1])
            now = time.time()
            if usage is not None and self._last_cpu is not None:
                du, dt = usage - self._last_cpu[0], now - self._last_cpu[1]
                out["used_pct"] = 100.0 * du / 1e6 / max(dt, 1e-3)
            if usage is not None:
                self._last_cpu = (usage, now)
        return out

    def snapshot(self) -> dict:
        pids = our_pids()
        return dict(time=time.time(), in_unit=IN_UNIT, unit=CGROUP.name if CGROUP else None,
                    gpu=self.gpu(pids), ram=self.ram(pids), cpu=self.cpu(), n_procs=len(pids))
