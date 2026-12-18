"""Resource helpers: peak RAM of the process tree, GPU memory, CPU limits, /dev/shm size."""
from __future__ import annotations

import logging
import math
import os
import shutil
import threading
import time

import psutil

log = logging.getLogger(__name__)


def fmt_bytes(n: float | None) -> str:
    if n is None or (isinstance(n, float) and not math.isfinite(n)):
        return "n/a"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


class PeakMemory:
    """Context manager sampling the memory (PSS) of this process + all its children (worker pools,
    DataLoader workers) in a background thread. ``peak_total`` is the max of the sum."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.peak_total = 0
        self.peak_main = 0
        self.t0 = None
        self.seconds = None
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _mem(p) -> int:
        """PSS (shared pages split between processes, so forked workers are not double counted); RSS fallback."""
        try:
            return p.memory_full_info().pss
        except (AttributeError, psutil.AccessDenied):
            return p.memory_info().rss

    def _sample(self):
        proc = psutil.Process()
        try:
            main = self._mem(proc)
            total = main
            for ch in proc.children(recursive=True):
                try:
                    total += self._mem(ch)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except psutil.Error:
            return
        self.peak_main = max(self.peak_main, main)
        self.peak_total = max(self.peak_total, total)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.t0 = time.perf_counter()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="peak-memory")
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._sample()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.seconds = time.perf_counter() - self.t0
        return False

    def summary(self) -> dict:
        return {"seconds": self.seconds, "peak_rss_total_bytes": self.peak_total,
                "peak_rss_main_bytes": self.peak_main}


def gpu_memory() -> dict:
    """Peak GPU memory of this process (torch allocator) + device totals."""
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    dev = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(dev)
    return {
        "gpu_name": torch.cuda.get_device_name(dev),
        "gpu_total_bytes": int(total),
        "gpu_max_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
        "gpu_max_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)),
    }


def available_cpus() -> int:
    """CPUs this process may really use: affinity mask and cgroup v2/v1 CPU quota (containers)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    quota = None
    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max") as f:
            q, p = f.read().split()[:2]
            if q != "max":
                quota = int(q) / int(p)
    except (OSError, ValueError):
        try:  # cgroup v1
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
                q = int(f.read())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
                p = int(f.read())
            if q > 0:
                quota = q / p
        except (OSError, ValueError):
            pass
    if quota is not None:
        n = min(n, max(1, int(quota)))
    return max(1, n)


def shm_bytes() -> int | None:
    try:
        return shutil.disk_usage("/dev/shm").total
    except OSError:
        return None


def auto_num_workers(requested, batch_bytes: int, prefetch_factor: int = 2, max_workers: int = 4) -> int:
    """Resolve ``num_workers``. ``auto`` = min(4, CPUs-1), reduced so that the batches in flight fit
    into /dev/shm (JupyterHub/Docker containers often have only 64 MB there)."""
    if requested not in (None, "auto"):
        return int(requested)
    n = min(max_workers, max(0, available_cpus() - 1))
    shm = shm_bytes()
    if n > 0 and shm is not None:
        # tensors of every in-flight batch live in shared memory; keep a 2x safety margin
        fits = int(shm // max(1, 2 * batch_bytes * prefetch_factor))
        if fits < n:
            log.warning("/dev/shm is %s: reducing DataLoader workers %d -> %d", fmt_bytes(shm), n, max(0, fits))
            n = max(0, fits)
    return n


def process_peak() -> dict:
    """Lifetime peak RSS of this process and of its largest finished child (Linux ru_maxrss, KB)."""
    import resource
    return {"peak_rss_main_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "peak_rss_largest_child_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
            "rss_now_bytes": psutil.Process().memory_info().rss}
