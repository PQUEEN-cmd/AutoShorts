"""Resource profiles and optional NVIDIA telemetry, without importing GPU libraries."""
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class Profile:
    whisper_compute: str
    llm_parallel: int
    candidates: int
    variants: int
    exclusive: bool


PROFILES = {
    "eco": Profile("int8", 1, 12, 1, True),
    "balanced": Profile("int8_float16", 1, 24, 2, True),
    "maximum": Profile("float16", 4, 36, 3, False),
}


def profile(name: str) -> Profile:
    return PROFILES.get(name, PROFILES["balanced"])


def is_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return isinstance(exc, MemoryError) or any(
        marker in message for marker in ("out of memory", "cuda_error_out_of_memory", "cublas_status_alloc_failed")
    )


def parse_gpu_stats(output: str) -> list[dict]:
    result = []
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 5:
            continue
        try:
            index, name, total, used, utilization = fields
            result.append({"index": int(index), "name": name, "total_mib": int(total),
                           "used_mib": int(used), "utilization": int(utilization)})
        except ValueError:
            continue
    return result


def gpu_stats() -> list[dict]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return parse_gpu_stats(result.stdout)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return []


class PeakUsage:
    """Sample the process tree's RSS and each visible GPU's device-wide memory."""
    def __init__(self, gpus, interval: float = 0.05):
        self.interval = interval
        self.process = psutil.Process()
        self.rss = 0
        self.cpu_seconds = 0.0
        self._cpu_previous = {}
        self._started_at = time.time()
        self.vram: dict[int, int] = {}
        self.monitor_gpu = bool(gpus)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample_rss(self):
        total = 0
        current = {}
        for proc in [self.process, *self.process.children(recursive=True)]:
            try:
                with proc.oneshot():
                    total += proc.memory_info().rss
                    times = proc.cpu_times()
                    key = (proc.pid, proc.create_time())
                used = times.user + times.system
                previous = self._cpu_previous.get(key, 0.0 if key[1] >= self._started_at else used)
                self.cpu_seconds += max(0.0, used - previous)
                current[key] = used
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self._cpu_previous = current
        self.rss = max(self.rss, total)

    def sample(self):
        next_gpu = 0.0
        while not self.stop.is_set():
            self.sample_rss()
            if self.monitor_gpu and time.monotonic() >= next_gpu:
                for gpu in gpu_stats():
                    i = gpu["index"]
                    self.vram[i] = max(self.vram.get(i, 0), gpu["used_mib"])
                next_gpu = time.monotonic() + 1
            self.stop.wait(self.interval)

    def measure(self, operation):
        self.sample_rss()
        self.thread.start()
        try:
            start = time.perf_counter()
            result = operation()
            seconds = time.perf_counter() - start
        finally:
            self.stop.set()
            self.thread.join()
        self.sample_rss()
        if sys.platform == "win32":
            peak_bytes = self.process.memory_info().peak_wset
        else:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_bytes = peak if sys.platform == "darwin" else peak * 1024
        return {"wall_s": seconds, "sampled_tree_cpu_s": round(self.cpu_seconds, 3), "sampled_peak_tree_rss_mib": round(self.rss / 2**20, 1),
                "process_lifetime_peak_rss_mib": round(peak_bytes / 2**20, 1),
                "peak_device_used_mib": self.vram or None, **result}
