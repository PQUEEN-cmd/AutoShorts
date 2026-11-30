"""Resource profiles and optional NVIDIA telemetry, without importing GPU libraries."""
import subprocess
from dataclasses import dataclass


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
