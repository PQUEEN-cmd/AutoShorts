from autoshorts.performance import is_oom, parse_gpu_stats, profile


def test_profiles():
    assert profile("eco").variants == 1
    assert profile("balanced").llm_parallel == 1
    assert profile("maximum").llm_parallel == 4
    assert profile("unknown") == profile("balanced")


def test_parse_gpu_stats():
    assert parse_gpu_stats("0, NVIDIA RTX 4060, 8192, 4096, 50") == [
        {"index": 0, "name": "NVIDIA RTX 4060", "total_mib": 8192, "used_mib": 4096, "utilization": 50}
    ]
    assert parse_gpu_stats("invalid\n0, GPU, N/A, 10, 2") == []


def test_oom_detection():
    assert is_oom(RuntimeError("CUDA out of memory"))
    assert is_oom(MemoryError())
    assert not is_oom(RuntimeError("invalid CUDA driver"))
