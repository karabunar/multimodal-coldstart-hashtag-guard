import os
import time

import psutil
import torch


def measure(fn, n_warmup=3, n_runs=20) -> dict:
    """Mean latency in ms, peak GPU MB (0 without CUDA), and process RSS in MB."""
    for _ in range(n_warmup):
        fn()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n_runs * 1000
    return {"ms": ms, "gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 2**20}
