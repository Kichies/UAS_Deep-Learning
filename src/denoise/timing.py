"""CPU inference timing (batch 1, fixed input size, fixed thread count)."""
from __future__ import annotations

import copy
import platform
import time

import numpy as np
import torch
from torch import nn


def cpu_model_name() -> str:
    """CPU model string from /proc/cpuinfo, falling back to platform.processor()."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def cpu_inference_time(
    model: nn.Module,
    size: tuple[int, int] = (256, 256),
    threads: int = 4,
    warmup: int = 10,
    runs: int = 50,
) -> dict:
    """Median and p90 latency in ms of one forward pass, batch 1, under torch.inference_mode().

    Runs on a CPU copy of `model`; restores the previous torch thread count on exit.
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        net = copy.deepcopy(model).cpu().eval()
        x = torch.rand(1, 3, *size)
        times: list[float] = []
        with torch.inference_mode():
            for _ in range(warmup):
                net(x)
            for _ in range(runs):
                t0 = time.perf_counter()
                net(x)
                times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(previous)
    return {
        "median_ms": float(np.median(times)),
        "p90_ms": float(np.percentile(times, 90)),
        "threads": threads,
        "cpu": cpu_model_name(),
    }
