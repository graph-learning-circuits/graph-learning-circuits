"""Measure process memory and PyTorch CUDA allocations."""

import os
from itertools import chain
from pathlib import Path

import torch
from torch import nn


def _cuda_devices(model: nn.Module) -> set[torch.device]:
    return {
        tensor.device
        for tensor in chain(model.parameters(), model.buffers())
        if tensor.device.type == "cuda"
    }


def reset_cuda_peak_memory_stats(model: nn.Module) -> None:
    for device in _cuda_devices(model):
        torch.cuda.reset_peak_memory_stats(device)


def cuda_telemetry_snapshot(model: nn.Module) -> dict[str, float]:
    snapshot = {}
    for device in _cuda_devices(model):
        torch.cuda.synchronize(device)
        for label, measure in (
            ("alloc_gib", torch.cuda.memory_allocated),
            ("reserved_gib", torch.cuda.memory_reserved),
            ("peak_alloc_gib", torch.cuda.max_memory_allocated),
            ("peak_reserved_gib", torch.cuda.max_memory_reserved),
        ):
            snapshot[f"{device}/{label}"] = measure(device) / 1024**3
    return snapshot


def host_telemetry_snapshot() -> dict[str, float]:
    times = os.times()
    snapshot = {"host/cpu_seconds": times.user + times.system}
    statm = Path("/proc/self/statm")
    if statm.exists():
        snapshot["host/rss_gib"] = (
            int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024**3
        )
        import resource

        snapshot["host/max_rss_gib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        )
    return snapshot
