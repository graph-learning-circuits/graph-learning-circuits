"""CUDA memory and timing probes, reported in one format everywhere.

Measurements print straight to stdout rather than going through the logging
module, so they survive in scheduler job output whatever the logging
configuration happens to be.
"""

from __future__ import annotations

import contextvars
import json
import os
import resource
import shutil
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from collections import defaultdict
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Union

import torch
import torch.nn as nn


_PROFILE_STACK: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "mi_profile_stack",
    default=(),
)
_PROFILE_COUNTER = count(1)
ALLOCATION_SNAPSHOT_SCHEMA_VERSION = 1


def _validate_nonnegative_int(value: object, *, field_name: str) -> None:
    if type(value) is not int or value < 0:
        raise TypeError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class CudaDeviceAllocationSnapshot:
    """Immutable CUDA capacity facts observed inside one allocation."""

    device: str
    name: str
    total_memory_bytes: int
    free_memory_bytes: int
    allocated_memory_bytes: int
    reserved_memory_bytes: int
    compute_capability_major: int
    compute_capability_minor: int
    multi_processor_count: int
    uuid: str | None = None

    def __post_init__(self) -> None:
        parsed_device = torch.device(self.device)
        if (
            parsed_device.type != "cuda"
            or parsed_device.index is None
            or str(parsed_device) != self.device
        ):
            raise ValueError("device must be an indexed CUDA device")
        if type(self.name) is not str or not self.name:
            raise TypeError("name must be a non-empty string")
        if self.uuid is not None and type(self.uuid) is not str:
            raise TypeError("uuid must be a string when present")
        for field_name in (
            "total_memory_bytes",
            "free_memory_bytes",
            "allocated_memory_bytes",
            "reserved_memory_bytes",
            "compute_capability_major",
            "compute_capability_minor",
            "multi_processor_count",
        ):
            _validate_nonnegative_int(getattr(self, field_name), field_name=field_name)
        if any(
            value > self.total_memory_bytes
            for value in (
                self.free_memory_bytes,
                self.allocated_memory_bytes,
                self.reserved_memory_bytes,
            )
        ):
            raise ValueError("CUDA memory values must not exceed total memory")

    def to_dict(self) -> dict[str, object]:
        """Return stable JSON-compatible device facts."""
        payload: dict[str, object] = {
            "device": self.device,
            "name": self.name,
            "total_memory_bytes": int(self.total_memory_bytes),
            "free_memory_bytes": int(self.free_memory_bytes),
            "allocated_memory_bytes": int(self.allocated_memory_bytes),
            "reserved_memory_bytes": int(self.reserved_memory_bytes),
            "compute_capability": [
                int(self.compute_capability_major),
                int(self.compute_capability_minor),
            ],
            "multi_processor_count": int(self.multi_processor_count),
        }
        if self.uuid is not None:
            payload["uuid"] = self.uuid
        return payload


@dataclass(frozen=True)
class AllocationSnapshot:
    """Immutable host, CUDA, and scratch capacity observed before a run."""

    device_source: str
    cuda_devices: tuple[CudaDeviceAllocationSnapshot, ...]
    host_available_memory_bytes: int | None
    host_total_memory_bytes: int | None
    cpu_count: int | None
    scratch_source: str
    scratch_path: str | None
    scratch_available_bytes: int | None

    def __post_init__(self) -> None:
        if type(self.cuda_devices) is not tuple or not all(
            isinstance(device, CudaDeviceAllocationSnapshot)
            for device in self.cuda_devices
        ):
            raise TypeError("cuda_devices must be a tuple of CUDA device snapshots")
        if self.device_source not in {"visible", "explicit"}:
            raise ValueError("device_source must be 'visible' or 'explicit'")
        if self.scratch_source not in {"explicit", "environment", "unavailable"}:
            raise ValueError(
                "scratch_source must be 'explicit', 'environment', or 'unavailable'"
            )
        if self.scratch_path is not None and type(self.scratch_path) is not str:
            raise TypeError("scratch_path must be a string when present")
        if self.scratch_source != "unavailable" and not self.scratch_path:
            raise ValueError("available scratch sources require a path")
        if self.scratch_source == "unavailable" and (
            self.scratch_path is not None or self.scratch_available_bytes is not None
        ):
            raise ValueError("unavailable scratch must not contain path or capacity")
        for field_name in (
            "host_available_memory_bytes",
            "host_total_memory_bytes",
            "cpu_count",
            "scratch_available_bytes",
        ):
            value = getattr(self, field_name)
            if value is not None:
                _validate_nonnegative_int(value, field_name=field_name)
        device_names = [device.device for device in self.cuda_devices]
        if len(device_names) != len(set(device_names)):
            raise ValueError("cuda_devices must not contain duplicate devices")
        if (
            self.host_available_memory_bytes is not None
            and self.host_total_memory_bytes is not None
            and self.host_available_memory_bytes > self.host_total_memory_bytes
        ):
            raise ValueError("host available memory must not exceed total memory")

    def available_memory_bytes_for(self, devices: tuple[str, ...]) -> int | None:
        """Return available memory for an exact CPU or CUDA device placement."""
        if type(devices) is not tuple or not devices:
            raise TypeError("devices must be a non-empty tuple")
        if devices == ("cpu",):
            return self.host_available_memory_bytes
        by_name = {device.device: device for device in self.cuda_devices}
        if any(device not in by_name for device in devices):
            return None
        return min(by_name[device].free_memory_bytes for device in devices)

    def to_dict(self) -> dict[str, object]:
        """Return stable JSON-compatible allocation facts."""
        return {
            "schema_version": ALLOCATION_SNAPSHOT_SCHEMA_VERSION,
            "basis": "measured",
            "device_source": self.device_source,
            "device_count": len(self.cuda_devices),
            "cuda_devices": [device.to_dict() for device in self.cuda_devices],
            "host_available_memory_bytes": self.host_available_memory_bytes,
            "host_total_memory_bytes": self.host_total_memory_bytes,
            "cpu_count": self.cpu_count,
            "scratch_source": self.scratch_source,
            "scratch_path": self.scratch_path,
            "scratch_available_bytes": self.scratch_available_bytes,
        }


def memory_profile_enabled() -> bool:
    """Return whether CUDA memory profiling logs are enabled."""
    value = (
        os.getenv("MI_MEMORY_PROFILE", "")
        or os.getenv("MI_PROFILE", "")
    )
    return value.lower() not in {"", "0", "false", "no"}


def profile_events_enabled() -> bool:
    """Return whether structured JSON profiling events should be emitted."""
    value = (
        os.getenv("MI_PROFILE_EVENTS", "")
        or os.getenv("MI_PROFILE", "")
        or os.getenv("MI_PROFILE_JSONL", "")
        or os.getenv("MI_PROFILE_PATH", "")
    )
    return value.lower() not in {"", "0", "false", "no"}


def _profile_max_depth() -> int | None:
    raw_value = os.getenv("MI_PROFILE_MAX_DEPTH", "").strip()
    if not raw_value:
        return None
    try:
        value = int(raw_value)
    except ValueError:
        return None
    return value if value > 0 else None


def _profile_depth_allowed(depth: int) -> bool:
    max_depth = _profile_max_depth()
    return max_depth is None or int(depth) <= max_depth


def _canonical_device(
    device: Optional[Union[str, torch.device]],
    *,
    fallback: Union[str, torch.device] = "cpu",
) -> torch.device:
    """Normalize optional device specs to a concrete torch.device."""
    resolved = fallback if device is None else device
    if isinstance(resolved, torch.device):
        return resolved
    if resolved == "cuda" and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device(str(resolved))


def _module_device(module: nn.Module) -> torch.device:
    """Best-effort device lookup for a module."""
    param = next(iter(module.parameters()), None)
    if param is not None:
        return param.device
    buffer = next(iter(module.buffers()), None)
    if buffer is not None:
        return buffer.device
    return torch.device("cpu")


def infer_device(obj: Any) -> Optional[torch.device]:
    """Infer a representative device for a tensor/module/device-like object."""
    if obj is None:
        return None
    if isinstance(obj, torch.device):
        return obj
    if isinstance(obj, str):
        return _canonical_device(obj)
    if isinstance(obj, torch.Tensor):
        return obj.device
    if isinstance(obj, nn.Module):
        return _module_device(obj)
    return None


def infer_devices(obj: Any) -> list[torch.device]:
    """Infer all relevant devices for a tensor/module/device-like object."""
    if obj is None:
        return []
    if isinstance(obj, torch.device):
        return [obj]
    if isinstance(obj, str):
        return [_canonical_device(obj)]
    if isinstance(obj, torch.Tensor):
        return [obj.device]
    if isinstance(obj, nn.Module):
        by_device = module_parameter_bytes_by_device(obj)
        if by_device:
            return sorted(by_device.keys(), key=str)
        return [_module_device(obj)]
    return []


def _format_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f}GiB"


def _process_identity() -> str:
    """Return a compact host/process identity suffix for profiling logs."""
    parts = [
        f"host={socket.gethostname()}",
        f"pid={os.getpid()}",
    ]
    for env_key, label in (
        ("SLURM_PROCID", "slurm_proc"),
        ("LOCAL_RANK", "local_rank"),
        ("RANK", "rank"),
    ):
        value = os.getenv(env_key)
        if value:
            parts.append(f"{label}={value}")
    return " ".join(parts)


def _process_identity_payload() -> dict[str, str | int]:
    """Return process identity fields for structured profile events."""
    payload: dict[str, str | int] = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }
    for env_key, label in (
        ("SLURM_JOB_ID", "slurm_job_id"),
        ("SLURM_STEP_ID", "slurm_step_id"),
        ("SLURM_PROCID", "slurm_proc"),
        ("LOCAL_RANK", "local_rank"),
        ("RANK", "rank"),
    ):
        value = os.getenv(env_key)
        if value:
            payload[label] = value
    return payload


def _profile_event_id() -> str:
    return f"{os.getpid()}-{next(_PROFILE_COUNTER)}"


def process_rss_bytes() -> int | None:
    """Best-effort current resident-set size in bytes."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return None


def host_meminfo_bytes() -> tuple[int | None, int | None]:
    """Best-effort available and total host RAM in bytes."""
    mem_available = None
    mem_total = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_available = int(parts[1]) * 1024
                elif line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_total = int(parts[1]) * 1024
                if mem_available is not None and mem_total is not None:
                    break
    except OSError:
        return None, None
    return mem_available, mem_total


def max_rss_bytes() -> int | None:
    """Best-effort max resident-set size in bytes."""
    try:
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    if os.uname().sysname == "Darwin":
        return value
    return value * 1024


def tensor_nbytes(tensor: torch.Tensor) -> int:
    """Return the storage size of a tensor in bytes."""
    return int(tensor.numel()) * int(tensor.element_size())


def module_parameter_bytes_by_device(module: nn.Module) -> dict[torch.device, int]:
    """Return parameter+buffer residency grouped by device."""
    by_device: dict[torch.device, int] = defaultdict(int)
    for tensor in module.parameters():
        by_device[tensor.device] += tensor_nbytes(tensor)
    for tensor in module.buffers():
        by_device[tensor.device] += tensor_nbytes(tensor)
    return dict(by_device)


def visible_cuda_devices() -> list[torch.device]:
    """Return all CUDA devices visible to the current process."""
    if not torch.cuda.is_available():
        return []
    return [torch.device(f"cuda:{idx}") for idx in range(torch.cuda.device_count())]


def capture_allocation_snapshot(
    *,
    devices: Union[
        str,
        torch.device,
        tuple[Union[str, torch.device], ...],
        list[Union[str, torch.device]],
        None,
    ] = None,
    scratch_path: Union[str, os.PathLike[str], None] = None,
) -> AllocationSnapshot:
    """Observe allocated device, host, and scratch capacity without choosing policy.

    Omitting ``devices`` records every CUDA device visible to the process.
    Passing a device or a sequence records only those.
    The function does
    not inspect device topology or benchmark bandwidth.
    """
    device_source = "visible" if devices is None else "explicit"
    if devices is None:
        selected_devices = visible_cuda_devices()
    elif isinstance(devices, (str, torch.device)):
        selected_devices = [_canonical_device(devices)]
    else:
        if not isinstance(devices, (tuple, list)):
            raise TypeError("devices must be a device, tuple, list, or None")
        selected_devices = [_canonical_device(device) for device in devices]
        if not selected_devices:
            raise ValueError("explicit devices must not be empty")

    deduplicated_devices: list[torch.device] = []
    seen_devices: set[torch.device] = set()
    for device in selected_devices:
        indexed_device = (
            torch.device("cuda:0")
            if device.type == "cuda" and device.index is None
            else device
        )
        if indexed_device.type != "cuda":
            raise ValueError("allocation snapshots accept only CUDA devices")
        if indexed_device in seen_devices:
            raise ValueError("allocation snapshot devices must not contain duplicates")
        seen_devices.add(indexed_device)
        deduplicated_devices.append(indexed_device)

    if deduplicated_devices and not torch.cuda.is_available():
        raise RuntimeError("CUDA devices were requested but CUDA is not available")

    cuda_devices: list[CudaDeviceAllocationSnapshot] = []
    for device in deduplicated_devices:
        properties = torch.cuda.get_device_properties(device)
        free_memory, _total_memory = torch.cuda.mem_get_info(device)
        raw_uuid = getattr(properties, "uuid", None)
        if isinstance(raw_uuid, bytes):
            uuid = raw_uuid.decode("utf-8", errors="replace")
        elif raw_uuid is None:
            uuid = None
        else:
            uuid = str(raw_uuid)
        cuda_devices.append(
            CudaDeviceAllocationSnapshot(
                device=str(device),
                name=str(torch.cuda.get_device_name(device)),
                total_memory_bytes=int(properties.total_memory),
                free_memory_bytes=int(free_memory),
                allocated_memory_bytes=int(torch.cuda.memory_allocated(device)),
                reserved_memory_bytes=int(torch.cuda.memory_reserved(device)),
                compute_capability_major=int(properties.major),
                compute_capability_minor=int(properties.minor),
                multi_processor_count=int(properties.multi_processor_count),
                uuid=uuid,
            )
        )

    environment_scratch = os.getenv("MI_SCRATCH_ROOT", "").strip()
    if scratch_path is not None:
        scratch_source = "explicit"
        raw_scratch_path: str | None = os.fspath(scratch_path)
    elif environment_scratch:
        scratch_source = "environment"
        raw_scratch_path = environment_scratch
    else:
        scratch_source = "unavailable"
        raw_scratch_path = None

    resolved_scratch_path: str | None = None
    scratch_available_bytes: int | None = None
    if raw_scratch_path is not None:
        resolved = Path(raw_scratch_path).expanduser().resolve()
        resolved_scratch_path = str(resolved)
        try:
            scratch_available_bytes = int(shutil.disk_usage(resolved).free)
        except OSError:
            scratch_available_bytes = None

    host_available, host_total = host_meminfo_bytes()
    return AllocationSnapshot(
        device_source=device_source,
        cuda_devices=tuple(cuda_devices),
        host_available_memory_bytes=host_available,
        host_total_memory_bytes=host_total,
        cpu_count=os.cpu_count(),
        scratch_source=scratch_source,
        scratch_path=resolved_scratch_path,
        scratch_available_bytes=scratch_available_bytes,
    )


def _dedup_cuda_devices(*items: Any) -> list[torch.device]:
    """Return distinct CUDA devices referenced by *items* in first-seen order."""
    seen: set[torch.device] = set()
    devices: list[torch.device] = []
    for item in items:
        for device in infer_devices(item):
            if device.type != "cuda" or device in seen:
                continue
            seen.add(device)
            devices.append(device)
    return devices


def reset_cuda_peak_memory_stats(*items: Any) -> None:
    """Reset CUDA peak stats for the referenced devices or all visible devices."""
    if not torch.cuda.is_available():
        return

    devices = _dedup_cuda_devices(*items) or visible_cuda_devices()

    for device in devices:
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:
            pass


def synchronize_cuda_devices(*items: Any) -> None:
    """Block until the referenced devices finish, so a timing after this is real."""
    if not torch.cuda.is_available():
        return
    for device in _dedup_cuda_devices(*items):
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass


def _nvml_device_telemetry(device: torch.device) -> dict[str, str]:
    """Best-effort optional NVML telemetry for one CUDA device."""
    if device.type != "cuda":
        return {}
    try:
        import pynvml  # type: ignore
    except Exception:
        return {}
    try:
        pynvml.nvmlInit()
        index = 0 if device.index is None else int(device.index)
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "gpu_util": f"{int(util.gpu)}%",
            "mem_util": f"{int(util.memory)}%",
            "nvml_used": _format_gib(int(memory.used)),
        }
    except Exception:
        return {}


def _nvidia_smi_device_telemetry(device: torch.device) -> dict[str, str]:
    """Best-effort fallback telemetry from nvidia-smi for one CUDA device."""
    if device.type != "cuda":
        return {}
    index = 0 if device.index is None else int(device.index)
    command = [
        "nvidia-smi",
        f"--id={index}",
        "--query-gpu=utilization.gpu,utilization.memory,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(
            command,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
    except Exception:
        return {}
    if not output:
        return {}
    parts = [part.strip() for part in output.split(",")]
    if len(parts) != 3:
        return {}
    gpu_util, mem_util, memory_used_mib = parts
    try:
        used_bytes = int(float(memory_used_mib) * 1024 ** 2)
    except ValueError:
        return {}
    return {
        "gpu_util": f"{gpu_util}%",
        "mem_util": f"{mem_util}%",
        "nvidia_smi_used": _format_gib(used_bytes),
    }


def _gpu_device_telemetry(device: torch.device) -> dict[str, str]:
    """Best-effort optional GPU telemetry from NVML or nvidia-smi."""
    telemetry = _nvml_device_telemetry(device)
    if telemetry:
        return telemetry
    return _nvidia_smi_device_telemetry(device)


def host_telemetry_snapshot() -> dict[str, float]:
    """Return structured host telemetry for trackers and local artifacts."""
    payload: dict[str, float] = {}
    rss = process_rss_bytes()
    if rss is not None:
        payload["host/rss_gib"] = rss / (1024 ** 3)
    peak = max_rss_bytes()
    if peak is not None:
        payload["host/max_rss_gib"] = peak / (1024 ** 3)
    available, total = host_meminfo_bytes()
    if available is not None:
        payload["host/avail_gib"] = available / (1024 ** 3)
    if total is not None:
        payload["host/total_gib"] = total / (1024 ** 3)
    cpu_seconds = process_cpu_seconds()
    if cpu_seconds is not None:
        payload["host/cpu_seconds"] = cpu_seconds
    return payload


def cuda_telemetry_snapshot(*items: Any) -> dict[str, float]:
    """Return structured per-device CUDA telemetry for trackers and local artifacts."""
    if not torch.cuda.is_available():
        return {}
    devices = _dedup_cuda_devices(*items)
    if not devices:
        return {}
    synchronize_cuda_devices(*items)
    payload: dict[str, float] = {}
    for device in devices:
        if device.type != "cuda":
            continue
        label = str(device)
        try:
            free_mem, total_mem = torch.cuda.mem_get_info(device)
        except Exception:
            free_mem, total_mem = None, None
        payload[f"{label}/alloc_gib"] = torch.cuda.memory_allocated(device) / (1024 ** 3)
        payload[f"{label}/reserved_gib"] = torch.cuda.memory_reserved(device) / (1024 ** 3)
        payload[f"{label}/peak_alloc_gib"] = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        )
        payload[f"{label}/peak_reserved_gib"] = (
            torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        )
        if free_mem is not None:
            payload[f"{label}/free_gib"] = free_mem / (1024 ** 3)
        if total_mem is not None:
            payload[f"{label}/total_gib"] = total_mem / (1024 ** 3)
    return payload


def tensor_profile_summary(tensor: torch.Tensor) -> dict[str, object]:
    """Return a JSON-friendly summary of one tensor."""
    summary: dict[str, object] = {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "requires_grad": bool(tensor.requires_grad),
        "numel": int(tensor.numel()),
        "element_size": int(tensor.element_size()),
        "size_gib": tensor_nbytes(tensor) / (1024 ** 3),
        "storage_offset": int(tensor.storage_offset()),
        "is_contiguous": bool(tensor.is_contiguous()),
    }
    try:
        storage = tensor.untyped_storage()
        summary["storage_data_ptr"] = int(storage.data_ptr())
        summary["storage_nbytes"] = int(storage.nbytes())
    except (AttributeError, RuntimeError):
        summary["storage_data_ptr"] = None
        summary["storage_nbytes"] = None
    return summary


def _profile_tensor_item_limit() -> int:
    raw = os.getenv("MI_PROFILE_MAX_TENSOR_ITEMS", "16").strip()
    if not raw:
        return 16
    try:
        value = int(raw)
    except ValueError:
        return 16
    return max(0, value)


def _jsonable(value: Any) -> Any:
    """Convert common runtime values into JSON-serializable profile fields."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, torch.Tensor):
        return tensor_profile_summary(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _profile_output_paths() -> list[str]:
    paths: list[str] = []
    for env_key in ("MI_PROFILE_JSONL", "MI_PROFILE_PATH"):
        raw = os.getenv(env_key, "").strip()
        if raw and raw not in paths:
            paths.append(raw)
    return paths


def _profile_stdout_enabled() -> bool:
    value = os.getenv("MI_PROFILE_STDOUT", "1").lower()
    return value not in {"0", "false", "no"}


def _profile_sample_interval_seconds() -> float:
    for env_key in (
        "MI_PROFILE_STAGE_INTERVAL_S",
        "MI_PROFILE_SAMPLE_INTERVAL_S",
        "MI_PROFILE_INTERVAL_S",
    ):
        raw = os.getenv(env_key, "").strip()
        if not raw:
            continue
        try:
            interval = float(raw)
        except ValueError:
            return 0.0
        return max(0.0, interval)
    return 0.0


def _write_profile_payload(payload: Mapping[str, object]) -> None:
    """Emit one structured profile payload to stdout and optional JSONL files."""
    line = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    if _profile_stdout_enabled():
        print(f"[profile] {line}", flush=True)
    for path in _profile_output_paths():
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.write("\n")
        except OSError:
            pass


def emit_profile_event(
    tag: str,
    *,
    phase: str = "mark",
    items: tuple[Any, ...] = (),
    fields: Mapping[str, Any] | None = None,
    elapsed_seconds: float | None = None,
    cpu_seconds: float | None = None,
    profile_id: str | None = None,
    parent_profile_id: str | None = None,
    depth: int | None = None,
) -> dict[str, object] | None:
    """Emit one structured profiling event and return its payload.

    The event stream is line-oriented JSON so it can be grepped in SLURM logs
    or post-processed from `MI_PROFILE_JSONL`.
    """
    if not profile_events_enabled():
        return None
    stack = _PROFILE_STACK.get()
    event_profile_id = profile_id or _profile_event_id()
    if parent_profile_id is not None:
        parent_id = parent_profile_id
    elif profile_id is not None and stack and stack[-1] == profile_id:
        parent_id = stack[-2] if len(stack) >= 2 else None
    else:
        parent_id = stack[-1] if stack else None
    event_depth = len(stack) if depth is None else int(depth)
    if not _profile_depth_allowed(event_depth):
        return None
    payload: dict[str, object] = {
        "event": "profile",
        "phase": str(phase),
        "tag": str(tag),
        "profile_id": event_profile_id,
        "depth": event_depth,
        "time_unix": time.time(),
        **_process_identity_payload(),
    }
    if parent_id is not None:
        payload["parent_profile_id"] = parent_id
    if elapsed_seconds is not None:
        payload["elapsed_s"] = float(elapsed_seconds)
    if cpu_seconds is not None:
        payload["cpu_s"] = float(cpu_seconds)
    rss = process_rss_bytes()
    if rss is not None:
        payload["rss_gib"] = rss / (1024 ** 3)
    peak = max_rss_bytes()
    if peak is not None:
        payload["max_rss_gib"] = peak / (1024 ** 3)
    available, total = host_meminfo_bytes()
    if available is not None:
        payload["host_avail_gib"] = available / (1024 ** 3)
    if total is not None:
        payload["host_total_gib"] = total / (1024 ** 3)
    current_cpu = process_cpu_seconds()
    if current_cpu is not None:
        payload["process_cpu_s"] = current_cpu
    cuda_payload = cuda_telemetry_snapshot(*items)
    if cuda_payload:
        payload["cuda"] = cuda_payload
    if fields:
        payload["fields"] = _jsonable(dict(fields))
    tensor_item_count = sum(1 for item in items if isinstance(item, torch.Tensor))
    tensor_item_limit = _profile_tensor_item_limit()
    tensor_items = []
    for item in items:
        if not isinstance(item, torch.Tensor):
            continue
        if len(tensor_items) >= tensor_item_limit:
            continue
        tensor_items.append(tensor_profile_summary(item))
    if tensor_items:
        payload["tensors"] = tensor_items
    if tensor_item_count:
        payload["tensor_count"] = tensor_item_count
        if tensor_item_count > len(tensor_items):
            payload["tensors_truncated"] = tensor_item_count - len(tensor_items)
    _write_profile_payload(payload)
    return payload


def _stage_delta_fields(
    start_payload: Mapping[str, object] | None,
    *items: Any,
) -> dict[str, object]:
    """Return structured deltas from a profiled-stage start event to now."""
    if not start_payload:
        return {}
    fields: dict[str, object] = {
        "stage_profile_scope": "current-allocation-delta",
    }
    start_rss = start_payload.get("rss_gib")
    end_rss_bytes = process_rss_bytes()
    if isinstance(start_rss, int | float) and end_rss_bytes is not None:
        end_rss = end_rss_bytes / (1024 ** 3)
        fields["stage_rss_start_gib"] = float(start_rss)
        fields["stage_rss_end_gib"] = end_rss
        fields["stage_rss_delta_gib"] = end_rss - float(start_rss)
    start_cuda = start_payload.get("cuda")
    if isinstance(start_cuda, Mapping):
        end_cuda = cuda_telemetry_snapshot(*items)
        stage_cuda: dict[str, dict[str, float]] = {}
        for key, start_value in start_cuda.items():
            if "/" not in str(key) or not isinstance(start_value, int | float):
                continue
            device, metric = str(key).split("/", 1)
            if metric not in {
                "alloc_gib",
                "reserved_gib",
                "peak_alloc_gib",
                "peak_reserved_gib",
            }:
                continue
            end_value = end_cuda.get(str(key))
            if not isinstance(end_value, int | float):
                continue
            device_fields = stage_cuda.setdefault(device, {})
            device_fields[f"{metric}_start"] = float(start_value)
            device_fields[f"{metric}_end"] = float(end_value)
            device_fields[f"{metric}_delta"] = float(end_value) - float(start_value)
        if stage_cuda:
            fields["stage_cuda"] = stage_cuda
    return fields


def _start_profile_stage_sampler(
    tag: str,
    *,
    profile_id: str,
    parent_profile_id: str | None,
    fields: Mapping[str, Any] | None,
    depth: int,
    start_time: float,
) -> tuple[threading.Event, threading.Thread] | None:
    if not _profile_depth_allowed(depth):
        return None
    interval = _profile_sample_interval_seconds()
    if interval <= 0.0 or not profile_events_enabled():
        return None
    stop_event = threading.Event()

    def _sample_loop() -> None:
        sample_index = 0
        while not stop_event.wait(interval):
            sample_index += 1
            try:
                elapsed = time.perf_counter() - start_time
                sample_fields: dict[str, Any] = {
                    "sample_index": sample_index,
                    "sample_interval_s": interval,
                }
                if fields:
                    sample_fields.update(dict(fields))
                emit_profile_event(
                    tag,
                    phase="sample",
                    fields=sample_fields,
                    elapsed_seconds=elapsed,
                    profile_id=profile_id,
                    parent_profile_id=parent_profile_id,
                    depth=depth,
                )
            except Exception:
                return

    thread = threading.Thread(
        target=_sample_loop,
        name=f"mi-profile-{profile_id}",
        daemon=True,
    )
    thread.start()
    return stop_event, thread


def profile_mark(
    tag: str,
    *items: Any,
    **fields: Any,
) -> dict[str, object] | None:
    """Emit one structured profiling mark if profile events are enabled."""
    return emit_profile_event(tag, items=items, fields=fields)


def log_cuda_memory(tag: str, device: Union[str, torch.device]) -> None:
    """Emit a compact CUDA memory snapshot for a single device."""
    if not memory_profile_enabled() or not torch.cuda.is_available():
        return

    device_obj = _canonical_device(device)
    if device_obj.type != "cuda":
        return

    try:
        torch.cuda.synchronize(device_obj)
    except Exception:
        pass

    free_mem = None
    total_mem = None
    try:
        free_mem, total_mem = torch.cuda.mem_get_info(device_obj)
    except Exception:
        pass
    try:
        device_name = torch.cuda.get_device_name(device_obj)
    except Exception:
        device_name = str(device_obj)
    alloc = torch.cuda.memory_allocated(device_obj) / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(device_obj) / (1024 ** 3)
    peak_alloc = torch.cuda.max_memory_allocated(device_obj) / (1024 ** 3)
    peak_reserved = torch.cuda.max_memory_reserved(device_obj) / (1024 ** 3)
    parts = [
        _process_identity(),
        f"device={device_name}",
        f"alloc={alloc:.2f}GiB",
        f"reserved={reserved:.2f}GiB",
        f"peak_alloc={peak_alloc:.2f}GiB",
        f"peak_reserved={peak_reserved:.2f}GiB",
    ]
    if free_mem is not None:
        parts.append(f"free={_format_gib(int(free_mem))}")
    if total_mem is not None:
        parts.append(f"total={_format_gib(int(total_mem))}")
    for key, value in _gpu_device_telemetry(device_obj).items():
        parts.append(f"{key}={value}")
    print(
        f"[cuda-mem] {tag}: " + " ".join(parts)
    , flush=True)


def log_process_memory(tag: str) -> None:
    """Emit current/max process RSS when profiling is enabled."""
    if not memory_profile_enabled():
        return
    current = process_rss_bytes()
    peak = max_rss_bytes()
    available, total = host_meminfo_bytes()
    parts: list[str] = []
    if current is not None:
        parts.append(f"rss={_format_gib(current)}")
    if peak is not None:
        parts.append(f"max_rss={_format_gib(peak)}")
    if available is not None:
        parts.append(f"host_avail={_format_gib(available)}")
    if total is not None:
        parts.append(f"host_total={_format_gib(total)}")
    if parts:
        print(f"[host-mem] {tag}: {_process_identity()} {' '.join(parts)}", flush=True)


def process_cpu_seconds() -> float | None:
    """Best-effort total process CPU time in seconds."""
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
    except Exception:
        return None
    return float(usage.ru_utime + usage.ru_stime)


def log_process_cpu(
    tag: str,
    *,
    cpu_seconds: float | None,
    elapsed_seconds: float | None = None,
) -> None:
    """Emit process CPU time and coarse utilization when profiling is enabled."""
    if not memory_profile_enabled() or cpu_seconds is None:
        return
    parts = [f"cpu={cpu_seconds:.2f}s"]
    if elapsed_seconds is not None and elapsed_seconds > 0:
        parts.append(f"cpu_pct={100.0 * cpu_seconds / elapsed_seconds:.1f}%")
    print(f"[host-cpu] {tag}: {_process_identity()} {' '.join(parts)}", flush=True)


def log_cuda_devices(tag: str, *items: Any) -> None:
    """Log CUDA memory for each distinct device referenced by *items*."""
    if not memory_profile_enabled():
        return
    for device in _dedup_cuda_devices(*items):
        log_cuda_memory(f"{tag} [{device}]", device)


def log_visible_cuda_memory(tag: str) -> None:
    if not memory_profile_enabled():
        return
    log_cuda_devices(tag, *visible_cuda_devices())


def log_model_devices(tag: str, **named_models: Any) -> None:
    """Log the inferred device placement for named model/tensor objects."""
    if not memory_profile_enabled():
        return

    parts: list[str] = []
    for name, model in named_models.items():
        devices = infer_devices(model)
        if not devices:
            parts.append(f"{name}=unknown")
            continue
        parts.append(f"{name}=" + ",".join(str(device) for device in devices))
    if parts:
        print(f"[cuda-layout] {tag}: {_process_identity()} {' '.join(parts)}", flush=True)


def log_model_device_bytes(tag: str, **named_models: Any) -> None:
    """Log parameter+buffer residency grouped by device for named modules."""
    if not memory_profile_enabled():
        return

    parts: list[str] = []
    for name, model in named_models.items():
        if not isinstance(model, nn.Module):
            device = infer_device(model)
            if device is None:
                parts.append(f"{name}=unknown")
            else:
                parts.append(f"{name}={device}")
            continue
        by_device = module_parameter_bytes_by_device(model)
        if not by_device:
            parts.append(f"{name}=empty")
            continue
        device_parts = [
            f"{device}:{_format_gib(num_bytes)}"
            for device, num_bytes in sorted(by_device.items(), key=lambda item: str(item[0]))
        ]
        parts.append(f"{name}=" + ",".join(device_parts))
    if parts:
        print(f"[cuda-layout-bytes] {tag}: {_process_identity()} {' '.join(parts)}", flush=True)


def log_tensor(tag: str, tensor: torch.Tensor | None) -> None:
    """Log one tensor's shape/device/storage footprint."""
    if not memory_profile_enabled() or tensor is None:
        return
    print(
        f"[tensor] {tag}: shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"device={tensor.device} {_process_identity()} size={_format_gib(tensor_nbytes(tensor))}"
    , flush=True)


def log_tensor_mapping(tag: str, payload: Mapping[str, torch.Tensor]) -> None:
    """Log a mapping of tensor payloads plus total storage footprint."""
    if not memory_profile_enabled():
        return
    total_bytes = 0
    details: list[str] = []
    for key, tensor in payload.items():
        size_bytes = tensor_nbytes(tensor)
        total_bytes += size_bytes
        details.append(
            f"{key}:shape={tuple(tensor.shape)} dtype={tensor.dtype} "
            f"device={tensor.device} size={_format_gib(size_bytes)}"
        )
    joined = "; ".join(details)
    print(
        f"[tensor-map] {tag}: {_process_identity()} total={_format_gib(total_bytes)} {joined}",
        flush=True,
    )


@contextmanager
def profiled_stage(
    tag: str,
    *items: Any,
    fields: Mapping[str, Any] | None = None,
) -> Iterator[None]:
    """Profile a coarse stage with start/end memory snapshots and elapsed time."""
    if not memory_profile_enabled() and not profile_events_enabled():
        yield
        return

    parent_stack = _PROFILE_STACK.get()
    profile_id = _profile_event_id()
    parent_profile_id = parent_stack[-1] if parent_stack else None
    token = _PROFILE_STACK.set((*parent_stack, profile_id))
    stage_depth = len(parent_stack) + 1
    if not _profile_depth_allowed(stage_depth):
        try:
            yield
        finally:
            _PROFILE_STACK.reset(token)
        return
    synchronize_cuda_devices(*items)
    start_payload = emit_profile_event(
        tag,
        phase="start",
        items=items,
        fields=fields,
        profile_id=profile_id,
        parent_profile_id=parent_profile_id,
    )
    log_process_memory(f"{tag} start")
    log_cuda_devices(f"{tag} start", *items)
    start = time.perf_counter()
    start_cpu = process_cpu_seconds()
    sampler = _start_profile_stage_sampler(
        tag,
        profile_id=profile_id,
        parent_profile_id=parent_profile_id,
        fields=fields,
        depth=stage_depth,
        start_time=start,
    )
    try:
        yield
    except Exception:
        synchronize_cuda_devices(*items)
        elapsed = time.perf_counter() - start
        end_cpu = process_cpu_seconds()
        cpu_elapsed = None if start_cpu is None or end_cpu is None else end_cpu - start_cpu
        exception_fields = dict(fields or {})
        exception_fields.update(_stage_delta_fields(start_payload, *items))
        emit_profile_event(
            tag,
            phase="exception",
            items=items,
            fields=exception_fields,
            elapsed_seconds=elapsed,
            cpu_seconds=cpu_elapsed,
            profile_id=profile_id,
            parent_profile_id=parent_profile_id,
        )
        log_process_memory(f"{tag} exception elapsed={elapsed:.2f}s")
        log_process_cpu(
            f"{tag} exception elapsed={elapsed:.2f}s",
            cpu_seconds=cpu_elapsed,
            elapsed_seconds=elapsed,
        )
        log_cuda_devices(f"{tag} exception elapsed={elapsed:.2f}s", *items)
        raise
    else:
        synchronize_cuda_devices(*items)
        elapsed = time.perf_counter() - start
        end_cpu = process_cpu_seconds()
        cpu_elapsed = None if start_cpu is None or end_cpu is None else end_cpu - start_cpu
        end_fields = dict(fields or {})
        end_fields.update(_stage_delta_fields(start_payload, *items))
        emit_profile_event(
            tag,
            phase="end",
            items=items,
            fields=end_fields,
            elapsed_seconds=elapsed,
            cpu_seconds=cpu_elapsed,
            profile_id=profile_id,
            parent_profile_id=parent_profile_id,
        )
        log_process_memory(f"{tag} end elapsed={elapsed:.2f}s")
        log_process_cpu(
            f"{tag} end elapsed={elapsed:.2f}s",
            cpu_seconds=cpu_elapsed,
            elapsed_seconds=elapsed,
        )
        log_cuda_devices(f"{tag} end elapsed={elapsed:.2f}s", *items)
    finally:
        if sampler is not None:
            stop_event, thread = sampler
            stop_event.set()
            thread.join(timeout=0.2)
        _PROFILE_STACK.reset(token)
