"""Runtime timing helpers for evaluation artifacts."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import math
import os
import platform
import socket
import statistics
import sys
import time
from typing import Any, Callable, TypeVar

import torch

from mi.utils.memory_profile import AllocationSnapshot


RUNTIME_TIMING_SCHEMA_VERSION = 1
RUNTIME_TIMING_SUMMARY_SCHEMA_VERSION = 1
LOAD_STAGE = "load_s"
PREPROCESS_STAGE = "preprocess_s"
SUPPORT_FEATURE_STAGE = "support_feature_construction_s"
PREDICTION_STAGE = "prediction_s"
METRICS_STAGE = "metrics_s"
TOTAL_STAGE = "total_s"
STAGE_TIMING_FILENAME = "stage_timing.jsonl"
EXECUTION_PLAN_SCHEMA_VERSION = 1
OperationalValue = bool | int | float | str | None
_ExecutionValue = TypeVar("_ExecutionValue")


def _validate_operational_value(value: OperationalValue, *, field_name: str) -> None:
    if type(value) not in {bool, int, float, str, type(None)}:
        raise TypeError(f"{field_name} must be a JSON scalar or None")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")


def _validate_nonnegative_int(value: object, *, field_name: str) -> None:
    if type(value) is not int or value < 0:
        raise TypeError(f"{field_name} must be a non-negative integer")


def _same_operational_value(left: OperationalValue, right: OperationalValue) -> bool:
    return type(left) is type(right) and left == right


def _validate_control_pairs(
    controls: object,
    *,
    field_name: str,
) -> None:
    if type(controls) is not tuple or not all(
        type(control) is tuple and len(control) == 2 for control in controls
    ):
        raise TypeError(f"{field_name} must be a tuple of name/value pairs")
    names: list[str] = []
    for name, value in controls:
        if type(name) is not str or not name:
            raise TypeError(f"{field_name} names must be non-empty strings")
        _validate_operational_value(value, field_name=name)
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError(f"{field_name} names must be unique")


@dataclass(frozen=True)
class WorkloadSnapshot:
    """Immutable facts, including maximum additional static bytes per device."""

    name: str
    phase: str
    dtype: str
    devices: tuple[str, ...]
    static_memory_bytes: int
    static_memory_basis: str
    item_count: int | None = None
    context_count: int | None = None
    feature_element_count: int | None = None
    graph_node_count: int | None = None
    graph_message_count: int | None = None
    edge_count: int | None = None
    backward: bool = False
    dropout_active: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.phase.strip() or not self.dtype.strip():
            raise ValueError("workload name, phase, and dtype must not be empty")
        if type(self.devices) is not tuple or not self.devices:
            raise TypeError("devices must be a non-empty tuple")
        if any(type(device) is not str or not device for device in self.devices):
            raise TypeError("devices must contain non-empty strings")
        if len(self.devices) != len(set(self.devices)):
            raise ValueError("devices must not contain duplicates")
        if self.devices != ("cpu",):
            for device in self.devices:
                parsed = torch.device(device)
                if parsed.type != "cuda" or parsed.index is None or str(parsed) != device:
                    raise ValueError(
                        "devices must be exactly ('cpu',) or indexed CUDA devices"
                    )
        if self.static_memory_basis not in {"estimated", "measured"}:
            raise ValueError("static_memory_basis must be 'estimated' or 'measured'")
        if type(self.backward) is not bool or type(self.dropout_active) is not bool:
            raise TypeError("backward and dropout_active must be booleans")
        for name in (
            "static_memory_bytes",
            "item_count",
            "context_count",
            "feature_element_count",
            "graph_node_count",
            "graph_message_count",
            "edge_count",
        ):
            value = getattr(self, name)
            if value is not None:
                _validate_nonnegative_int(value, field_name=name)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "phase": self.phase,
            "dtype": self.dtype,
            "devices": list(self.devices),
            "device_count": len(self.devices),
            "memory_domain": "cpu" if self.devices == ("cpu",) else "cuda",
            "static_memory_bytes": self.static_memory_bytes,
            "static_memory_basis": self.static_memory_basis,
            "item_count": self.item_count,
            "context_count": self.context_count,
            "feature_element_count": self.feature_element_count,
            "graph_node_count": self.graph_node_count,
            "graph_message_count": self.graph_message_count,
            "edge_count": self.edge_count,
            "backward": self.backward,
            "dropout_active": self.dropout_active,
        }


@dataclass(frozen=True)
class ExecutionOption:
    """A legal control combination and maximum additional bytes per device."""

    name: str
    effective_controls: tuple[tuple[str, OperationalValue], ...]
    working_memory_bytes: int
    memory_basis: str
    predicted_chunk_count: int | None = None
    predicted_item_count: int | None = None
    predicted_bytes: int | None = None
    fallback: str | None = None
    memory_source: str | None = None

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise TypeError("option name must be a non-empty string")
        if self.memory_basis not in {"estimated", "measured"}:
            raise ValueError("memory_basis must be 'estimated' or 'measured'")
        if self.memory_source is not None and (
            type(self.memory_source) is not str or not self.memory_source.strip()
        ):
            raise TypeError("memory_source must be a non-empty string when present")
        if self.fallback is not None and (
            type(self.fallback) is not str or not self.fallback
        ):
            raise TypeError("fallback must be a non-empty string when present")
        _validate_nonnegative_int(
            self.working_memory_bytes,
            field_name="working_memory_bytes",
        )
        _validate_control_pairs(
            self.effective_controls,
            field_name="effective_controls",
        )
        for name in ("predicted_chunk_count", "predicted_item_count", "predicted_bytes"):
            value = getattr(self, name)
            if value is not None:
                _validate_nonnegative_int(value, field_name=name)

    def controls_dict(self) -> dict[str, OperationalValue]:
        return {str(name): value for name, value in self.effective_controls}


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable output from resolving a workflow's legal execution options."""

    status: str
    allocation: AllocationSnapshot
    workload: WorkloadSnapshot
    resolved_controls: tuple[tuple[str, OperationalValue], ...]
    requested_controls: tuple[tuple[str, OperationalValue], ...]
    effective_controls: tuple[tuple[str, OperationalValue], ...]
    option_name: str | None
    available_memory_bytes: int | None
    required_memory_bytes: int | None
    required_headroom_bytes: int
    headroom_after_plan_bytes: int | None
    working_memory_basis: str | None
    predicted_chunk_count: int | None
    predicted_item_count: int | None
    predicted_bytes: int | None
    fallback: str | None
    equivalence_gate: str
    reason: str
    working_memory_source: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.allocation, AllocationSnapshot) or not isinstance(
            self.workload,
            WorkloadSnapshot,
        ):
            raise TypeError("allocation and workload must be immutable snapshots")
        if self.status not in {"resolved", "no_safe_choice"}:
            raise ValueError("status must be 'resolved' or 'no_safe_choice'")
        _validate_nonnegative_int(
            self.required_headroom_bytes,
            field_name="required_headroom_bytes",
        )
        if (
            type(self.equivalence_gate) is not str
            or not self.equivalence_gate
            or type(self.reason) is not str
            or not self.reason
        ):
            raise TypeError("equivalence gate and reason must be non-empty strings")
        if self.option_name is not None and (
            type(self.option_name) is not str or not self.option_name
        ):
            raise TypeError("option_name must be a non-empty string when present")
        if self.fallback is not None and (
            type(self.fallback) is not str or not self.fallback
        ):
            raise TypeError("fallback must be a non-empty string when present")
        if self.working_memory_source is not None and (
            type(self.working_memory_source) is not str
            or not self.working_memory_source.strip()
        ):
            raise TypeError(
                "working_memory_source must be a non-empty string when present"
            )
        for name in (
            "available_memory_bytes",
            "required_memory_bytes",
            "headroom_after_plan_bytes",
            "predicted_chunk_count",
            "predicted_item_count",
            "predicted_bytes",
        ):
            value = getattr(self, name)
            if value is not None:
                _validate_nonnegative_int(value, field_name=name)
        for name in (
            "resolved_controls",
            "requested_controls",
            "effective_controls",
        ):
            _validate_control_pairs(getattr(self, name), field_name=name)
        resolved = dict(self.resolved_controls)
        requested = dict(self.requested_controls)
        effective = dict(self.effective_controls)
        if not resolved or not set(requested).issubset(resolved):
            raise ValueError("requested controls must be a subset of resolved controls")
        if self.available_memory_bytes != self.allocation.available_memory_bytes_for(
            self.workload.devices
        ):
            raise ValueError("available memory must match the workload device placement")
        if self.status == "resolved":
            if (
                not self.option_name
                or not self.effective_controls
                or self.available_memory_bytes is None
                or self.required_memory_bytes is None
                or self.headroom_after_plan_bytes is None
                or self.available_memory_bytes - self.required_memory_bytes
                != self.headroom_after_plan_bytes
                or self.required_memory_bytes < self.workload.static_memory_bytes
                or self.headroom_after_plan_bytes < self.required_headroom_bytes
                or self.working_memory_basis not in {"estimated", "measured"}
                or set(effective) != set(resolved)
                or any(
                    not _same_operational_value(effective[name], value)
                    for name, value in requested.items()
                )
            ):
                raise ValueError("resolved plans require a complete selected option")
        elif (
            self.option_name is not None
            or self.effective_controls
            or self.required_memory_bytes is not None
            or self.headroom_after_plan_bytes is not None
            or self.working_memory_basis is not None
            or self.working_memory_source is not None
            or self.predicted_chunk_count is not None
            or self.predicted_item_count is not None
            or self.predicted_bytes is not None
            or not self.fallback
        ):
            raise ValueError("no-safe-choice plans must not contain a selected option")

    def to_dict(self) -> dict[str, object]:
        requested = dict(self.requested_controls)
        effective = dict(self.effective_controls)
        controls = []
        for name, resolved_value in self.resolved_controls:
            control: dict[str, object] = {
                "name": name,
                "request_kind": "explicit" if name in requested else "omitted",
                "resolved_value": resolved_value,
            }
            if name in requested:
                control["requested_value"] = requested[name]
            if name in effective:
                control["effective_value"] = effective[name]
            controls.append(control)
        memory_basis: dict[str, object] = {
            "static": self.workload.static_memory_basis,
            "working": self.working_memory_basis,
        }
        if self.working_memory_source is not None:
            memory_basis["working_source"] = self.working_memory_source
        return {
            "schema_version": EXECUTION_PLAN_SCHEMA_VERSION,
            "status": self.status,
            "allocation": self.allocation.to_dict(),
            "workload": self.workload.to_dict(),
            "controls": controls,
            "option_name": self.option_name,
            "available_memory_bytes": self.available_memory_bytes,
            "required_memory_bytes": self.required_memory_bytes,
            "required_headroom_bytes": self.required_headroom_bytes,
            "headroom_after_plan_bytes": self.headroom_after_plan_bytes,
            "memory_basis": memory_basis,
            "predicted_chunk_count": self.predicted_chunk_count,
            "predicted_item_count": self.predicted_item_count,
            "predicted_bytes": self.predicted_bytes,
            "fallback": self.fallback,
            "equivalence_gate": self.equivalence_gate,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExecutionObservation:
    """Measured chunk, item, byte, and memory realization of a plan."""

    realized_chunk_count: int
    realized_item_count: int
    realized_bytes: int
    peak_host_rss_bytes: int | None = None
    peak_cuda_allocated_bytes: int | None = None
    peak_cuda_reserved_bytes: int | None = None
    attempted_option_names: tuple[str, ...] = ()
    oom_fallback_count: int = 0

    def __post_init__(self) -> None:
        values = (
            self.realized_chunk_count,
            self.realized_item_count,
            self.realized_bytes,
            self.peak_host_rss_bytes,
            self.peak_cuda_allocated_bytes,
            self.peak_cuda_reserved_bytes,
        )
        for index, value in enumerate(values):
            if value is not None:
                _validate_nonnegative_int(value, field_name=f"realized_value_{index}")
        if type(self.attempted_option_names) is not tuple or any(
            type(name) is not str or not name for name in self.attempted_option_names
        ):
            raise TypeError("attempted_option_names must be a tuple of names")
        if len(self.attempted_option_names) != len(set(self.attempted_option_names)):
            raise ValueError("attempted_option_names must not contain duplicates")
        _validate_nonnegative_int(
            self.oom_fallback_count,
            field_name="oom_fallback_count",
        )
        expected_fallback_count = max(0, len(self.attempted_option_names) - 1)
        if self.oom_fallback_count != expected_fallback_count:
            raise ValueError("OOM fallback count must match attempted options")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "basis": "measured",
            "realized_chunk_count": self.realized_chunk_count,
            "realized_item_count": self.realized_item_count,
            "realized_bytes": self.realized_bytes,
            "peak_host_rss_bytes": self.peak_host_rss_bytes,
            "peak_cuda_allocated_bytes": self.peak_cuda_allocated_bytes,
            "peak_cuda_reserved_bytes": self.peak_cuda_reserved_bytes,
        }
        if self.attempted_option_names:
            payload["attempted_option_names"] = list(self.attempted_option_names)
            payload["oom_fallback_count"] = self.oom_fallback_count
        return payload


class ExecutionPlanError(RuntimeError):
    """Fail-closed automatic execution error carrying its last plan receipt."""

    def __init__(
        self,
        message: str,
        *,
        plan: ExecutionPlan,
        attempted_option_names: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.plan = plan
        self.attempted_option_names = attempted_option_names


def resolve_execution_plan(
    *,
    allocation: AllocationSnapshot,
    workload: WorkloadSnapshot,
    resolved_controls: Mapping[str, OperationalValue],
    requested_controls: Mapping[str, OperationalValue] | None,
    options: Iterable[ExecutionOption],
    required_headroom_bytes: int,
    equivalence_gate: str,
    no_safe_choice_fallback: str,
) -> ExecutionPlan:
    """Return the highest-throughput safe caller-ordered option."""
    resolved = dict(resolved_controls)
    requested = dict(requested_controls or {})
    option_tuple = tuple(options)
    if not resolved or not option_tuple:
        raise ValueError("resolved controls and legal options must not be empty")
    if not set(requested).issubset(resolved):
        raise ValueError("requested controls must be a subset of resolved controls")
    _validate_nonnegative_int(
        required_headroom_bytes,
        field_name="required_headroom_bytes",
    )
    if not equivalence_gate.strip() or not no_safe_choice_fallback.strip():
        raise ValueError("equivalence gate and fallback must not be empty")
    for name, value in (*resolved.items(), *requested.items()):
        if type(name) is not str or not name:
            raise TypeError("control names must be non-empty strings")
        _validate_operational_value(value, field_name=name)
    if len({option.name for option in option_tuple}) != len(option_tuple):
        raise ValueError("execution option names must be unique")
    for option in option_tuple:
        if set(option.controls_dict()) != set(resolved):
            raise ValueError(f"option {option.name!r} must define every resolved control")

    resolved_tuple = tuple(sorted(resolved.items()))
    requested_tuple = tuple(sorted(requested.items()))
    available = allocation.available_memory_bytes_for(workload.devices)
    matching = tuple(
        option
        for option in option_tuple
        if all(
            _same_operational_value(option.controls_dict()[name], value)
            for name, value in requested.items()
        )
    )

    def no_safe_choice(reason: str) -> ExecutionPlan:
        return ExecutionPlan(
            status="no_safe_choice",
            allocation=allocation,
            workload=workload,
            resolved_controls=resolved_tuple,
            requested_controls=requested_tuple,
            effective_controls=(),
            option_name=None,
            available_memory_bytes=available,
            required_memory_bytes=None,
            required_headroom_bytes=required_headroom_bytes,
            headroom_after_plan_bytes=None,
            working_memory_basis=None,
            predicted_chunk_count=None,
            predicted_item_count=None,
            predicted_bytes=None,
            fallback=no_safe_choice_fallback,
            equivalence_gate=equivalence_gate,
            reason=reason,
            working_memory_source=None,
        )

    if not matching:
        return no_safe_choice("no legal option matches the explicit controls")
    if available is None:
        return no_safe_choice("available memory is not known")
    for index, option in enumerate(matching):
        required = workload.static_memory_bytes + option.working_memory_bytes
        remaining = available - required
        if remaining < required_headroom_bytes:
            continue
        return ExecutionPlan(
            status="resolved",
            allocation=allocation,
            workload=workload,
            resolved_controls=resolved_tuple,
            requested_controls=requested_tuple,
            effective_controls=tuple(sorted(option.controls_dict().items())),
            option_name=option.name,
            available_memory_bytes=available,
            required_memory_bytes=required,
            required_headroom_bytes=required_headroom_bytes,
            headroom_after_plan_bytes=remaining,
            working_memory_basis=option.memory_basis,
            predicted_chunk_count=option.predicted_chunk_count,
            predicted_item_count=option.predicted_item_count,
            predicted_bytes=option.predicted_bytes,
            fallback=(
                None
                if index == 0
                else option.fallback or "later legal option"
            ),
            equivalence_gate=equivalence_gate,
            reason=(
                "selected the first legal option with the required headroom"
                if index == 0
                else "selected a later legal option with the required headroom"
            ),
            working_memory_source=option.memory_source,
        )
    return no_safe_choice("no legal option leaves the required headroom")


def execute_execution_options(
    *,
    allocation_snapshot: Callable[[], AllocationSnapshot],
    workload: WorkloadSnapshot,
    resolved_controls: Mapping[str, OperationalValue],
    requested_controls: Mapping[str, OperationalValue] | None,
    options: Iterable[ExecutionOption],
    required_headroom_bytes: int,
    equivalence_gate: str,
    no_safe_choice_fallback: str,
    run_attempt: Callable[
        [ExecutionPlan],
        tuple[_ExecutionValue, ExecutionObservation],
    ],
    restart_after_oom: Callable[[ExecutionPlan, BaseException], None],
) -> tuple[_ExecutionValue, ExecutionPlan, ExecutionObservation]:
    """Try each option in turn, falling back on out-of-memory.

    Options must be ordered from highest expected throughput downwards, and
    must already produce identical results.
    Equivalence is the caller's to establish: nothing here can tell an
    operational control from a scientific one, and nothing here checks.

    ``run_attempt`` must publish no output and mutate no persistent state
    before it returns, since an attempt that raises is retried.
    After an out-of-memory failure, ``restart_after_oom`` must discard the
    affected evaluation unit; only then is the next option resolved, against a
    fresh allocation snapshot.

    Passing ``requested_controls`` pins one option and disables the fallback.
    """
    option_tuple = tuple(options)
    requested = dict(requested_controls or {})
    if workload.phase != "evaluation" or workload.backward or workload.dropout_active:
        raise ValueError(
            "automatic execution is limited to evaluation without backward or dropout"
        )
    if len(workload.devices) != 1:
        raise ValueError("automatic execution requires exactly one device")
    if not option_tuple:
        raise ValueError("automatic execution requires at least one legal option")
    if any(option.memory_source is None for option in option_tuple):
        raise ValueError("automatic execution options require a memory source")
    option_control_names = set(option_tuple[0].controls_dict())
    if requested and set(requested) != option_control_names:
        raise ValueError("fixed execution requires every operational control")
    control_sets = tuple(
        tuple(sorted(option.effective_controls)) for option in option_tuple
    )
    if len(control_sets) != len(set(control_sets)):
        raise ValueError("automatic execution options must have distinct controls")

    remaining_options = option_tuple
    attempted_names: list[str] = []
    fallback_notes: list[str] = []
    oom_fallback_count = 0
    while True:
        allocation = allocation_snapshot()
        if not isinstance(allocation, AllocationSnapshot):
            raise TypeError("allocation_snapshot must return AllocationSnapshot")
        plan = resolve_execution_plan(
            allocation=allocation,
            workload=workload,
            resolved_controls=resolved_controls,
            requested_controls=requested,
            options=remaining_options,
            required_headroom_bytes=required_headroom_bytes,
            equivalence_gate=equivalence_gate,
            no_safe_choice_fallback=no_safe_choice_fallback,
        )
        if plan.status != "resolved":
            if fallback_notes:
                plan = replace(
                    plan,
                    fallback="; ".join((*fallback_notes, plan.fallback or "stop")),
                    reason="no safe option remained after bounded fallback",
                )
            raise ExecutionPlanError(
                plan.reason,
                plan=plan,
                attempted_option_names=tuple(attempted_names),
            )

        selected_index = next(
            index
            for index, option in enumerate(remaining_options)
            if option.name == plan.option_name
        )
        if plan.fallback:
            fallback_notes.append(plan.fallback)
        attempted_names.append(plan.option_name or "")
        oom_error: torch.cuda.OutOfMemoryError | None = None
        try:
            value, observation = run_attempt(plan)
        except torch.cuda.OutOfMemoryError as error:
            oom_error = error.with_traceback(None)
        if oom_error is not None:
            restart_after_oom(plan, oom_error)
            fallback_notes.append(
                f"CUDA out of memory for {plan.option_name}; evaluation unit restarted"
            )
            if requested:
                failed_plan = replace(
                    plan,
                    fallback="; ".join(fallback_notes),
                    reason="explicit option failed with CUDA out of memory",
                )
                raise ExecutionPlanError(
                    failed_plan.reason,
                    plan=failed_plan,
                    attempted_option_names=tuple(attempted_names),
                ) from oom_error
            remaining_options = remaining_options[selected_index + 1 :]
            if not remaining_options:
                failed_plan = replace(
                    plan,
                    fallback="; ".join(fallback_notes),
                    reason="all safe legal options failed with CUDA out of memory",
                )
                raise ExecutionPlanError(
                    failed_plan.reason,
                    plan=failed_plan,
                    attempted_option_names=tuple(attempted_names),
                ) from oom_error
            oom_fallback_count += 1
            continue

        if not isinstance(observation, ExecutionObservation):
            raise TypeError("run_attempt must return an ExecutionObservation")
        if fallback_notes:
            plan = replace(
                plan,
                fallback="; ".join(fallback_notes),
                reason="selected a legal option after bounded fallback",
            )
        observation = replace(
            observation,
            attempted_option_names=tuple(attempted_names),
            oom_fallback_count=oom_fallback_count,
        )
        return value, plan, observation


@dataclass
class RuntimeTimingRecorder:
    """Accumulate synchronized wall-clock timings for evaluation stages."""

    device: str | torch.device | object | None = None
    metadata: Mapping[str, object] | None = None
    stages: dict[str, float] = field(default_factory=dict)
    execution_plan: ExecutionPlan | None = None
    execution_observation: ExecutionObservation | None = None

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure and add one named stage duration."""
        self._synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._synchronize()
            self.add(name, time.perf_counter() - start)

    def add(self, name: str, elapsed_s: float) -> None:
        """Add one elapsed duration to a stage."""
        key = str(name)
        self.stages[key] = float(self.stages.get(key, 0.0) + max(0.0, elapsed_s))

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-compatible timing payload."""
        stages = {key: float(value) for key, value in sorted(self.stages.items())}
        total_s = float(sum(stages.values()))
        payload: dict[str, object] = {
            "schema_version": RUNTIME_TIMING_SCHEMA_VERSION,
            "total_s": total_s,
            "stages": stages,
            "metadata": dict(self.metadata or {}),
        }
        if self.execution_plan is not None:
            payload["execution_plan"] = _execution_result_payload(self.execution_plan)
        if self.execution_observation is not None:
            payload["execution_observation"] = _execution_result_payload(
                self.execution_observation
            )
        return payload

    def _synchronize(self) -> None:
        synchronize_runtime_devices(self.device)


def synchronize_runtime_devices(device: object | None) -> None:
    """Synchronize every CUDA device referenced by a timed operation."""
    if device is None or not torch.cuda.is_available():
        return
    if hasattr(device, "parameters"):
        devices = {
            param.device
            for param in device.parameters()
            if getattr(param, "is_cuda", False)
        }
        for cuda_device in devices:
            torch.cuda.synchronize(cuda_device)
        return
    if isinstance(device, Iterable) and not isinstance(device, (str, bytes, Mapping)):
        for cuda_device in device:
            synchronize_runtime_devices(cuda_device)
        return
    device_text = str(device)
    if device_text.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device_text))


def empty_runtime_timing(
    *,
    metadata: Mapping[str, object] | None = None,
    execution_plan: ExecutionPlan | None = None,
    execution_observation: ExecutionObservation | None = None,
) -> dict[str, object]:
    """Return an empty timing payload for schemas that require the field."""
    payload: dict[str, object] = {
        "schema_version": RUNTIME_TIMING_SCHEMA_VERSION,
        "total_s": 0.0,
        "stages": {},
        "metadata": dict(metadata or {}),
    }
    if execution_plan is not None:
        payload["execution_plan"] = _execution_result_payload(execution_plan)
    if execution_observation is not None:
        payload["execution_observation"] = _execution_result_payload(
            execution_observation
        )
    return payload


def runtime_timing_total(timing: Mapping[str, Any] | None) -> float:
    """Return the total seconds from a timing payload when present."""
    if not isinstance(timing, Mapping):
        return 0.0
    value = timing.get("total_s")
    return 0.0 if value is None else float(value)


def runtime_timing_stages(
    timing: Mapping[str, Any] | None,
) -> dict[str, float]:
    """Return stage seconds from a timing payload."""
    if not isinstance(timing, Mapping):
        return {}
    stages = timing.get("stages")
    if not isinstance(stages, Mapping):
        return {}
    return {str(stage): float(seconds) for stage, seconds in stages.items()}


def runtime_timing_stage_total(
    timing: Mapping[str, Any] | None,
    stage_name: str,
) -> float:
    """Return one stage duration from a timing payload when present."""
    return float(runtime_timing_stages(timing).get(str(stage_name), 0.0))


def summarize_runtime_timings(
    runtime_timings: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
    *,
    shared_context_runtime_timings: Mapping[str, Mapping[str, Any]] | None = None,
    checkpoint_load_runtime_timings: Mapping[str, Mapping[str, Any]] | None = None,
    case_ids: Iterable[str] | None = None,
    split_names: Iterable[str] | None = None,
) -> dict[str, object]:
    """Summarize per-case, per-split runtime timings for comparison artifacts."""
    requested_cases = None if case_ids is None else {str(case_id) for case_id in case_ids}
    requested_splits = (
        None
        if split_names is None
        else {str(getattr(split_name, "value", split_name)) for split_name in split_names}
    )
    split_counts: dict[str, int] = {}
    split_totals_s: dict[str, float] = {}
    stage_totals_s: dict[str, float] = {}
    case_split_totals_s: dict[str, dict[str, float]] = {}
    split_total_values: list[float] = []

    for case_id, split_payloads in sorted(
        (runtime_timings or {}).items(),
        key=lambda item: str(item[0]),
    ):
        case_key = str(case_id)
        if requested_cases is not None and case_key not in requested_cases:
            continue
        if not isinstance(split_payloads, Mapping):
            continue
        for split_name, timing in sorted(
            split_payloads.items(),
            key=lambda item: str(getattr(item[0], "value", item[0])),
        ):
            split_key = str(getattr(split_name, "value", split_name))
            if requested_splits is not None and split_key not in requested_splits:
                continue
            if not isinstance(timing, Mapping):
                continue
            total_s = runtime_timing_total(timing)
            split_counts[split_key] = split_counts.get(split_key, 0) + 1
            split_totals_s[split_key] = split_totals_s.get(split_key, 0.0) + total_s
            case_split_totals_s.setdefault(case_key, {})[split_key] = total_s
            split_total_values.append(total_s)
            for stage, elapsed_s in runtime_timing_stages(timing).items():
                stage_totals_s[stage] = stage_totals_s.get(stage, 0.0) + elapsed_s

    case_totals_s = {
        case_id: float(sum(split_payloads.values()))
        for case_id, split_payloads in sorted(case_split_totals_s.items())
    }
    timed_case_ids = sorted(case_totals_s)
    selected_case_ids = (
        timed_case_ids
        if requested_cases is None
        else sorted(requested_cases)
    )
    shared_context_summary = _sum_shared_context_timing_totals(
        shared_context_runtime_timings,
        requested_cases=selected_case_ids,
        requested_splits=requested_splits,
    )
    checkpoint_load_total_s = _sum_case_timing_totals(
        checkpoint_load_runtime_timings,
        requested_cases=selected_case_ids,
    )
    evaluation_split_total_s = float(sum(split_total_values))
    checkpoint_comparable_total_s = evaluation_split_total_s + checkpoint_load_total_s
    end_to_end_total_s = checkpoint_comparable_total_s + shared_context_summary["total_s"]
    missing_timing_case_ids = sorted(set(selected_case_ids) - set(timed_case_ids))
    return {
        "schema_version": RUNTIME_TIMING_SUMMARY_SCHEMA_VERSION,
        "case_count": len(selected_case_ids),
        "case_ids": selected_case_ids,
        "timed_case_count": len(timed_case_ids),
        "timed_case_ids": timed_case_ids,
        "missing_timing_case_ids": missing_timing_case_ids,
        "split_counts": dict(sorted(split_counts.items())),
        "timing_count": len(split_total_values),
        "evaluation_split_total_s": evaluation_split_total_s,
        "shared_context_total_s": float(shared_context_summary["total_s"]),
        "shared_context_unfiltered_total_s": float(
            shared_context_summary["unfiltered_total_s"]
        ),
        "shared_context_included_case_ids": shared_context_summary["included_case_ids"],
        "shared_context_unfiltered_case_ids": shared_context_summary[
            "unfiltered_case_ids"
        ],
        "checkpoint_load_total_s": checkpoint_load_total_s,
        "checkpoint_comparable_total_s": checkpoint_comparable_total_s,
        "end_to_end_total_s": end_to_end_total_s,
        "split_totals_s": {
            split: float(total_s)
            for split, total_s in sorted(split_totals_s.items())
        },
        "stage_totals_s": {
            stage: float(total_s)
            for stage, total_s in sorted(stage_totals_s.items())
        },
        "case_totals_s": case_totals_s,
        "case_split_totals_s": case_split_totals_s,
        "split_total_s_summary": _numeric_summary(split_total_values),
    }


def runtime_timing_summary_delta(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, dict[str, float | None]]:
    """Compare two runtime summaries, treating lower runtime as better."""
    keys = (
        "evaluation_split_total_s",
        "checkpoint_load_total_s",
        "checkpoint_comparable_total_s",
        "shared_context_total_s",
        "end_to_end_total_s",
    )
    deltas: dict[str, dict[str, float | None]] = {}
    for key in keys:
        current_value = float(current.get(key, 0.0) or 0.0)
        baseline_value = float(baseline.get(key, 0.0) or 0.0)
        deltas[key] = {
            "baseline_s": baseline_value,
            "current_s": current_value,
            "delta_s": current_value - baseline_value,
            "ratio_to_baseline": (
                None if baseline_value <= 0.0 else current_value / baseline_value
            ),
            "speedup_vs_baseline": (
                None if current_value <= 0.0 else baseline_value / current_value
            ),
        }
    return deltas


def runtime_environment_metadata(
    *,
    device: str | torch.device | Iterable[object] | object | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return lightweight host, device, and cache-presence metadata."""
    cache_env_keys = (
        "DATA_ROOT",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "TRANSFORMERS_CACHE",
        "TORCH_HOME",
    )
    payload: dict[str, object] = {
        "schema_version": 1,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "requested_device": _jsonable_device(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "cache_env_keys_present": {
            name: bool(os.environ.get(name))
            for name in cache_env_keys
        },
    }
    if torch.cuda.is_available():
        devices: list[dict[str, object]] = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "total_memory_bytes": int(props.total_memory),
                    "major": int(props.major),
                    "minor": int(props.minor),
                    "multi_processor_count": int(props.multi_processor_count),
                }
            )
        payload["cuda_devices"] = devices
    else:
        payload["cuda_devices"] = []
    if extra is not None:
        payload.update(dict(extra))
    return payload


def _sum_case_timing_totals(
    timings: Mapping[str, Mapping[str, Any]] | None,
    *,
    requested_cases: Iterable[str],
) -> float:
    requested = {str(case_id) for case_id in requested_cases}
    total = 0.0
    for case_id, timing in (timings or {}).items():
        if str(case_id) not in requested or not isinstance(timing, Mapping):
            continue
        total += runtime_timing_total(timing)
    return float(total)


def _sum_shared_context_timing_totals(
    timings: Mapping[str, Mapping[str, Any]] | None,
    *,
    requested_cases: Iterable[str],
    requested_splits: set[str] | None,
) -> dict[str, object]:
    requested = {str(case_id) for case_id in requested_cases}
    included_total = 0.0
    unfiltered_total = 0.0
    included_case_ids: list[str] = []
    unfiltered_case_ids: list[str] = []
    for case_id, timing in (timings or {}).items():
        case_key = str(case_id)
        if case_key not in requested or not isinstance(timing, Mapping):
            continue
        if requested_splits is None or _timing_split_scope(timing) == requested_splits:
            included_total += runtime_timing_total(timing)
            included_case_ids.append(case_key)
        else:
            unfiltered_total += runtime_timing_total(timing)
            unfiltered_case_ids.append(case_key)
    return {
        "total_s": float(included_total),
        "unfiltered_total_s": float(unfiltered_total),
        "included_case_ids": sorted(included_case_ids),
        "unfiltered_case_ids": sorted(unfiltered_case_ids),
    }


def _timing_split_scope(timing: Mapping[str, Any]) -> set[str] | None:
    metadata = timing.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    splits = metadata.get("splits")
    if isinstance(splits, Iterable) and not isinstance(splits, (str, bytes, Mapping)):
        return {str(getattr(split, "value", split)) for split in splits}
    split = metadata.get("split")
    if split is None:
        return None
    return {str(getattr(split, "value", split))}


def _numeric_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    numeric_values = [float(value) for value in values]
    if not numeric_values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
        }
    return {
        "count": len(numeric_values),
        "min": min(numeric_values),
        "max": max(numeric_values),
        "mean": float(statistics.mean(numeric_values)),
        "median": float(statistics.median(numeric_values)),
    }


def _jsonable_device(device: object | None) -> object:
    if device is None:
        return None
    if isinstance(device, (str, bytes)):
        return str(device)
    if isinstance(device, Iterable) and not isinstance(device, Mapping):
        return [str(item) for item in device]
    return str(device)


def _execution_result_payload(
    value: ExecutionPlan | ExecutionObservation,
) -> dict[str, object]:
    """Return a fresh JSON-compatible plan or observation mapping."""
    if isinstance(value, (ExecutionPlan, ExecutionObservation)):
        return value.to_dict()
    raise TypeError("execution results must be an execution plan or observation")


__all__ = [
    "EXECUTION_PLAN_SCHEMA_VERSION",
    "ExecutionOption",
    "ExecutionObservation",
    "ExecutionPlan",
    "ExecutionPlanError",
    "LOAD_STAGE",
    "METRICS_STAGE",
    "PREDICTION_STAGE",
    "PREPROCESS_STAGE",
    "RUNTIME_TIMING_SCHEMA_VERSION",
    "RUNTIME_TIMING_SUMMARY_SCHEMA_VERSION",
    "RuntimeTimingRecorder",
    "SUPPORT_FEATURE_STAGE",
    "STAGE_TIMING_FILENAME",
    "TOTAL_STAGE",
    "WorkloadSnapshot",
    "empty_runtime_timing",
    "execute_execution_options",
    "resolve_execution_plan",
    "runtime_environment_metadata",
    "runtime_timing_stage_total",
    "runtime_timing_stages",
    "runtime_timing_summary_delta",
    "runtime_timing_total",
    "summarize_runtime_timings",
    "synchronize_runtime_devices",
]
