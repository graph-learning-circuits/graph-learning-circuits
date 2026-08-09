from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from enum import IntEnum
import gc
import json
import weakref

import pytest
import torch

import mi.evaluation as evaluation
from mi.evaluation.runtime_timing import (
    ExecutionObservation,
    ExecutionOption,
    ExecutionPlan,
    ExecutionPlanError,
    LOAD_STAGE,
    PREDICTION_STAGE,
    RuntimeTimingRecorder,
    empty_runtime_timing,
    execute_execution_options,
    runtime_environment_metadata,
    runtime_timing_stage_total,
    runtime_timing_summary_delta,
    runtime_timing_total,
    resolve_execution_plan,
    summarize_runtime_timings,
    WorkloadSnapshot,
)
from mi.utils.memory_profile import (
    AllocationSnapshot,
    CudaDeviceAllocationSnapshot,
    capture_allocation_snapshot,
)


def _allocation_snapshot(
    *,
    free_memory_bytes: int,
    total_memory_bytes: int = 16 * 1024 ** 3,
    device_name: str = "Test GPU",
) -> AllocationSnapshot:
    return AllocationSnapshot(
        device_source="explicit",
        cuda_devices=(
            CudaDeviceAllocationSnapshot(
                device="cuda:0",
                name=device_name,
                total_memory_bytes=total_memory_bytes,
                free_memory_bytes=free_memory_bytes,
                allocated_memory_bytes=0,
                reserved_memory_bytes=0,
                compute_capability_major=9,
                compute_capability_minor=0,
                multi_processor_count=120,
            ),
        ),
        host_available_memory_bytes=64 * 1024 ** 3,
        host_total_memory_bytes=128 * 1024 ** 3,
        cpu_count=8,
        scratch_source="explicit",
        scratch_path="/scratch/job",
        scratch_available_bytes=100 * 1024 ** 3,
    )


def _workload_snapshot(*, devices: tuple[str, ...] = ("cuda:0",)) -> WorkloadSnapshot:
    return WorkloadSnapshot(
        name="feature_attention_eval",
        phase="evaluation",
        dtype="torch.float32",
        devices=devices,
        static_memory_bytes=1 * 1024 ** 3,
        static_memory_basis="estimated",
        item_count=1000,
        context_count=1000,
        feature_element_count=20_000,
        graph_node_count=110,
        graph_message_count=5_572,
        edge_count=479,
        backward=False,
        dropout_active=False,
    )


def _execution_options() -> tuple[ExecutionOption, ...]:
    return (
        ExecutionOption(
            name="batch_32",
            effective_controls=(("max_batch_size", 32),),
            working_memory_bytes=8 * 1024 ** 3,
            memory_basis="estimated",
            predicted_chunk_count=32,
            predicted_item_count=1000,
            predicted_bytes=8 * 1024 ** 3,
        ),
        ExecutionOption(
            name="batch_16",
            effective_controls=(("max_batch_size", 16),),
            working_memory_bytes=4 * 1024 ** 3,
            memory_basis="measured",
            predicted_chunk_count=63,
            predicted_item_count=1000,
            predicted_bytes=4 * 1024 ** 3,
            fallback="smaller batch",
        ),
    )


def test_runtime_timing_recorder_accumulates_named_stages():
    recorder = RuntimeTimingRecorder(metadata={"method": "demo"})

    with recorder.stage(PREDICTION_STAGE):
        pass
    recorder.add(PREDICTION_STAGE, 0.25)
    payload = recorder.to_dict()

    assert payload["schema_version"] == 1
    assert payload["metadata"] == {"method": "demo"}
    assert payload["stages"][PREDICTION_STAGE] >= 0.25
    assert runtime_timing_total(payload) >= payload["stages"][PREDICTION_STAGE]


def test_execution_plan_api_is_lazily_exported():
    assert evaluation.ExecutionOption is ExecutionOption
    assert evaluation.ExecutionObservation is ExecutionObservation
    assert evaluation.ExecutionPlan is ExecutionPlan
    assert evaluation.ExecutionPlanError is ExecutionPlanError
    assert evaluation.WorkloadSnapshot is WorkloadSnapshot
    assert evaluation.execute_execution_options is execute_execution_options
    assert evaluation.resolve_execution_plan is resolve_execution_plan


def _automatic_execution_options() -> tuple[ExecutionOption, ...]:
    gib = 1024 ** 3
    return (
        ExecutionOption(
            name="high_throughput",
            effective_controls=(("max_batch_size", 32),),
            working_memory_bytes=8 * gib,
            memory_basis="estimated",
            memory_source="synthetic_shape_formula_v1",
            predicted_chunk_count=32,
            predicted_item_count=1000,
            predicted_bytes=8 * gib,
        ),
        ExecutionOption(
            name="medium_throughput",
            effective_controls=(("max_batch_size", 16),),
            working_memory_bytes=4 * gib,
            memory_basis="estimated",
            memory_source="synthetic_shape_formula_v1",
            predicted_chunk_count=63,
            predicted_item_count=1000,
            predicted_bytes=4 * gib,
            fallback="capacity selected a smaller exact-equivalent option",
        ),
        ExecutionOption(
            name="low_memory",
            effective_controls=(("max_batch_size", 8),),
            working_memory_bytes=1 * gib,
            memory_basis="measured",
            memory_source="synthetic_calibration_receipt_v1",
            predicted_chunk_count=125,
            predicted_item_count=1000,
            predicted_bytes=1 * gib,
            fallback="capacity selected the lowest-memory exact-equivalent option",
        ),
    )


def test_automatic_execution_selects_by_capacity_and_restarts_cleanly_after_oom():
    attempted: list[str] = []
    restarted: list[str] = []
    snapshots: list[str] = []
    attempt_state_references: list[weakref.ReferenceType[object]] = []

    class AttemptState:
        pass

    def allocation_snapshot() -> AllocationSnapshot:
        snapshots.append("snapshot")
        return _allocation_snapshot(
            free_memory_bytes=7 * 1024 ** 3,
            device_name="Unfamiliar Accelerator",
        )

    def run_attempt(plan: ExecutionPlan):
        attempted.append(plan.option_name)
        if plan.option_name == "medium_throughput":
            attempt_state = AttemptState()
            attempt_state_references.append(weakref.ref(attempt_state))
            raise torch.cuda.OutOfMemoryError("synthetic CUDA OOM")
        return (
            (0.25, 0.75),
            ExecutionObservation(
                realized_chunk_count=125,
                realized_item_count=1000,
                realized_bytes=768 * 1024 ** 2,
                peak_cuda_allocated_bytes=2 * 1024 ** 3,
                peak_cuda_reserved_bytes=3 * 1024 ** 3,
            ),
        )

    def restart_after_oom(plan: ExecutionPlan, error: BaseException) -> None:
        gc.collect()
        assert error.__traceback__ is None
        assert attempt_state_references[-1]() is None
        restarted.append(plan.option_name)

    value, plan, observation = execute_execution_options(
        allocation_snapshot=allocation_snapshot,
        workload=_workload_snapshot(),
        resolved_controls={"max_batch_size": 8},
        requested_controls=None,
        options=_automatic_execution_options(),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="complete ordered output parity",
        no_safe_choice_fallback="stop without execution",
        run_attempt=run_attempt,
        restart_after_oom=restart_after_oom,
    )

    assert value == (0.25, 0.75)
    assert snapshots == ["snapshot", "snapshot"]
    assert attempted == ["medium_throughput", "low_memory"]
    assert restarted == ["medium_throughput"]
    assert plan.option_name == "low_memory"
    assert plan.working_memory_source == "synthetic_calibration_receipt_v1"
    assert "capacity selected" in plan.fallback
    assert "CUDA out of memory" in plan.fallback
    assert observation.attempted_option_names == (
        "medium_throughput",
        "low_memory",
    )
    assert observation.oom_fallback_count == 1
    payload = RuntimeTimingRecorder(
        execution_plan=plan,
        execution_observation=observation,
    ).to_dict()
    assert payload["execution_plan"]["memory_basis"]["working_source"] == (
        "synthetic_calibration_receipt_v1"
    )
    assert payload["execution_observation"]["attempted_option_names"] == [
        "medium_throughput",
        "low_memory",
    ]


def test_fixed_execution_oom_fails_without_substituting_an_option():
    attempted: list[str] = []
    restarted: list[str] = []

    def run_attempt(plan: ExecutionPlan):
        attempted.append(plan.option_name)
        raise torch.cuda.OutOfMemoryError("synthetic CUDA OOM")

    with pytest.raises(ExecutionPlanError, match="explicit option failed") as error:
        execute_execution_options(
            allocation_snapshot=lambda: _allocation_snapshot(
                free_memory_bytes=12 * 1024 ** 3
            ),
            workload=_workload_snapshot(),
            resolved_controls={"max_batch_size": 8},
            requested_controls={"max_batch_size": 16},
            options=_automatic_execution_options(),
            required_headroom_bytes=2 * 1024 ** 3,
            equivalence_gate="complete ordered output parity",
            no_safe_choice_fallback="stop without execution",
            run_attempt=run_attempt,
            restart_after_oom=lambda plan, _error: restarted.append(plan.option_name),
        )

    assert attempted == ["medium_throughput"]
    assert restarted == ["medium_throughput"]
    assert error.value.attempted_option_names == ("medium_throughput",)
    assert error.value.plan.option_name == "medium_throughput"
    assert error.value.plan.effective_controls == (("max_batch_size", 16),)


def test_fixed_execution_requires_a_complete_explicit_control_set():
    options = tuple(
        replace(
            option,
            effective_controls=(
                *option.effective_controls,
                ("prefetch_count", 2),
            ),
        )
        for option in _automatic_execution_options()
    )

    with pytest.raises(ValueError, match="every operational control"):
        execute_execution_options(
            allocation_snapshot=lambda: _allocation_snapshot(
                free_memory_bytes=12 * 1024 ** 3
            ),
            workload=_workload_snapshot(),
            resolved_controls={"max_batch_size": 8, "prefetch_count": 2},
            requested_controls={"max_batch_size": 16},
            options=options,
            required_headroom_bytes=2 * 1024 ** 3,
            equivalence_gate="complete ordered output parity",
            no_safe_choice_fallback="stop without execution",
            run_attempt=lambda _plan: None,
            restart_after_oom=lambda _plan, _error: None,
        )


def test_automatic_execution_fails_closed_before_running_without_a_safe_option():
    ran = False

    def run_attempt(_plan: ExecutionPlan):
        nonlocal ran
        ran = True

    with pytest.raises(ExecutionPlanError, match="required headroom") as error:
        execute_execution_options(
            allocation_snapshot=lambda: _allocation_snapshot(
                free_memory_bytes=4 * 1024 ** 3
            ),
            workload=_workload_snapshot(),
            resolved_controls={"max_batch_size": 8},
            requested_controls=None,
            options=_automatic_execution_options(),
            required_headroom_bytes=4 * 1024 ** 3,
            equivalence_gate="complete ordered output parity",
            no_safe_choice_fallback="stop without execution",
            run_attempt=run_attempt,
            restart_after_oom=lambda _plan, _error: None,
        )

    assert not ran
    assert error.value.plan.status == "no_safe_choice"
    assert error.value.attempted_option_names == ()


def test_automatic_execution_propagates_non_oom_failures_without_restart():
    restarted = False

    def restart_after_oom(_plan: ExecutionPlan, _error: BaseException) -> None:
        nonlocal restarted
        restarted = True

    with pytest.raises(RuntimeError, match="scientific failure"):
        execute_execution_options(
            allocation_snapshot=lambda: _allocation_snapshot(
                free_memory_bytes=12 * 1024 ** 3
            ),
            workload=_workload_snapshot(),
            resolved_controls={"max_batch_size": 8},
            requested_controls=None,
            options=_automatic_execution_options(),
            required_headroom_bytes=2 * 1024 ** 3,
            equivalence_gate="complete ordered output parity",
            no_safe_choice_fallback="stop without execution",
            run_attempt=lambda _plan: (_ for _ in ()).throw(
                RuntimeError("scientific failure")
            ),
            restart_after_oom=restart_after_oom,
        )

    assert not restarted


def test_automatic_execution_requires_memory_source_and_distinct_controls():
    options = _automatic_execution_options()
    base_kwargs = {
        "allocation_snapshot": lambda: _allocation_snapshot(
            free_memory_bytes=12 * 1024 ** 3
        ),
        "workload": _workload_snapshot(),
        "resolved_controls": {"max_batch_size": 8},
        "requested_controls": None,
        "required_headroom_bytes": 2 * 1024 ** 3,
        "equivalence_gate": "complete ordered output parity",
        "no_safe_choice_fallback": "stop without execution",
        "run_attempt": lambda _plan: None,
        "restart_after_oom": lambda _plan, _error: None,
    }

    with pytest.raises(ValueError, match="memory source"):
        execute_execution_options(
            **base_kwargs,
            options=(replace(options[0], memory_source=None),),
        )
    with pytest.raises(ValueError, match="distinct controls"):
        execute_execution_options(
            **base_kwargs,
            options=(
                options[0],
                replace(
                    options[1],
                    effective_controls=options[0].effective_controls,
                ),
            ),
        )


@pytest.mark.parametrize(
    "workload",
    [
        replace(_workload_snapshot(), phase="training"),
        replace(_workload_snapshot(), backward=True),
        replace(_workload_snapshot(), dropout_active=True),
        replace(_workload_snapshot(), devices=("cuda:0", "cuda:1")),
    ],
)
def test_automatic_execution_rejects_training_or_multiple_devices(workload):
    with pytest.raises(ValueError):
        execute_execution_options(
            allocation_snapshot=lambda: _allocation_snapshot(
                free_memory_bytes=12 * 1024 ** 3
            ),
            workload=workload,
            resolved_controls={"max_batch_size": 8},
            requested_controls=None,
            options=_automatic_execution_options(),
            required_headroom_bytes=2 * 1024 ** 3,
            equivalence_gate="complete ordered output parity",
            no_safe_choice_fallback="stop without execution",
            run_attempt=lambda _plan: None,
            restart_after_oom=lambda _plan, _error: None,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_execution_plan_capacity_canary_on_allocated_cuda_device():
    gib = 1024 ** 3
    allocation = capture_allocation_snapshot(devices="cuda:0")
    options = (
        ExecutionOption(
            name="large_capacity",
            effective_controls=(("capacity_bytes", 120 * gib),),
            working_memory_bytes=120 * gib,
            memory_basis="estimated",
            memory_source="capacity_canary_v1",
        ),
        ExecutionOption(
            name="high_capacity",
            effective_controls=(("capacity_bytes", 60 * gib),),
            working_memory_bytes=60 * gib,
            memory_basis="estimated",
            memory_source="capacity_canary_v1",
        ),
        ExecutionOption(
            name="medium_capacity",
            effective_controls=(("capacity_bytes", 32 * gib),),
            working_memory_bytes=32 * gib,
            memory_basis="estimated",
            memory_source="capacity_canary_v1",
        ),
        ExecutionOption(
            name="minimum_capacity",
            effective_controls=(("capacity_bytes", 0),),
            working_memory_bytes=0,
            memory_basis="estimated",
            memory_source="capacity_canary_v1",
        ),
    )
    workload = WorkloadSnapshot(
        name="capacity_canary",
        phase="evaluation",
        dtype="torch.float32",
        devices=("cuda:0",),
        static_memory_bytes=0,
        static_memory_basis="measured",
    )
    plan = resolve_execution_plan(
        allocation=allocation,
        workload=workload,
        resolved_controls={"capacity_bytes": 0},
        requested_controls=None,
        options=options,
        required_headroom_bytes=0,
        equivalence_gate="selection only; no tensor output",
        no_safe_choice_fallback="stop without execution",
    )
    expected = next(
        option.name
        for option in options
        if allocation.available_memory_bytes_for(("cuda:0",))
        >= option.working_memory_bytes
    )

    assert plan.status == "resolved"
    assert plan.option_name == expected
    print(
        json.dumps(
            {
                "device": allocation.cuda_devices[0].name,
                "total_memory_bytes": allocation.cuda_devices[0].total_memory_bytes,
                "available_memory_bytes": plan.available_memory_bytes,
                "selected_option": plan.option_name,
                "headroom_after_plan_bytes": plan.headroom_after_plan_bytes,
            },
            sort_keys=True,
        )
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_automatic_execution_releases_failed_cuda_attempt_before_retry():
    options = (
        ExecutionOption(
            name="bounded_failed_attempt",
            effective_controls=(("allocation", "bounded_failed_attempt"),),
            working_memory_bytes=4 * 1024 ** 2,
            memory_basis="estimated",
            memory_source="bounded_cuda_retry_canary_v1",
        ),
        ExecutionOption(
            name="bounded_allocation",
            effective_controls=(("allocation", "one_element"),),
            working_memory_bytes=4,
            memory_basis="estimated",
            memory_source="bounded_cuda_retry_canary_v1",
        ),
    )
    restarted: list[str] = []
    failed_tensor_references: list[weakref.ReferenceType[torch.Tensor]] = []
    baseline_allocated_bytes = torch.cuda.memory_allocated("cuda:0")

    def run_attempt(plan: ExecutionPlan):
        if plan.option_name == "bounded_failed_attempt":
            failed_tensor = torch.empty(
                (1024 ** 2,),
                dtype=torch.float32,
                device="cuda:0",
            )
            failed_tensor_references.append(weakref.ref(failed_tensor))
            raise torch.cuda.OutOfMemoryError("synthetic bounded CUDA retry")
        output = torch.ones((), dtype=torch.float32, device="cuda:0")
        torch.cuda.synchronize("cuda:0")
        return (
            float(output.item()),
            ExecutionObservation(
                realized_chunk_count=1,
                realized_item_count=1,
                realized_bytes=output.element_size(),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated("cuda:0"),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved("cuda:0"),
            ),
        )

    def restart_after_oom(plan: ExecutionPlan, error: BaseException) -> None:
        assert error.__traceback__ is None
        restarted.append(plan.option_name or "")
        gc.collect()
        assert failed_tensor_references[-1]() is None
        torch.cuda.empty_cache()
        assert torch.cuda.memory_allocated("cuda:0") <= baseline_allocated_bytes

    value, plan, observation = execute_execution_options(
        allocation_snapshot=lambda: capture_allocation_snapshot(devices="cuda:0"),
        workload=WorkloadSnapshot(
            name="bounded_cuda_retry_canary",
            phase="evaluation",
            dtype="torch.float32",
            devices=("cuda:0",),
            static_memory_bytes=0,
            static_memory_basis="measured",
            item_count=1,
        ),
        resolved_controls={"allocation": "one_element"},
        requested_controls=None,
        options=options,
        required_headroom_bytes=0,
        equivalence_gate="selection canary; successful output is one scalar",
        no_safe_choice_fallback="stop without execution",
        run_attempt=run_attempt,
        restart_after_oom=restart_after_oom,
    )

    assert value == 1.0
    assert plan.option_name == "bounded_allocation"
    assert restarted == ["bounded_failed_attempt"]
    assert observation.attempted_option_names == (
        "bounded_failed_attempt",
        "bounded_allocation",
    )
    assert observation.oom_fallback_count == 1


def test_execution_plan_uses_lower_memory_option_for_omitted_control():
    plan = resolve_execution_plan(
        allocation=_allocation_snapshot(free_memory_bytes=7 * 1024 ** 3),
        workload=_workload_snapshot(),
        resolved_controls={"max_batch_size": 8},
        requested_controls=None,
        options=_execution_options(),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="complete score and metric parity",
        no_safe_choice_fallback="stop without execution",
    )
    payload = plan.to_dict()

    assert payload["status"] == "resolved"
    assert payload["option_name"] == "batch_16"
    assert payload["controls"] == [
        {
            "name": "max_batch_size",
            "request_kind": "omitted",
            "resolved_value": 8,
            "effective_value": 16,
        }
    ]
    assert payload["required_memory_bytes"] == 5 * 1024 ** 3
    assert payload["headroom_after_plan_bytes"] == 2 * 1024 ** 3
    assert payload["memory_basis"] == {
        "static": "estimated",
        "working": "measured",
    }
    assert payload["predicted_chunk_count"] == 63
    assert payload["predicted_item_count"] == 1000
    assert payload["predicted_bytes"] == 4 * 1024 ** 3
    assert payload["fallback"] == "smaller batch"
    assert payload["equivalence_gate"] == "complete score and metric parity"
    with pytest.raises(FrozenInstanceError):
        plan.status = "changed"


def test_execution_plan_does_not_fallback_away_from_explicit_override():
    plan = resolve_execution_plan(
        allocation=_allocation_snapshot(free_memory_bytes=10 * 1024 ** 3),
        workload=_workload_snapshot(),
        resolved_controls={"max_batch_size": 8},
        requested_controls={"max_batch_size": 32},
        options=_execution_options(),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="complete score and metric parity",
        no_safe_choice_fallback="stop without execution",
    )
    payload = plan.to_dict()

    assert payload["status"] == "no_safe_choice"
    assert payload["controls"] == [
        {
            "name": "max_batch_size",
            "request_kind": "explicit",
            "resolved_value": 8,
            "requested_value": 32,
        }
    ]
    assert payload["option_name"] is None
    assert payload["fallback"] == "stop without execution"
    assert payload["reason"] == "no legal option leaves the required headroom"


@pytest.mark.parametrize("option_value", [True, 1.0])
def test_execution_plan_matches_explicit_overrides_by_type_and_value(option_value):
    plan = resolve_execution_plan(
        allocation=_allocation_snapshot(free_memory_bytes=10 * 1024 ** 3),
        workload=_workload_snapshot(),
        resolved_controls={"max_batch_size": 1},
        requested_controls={"max_batch_size": 1},
        options=(
            ExecutionOption(
                name="different_scalar_type",
                effective_controls=(("max_batch_size", option_value),),
                working_memory_bytes=0,
                memory_basis="estimated",
            ),
        ),
        required_headroom_bytes=0,
        equivalence_gate="complete score parity",
        no_safe_choice_fallback="stop without execution",
    )

    assert plan.status == "no_safe_choice"
    assert plan.reason == "no legal option matches the explicit controls"


def test_execution_plan_uses_only_the_workload_devices():
    cuda_0 = _allocation_snapshot(free_memory_bytes=10 * 1024 ** 3).cuda_devices[0]
    cuda_1 = replace(cuda_0, device="cuda:1", free_memory_bytes=1 * 1024 ** 3)
    allocation = replace(
        _allocation_snapshot(free_memory_bytes=10 * 1024 ** 3),
        cuda_devices=(cuda_0, cuda_1),
    )

    plan = resolve_execution_plan(
        allocation=allocation,
        workload=_workload_snapshot(devices=("cuda:0",)),
        resolved_controls={"max_batch_size": 8},
        requested_controls=None,
        options=_execution_options(),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="complete score parity",
        no_safe_choice_fallback="stop without execution",
    )

    assert plan.status == "resolved"
    assert plan.available_memory_bytes == 10 * 1024 ** 3


@pytest.mark.parametrize("devices", [("cuda:1",), ("cuda:0", "cuda:1")])
def test_execution_plan_fails_closed_when_workload_devices_were_not_observed(devices):
    plan = resolve_execution_plan(
        allocation=_allocation_snapshot(free_memory_bytes=10 * 1024 ** 3),
        workload=_workload_snapshot(devices=devices),
        resolved_controls={"max_batch_size": 8},
        requested_controls=None,
        options=_execution_options(),
        required_headroom_bytes=0,
        equivalence_gate="complete score parity",
        no_safe_choice_fallback="stop without execution",
    )

    assert plan.status == "no_safe_choice"
    assert plan.reason == "available memory is not known"


def test_execution_plan_does_not_use_host_memory_for_cuda_workload():
    allocation = replace(
        _allocation_snapshot(free_memory_bytes=10 * 1024 ** 3),
        cuda_devices=(),
    )
    plan = resolve_execution_plan(
        allocation=allocation,
        workload=_workload_snapshot(),
        resolved_controls={"max_batch_size": 8},
        requested_controls=None,
        options=_execution_options(),
        required_headroom_bytes=0,
        equivalence_gate="complete score parity",
        no_safe_choice_fallback="stop without execution",
    )

    assert plan.status == "no_safe_choice"
    assert plan.available_memory_bytes is None


def test_execution_plan_uses_host_memory_only_for_cpu_workloads():
    allocation = replace(
        _allocation_snapshot(free_memory_bytes=1),
        host_available_memory_bytes=10 * 1024 ** 3,
    )
    plan = resolve_execution_plan(
        allocation=allocation,
        workload=_workload_snapshot(devices=("cpu",)),
        resolved_controls={"max_batch_size": 8},
        requested_controls=None,
        options=_execution_options(),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="complete score parity",
        no_safe_choice_fallback="stop without execution",
    )

    assert plan.status == "resolved"
    assert plan.available_memory_bytes == 10 * 1024 ** 3


def test_execution_plan_distinguishes_explicit_none_from_omission():
    option = ExecutionOption(
        name="checkpoint_cache_policy",
        effective_controls=(("operator_factor_cache", None),),
        working_memory_bytes=0,
        memory_basis="estimated",
    )
    plan = resolve_execution_plan(
        allocation=_allocation_snapshot(free_memory_bytes=10 * 1024 ** 3),
        workload=_workload_snapshot(),
        resolved_controls={"operator_factor_cache": True},
        requested_controls={"operator_factor_cache": None},
        options=(option,),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="ordered score parity",
        no_safe_choice_fallback="stop without execution",
    )

    assert plan.to_dict()["controls"] == [
        {
            "name": "operator_factor_cache",
            "request_kind": "explicit",
            "resolved_value": True,
            "requested_value": None,
            "effective_value": None,
        }
    ]


def test_runtime_timing_records_plan_and_measured_realization_only_when_supplied():
    plan = resolve_execution_plan(
        allocation=_allocation_snapshot(free_memory_bytes=12 * 1024 ** 3),
        workload=_workload_snapshot(),
        resolved_controls={"max_batch_size": 8},
        requested_controls={"max_batch_size": 16},
        options=_execution_options(),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="complete score and metric parity",
        no_safe_choice_fallback="stop without execution",
    )
    observation = ExecutionObservation(
        realized_chunk_count=63,
        realized_item_count=1000,
        realized_bytes=3 * 1024 ** 3,
        peak_host_rss_bytes=6 * 1024 ** 3,
        peak_cuda_allocated_bytes=4 * 1024 ** 3,
        peak_cuda_reserved_bytes=5 * 1024 ** 3,
    )
    payload = RuntimeTimingRecorder(
        execution_plan=plan,
        execution_observation=observation,
    ).to_dict()

    assert payload["execution_plan"]["status"] == "resolved"
    assert payload["execution_observation"] == {
        "basis": "measured",
        "realized_chunk_count": 63,
        "realized_item_count": 1000,
        "realized_bytes": 3 * 1024 ** 3,
        "peak_host_rss_bytes": 6 * 1024 ** 3,
        "peak_cuda_allocated_bytes": 4 * 1024 ** 3,
        "peak_cuda_reserved_bytes": 5 * 1024 ** 3,
    }
    json.dumps(payload)
    with pytest.raises(ValueError, match="complete selected option"):
        replace(plan, option_name=None)


def test_execution_types_reject_mutable_or_noninteger_state():
    class BatchSize(IntEnum):
        SMALL = 1

    snapshot = _allocation_snapshot(free_memory_bytes=10 * 1024 ** 3)
    with pytest.raises(TypeError, match="tuple of CUDA device snapshots"):
        replace(snapshot, cuda_devices=list(snapshot.cuda_devices))
    with pytest.raises(TypeError, match="non-negative integer"):
        replace(_workload_snapshot(), static_memory_bytes=True)
    with pytest.raises(TypeError, match="non-negative integer"):
        replace(_execution_options()[0], working_memory_bytes=1.5)
    with pytest.raises(TypeError, match="must be booleans"):
        replace(_workload_snapshot(), backward=[])
    with pytest.raises(TypeError, match="JSON scalar"):
        replace(
            _execution_options()[0],
            effective_controls=(("max_batch_size", BatchSize.SMALL),),
        )
    with pytest.raises(TypeError, match="execution plan or observation"):
        RuntimeTimingRecorder(execution_plan={"status": "resolved"}).to_dict()
    with pytest.raises(ValueError, match="must match attempted options"):
        ExecutionObservation(
            realized_chunk_count=1,
            realized_item_count=1,
            realized_bytes=1,
            attempted_option_names=("first", "second"),
            oom_fallback_count=0,
        )


def test_execution_option_preserves_original_positional_constructor_contract():
    option = ExecutionOption(
        "positional",
        (("max_batch_size", 8),),
        1024,
        "estimated",
        2,
        16,
        512,
        "later option",
    )

    assert option.predicted_chunk_count == 2
    assert option.predicted_item_count == 16
    assert option.predicted_bytes == 512
    assert option.fallback == "later option"
    assert option.memory_source is None


def test_execution_plan_rejects_capacity_or_static_memory_inconsistency():
    plan = resolve_execution_plan(
        allocation=_allocation_snapshot(free_memory_bytes=7 * 1024 ** 3),
        workload=_workload_snapshot(),
        resolved_controls={"max_batch_size": 8},
        requested_controls=None,
        options=_execution_options(),
        required_headroom_bytes=2 * 1024 ** 3,
        equivalence_gate="complete score parity",
        no_safe_choice_fallback="stop without execution",
    )

    with pytest.raises(ValueError, match="workload device placement"):
        replace(
            plan,
            available_memory_bytes=plan.available_memory_bytes + 1,
            headroom_after_plan_bytes=plan.headroom_after_plan_bytes + 1,
        )
    with pytest.raises(ValueError, match="complete selected option"):
        replace(
            plan,
            required_memory_bytes=plan.workload.static_memory_bytes - 1,
            headroom_after_plan_bytes=(
                plan.available_memory_bytes - plan.workload.static_memory_bytes + 1
            ),
        )


def test_runtime_timing_recorder_synchronizes_multiple_cuda_devices(monkeypatch):
    synchronized_devices: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda device=None: synchronized_devices.append(str(device)),
    )
    recorder = RuntimeTimingRecorder(device=["cuda:0", "cuda:1"])

    with recorder.stage(PREDICTION_STAGE):
        pass

    assert synchronized_devices == ["cuda:0", "cuda:1", "cuda:0", "cuda:1"]


def test_empty_runtime_timing_is_schema_compatible():
    payload = empty_runtime_timing(metadata={"scope": "legacy"})

    assert payload == {
        "schema_version": 1,
        "total_s": 0.0,
        "stages": {},
        "metadata": {"scope": "legacy"},
    }
    assert runtime_timing_total(None) == 0.0


def test_summarize_runtime_timings_separates_shared_and_checkpoint_costs():
    runtime_timings = {
        "gpt2_ioi": {
            "val": {
                "total_s": 1.5,
                "stages": {
                    PREDICTION_STAGE: 1.0,
                    "metrics_s": 0.5,
                },
            },
            "test": {
                "total_s": 2.5,
                "stages": {
                    PREDICTION_STAGE: 2.0,
                    "metrics_s": 0.5,
                },
            },
        },
        "qwen2.5_ioi": {
            "val": {
                "total_s": 4.0,
                "stages": {
                    PREDICTION_STAGE: 3.0,
                    "metrics_s": 1.0,
                },
            },
        },
    }
    shared = {
        "gpt2_ioi": {
            "total_s": 10.0,
            "stages": {LOAD_STAGE: 10.0},
            "metadata": {"splits": ["val", "test"]},
        },
        "qwen2.5_ioi": {
            "total_s": 20.0,
            "stages": {LOAD_STAGE: 20.0},
            "metadata": {"splits": ["val"]},
        },
    }
    checkpoint_load = {
        "gpt2_ioi": {"total_s": 3.0, "stages": {LOAD_STAGE: 3.0}},
        "qwen2.5_ioi": {"total_s": 4.0, "stages": {LOAD_STAGE: 4.0}},
    }

    summary = summarize_runtime_timings(
        runtime_timings,
        shared_context_runtime_timings=shared,
        checkpoint_load_runtime_timings=checkpoint_load,
        case_ids=["gpt2_ioi"],
        split_names=["val", "test"],
    )

    assert summary["case_ids"] == ["gpt2_ioi"]
    assert summary["timing_count"] == 2
    assert summary["evaluation_split_total_s"] == 4.0
    assert summary["shared_context_total_s"] == 10.0
    assert summary["checkpoint_load_total_s"] == 3.0
    assert summary["checkpoint_comparable_total_s"] == 7.0
    assert summary["end_to_end_total_s"] == 17.0
    assert summary["timed_case_ids"] == ["gpt2_ioi"]
    assert summary["missing_timing_case_ids"] == []
    assert summary["stage_totals_s"][PREDICTION_STAGE] == 3.0
    assert summary["split_counts"] == {"test": 1, "val": 1}


def test_summarize_runtime_timings_marks_unfiltered_shared_context_for_split_subsets():
    runtime_timings = {
        "gpt2_ioi": {
            "val": {"total_s": 1.0, "stages": {PREDICTION_STAGE: 1.0}},
            "test": {"total_s": 2.0, "stages": {PREDICTION_STAGE: 2.0}},
        },
    }
    shared = {
        "gpt2_ioi": {
            "total_s": 3.0,
            "stages": {LOAD_STAGE: 3.0},
            "metadata": {"splits": ["val", "test"]},
        },
    }

    summary = summarize_runtime_timings(
        runtime_timings,
        shared_context_runtime_timings=shared,
        case_ids=["gpt2_ioi", "missing_legacy_task"],
        split_names=["val"],
    )

    assert summary["case_ids"] == ["gpt2_ioi", "missing_legacy_task"]
    assert summary["timed_case_ids"] == ["gpt2_ioi"]
    assert summary["missing_timing_case_ids"] == ["missing_legacy_task"]
    assert summary["evaluation_split_total_s"] == 1.0
    assert summary["shared_context_total_s"] == 0.0
    assert summary["shared_context_unfiltered_total_s"] == 3.0
    assert summary["shared_context_unfiltered_case_ids"] == ["gpt2_ioi"]
    assert summary["checkpoint_comparable_total_s"] == 1.0
    assert summary["end_to_end_total_s"] == 1.0


def test_runtime_timing_summary_delta_reports_speedup():
    baseline = {"checkpoint_comparable_total_s": 10.0, "evaluation_split_total_s": 6.0}
    current = {"checkpoint_comparable_total_s": 5.0, "evaluation_split_total_s": 3.0}

    delta = runtime_timing_summary_delta(current, baseline)

    assert delta["checkpoint_comparable_total_s"]["delta_s"] == -5.0
    assert delta["checkpoint_comparable_total_s"]["ratio_to_baseline"] == 0.5
    assert delta["checkpoint_comparable_total_s"]["speedup_vs_baseline"] == 2.0


def test_runtime_timing_stage_total_and_environment_metadata(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("HF_HOME", "/machine/local/cache")
    timing = {"stages": {PREDICTION_STAGE: 2.0}}

    metadata = runtime_environment_metadata(device=["cpu"], extra={"scope": "test"})

    assert runtime_timing_stage_total(timing, PREDICTION_STAGE) == 2.0
    assert metadata["cuda_available"] is False
    assert metadata["requested_device"] == ["cpu"]
    assert metadata["scope"] == "test"
    assert "cache_paths" not in metadata
    assert metadata["cache_env_keys_present"]["HF_HOME"] is True
