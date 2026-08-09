import io
import json
import sys
import types
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError
from subprocess import CalledProcessError
from unittest.mock import call, patch

import pytest
import torch
from torch import nn

import mi.utils.memory_profile as memory_profile
from mi.utils.memory_profile import (
    capture_allocation_snapshot,
    cuda_telemetry_snapshot,
    emit_profile_event,
    log_cuda_memory,
    log_cuda_devices,
    log_model_devices,
    log_model_device_bytes,
    log_process_memory,
    profile_events_enabled,
    profile_mark,
    profiled_stage,
    log_tensor,
    log_tensor_mapping,
    module_parameter_bytes_by_device,
    reset_cuda_peak_memory_stats,
    synchronize_cuda_devices,
    tensor_profile_summary,
    tensor_nbytes,
    visible_cuda_devices,
)


@patch("mi.utils.memory_profile.torch.cuda.device_count", return_value=3)
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_visible_cuda_devices_returns_all_visible_devices(_mock_available, _mock_count):
    devices = visible_cuda_devices()
    assert devices == [
        torch.device("cuda:0"),
        torch.device("cuda:1"),
        torch.device("cuda:2"),
    ]


def test_capture_allocation_snapshot_records_explicit_device_and_scratch(
    monkeypatch,
    tmp_path,
):
    properties = types.SimpleNamespace(
        total_memory=48 * 1024 ** 3,
        major=8,
        minor=9,
        multi_processor_count=142,
        uuid="GPU-test",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: properties)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "Test L40S")
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _device: (40 * 1024 ** 3, 48 * 1024 ** 3),
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 2 * 1024 ** 3)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 3 * 1024 ** 3)
    monkeypatch.setattr(memory_profile, "host_meminfo_bytes", lambda: (64, 128))
    monkeypatch.setattr(memory_profile.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(
        memory_profile.shutil,
        "disk_usage",
        lambda _path: types.SimpleNamespace(free=1234),
    )

    snapshot = capture_allocation_snapshot(
        devices="cuda:1",
        scratch_path=tmp_path,
    )
    payload = snapshot.to_dict()

    assert payload["basis"] == "measured"
    assert payload["device_source"] == "explicit"
    assert payload["device_count"] == 1
    assert payload["cuda_devices"] == [
        {
            "device": "cuda:1",
            "name": "Test L40S",
            "total_memory_bytes": 48 * 1024 ** 3,
            "free_memory_bytes": 40 * 1024 ** 3,
            "allocated_memory_bytes": 2 * 1024 ** 3,
            "reserved_memory_bytes": 3 * 1024 ** 3,
            "compute_capability": [8, 9],
            "multi_processor_count": 142,
            "uuid": "GPU-test",
        }
    ]
    assert payload["scratch_source"] == "explicit"
    assert payload["scratch_path"] == str(tmp_path.resolve())
    assert payload["scratch_available_bytes"] == 1234
    assert "topology" not in payload
    assert snapshot.available_memory_bytes_for(("cuda:1",)) == 40 * 1024 ** 3
    with pytest.raises(FrozenInstanceError):
        snapshot.cpu_count = 16


def test_capture_allocation_snapshot_distinguishes_environment_defaults(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(memory_profile, "host_meminfo_bytes", lambda: (64, 128))
    monkeypatch.setattr(memory_profile.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(
        memory_profile.shutil,
        "disk_usage",
        lambda _path: types.SimpleNamespace(free=512),
    )
    monkeypatch.setenv("MI_SCRATCH_ROOT", str(tmp_path))

    snapshot = capture_allocation_snapshot()

    assert snapshot.device_source == "visible"
    assert snapshot.cuda_devices == ()
    assert snapshot.scratch_source == "environment"
    assert snapshot.available_memory_bytes_for(("cpu",)) == 64
    with pytest.raises(ValueError, match="must not be empty"):
        capture_allocation_snapshot(devices=[])
    with pytest.raises(ValueError, match="must not contain duplicates"):
        capture_allocation_snapshot(devices=["cuda:0", "cuda:0"])


def test_capture_allocation_snapshot_records_unavailable_scratch_capacity(
    monkeypatch,
    tmp_path,
):
    def unavailable_scratch(_path):
        raise OSError("unavailable")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(memory_profile, "host_meminfo_bytes", lambda: (64, 128))
    monkeypatch.setattr(memory_profile.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(
        memory_profile.shutil,
        "disk_usage",
        unavailable_scratch,
    )

    snapshot = capture_allocation_snapshot(scratch_path=tmp_path)

    assert snapshot.scratch_path == str(tmp_path.resolve())
    assert snapshot.scratch_available_bytes is None
    with pytest.raises(ValueError, match="require a path"):
        memory_profile.AllocationSnapshot(
            device_source=snapshot.device_source,
            cuda_devices=snapshot.cuda_devices,
            host_available_memory_bytes=snapshot.host_available_memory_bytes,
            host_total_memory_bytes=snapshot.host_total_memory_bytes,
            cpu_count=snapshot.cpu_count,
            scratch_source="explicit",
            scratch_path=None,
            scratch_available_bytes=None,
        )


@patch("mi.utils.memory_profile.torch.cuda.reset_peak_memory_stats")
@patch("mi.utils.memory_profile.torch.cuda.device_count", return_value=2)
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_reset_cuda_peak_memory_stats_defaults_to_all_visible_devices(
    _mock_available,
    _mock_count,
    mock_reset,
):
    reset_cuda_peak_memory_stats()

    assert mock_reset.call_args_list == [
        call(torch.device("cuda:0")),
        call(torch.device("cuda:1")),
    ]


@patch("mi.utils.memory_profile.torch.cuda.reset_peak_memory_stats")
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_reset_cuda_peak_memory_stats_deduplicates_devices(
    _mock_available,
    mock_reset,
):
    reset_cuda_peak_memory_stats(
        torch.device("cuda:1"),
        "cuda:1",
        torch.device("cuda:0"),
    )

    assert mock_reset.call_args_list == [
        call(torch.device("cuda:1")),
        call(torch.device("cuda:0")),
    ]


@patch("mi.utils.memory_profile.module_parameter_bytes_by_device")
@patch("mi.utils.memory_profile.torch.cuda.reset_peak_memory_stats")
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_reset_cuda_peak_memory_stats_expands_multi_gpu_modules(
    _mock_available,
    mock_reset,
    mock_bytes,
):
    module = nn.Linear(2, 2, bias=False)
    mock_bytes.return_value = {
        torch.device("cuda:0"): 16,
        torch.device("cuda:2"): 16,
    }

    reset_cuda_peak_memory_stats(module)

    assert mock_reset.call_args_list == [
        call(torch.device("cuda:0")),
        call(torch.device("cuda:2")),
    ]


def test_tensor_nbytes_matches_storage_size():
    tensor = torch.zeros(3, 4, dtype=torch.float16)
    assert tensor_nbytes(tensor) == 3 * 4 * 2


def test_tensor_profile_summary_reports_json_friendly_tensor_metadata():
    tensor = torch.zeros(2, 3, dtype=torch.float16, requires_grad=True)

    summary = tensor_profile_summary(tensor)

    assert summary == {
        "shape": [2, 3],
        "stride": [3, 1],
        "dtype": "torch.float16",
        "device": "cpu",
        "requires_grad": True,
        "numel": 6,
        "element_size": 2,
        "size_gib": tensor_nbytes(tensor) / (1024 ** 3),
        "storage_offset": 0,
        "is_contiguous": True,
        "storage_data_ptr": tensor.untyped_storage().data_ptr(),
        "storage_nbytes": tensor.untyped_storage().nbytes(),
    }


def test_tensor_profile_summary_distinguishes_logical_bytes_from_shared_storage():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    view = base[1:, 1:]

    base_summary = tensor_profile_summary(base)
    view_summary = tensor_profile_summary(view)

    assert view_summary["numel"] == 6
    assert view_summary["element_size"] == 4
    assert view_summary["storage_offset"] == 5
    assert view_summary["is_contiguous"] is False
    assert view_summary["storage_data_ptr"] == base_summary["storage_data_ptr"]
    assert view_summary["storage_nbytes"] == base_summary["storage_nbytes"] == 48


def test_profile_events_enabled_honors_structured_profile_env_vars():
    with patch.dict("os.environ", {}, clear=True):
        assert not profile_events_enabled()
    with patch.dict("os.environ", {"MI_PROFILE_EVENTS": "1"}, clear=True):
        assert profile_events_enabled()
    with patch.dict("os.environ", {"MI_PROFILE_JSONL": "profile.jsonl"}, clear=True):
        assert profile_events_enabled()
    with patch.dict("os.environ", {"MI_PROFILE_PATH": "profile.jsonl"}, clear=True):
        assert profile_events_enabled()
    with patch.dict("os.environ", {"MI_PROFILE": "false"}, clear=True):
        assert not profile_events_enabled()


@patch.dict("os.environ", {"MI_PROFILE_EVENTS": "1", "MI_PROFILE_STDOUT": "1"}, clear=True)
@patch("mi.utils.memory_profile.cuda_telemetry_snapshot", return_value={"cuda:0/alloc_gib": 1.25})
@patch("mi.utils.memory_profile.host_meminfo_bytes", return_value=(8 * 1024 ** 3, 16 * 1024 ** 3))
@patch("mi.utils.memory_profile.max_rss_bytes", return_value=3 * 1024 ** 3)
@patch("mi.utils.memory_profile.process_rss_bytes", return_value=2 * 1024 ** 3)
@patch("mi.utils.memory_profile.process_cpu_seconds", return_value=12.5)
@patch("mi.utils.memory_profile.time.time", return_value=123.0)
def test_profile_mark_emits_structured_json_event(
    _mock_time,
    _mock_cpu,
    _mock_rss,
    _mock_max_rss,
    _mock_host,
    _mock_cuda,
):
    tensor = torch.ones(2, 3)
    stream = io.StringIO()

    with redirect_stdout(stream):
        payload = profile_mark("test mark", tensor, answer=42)

    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("[profile] ")
    event = json.loads(lines[0][len("[profile] "):])
    assert payload == event
    assert event["event"] == "profile"
    assert event["phase"] == "mark"
    assert event["tag"] == "test mark"
    assert event["fields"] == {"answer": 42}
    assert event["rss_gib"] == 2.0
    assert event["max_rss_gib"] == 3.0
    assert event["host_avail_gib"] == 8.0
    assert event["host_total_gib"] == 16.0
    assert event["cuda"] == {"cuda:0/alloc_gib": 1.25}
    assert event["tensors"][0]["shape"] == [2, 3]


@patch.dict(
    "os.environ",
    {
        "MI_PROFILE_EVENTS": "1",
        "MI_PROFILE_STDOUT": "1",
        "MI_PROFILE_MAX_TENSOR_ITEMS": "2",
    },
    clear=True,
)
@patch("mi.utils.memory_profile.cuda_telemetry_snapshot", return_value={})
def test_profile_event_caps_serialized_tensor_items(_mock_cuda):
    tensors = tuple(torch.zeros(1) for _ in range(4))
    stream = io.StringIO()

    with redirect_stdout(stream):
        payload = emit_profile_event("many tensors", items=tensors)

    event = json.loads(stream.getvalue().splitlines()[0][len("[profile] "):])
    assert payload == event
    assert event["tensor_count"] == 4
    assert event["tensors_truncated"] == 2
    assert len(event["tensors"]) == 2


@patch("mi.utils.memory_profile.synchronize_cuda_devices")
@patch("mi.utils.memory_profile.visible_cuda_devices")
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_cuda_telemetry_snapshot_without_items_does_not_scan_visible_devices(
    _mock_available,
    mock_visible_devices,
    mock_sync,
):
    assert cuda_telemetry_snapshot() == {}
    mock_visible_devices.assert_not_called()
    mock_sync.assert_not_called()


@patch.dict("os.environ", {"MI_PROFILE_EVENTS": "1", "MI_PROFILE_STDOUT": "0"}, clear=True)
@patch("mi.utils.memory_profile.cuda_telemetry_snapshot", return_value={})
def test_emit_profile_event_writes_jsonl_without_stdout(_mock_cuda, tmp_path):
    profile_path = tmp_path / "profile.jsonl"
    stream = io.StringIO()

    with patch.dict(
        "os.environ",
        {
            "MI_PROFILE_EVENTS": "1",
            "MI_PROFILE_STDOUT": "0",
            "MI_PROFILE_JSONL": str(profile_path),
        },
        clear=True,
    ):
        with redirect_stdout(stream):
            payload = emit_profile_event("file event", fields={"x": 1})

    assert stream.getvalue() == ""
    records = [json.loads(line) for line in profile_path.read_text().splitlines()]
    assert records == [payload]
    assert records[0]["tag"] == "file event"
    assert records[0]["fields"] == {"x": 1}


@patch.dict("os.environ", {"MI_PROFILE_EVENTS": "1", "MI_PROFILE_STDOUT": "0"}, clear=True)
@patch("mi.utils.memory_profile.cuda_telemetry_snapshot", return_value={})
def test_emit_profile_event_writes_profile_path_without_stdout(_mock_cuda, tmp_path):
    profile_path = tmp_path / "profile-path.jsonl"
    stream = io.StringIO()

    with patch.dict(
        "os.environ",
        {
            "MI_PROFILE_EVENTS": "1",
            "MI_PROFILE_STDOUT": "0",
            "MI_PROFILE_PATH": str(profile_path),
        },
        clear=True,
    ):
        with redirect_stdout(stream):
            payload = emit_profile_event("path event", fields={"x": 2})

    assert stream.getvalue() == ""
    records = [json.loads(line) for line in profile_path.read_text().splitlines()]
    assert records == [payload]
    assert records[0]["tag"] == "path event"
    assert records[0]["fields"] == {"x": 2}


def test_module_parameter_bytes_by_device_counts_parameters_and_buffers():
    module = nn.Linear(3, 2, bias=False)
    module.register_buffer("buf", torch.ones(5, dtype=torch.float32))

    result = module_parameter_bytes_by_device(module)

    expected = tensor_nbytes(module.weight) + tensor_nbytes(module.buf)
    assert result == {module.weight.device: expected}


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
def test_log_model_device_bytes_reports_parameter_residency():
    module = nn.Linear(2, 2, bias=False)
    stream = io.StringIO()

    with redirect_stdout(stream):
        log_model_device_bytes("test", model=module)

    output = stream.getvalue()
    assert "[cuda-layout-bytes] test:" in output
    assert "host=" in output
    assert "pid=" in output
    assert "model=cpu:" in output


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
@patch("mi.utils.memory_profile.module_parameter_bytes_by_device")
def test_log_model_devices_reports_multi_gpu_modules(mock_bytes):
    module = nn.Linear(2, 2, bias=False)
    mock_bytes.return_value = {
        torch.device("cuda:0"): 16,
        torch.device("cuda:1"): 16,
    }
    stream = io.StringIO()

    with redirect_stdout(stream):
        log_model_devices("test", model=module)

    output = stream.getvalue()
    assert "[cuda-layout] test:" in output
    assert "model=cuda:0,cuda:1" in output


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
@patch("mi.utils.memory_profile.log_cuda_memory")
@patch("mi.utils.memory_profile.module_parameter_bytes_by_device")
def test_log_cuda_devices_expands_multi_gpu_modules(mock_bytes, mock_log_cuda_memory):
    module = nn.Linear(2, 2, bias=False)
    mock_bytes.return_value = {
        torch.device("cuda:0"): 16,
        torch.device("cuda:2"): 16,
    }

    log_cuda_devices("test", module)

    assert mock_log_cuda_memory.call_args_list == [
        call("test [cuda:0]", torch.device("cuda:0")),
        call("test [cuda:2]", torch.device("cuda:2")),
    ]


@patch("mi.utils.memory_profile.torch.cuda.synchronize")
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_synchronize_cuda_devices_deduplicates_referenced_devices(
    _mock_available,
    mock_sync,
):
    synchronize_cuda_devices("cuda:1", torch.device("cuda:1"), "cuda:0")

    assert mock_sync.call_args_list == [
        call(torch.device("cuda:1")),
        call(torch.device("cuda:0")),
    ]


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
@patch("mi.utils.memory_profile.log_cuda_devices")
@patch("mi.utils.memory_profile.log_process_memory")
@patch("mi.utils.memory_profile.log_process_cpu")
@patch("mi.utils.memory_profile.synchronize_cuda_devices")
@patch("mi.utils.memory_profile.process_cpu_seconds", side_effect=[1.0, 1.3])
@patch("mi.utils.memory_profile.time.perf_counter", side_effect=[10.0, 10.5])
def test_profiled_stage_logs_cpu_time_and_synchronizes(
    _mock_perf_counter,
    _mock_process_cpu,
    mock_sync,
    mock_log_cpu,
    mock_log_mem,
    mock_log_cuda,
):
    with profiled_stage("stage", "cuda:0", "cuda:1"):
        pass

    assert mock_sync.call_args_list == [
        call("cuda:0", "cuda:1"),
        call("cuda:0", "cuda:1"),
    ]
    mock_log_mem.assert_any_call("stage start")
    mock_log_mem.assert_any_call("stage end elapsed=0.50s")
    mock_log_cuda.assert_any_call("stage start", "cuda:0", "cuda:1")
    mock_log_cuda.assert_any_call("stage end elapsed=0.50s", "cuda:0", "cuda:1")
    mock_log_cpu.assert_called_once()
    args, kwargs = mock_log_cpu.call_args
    assert args == ("stage end elapsed=0.50s",)
    assert kwargs["elapsed_seconds"] == 0.5
    assert abs(kwargs["cpu_seconds"] - 0.3) < 1e-8


@patch.dict("os.environ", {"MI_PROFILE_EVENTS": "1"}, clear=True)
@patch("mi.utils.memory_profile.cuda_telemetry_snapshot", return_value={})
@patch("mi.utils.memory_profile.log_cuda_devices")
@patch("mi.utils.memory_profile.log_process_memory")
@patch("mi.utils.memory_profile.log_process_cpu")
@patch("mi.utils.memory_profile.synchronize_cuda_devices")
@patch("mi.utils.memory_profile.process_cpu_seconds", return_value=1.0)
@patch("mi.utils.memory_profile.time.perf_counter", side_effect=[10.0, 20.0, 20.5, 30.0])
def test_profiled_stage_emits_nested_structured_events(
    _mock_perf_counter,
    _mock_process_cpu,
    _mock_sync,
    _mock_log_cpu,
    _mock_log_mem,
    _mock_log_cuda,
    _mock_cuda_snapshot,
):
    stream = io.StringIO()

    with redirect_stdout(stream):
        with profiled_stage("outer", fields={"level": "outer"}):
            with profiled_stage("inner", fields={"level": "inner"}):
                pass

    events = [
        json.loads(line[len("[profile] "):])
        for line in stream.getvalue().splitlines()
        if line.startswith("[profile] ")
    ]
    assert [(event["tag"], event["phase"]) for event in events] == [
        ("outer", "start"),
        ("inner", "start"),
        ("inner", "end"),
        ("outer", "end"),
    ]
    outer_id = events[0]["profile_id"]
    inner_id = events[1]["profile_id"]
    assert "parent_profile_id" not in events[0]
    assert events[1]["parent_profile_id"] == outer_id
    assert events[2]["parent_profile_id"] == outer_id
    assert events[2]["profile_id"] == inner_id
    assert events[3]["profile_id"] == outer_id
    assert events[0]["depth"] == 1
    assert events[1]["depth"] == 2
    assert events[2]["elapsed_s"] == 0.5
    assert events[3]["elapsed_s"] == 20.0


@patch.dict(
    "os.environ",
    {"MI_PROFILE_EVENTS": "1", "MI_PROFILE_STDOUT": "1", "MI_PROFILE_MAX_DEPTH": "1"},
    clear=True,
)
@patch("mi.utils.memory_profile.cuda_telemetry_snapshot", return_value={})
@patch("mi.utils.memory_profile.log_cuda_devices")
@patch("mi.utils.memory_profile.log_process_memory")
@patch("mi.utils.memory_profile.log_process_cpu")
@patch("mi.utils.memory_profile.synchronize_cuda_devices")
@patch("mi.utils.memory_profile._start_profile_stage_sampler", return_value=None)
def test_profiled_stage_respects_max_depth(
    mock_sampler,
    _mock_sync,
    _mock_log_cpu,
    _mock_log_mem,
    _mock_log_cuda,
    _mock_cuda_snapshot,
):
    stream = io.StringIO()

    with redirect_stdout(stream):
        with profiled_stage("outer"):
            with profiled_stage("inner"):
                pass

    events = [
        json.loads(line[len("[profile] "):])
        for line in stream.getvalue().splitlines()
        if line.startswith("[profile] ")
    ]
    assert [(event["tag"], event["phase"]) for event in events] == [
        ("outer", "start"),
        ("outer", "end"),
    ]
    assert mock_sampler.call_count == 1
    assert _mock_sync.call_count == 2
    assert _mock_log_mem.call_count == 2
    assert _mock_log_cuda.call_count == 2
    assert _mock_log_cpu.call_count == 1


@patch.dict("os.environ", {"MI_PROFILE_EVENTS": "1"}, clear=True)
@patch("mi.utils.memory_profile.cuda_telemetry_snapshot", return_value={})
@patch("mi.utils.memory_profile.log_cuda_devices")
@patch("mi.utils.memory_profile.log_process_memory")
@patch("mi.utils.memory_profile.log_process_cpu")
@patch("mi.utils.memory_profile.synchronize_cuda_devices")
def test_profiled_stage_end_event_includes_stage_delta_fields(
    _mock_sync,
    _mock_log_cpu,
    _mock_log_mem,
    _mock_log_cuda,
    _mock_cuda_snapshot,
):
    stream = io.StringIO()

    with redirect_stdout(stream):
        with profiled_stage("stage"):
            pass

    events = [
        json.loads(line[len("[profile] "):])
        for line in stream.getvalue().splitlines()
        if line.startswith("[profile] ")
    ]
    end_event = [event for event in events if event["phase"] == "end"][0]

    assert end_event["fields"]["stage_profile_scope"] == "current-allocation-delta"
    assert "stage_rss_delta_gib" in end_event["fields"]


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
@patch("mi.utils.memory_profile.max_rss_bytes", return_value=6 * 1024 ** 3)
@patch("mi.utils.memory_profile.process_rss_bytes", return_value=4 * 1024 ** 3)
@patch("mi.utils.memory_profile.host_meminfo_bytes", return_value=(32 * 1024 ** 3, 64 * 1024 ** 3))
def test_log_process_memory_reports_host_capacity(
    _mock_host_meminfo,
    _mock_process_rss,
    _mock_max_rss,
):
    stream = io.StringIO()

    with redirect_stdout(stream):
        log_process_memory("test")

    output = stream.getvalue()
    assert "[host-mem] test:" in output
    assert "rss=4.00GiB" in output
    assert "max_rss=6.00GiB" in output
    assert "host_avail=32.00GiB" in output
    assert "host_total=64.00GiB" in output


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
@patch("mi.utils.memory_profile._nvml_device_telemetry", return_value={"gpu_util": "75%", "mem_util": "20%"})
@patch("mi.utils.memory_profile.torch.cuda.get_device_name", return_value="Test GPU")
@patch("mi.utils.memory_profile.torch.cuda.mem_get_info", return_value=(8 * 1024 ** 3, 16 * 1024 ** 3))
@patch("mi.utils.memory_profile.torch.cuda.max_memory_reserved", return_value=3 * 1024 ** 3)
@patch("mi.utils.memory_profile.torch.cuda.max_memory_allocated", return_value=2 * 1024 ** 3)
@patch("mi.utils.memory_profile.torch.cuda.memory_reserved", return_value=1 * 1024 ** 3)
@patch("mi.utils.memory_profile.torch.cuda.memory_allocated", return_value=512 * 1024 ** 2)
@patch("mi.utils.memory_profile.torch.cuda.synchronize")
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_log_cuda_memory_reports_capacity_and_optional_nvml(
    _mock_available,
    _mock_sync,
    _mock_alloc,
    _mock_reserved,
    _mock_peak_alloc,
    _mock_peak_reserved,
    _mock_mem_get_info,
    _mock_device_name,
    _mock_nvml,
):
    stream = io.StringIO()

    with redirect_stdout(stream):
        log_cuda_memory("test", "cuda:0")

    output = stream.getvalue()
    assert "[cuda-mem] test:" in output
    assert "device=Test GPU" in output
    assert "alloc=0.50GiB" in output
    assert "reserved=1.00GiB" in output
    assert "free=8.00GiB" in output
    assert "total=16.00GiB" in output
    assert "gpu_util=75%" in output
    assert "mem_util=20%" in output


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
@patch("mi.utils.memory_profile._nvml_device_telemetry", return_value={})
@patch("mi.utils.memory_profile.subprocess.check_output", return_value="60, 15, 2048\n")
@patch("mi.utils.memory_profile.torch.cuda.get_device_name", return_value="Test GPU")
@patch("mi.utils.memory_profile.torch.cuda.mem_get_info", return_value=(8 * 1024 ** 3, 16 * 1024 ** 3))
@patch("mi.utils.memory_profile.torch.cuda.max_memory_reserved", return_value=3 * 1024 ** 3)
@patch("mi.utils.memory_profile.torch.cuda.max_memory_allocated", return_value=2 * 1024 ** 3)
@patch("mi.utils.memory_profile.torch.cuda.memory_reserved", return_value=1 * 1024 ** 3)
@patch("mi.utils.memory_profile.torch.cuda.memory_allocated", return_value=512 * 1024 ** 2)
@patch("mi.utils.memory_profile.torch.cuda.synchronize")
@patch("mi.utils.memory_profile.torch.cuda.is_available", return_value=True)
def test_log_cuda_memory_falls_back_to_nvidia_smi(
    _mock_available,
    _mock_sync,
    _mock_alloc,
    _mock_reserved,
    _mock_peak_alloc,
    _mock_peak_reserved,
    _mock_mem_get_info,
    _mock_device_name,
    mock_check_output,
    _mock_nvml,
):
    stream = io.StringIO()

    with redirect_stdout(stream):
        log_cuda_memory("test", "cuda:0")

    output = stream.getvalue()
    assert "gpu_util=60%" in output
    assert "mem_util=15%" in output
    assert "nvidia_smi_used=2.00GiB" in output
    mock_check_output.assert_called_once()


@patch("mi.utils.memory_profile.subprocess.check_output", side_effect=CalledProcessError(1, ["nvidia-smi"]))
def test_log_cuda_memory_nvidia_smi_fallback_is_optional(mock_check_output):
    from mi.utils.memory_profile import _nvidia_smi_device_telemetry

    telemetry = _nvidia_smi_device_telemetry(torch.device("cuda:0"))

    assert telemetry == {}
    mock_check_output.assert_called_once()


def test_nvml_device_telemetry_reports_utilization():
    from mi.utils.memory_profile import _nvml_device_telemetry

    fake_pynvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetUtilizationRates=lambda handle: types.SimpleNamespace(gpu=70, memory=25),
        nvmlDeviceGetMemoryInfo=lambda handle: types.SimpleNamespace(used=3 * 1024 ** 3),
    )

    with patch.dict(sys.modules, {"pynvml": fake_pynvml}):
        telemetry = _nvml_device_telemetry(torch.device("cuda:0"))

    assert telemetry == {
        "gpu_util": "70%",
        "mem_util": "25%",
        "nvml_used": "3.00GiB",
    }


@patch.dict("os.environ", {"MI_MEMORY_PROFILE": "1"}, clear=False)
def test_log_tensor_and_mapping_emit_shape_and_total_bytes():
    stream = io.StringIO()
    tensor = torch.ones(2, 3, dtype=torch.float32)
    payload = {"a": tensor, "b": torch.zeros(1, dtype=torch.int64)}

    with redirect_stdout(stream):
        log_tensor("single", tensor)
        log_tensor_mapping("payload", payload)

    output = stream.getvalue()
    assert "[tensor] single:" in output
    assert "shape=(2, 3)" in output
    assert "[tensor-map] payload:" in output
    assert "total=" in output
