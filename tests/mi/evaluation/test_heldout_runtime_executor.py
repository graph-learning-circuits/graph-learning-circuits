from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import stat
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from mi.evaluation import heldout_runtime_executor as executor
from mi.evaluation import heldout_runtime_protocol as protocol
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_BASELINE_REPORTED_VARIANTS,
    OFFICIAL_INTERPBENCH_MODEL_FILES,
    SUPPORTED_OFFICIAL_BASELINE_METHODS,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_BYTES = b"official-model"
CONFIG_BYTES = b"official-config"


def _plan() -> dict[str, object]:
    policy = {
        "id": protocol.COLD_CACHE_REGIME,
        "process_policy": "fresh_process_per_measured_repetition",
        "study_owned_cache_policy": "empty_derived_cache_namespace_per_repetition",
        "immutable_input_policy": "prematerialized_and_verified_before_headline_timer",
        "operating_system_page_cache": "not_reset_and_recorded_as_uncontrolled",
    }
    warm_policy = {
        **policy,
        "id": protocol.WARM_CACHE_REGIME,
        "study_owned_cache_policy": (
            "reuse_one_namespace_after_one_successful_unmeasured_prime"
        ),
    }
    evaluator = {
        "status": "bound",
        "module": "mi.evaluation.official_interpbench_evaluation",
        "callable": "evaluate_official_interpbench_scores",
        "schema_version": 1,
        "spec_sha256": "1" * 64,
        "supported_inventory": "paper_16",
        "interpbench_gitlink": "2" * 40,
        "runtime_eval_contract": "paper_16",
    }
    return {
        "study_id": "runtime-test",
        "source_identity": {
            "git": {"commit": "3" * 40, "tree": "4" * 40},
            "source_tree_digest": {"sha256": "5" * 64},
            "dependency_gitlinks": {"submodules/interpbench": "2" * 40},
        },
        "environment_lock_files": {
            "environment.yml": {"sha256": "6" * 64, "size_bytes": 1}
        },
        "measurement": {"cache_regimes": [policy, warm_policy]},
        "timeout_calibration": {
            "minimum_timeout_seconds": 1,
            "maximum_timeout_seconds": 3600,
        },
        "scheduling": {
            "full_runtime": {
                "device_type": "cuda",
                "allocated_gpu_count": 1,
                "cpu_fallback": False,
            }
        },
        "official_model_contract": {
            "repository": "cybershiptrooper/InterpBench",
            "revision": "7" * 40,
            "sha256_by_case": {
                "3": {
                    "model": hashlib.sha256(MODEL_BYTES).hexdigest(),
                    "config": hashlib.sha256(CONFIG_BYTES).hexdigest(),
                }
            },
        },
        "official_evaluator": evaluator,
        "learned_checkpoint_bindings": [],
    }


def _cell(
    method_id: str = "eap",
    *,
    cell_id: str = "cell_test",
    role: str = "measured",
    regime: str = protocol.COLD_CACHE_REGIME,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "cell_id": cell_id,
        "inventory_id": "paper_16",
        "method_id": method_id,
        "case_id": "3",
        "cache_regime": regime,
        "cell_role": role,
        "repetition_index": 1,
        "method_family": protocol.OFFICIAL_BASELINE_FAMILY,
        "method_label": method_id,
        "binding_id": None,
        "cell_state": executor.EXECUTABLE_CELL_STATE,
        "blockers": [],
        "reportable": role == "measured",
        "application_timeout_seconds": 30,
        "command_template": {
            "argv": [
                "python",
                "-u",
                protocol.OFFICIAL_BASELINE_RUNNER,
                "--methods",
                method_id,
                "--case-ids",
                "3",
                "--interpbench-eval-contract",
                "paper_16",
                "--device",
                "cuda:0",
                "--runner-output-root",
                "{unique_runner_output_root}",
                "--model-cache-dir",
                "{validated_model_cache_dir}",
                "--output",
                "{runtime_artifact_path}",
            ]
        },
    }


def _preflight(plan: dict[str, object]) -> dict[str, object]:
    environment = {
            "lock_files": plan["environment_lock_files"],
            "python_version": "3.12.0",
            "torch_version": "2.7.0",
            "cuda_runtime_version": "12.8",
            "packages_sha256": "a" * 64,
        }
    device = {
            "hostname": "node-a",
            "platform": "linux-test",
            "machine": "x86_64",
            "driver_version": "57000",
            "cuda_runtime_version": "12.8",
            "uuids": ["GPU-test"],
            "gpu_models": ["Test GPU"],
            "total_memory_bytes": [80_000_000_000],
            "compute_capabilities": ["9.0"],
        }
    return {
        "environment": environment,
        "device": {
            **device,
            **protocol.runtime_hardware_identity(
                environment=environment,
                device=device,
            ),
        },
    }


def _authorization(
    *,
    plan: Mapping[str, object],
    cells: list[dict[str, object]],
) -> dict[str, object]:
    payload = {
        "schema_version": executor.EXECUTION_AUTHORIZATION_SCHEMA_VERSION,
        "artifact_kind": "heldout_runtime_execution_authorization",
        "package": {"sha256": "d" * 64, "size_bytes": 1},
        "source_identity": plan["source_identity"],
        "execution_gates": {
            gate: {"state": "passed", "evidence_sha256": "e" * 64}
            for gate in protocol.EXECUTION_BLOCKERS
        },
        "authorized_cells": [
            {
                "cell_id": cell["cell_id"],
                "planned_cell_sha256": executor._sha256_json(cell),
                "application_timeout_seconds": cell["application_timeout_seconds"],
            }
            for cell in cells
        ],
    }
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "payload": payload,
    }


def _worker_response(
    request: dict[str, object],
    *,
    state: str = "succeeded",
) -> dict[str, object]:
    response: dict[str, object] = {
        "schema_version": executor.WORKER_SCHEMA_VERSION,
        "cell_id": request["cell"]["cell_id"],
        "preflight_sha256": request["preflight_sha256"],
        "state": state,
        "supplemental_stages": {
            "prediction_s": {"seconds": 0.5, "cuda_synchronized": True}
        },
        "resources": {
            "host": {
                "peak_rss_bytes": 100,
                "cpu_user_time_s": 0.2,
                "cpu_system_time_s": 0.1,
            },
            "cuda_devices": [
                {
                    "uuid": "GPU-test",
                    "peak_allocated_bytes": 10,
                    "peak_reserved_bytes": 20,
                }
            ],
        },
    }
    if state == "succeeded":
        response["headline_seconds"] = 1.0
        response["result_artifact"] = {"official": True}
    else:
        response["failure"] = {"type": "test_failure", "message": "failed"}
    return response


@dataclass
class _ProcessRecorder:
    response_state: str = "succeeded"
    calls: list[dict[str, object]] | None = None

    def __post_init__(self) -> None:
        self.calls = []

    def __call__(self, argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert self.calls is not None
        request_path = Path(argv[argv.index("--worker-request") + 1])
        response_path = Path(argv[argv.index("--worker-response") + 1])
        request = json.loads(request_path.read_text(encoding="utf-8"))
        response_path.write_text(
            json.dumps(_worker_response(request, state=self.response_state)),
            encoding="utf-8",
        )
        self.calls.append({"argv": argv, **kwargs})
        return subprocess.CompletedProcess(argv, 0, "", "")


def _execute(
    tmp_path: Path,
    *,
    cell: dict[str, object],
    cells: list[dict[str, object]] | None = None,
    process_runner: Any | None = None,
) -> dict[str, object]:
    plan = _plan()
    selected_cells = cells or [cell]
    model_cache = tmp_path / "model-cache"
    model_cache.mkdir(parents=True, exist_ok=True)
    snapshot = (
        model_cache
        / "models--cybershiptrooper--InterpBench"
        / "snapshots"
        / ("7" * 40)
        / "3"
    )
    snapshot.mkdir(parents=True, exist_ok=True)
    model_path = snapshot / OFFICIAL_INTERPBENCH_MODEL_FILES["model"]
    config_path = snapshot / OFFICIAL_INTERPBENCH_MODEL_FILES["config"]
    if not model_path.exists():
        model_path.write_bytes(MODEL_BYTES)
    if not config_path.exists():
        config_path.write_bytes(CONFIG_BYTES)
    times = iter([10.0, 12.0])
    return executor.execute_runtime_cell(
        repo_root=REPO_ROOT,
        plan=plan,
        cells=selected_cells,
        cell=cell,
        package={"sha256": "d" * 64, "size_bytes": 1},
        authorization=_authorization(plan=plan, cells=selected_cells),
        observations_root=tmp_path / "observations",
        scratch_root=tmp_path / "scratch",
        cache_root=tmp_path / "cache",
        runner_output_root=tmp_path / "runner-output",
        model_cache_dir=model_cache,
        cuda_preflight=lambda _: _preflight(plan),
        process_runner=process_runner or _ProcessRecorder(),
        clock=lambda: next(times),
        clock_ns=lambda: 1_000_000_000,
    )


@pytest.mark.parametrize("method_id", SUPPORTED_OFFICIAL_BASELINE_METHODS)
def test_all_official_method_variants_use_one_fresh_worker(
    tmp_path: Path,
    method_id: str,
) -> None:
    cell = _cell(method_id)
    recorder = _ProcessRecorder()
    observation = _execute(tmp_path, cell=cell, process_runner=recorder)
    assert observation["state"] == "succeeded"
    assert observation["headline"]["seconds"] == 1.0
    assert observation["headline"]["scope"] == protocol.HEADLINE_SCOPE
    assert observation["method_artifact"] == {"official": True}
    assert observation["provenance"]["package"] == {
        "sha256": "d" * 64,
        "size_bytes": 1,
    }
    assert observation["provenance"]["model"]["case_id"] == "3"
    assert len(recorder.calls or []) == 1
    call = recorder.calls[0]
    assert call["argv"][1:4] == [
        "-u",
        "-m",
        "mi.evaluation.heldout_runtime_executor",
    ]
    assert call["env"][executor.WORKER_START_NS_ENV] == "1000000000"
    assert call["timeout"] == 30
    assert (
        tmp_path / "observations" / f"{cell['cell_id']}.json"
    ).is_file()


def test_blocked_and_edge_pruning_cells_never_start_a_worker(tmp_path: Path) -> None:
    blocked = _cell()
    blocked["cell_state"] = "blocked"
    blocked["blockers"] = list(protocol.EXECUTION_BLOCKERS)
    blocked["reportable"] = False
    recorder = _ProcessRecorder()
    with pytest.raises(RuntimeError, match="remains blocked"):
        _execute(tmp_path, cell=blocked, process_runner=recorder)
    assert recorder.calls == []

    edge_pruning = _cell()
    edge_pruning["method_family"] = protocol.EDGE_PRUNING_FAMILY
    with pytest.raises(ValueError, match="Only official or Circuit Learning"):
        _execute(tmp_path, cell=edge_pruning, process_runner=recorder)
    assert recorder.calls == []


def test_timeout_is_final_and_not_retried(tmp_path: Path) -> None:
    calls = 0

    def timeout_runner(*args: object, **kwargs: object) -> Any:
        nonlocal calls
        calls += 1
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=30)

    observation = _execute(
        tmp_path,
        cell=_cell(),
        process_runner=timeout_runner,
    )
    assert calls == 1
    assert observation["state"] == "timed_out"
    assert observation["headline"] is None
    assert observation["failure"]["type"] == "application_timeout"
    assert observation["gpu_cost"]["includes_process_startup_and_teardown"] is True


def test_process_spawn_failure_becomes_explicit_observation(tmp_path: Path) -> None:
    def unavailable(*args: object, **kwargs: object) -> Any:
        raise OSError("worker executable is unavailable")

    observation = _execute(
        tmp_path,
        cell=_cell(),
        process_runner=unavailable,
    )
    assert observation["state"] == "failed"
    assert observation["headline"] is None
    assert observation["failure"]["type"] == "worker_process_start_failure"


def test_missing_and_malformed_worker_responses_become_explicit_observations(
    tmp_path: Path,
) -> None:
    def missing(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "worker failed")

    missing_observation = _execute(
        tmp_path / "missing",
        cell=_cell(),
        process_runner=missing,
    )
    assert missing_observation["state"] == "failed"
    assert missing_observation["failure"]["type"] == "worker_process_failure"

    def malformed(
        argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        response_path = Path(argv[argv.index("--worker-response") + 1])
        response_path.write_text("{not-json", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 1, "", "")

    malformed_observation = _execute(
        tmp_path / "malformed",
        cell=_cell(),
        process_runner=malformed,
    )
    assert malformed_observation["state"] == "invalid_artifact"
    assert malformed_observation["failure"]["type"] == "invalid_worker_response"


def test_observation_is_immutable(tmp_path: Path) -> None:
    cell = _cell()
    _execute(tmp_path, cell=cell)
    with pytest.raises(FileExistsError, match="cannot be replaced"):
        _execute(tmp_path, cell=cell)


def test_warm_measurement_requires_and_preserves_prime_state(tmp_path: Path) -> None:
    prime = _cell(
        cell_id="cell_prime",
        role="warmup",
        regime=protocol.WARM_CACHE_REGIME,
    )
    measured = _cell(
        cell_id="cell_warm",
        regime=protocol.WARM_CACHE_REGIME,
    )
    cells = [prime, measured]
    prime_observation = _execute(tmp_path, cell=prime, cells=cells)
    assert prime_observation["headline"] is None
    warm_observation = _execute(tmp_path, cell=measured, cells=cells)
    assert warm_observation["state"] == "succeeded"
    assert warm_observation["provenance"]["cache"]["access_mode"] == (
        "measured_read_only"
    )
    assert (
        warm_observation["provenance"]["cache"]["state_manifest_sha256"]
        == prime_observation["provenance"]["cache"]["state_manifest_sha256"]
    )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("package", "package"),
        ("source", "source provenance"),
        ("hardware", "different hardware class"),
    ],
)
def test_warm_measurement_rejects_stale_prime_provenance(
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    prime = _cell(
        cell_id="cell_prime",
        role="warmup",
        regime=protocol.WARM_CACHE_REGIME,
    )
    measured = _cell(
        cell_id="cell_warm",
        regime=protocol.WARM_CACHE_REGIME,
    )
    cells = [prime, measured]
    _execute(tmp_path, cell=prime, cells=cells)
    prime_path = tmp_path / "observations" / "cell_prime.json"
    payload = json.loads(prime_path.read_text(encoding="utf-8"))
    provenance = payload["provenance"]
    if tamper == "package":
        provenance["package"]["sha256"] = "0" * 64
    elif tamper == "source":
        provenance["source"]["commit"] = "0" * 40
    else:
        device = provenance["device"]
        device["gpu_models"] = ["Different GPU class"]
        device.update(
            protocol.runtime_hardware_identity(
                environment=provenance["environment"],
                device=device,
            )
        )
    prime_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError), match=message):
        _execute(tmp_path, cell=measured, cells=cells)


def test_packaged_execution_propagates_authentication_failure(tmp_path: Path) -> None:
    started = False

    def invalid_loader(**kwargs: object) -> dict[str, object]:
        raise ValueError("Package bytes do not match the external SHA-256.")

    def preflight(plan: Mapping[str, object]) -> dict[str, object]:
        nonlocal started
        started = True
        return {}

    with pytest.raises(ValueError, match="external SHA-256"):
        executor.execute_packaged_runtime_cell(
            repo_root=REPO_ROOT,
            package_root=tmp_path / "package",
            package_sha256="0" * 64,
            authorization_receipt=tmp_path / "authorization.json",
            authorization_sha256="1" * 64,
            cell_id="cell_test",
            observations_root=tmp_path / "observations",
            scratch_root=tmp_path / "scratch",
            cache_root=tmp_path / "cache",
            runner_output_root=tmp_path / "runner-output",
            model_cache_dir=tmp_path / "models",
            package_loader=invalid_loader,
            cuda_preflight=preflight,
        )
    assert started is False


def test_authenticated_receipt_authorizes_immutable_packaged_cell(
    tmp_path: Path,
) -> None:
    plan = _plan()
    planned = _cell()
    planned.update(
        {
            "cell_state": "blocked",
            "blockers": list(protocol.EXECUTION_BLOCKERS),
            "reportable": False,
            "application_timeout_seconds": None,
        }
    )
    package = {"sha256": "d" * 64, "size_bytes": 1}
    payload = {
        "schema_version": executor.EXECUTION_AUTHORIZATION_SCHEMA_VERSION,
        "artifact_kind": "heldout_runtime_execution_authorization",
        "package": package,
        "source_identity": plan["source_identity"],
        "execution_gates": {
            gate: {"state": "passed", "evidence_sha256": "e" * 64}
            for gate in protocol.EXECUTION_BLOCKERS
        },
        "authorized_cells": [
            {
                "cell_id": planned["cell_id"],
                "planned_cell_sha256": executor._sha256_json(planned),
                "application_timeout_seconds": 30,
            }
        ],
    }
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    receipt = tmp_path / "authorization.json"
    receipt.write_bytes(data)
    package_root = tmp_path / "package"
    package_root.mkdir()
    model_cache = tmp_path / "model-cache"
    snapshot = (
        model_cache
        / "models--cybershiptrooper--InterpBench"
        / "snapshots"
        / ("7" * 40)
        / "3"
    )
    snapshot.mkdir(parents=True)
    (snapshot / OFFICIAL_INTERPBENCH_MODEL_FILES["model"]).write_bytes(MODEL_BYTES)
    (snapshot / OFFICIAL_INTERPBENCH_MODEL_FILES["config"]).write_bytes(CONFIG_BYTES)
    recorder = _ProcessRecorder()
    times = iter([1.0, 2.0])
    observation = executor.execute_packaged_runtime_cell(
        repo_root=REPO_ROOT,
        package_root=package_root,
        package_sha256=package["sha256"],
        authorization_receipt=receipt,
        authorization_sha256=hashlib.sha256(data).hexdigest(),
        cell_id=planned["cell_id"],
        observations_root=tmp_path / "observations",
        scratch_root=tmp_path / "scratch",
        cache_root=tmp_path / "cache",
        runner_output_root=tmp_path / "runner-output",
        model_cache_dir=model_cache,
        package_loader=lambda **kwargs: {
            "study_plan": plan,
            "cells": [planned],
            "package": package,
        },
        cuda_preflight=lambda _: _preflight(plan),
        process_runner=recorder,
        clock=lambda: next(times),
        clock_ns=lambda: 1_000_000_000,
    )
    assert observation["state"] == "succeeded"
    assert observation["provenance"]["authorization"]["sha256"] == (
        hashlib.sha256(data).hexdigest()
    )
    assert len(recorder.calls or []) == 1

    root_arguments = {
        "observations_root": tmp_path / "isolated-observations",
        "scratch_root": tmp_path / "isolated-scratch",
        "cache_root": tmp_path / "isolated-cache",
        "runner_output_root": tmp_path / "isolated-runner",
        "model_cache_dir": model_cache,
    }
    for root_name in root_arguments:
        for immutable_path in (package_root, receipt):
            overlapping = {**root_arguments, root_name: immutable_path}
            with pytest.raises(
                ValueError,
                match="disjoint from authenticated artifacts",
            ):
                executor.execute_packaged_runtime_cell(
                    repo_root=REPO_ROOT,
                    package_root=package_root,
                    package_sha256=package["sha256"],
                    authorization_receipt=receipt,
                    authorization_sha256=hashlib.sha256(data).hexdigest(),
                    cell_id=planned["cell_id"],
                    package_loader=lambda **kwargs: {
                        "study_plan": plan,
                        "cells": [planned],
                        "package": package,
                    },
                    **overlapping,
                )


def test_observation_package_identity_is_tamper_checked(tmp_path: Path) -> None:
    plan = _plan()
    cell = _cell()
    observation = _execute(tmp_path, cell=cell)
    observation["provenance"]["package"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="authenticated package"):
        protocol.validate_runtime_observation(
            observation,
            plan=plan,
            cell=cell,
            package_identity={"sha256": "d" * 64, "size_bytes": 1},
        )


@pytest.mark.parametrize(
    ("failure", "error", "message"),
    [
        ("missing", FileNotFoundError, "Prematerialized official model cache lacks"),
        ("hash", ValueError, "Official model cache bytes differ"),
    ],
)
def test_official_model_cache_rejects_missing_or_tampered_files(
    tmp_path: Path,
    failure: str,
    error: type[Exception],
    message: str,
) -> None:
    model_cache = tmp_path / "model-cache"
    snapshot = (
        model_cache
        / "models--cybershiptrooper--InterpBench"
        / "snapshots"
        / ("7" * 40)
        / "3"
    )
    snapshot.mkdir(parents=True)
    (snapshot / OFFICIAL_INTERPBENCH_MODEL_FILES["config"]).write_bytes(CONFIG_BYTES)
    if failure == "hash":
        (snapshot / OFFICIAL_INTERPBENCH_MODEL_FILES["model"]).write_bytes(b"tampered")
    with pytest.raises(error, match=message):
        executor._prepare_model_cache(
            plan=_plan(),
            cell=_cell(),
            model_cache_dir=model_cache,
        )


def test_official_model_cache_post_run_mutation_invalidates_observation(
    tmp_path: Path,
) -> None:
    recorder = _ProcessRecorder()

    def mutate_after_worker(
        argv: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        completed = recorder(argv, **kwargs)
        model_path = (
            tmp_path
            / "model-cache"
            / "models--cybershiptrooper--InterpBench"
            / "snapshots"
            / ("7" * 40)
            / "3"
            / OFFICIAL_INTERPBENCH_MODEL_FILES["model"]
        )
        model_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        model_path.write_bytes(b"changed-model")
        return completed

    observation = _execute(
        tmp_path,
        cell=_cell(),
        process_runner=mutate_after_worker,
    )
    assert observation["state"] == "model_mismatch"
    assert observation["headline"] is None
    assert observation["failure"]["type"] == "official_model_cache_changed"


def test_model_cache_read_only_preserves_internal_symlinks_and_refuses_external_ones(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "internal-cache"
    blob = cache / "blobs" / "model"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(MODEL_BYTES)
    snapshot = cache / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    internal_link = snapshot / "model"
    try:
        internal_link.symlink_to(Path("..") / ".." / "blobs" / "model")
    except OSError as error:
        pytest.skip(f"Symbolic links are unavailable: {error}")

    before = executor._cache_manifest(cache)
    modes = executor._make_tree_read_only(cache)
    try:
        assert executor._cache_manifest(cache) == before
        assert internal_link.is_symlink()
        assert internal_link.resolve() == blob.resolve()
        assert stat.S_IMODE(blob.stat().st_mode) & stat.S_IWUSR == 0
        assert before["entry_count"] == 5
    finally:
        executor._restore_tree_modes(modes)

    external = tmp_path / "external-model"
    external.write_bytes(MODEL_BYTES)
    unsafe_cache = tmp_path / "external-cache"
    unsafe_cache.mkdir()
    ordinary = unsafe_cache / "ordinary"
    ordinary.write_bytes(b"unchanged")
    ordinary_mode = stat.S_IMODE(ordinary.stat().st_mode)
    external_mode = stat.S_IMODE(external.stat().st_mode)
    (unsafe_cache / "model").symlink_to(external)
    with pytest.raises(ValueError, match="within the cache root"):
        executor._make_tree_read_only(unsafe_cache)
    assert stat.S_IMODE(ordinary.stat().st_mode) == ordinary_mode
    assert stat.S_IMODE(external.stat().st_mode) == external_mode


def test_hardware_class_ignores_instance_but_not_device_class(
    tmp_path: Path,
) -> None:
    plan = _plan()
    preflight = _preflight(plan)
    environment = preflight["environment"]
    base = {
        key: value
        for key, value in preflight["device"].items()
        if key not in {"host_class_key", "host_instance_key", "hardware_class_key"}
    }
    same_node_other_slot = {**base, "uuids": ["GPU-other-slot"]}
    other_node = {**base, "hostname": "node-b", "uuids": ["GPU-node-b"]}
    other_class = {**base, "gpu_models": ["Different GPU class"]}
    base_identity = protocol.runtime_hardware_identity(
        environment=environment,
        device=base,
    )
    slot_identity = protocol.runtime_hardware_identity(
        environment=environment,
        device=same_node_other_slot,
    )
    node_identity = protocol.runtime_hardware_identity(
        environment=environment,
        device=other_node,
    )
    class_identity = protocol.runtime_hardware_identity(
        environment=environment,
        device=other_class,
    )
    assert slot_identity == base_identity
    assert node_identity["hardware_class_key"] == base_identity["hardware_class_key"]
    assert node_identity["host_instance_key"] != base_identity["host_instance_key"]
    assert class_identity["hardware_class_key"] != base_identity["hardware_class_key"]

    cell = _cell()
    observation = _execute(tmp_path, cell=cell)
    observation["provenance"]["device"]["hardware_class_key"] = "0" * 64
    with pytest.raises(ValueError, match="hardware class identity is invalid"):
        protocol.validate_runtime_observation(
            observation,
            plan=plan,
            cell=cell,
            package_identity={"sha256": "d" * 64, "size_bytes": 1},
        )


@pytest.mark.parametrize("cuda_available,device_count", [(False, 0), (True, 2)])
def test_cuda_preflight_forbids_cpu_and_multiple_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
    cuda_available: bool,
    device_count: int,
) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            device_count=lambda: device_count,
        )
    )
    monkeypatch.setattr(
        executor.importlib,
        "import_module",
        lambda name: fake_torch if name == "torch" else None,
    )
    with pytest.raises(RuntimeError, match="exactly one visible CUDA device"):
        executor.capture_cuda_preflight(_plan())


@pytest.mark.parametrize("method_id", SUPPORTED_OFFICIAL_BASELINE_METHODS)
def test_official_worker_delegates_each_variant_to_canonical_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    method_id: str,
) -> None:
    cell = _cell(method_id)
    captured: dict[str, object] = {}

    def parse_args() -> SimpleNamespace:
        captured["argv"] = list(executor.sys.argv)
        return SimpleNamespace(
            case_ids="3",
            interpbench_eval_contract="paper_16",
            require_curated_atb=False,
        )

    config = SimpleNamespace(methods=(method_id,), case_ids=("3",))
    fake_runner = SimpleNamespace(
        parse_args=parse_args,
        resolve_staged_maintained_interpbench_eval_contract=lambda **kwargs: object(),
        config_from_args=lambda args, resolution: config,
        run_config=lambda config, eval_resolution: {
            "runtime_timings_by_method": {
                method_id: {"3": {"test": {"total_s": 2.0}}}
            }
        },
    )
    monkeypatch.setattr(
        executor.importlib,
        "import_module",
        lambda name: fake_runner
        if name == "scripts.line_graph.evaluate_interpbench_baseline_runtime"
        else pytest.fail(f"unexpected import {name}"),
    )
    request = {
        "cell": cell,
        "runner_output_root": str(tmp_path / "out"),
        "model_cache_dir": str(tmp_path / "models"),
    }
    result = executor._run_official_worker(request)
    assert result["supplemental_stages"]["prediction_s"]["seconds"] == 2.0
    assert captured["argv"][captured["argv"].index("--methods") + 1] == method_id
    assert OFFICIAL_BASELINE_REPORTED_VARIANTS[method_id]


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("source", "source differs"),
        ("import", "Imported official evaluator"),
        ("callable", "callable has a different source path"),
        ("spec", "specification differs"),
    ],
)
def test_evaluator_runtime_identity_rejects_execution_time_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    source_path = tmp_path / "official_evaluator.py"
    source_path.write_text("def evaluate():\n    return [0.0]\n", encoding="utf-8")
    alternate_path = tmp_path / "other_evaluator.py"
    alternate_path.write_text("def evaluate():\n    return [1.0]\n", encoding="utf-8")

    def evaluate() -> list[float]:
        return [0.0]

    module = SimpleNamespace(
        __file__=str(source_path),
        evaluate=evaluate,
        OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256="1" * 64,
    )
    monkeypatch.setattr(executor.importlib, "import_module", lambda name: module)
    monkeypatch.setattr(
        executor.inspect,
        "getsourcefile",
        lambda value: str(source_path),
    )
    request = {
        "evaluator_runtime_identity": {
            "module": "runtime.official_evaluator",
            "callable": "evaluate",
            "source_path": str(source_path),
            "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "spec_sha256": "1" * 64,
        }
    }
    if tamper == "source":
        source_path.write_text("def evaluate():\n    return [2.0]\n", encoding="utf-8")
    elif tamper == "import":
        module.__file__ = str(alternate_path)
    elif tamper == "callable":
        monkeypatch.setattr(
            executor.inspect,
            "getsourcefile",
            lambda value: str(alternate_path),
        )
    else:
        module.OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256 = "2" * 64
    with pytest.raises(ValueError, match=message):
        executor._verify_evaluator_runtime_identity(request)


def _learned_worker_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    legacy_evaluation_descriptor: bool = False,
    persist_evaluation_artifact: bool = True,
    reject_evaluation_artifact: bool = False,
) -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    Path,
    Path,
]:
    captured: dict[str, object] = {}
    official_evaluator = dict(_plan()["official_evaluator"])
    raw_graph = object()
    score_vector = object()
    output_root = tmp_path / "out"
    evaluation_path = output_root / "official-evaluation.json"
    evaluation_config = SimpleNamespace(output_path=evaluation_path)

    def adapter(**kwargs: object) -> dict[str, object]:
        captured["adapter"] = kwargs
        return {
            "supplemental_stages": {
                "prediction_s": {"seconds": 1.0, "cuda_synchronized": True}
            },
            "official_evaluation": (
                {
                    "evaluator": official_evaluator,
                    "score_vector": [0.1],
                }
                if legacy_evaluation_descriptor
                else {
                    "raw_graph": raw_graph,
                    "score_vector": score_vector,
                    "config": evaluation_config,
                }
            ),
        }

    def evaluate_official_interpbench_scores(
        *,
        raw_graph: object,
        score_vector: object,
        config: object,
    ) -> dict[str, object]:
        captured["evaluator"] = {
            "raw_graph": raw_graph,
            "score_vector": score_vector,
            "config": config,
        }
        payload = {"schema_version": 1, "case_id": "3", "result": "official"}
        if persist_evaluation_artifact:
            evaluation_path.parent.mkdir(parents=True, exist_ok=True)
            evaluation_path.write_text(json.dumps(payload), encoding="utf-8")
            evaluation_path.with_name(
                f"{evaluation_path.stem}.raw_scores.json"
            ).write_text(json.dumps({"case_id": "3"}), encoding="utf-8")
        return payload

    def require_official_interpbench_evaluation_artifact(
        payload: Mapping[str, object],
        *,
        artifact_path: Path,
    ) -> None:
        captured["artifact_validation"] = {
            "payload": dict(payload),
            "artifact_path": artifact_path,
        }
        if reject_evaluation_artifact:
            raise ValueError("Official evaluation score sidecar is invalid.")
        sidecar = artifact_path.with_name(f"{artifact_path.stem}.raw_scores.json")
        if not sidecar.is_file():
            raise ValueError("Official evaluation score sidecar is missing.")

    adapter_path = tmp_path / "adapter.py"
    adapter_path.write_text("def run_case(**kwargs):\n    return kwargs\n", encoding="utf-8")
    adapter_module = SimpleNamespace(run_case=adapter, __file__=str(adapter_path))
    evaluator_module = SimpleNamespace(
        evaluate_official_interpbench_scores=evaluate_official_interpbench_scores,
        require_official_interpbench_evaluation_artifact=(
            require_official_interpbench_evaluation_artifact
        ),
    )

    def import_module(name: str) -> object:
        if name == "runtime.adapter":
            return adapter_module
        if name == official_evaluator["module"]:
            return evaluator_module
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(executor.importlib, "import_module", import_module)
    monkeypatch.setattr(executor.inspect, "getsourcefile", lambda value: str(adapter_path))
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"x")
    checkpoint = {
        "path": str(checkpoint_path),
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "size_bytes": 1,
    }
    cell = _cell()
    cell.update(
        {
            "method_family": protocol.CIRCUIT_LEARNING_FAMILY,
            "binding_id": "arm_00__seed_0",
            "command_template": {
                "runtime_adapter": {
                    "module": "runtime.adapter",
                    "callable": "run_case",
                    "source_path": str(adapter_path),
                    "source_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
                    "official_score_vector_delegation": True,
                },
                "checkpoint_identity": checkpoint,
            },
        }
    )
    request = {
        "cell": cell,
        "study_plan": {"official_evaluator": official_evaluator},
        "cache_namespace": str(tmp_path / "cache"),
        "runner_output_root": str(output_root),
    }
    return captured, request, checkpoint, checkpoint_path, adapter_path


def test_learned_worker_passes_exact_checkpoint_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured, request, checkpoint, _, _ = _learned_worker_case(monkeypatch, tmp_path)
    result = executor._run_learned_worker(request)
    adapter_call = captured["adapter"]
    assert adapter_call["checkpoint_identity"] == checkpoint
    assert adapter_call["case_id"] == "3"
    assert adapter_call["device"] == "cuda:0"
    assert captured["evaluator"]["raw_graph"] is not None
    assert captured["evaluator"]["score_vector"] is not None
    validation = captured["artifact_validation"]
    artifact = result["result_artifact"]["official_evaluation"]
    assert validation["payload"] == artifact["payload"]
    assert validation["artifact_path"].name == "official-evaluation.json"
    assert artifact["relative_path"] == "official-evaluation.json"
    assert artifact["sha256"] == hashlib.sha256(
        validation["artifact_path"].read_bytes()
    ).hexdigest()


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("legacy", "exact official-evaluation inputs"),
        ("missing_artifact", "regular file in the runner output"),
        ("invalid_artifact", "score sidecar is invalid"),
    ],
)
def test_learned_worker_requires_bound_official_evaluation_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
    message: str,
) -> None:
    _, request, _, _, _ = _learned_worker_case(
        monkeypatch,
        tmp_path,
        legacy_evaluation_descriptor=case == "legacy",
        persist_evaluation_artifact=case != "missing_artifact",
        reject_evaluation_artifact=case == "invalid_artifact",
    )
    with pytest.raises(ValueError, match=message):
        executor._run_learned_worker(request)


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("checkpoint", "Learned checkpoint identity differs"),
        ("adapter", "Learned runtime adapter source differs"),
    ],
)
def test_learned_worker_rejects_checkpoint_or_adapter_byte_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    _, request, _, checkpoint_path, adapter_path = _learned_worker_case(
        monkeypatch,
        tmp_path,
    )
    if tamper == "checkpoint":
        checkpoint_path.write_bytes(b"y")
    else:
        original = adapter_path.read_bytes()
        adapter_path.write_bytes(b"x" * len(original))
    with pytest.raises(ValueError, match=message):
        executor._run_learned_worker(request)
