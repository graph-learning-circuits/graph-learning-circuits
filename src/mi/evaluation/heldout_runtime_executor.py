"""Execute one authenticated held-out runtime cell in a fresh process."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import time
from typing import Any

from mi.evaluation import heldout_runtime_protocol as protocol
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_MODEL_FILES,
)


EXECUTOR_SCHEMA_VERSION = 1
WORKER_SCHEMA_VERSION = 1
EXECUTION_AUTHORIZATION_SCHEMA_VERSION = protocol.EXECUTION_AUTHORIZATION_SCHEMA_VERSION
EXECUTABLE_CELL_STATE = "ready_after_global_gates"
WORKER_START_NS_ENV = "MI_HELDOUT_RUNTIME_PROCESS_START_NS"
_CACHE_ENV_KEYS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TRANSFORMERS_CACHE",
    "TORCH_HOME",
    "WANDB_DIR",
    "XDG_CACHE_HOME",
)


def execute_packaged_runtime_cell(
    *,
    repo_root: str | Path,
    package_root: str | Path,
    package_sha256: str,
    authorization_receipt: str | Path,
    authorization_sha256: str,
    cell_id: str,
    observations_root: str | Path,
    scratch_root: str | Path,
    cache_root: str | Path,
    runner_output_root: str | Path,
    model_cache_dir: str | Path,
    package_loader: Callable[..., dict[str, object]] = (
        protocol.load_authenticated_runtime_package
    ),
    authorization_loader: Callable[..., dict[str, object]] | None = None,
    cuda_preflight: Callable[[Mapping[str, object]], dict[str, object]] | None = None,
    process_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    clock: Callable[[], float] = time.perf_counter,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, object]:
    """Authenticate a package and execute exactly one already-authorized cell."""
    source_root = Path(repo_root).resolve()
    authenticated = package_loader(
        repo_root=source_root,
        package_root=package_root,
        package_sha256=package_sha256,
    )
    plan = _required_mapping(authenticated.get("study_plan"), "study_plan")
    raw_cells = _required_sequence(authenticated.get("cells"), "cells")
    matches = [
        _required_mapping(item, "cell")
        for item in raw_cells
        if isinstance(item, Mapping) and item.get("cell_id") == cell_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Runtime package has no unique cell {cell_id!r}.")
    package = _required_mapping(authenticated.get("package"), "package")
    load_authorization = authorization_loader or _load_selected_execution_authorization
    authorization = load_authorization(
        repo_root=source_root,
        receipt_path=authorization_receipt,
        receipt_sha256=authorization_sha256,
        package=package,
        plan=plan,
        cells=[_required_mapping(item, "cell") for item in raw_cells],
        cell_id=cell_id,
    )
    _validate_artifact_root_isolation(
        immutable_paths=(Path(package_root).resolve(), Path(authorization_receipt).resolve()),
        mutable_roots=(
            observations_root,
            scratch_root,
            cache_root,
            runner_output_root,
            model_cache_dir,
        ),
    )
    return execute_runtime_cell(
        repo_root=source_root,
        plan=plan,
        cells=[_required_mapping(item, "cell") for item in raw_cells],
        cell=_required_mapping(authorization.get("cell"), "authorized cell"),
        package=package,
        authorization=_required_mapping(
            authorization.get("identity"), "authorization identity"
        ),
        observations_root=observations_root,
        scratch_root=scratch_root,
        cache_root=cache_root,
        runner_output_root=runner_output_root,
        model_cache_dir=model_cache_dir,
        cuda_preflight=cuda_preflight,
        process_runner=process_runner,
        clock=clock,
        clock_ns=clock_ns,
    )


def _load_selected_execution_authorization(
    *,
    repo_root: str | Path,
    receipt_path: str | Path,
    receipt_sha256: str,
    package: Mapping[str, object],
    plan: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
    cell_id: str,
) -> dict[str, object]:
    """Authenticate external gate evidence through the canonical protocol parser."""
    authorization = protocol.load_execution_authorization(
        repo_root=repo_root,
        receipt_path=receipt_path,
        receipt_sha256=receipt_sha256,
        package=package,
        plan=plan,
        cells=cells,
    )
    authorized_cells = _required_mapping(
        authorization.get("authorized_cells"),
        "authorized cells",
    )
    selected = authorized_cells.get(cell_id)
    if not isinstance(selected, Mapping):
        raise ValueError("Execution authorization does not authorize the selected cell.")
    return {
        "cell": dict(selected),
        "identity": dict(
            _required_mapping(authorization.get("identity"), "authorization identity")
        ),
    }


def execute_runtime_cell(
    *,
    repo_root: str | Path,
    plan: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
    cell: Mapping[str, object],
    package: Mapping[str, object],
    authorization: Mapping[str, object],
    observations_root: str | Path,
    scratch_root: str | Path,
    cache_root: str | Path,
    runner_output_root: str | Path,
    model_cache_dir: str | Path,
    cuda_preflight: Callable[[Mapping[str, object]], dict[str, object]] | None = None,
    process_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    clock: Callable[[], float] = time.perf_counter,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, object]:
    """Execute one ready cell and atomically write its immutable observation."""
    source_root = Path(repo_root).resolve()
    _validate_executable_cell(cell)
    authorization = protocol.validate_execution_authorization_identity(
        authorization,
        package_identity=package,
        plan=plan,
        cell=cell,
    )
    roots = _resolve_execution_roots(
        source_root=source_root,
        observations_root=observations_root,
        scratch_root=scratch_root,
        cache_root=cache_root,
        runner_output_root=runner_output_root,
        model_cache_dir=model_cache_dir,
    )
    observation_path = roots["observations"] / f"{cell['cell_id']}.json"
    if observation_path.exists() or observation_path.is_symlink():
        raise FileExistsError(
            f"Runtime observation already exists and cannot be replaced: {observation_path}"
        )
    worker_scratch = roots["scratch"] / str(cell["cell_id"])
    if worker_scratch.exists():
        raise FileExistsError(f"Runtime worker scratch already exists: {worker_scratch}")
    worker_scratch.mkdir(parents=True)
    cell_runner_output = roots["runner_output"] / str(cell["cell_id"])
    if cell_runner_output.exists():
        raise FileExistsError(
            f"Runtime runner output already exists: {cell_runner_output}"
        )

    model_cache_before = _prepare_model_cache(
        plan=plan,
        cell=cell,
        model_cache_dir=roots["model_cache"],
    )

    preflight_fn = cuda_preflight or capture_cuda_preflight
    preflight = preflight_fn(plan)
    _validate_preflight(preflight, plan=plan)
    cache = _prepare_cache_namespace(
        plan=plan,
        cells=cells,
        cell=cell,
        package=package,
        authorization=authorization,
        preflight=preflight,
        cache_root=roots["cache"],
        observations_root=roots["observations"],
    )
    request = {
        "schema_version": WORKER_SCHEMA_VERSION,
        "cell": dict(cell),
        "study_plan": dict(plan),
        "preflight": preflight,
        "preflight_sha256": _sha256_json(preflight),
        "cache_namespace": str(cache["path"]),
        "runner_output_root": str(cell_runner_output),
        "model_cache_dir": str(roots["model_cache"]),
        "evaluator_runtime_identity": _capture_evaluator_runtime_identity(
            source_root=source_root,
            plan=plan,
        ),
    }
    request_path = worker_scratch / "request.json"
    response_path = worker_scratch / "response.json"
    _atomic_write_json(request_path, request)
    argv = [
        sys.executable,
        "-u",
        "-m",
        "mi.evaluation.heldout_runtime_executor",
        "--worker-request",
        str(request_path),
        "--worker-response",
        str(response_path),
    ]
    environment = os.environ.copy()
    for key in _CACHE_ENV_KEYS:
        environment[key] = str(cache["path"])
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    process_started_ns = clock_ns()
    environment[WORKER_START_NS_ENV] = str(process_started_ns)
    started_at = clock()
    timeout_seconds = _positive_int(
        cell.get("application_timeout_seconds"),
        "cell.application_timeout_seconds",
    )
    completed: subprocess.CompletedProcess[str] | None = None
    timed_out = False
    process_error: OSError | None = None
    model_cache_modes = _make_tree_read_only(roots["model_cache"])
    try:
        completed = process_runner(
            argv,
            cwd=source_root,
            env=environment,
            check=False,
            timeout=timeout_seconds,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.TimeoutExpired:
        timed_out = True
    except OSError as error:
        process_error = error
    finally:
        _restore_tree_modes(model_cache_modes)
    allocation_elapsed_seconds = max(0.0, clock() - started_at)
    cache_after = _finalize_cache_namespace(cache)

    if timed_out:
        worker = {
            "state": "timed_out",
            "failure": {
                "type": "application_timeout",
                "message": f"Cell exceeded {timeout_seconds} seconds.",
            },
            "supplemental_stages": {},
            "resources": {},
        }
    elif process_error is not None:
        worker = _canonical_failure_worker(
            state="failed",
            failure_type="worker_process_start_failure",
            message=f"{type(process_error).__name__}: {process_error}",
            cell=cell,
            preflight=preflight,
        )
    elif response_path.is_file():
        try:
            worker = _load_json_mapping(response_path)
            _validate_worker_response(
                worker,
                cell=cell,
                preflight=preflight,
                required=True,
            )
        except (OSError, TypeError, ValueError) as error:
            worker = _canonical_failure_worker(
                state="invalid_artifact",
                failure_type="invalid_worker_response",
                message=str(error),
                cell=cell,
                preflight=preflight,
            )
    else:
        return_code = completed.returncode if completed is not None else None
        worker = _canonical_failure_worker(
            state="failed",
            failure_type="worker_process_failure",
            message=f"Worker exited without a response (return code {return_code}).",
            cell=cell,
            preflight=preflight,
        )
    if completed is not None and completed.returncode != 0 and worker.get("state") == "succeeded":
        worker = {
            **worker,
            "state": "failed",
            "failure": {
                "type": "worker_process_failure",
                "message": f"Worker returned code {completed.returncode} after success output.",
            },
            "headline_seconds": None,
        }
    if cache_after.get("state_mismatch") is True:
        worker = {
            **worker,
            "state": "cache_mismatch",
            "failure": {
                "type": "warm_cache_state_changed",
                "message": "A measured warm-cache process changed its read-only prime state.",
            },
            "headline_seconds": None,
        }
    try:
        model_cache_after = _official_model_cache_identity(
            plan=plan,
            cell=cell,
            model_cache_dir=roots["model_cache"],
        )
    except (OSError, TypeError, ValueError) as error:
        worker = _canonical_failure_worker(
            state="model_mismatch",
            failure_type="official_model_cache_changed",
            message=str(error),
            cell=cell,
            preflight=preflight,
        )
    else:
        if model_cache_before != model_cache_after:
            worker = _canonical_failure_worker(
                state="model_mismatch",
                failure_type="official_model_cache_changed",
                message="The immutable official model cache changed during execution.",
                cell=cell,
                preflight=preflight,
            )
    observation = _build_observation(
        plan=plan,
        cell=cell,
        package=package,
        authorization=authorization,
        worker=worker,
        preflight=preflight,
        cache=cache_after,
        allocation_elapsed_seconds=allocation_elapsed_seconds,
    )
    validated = protocol.validate_runtime_observation(
        observation,
        plan=plan,
        cell=cell,
        package_identity=package,
        authorization_identity=authorization,
    )
    roots["observations"].mkdir(parents=True, exist_ok=True)
    _atomic_write_json(observation_path, validated)
    return validated


def capture_cuda_preflight(plan: Mapping[str, object]) -> dict[str, object]:
    """Capture the single visible CUDA device and execution environment."""
    torch = importlib.import_module("torch")
    if not bool(torch.cuda.is_available()) or int(torch.cuda.device_count()) != 1:
        raise RuntimeError(
            "Held-out runtime execution requires exactly one visible CUDA device."
        )
    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    props = torch.cuda.get_device_properties(device)
    uuid = str(getattr(props, "uuid", ""))
    if not uuid:
        raise RuntimeError("The allocated CUDA device does not expose a stable UUID.")
    driver_version_fn = getattr(getattr(torch, "_C", object()), "_cuda_getDriverVersion", None)
    driver_version = str(driver_version_fn()) if callable(driver_version_fn) else ""
    if not driver_version:
        raise RuntimeError("The CUDA driver version is unavailable.")
    cuda_runtime_version = str(getattr(torch.version, "cuda", "") or "")
    if not cuda_runtime_version:
        raise RuntimeError("The CUDA runtime version is unavailable.")
    package_rows = sorted(
        f"{distribution.metadata.get('Name', '')}=={distribution.version}"
        for distribution in importlib.metadata.distributions()
    )
    packages_sha256 = hashlib.sha256(
        "\n".join(package_rows).encode("utf-8")
    ).hexdigest()
    lock_files = dict(
        _required_mapping(plan.get("environment_lock_files"), "environment_lock_files")
    )
    environment = {
        "lock_files": lock_files,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": cuda_runtime_version,
        "packages_sha256": packages_sha256,
    }
    device_without_class = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "driver_version": driver_version,
        "cuda_runtime_version": cuda_runtime_version,
        "uuids": [uuid],
        "gpu_models": [str(torch.cuda.get_device_name(device))],
        "total_memory_bytes": [int(props.total_memory)],
        "compute_capabilities": [f"{int(props.major)}.{int(props.minor)}"],
    }
    class_identity = protocol.runtime_hardware_identity(
        environment=environment,
        device=device_without_class,
    )
    return {
        "environment": environment,
        "device": {
            **device_without_class,
            **class_identity,
        },
    }


def _worker_execute(request: Mapping[str, object], *, started_ns: int) -> dict[str, object]:
    plan = _required_mapping(request.get("study_plan"), "study_plan")
    cell = _required_mapping(request.get("cell"), "cell")
    expected_preflight = _required_mapping(request.get("preflight"), "preflight")
    observed_preflight = capture_cuda_preflight(plan)
    if _sha256_json(observed_preflight) != request.get("preflight_sha256"):
        raise RuntimeError("Worker CUDA/environment identity differs from preflight.")
    if _canonical_json(observed_preflight) != _canonical_json(expected_preflight):
        raise RuntimeError("Worker preflight payload differs from the parent payload.")
    torch = importlib.import_module("torch")
    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        _verify_evaluator_runtime_identity(request)
        if cell.get("method_family") == protocol.OFFICIAL_BASELINE_FAMILY:
            result = _run_official_worker(request)
        elif cell.get("method_family") == protocol.CIRCUIT_LEARNING_FAMILY:
            result = _run_learned_worker(request)
        else:
            raise ValueError("Runtime worker received an unsupported method family.")
        torch.cuda.synchronize(device)
        headline_seconds = max(0.0, (time.perf_counter_ns() - started_ns) / 1e9)
        return {
            "schema_version": WORKER_SCHEMA_VERSION,
            "cell_id": cell["cell_id"],
            "preflight_sha256": request["preflight_sha256"],
            "state": "succeeded",
            "headline_seconds": headline_seconds,
            "supplemental_stages": result["supplemental_stages"],
            "resources": _worker_resources(torch, observed_preflight),
            "result_artifact": result["result_artifact"],
        }
    except BaseException as error:
        try:
            torch.cuda.synchronize(device)
        except BaseException:
            pass
        return {
            "schema_version": WORKER_SCHEMA_VERSION,
            "cell_id": cell.get("cell_id"),
            "preflight_sha256": request.get("preflight_sha256"),
            "state": _classify_failure_state(error),
            "failure": {
                "type": type(error).__name__,
                "message": str(error),
            },
            "supplemental_stages": {},
            "resources": _worker_resources(torch, observed_preflight, partial=True),
        }


def _run_official_worker(request: Mapping[str, object]) -> dict[str, object]:
    cell = _required_mapping(request.get("cell"), "cell")
    command = _required_mapping(cell.get("command_template"), "command_template")
    argv = _required_string_sequence(command.get("argv"), "command_template.argv")
    if len(argv) < 4 or argv[2] != protocol.OFFICIAL_BASELINE_RUNNER:
        raise ValueError("Official runtime cell does not use the maintained runner.")
    replacements = {
        "{unique_runner_output_root}": str(request["runner_output_root"]),
        "{validated_model_cache_dir}": str(request["model_cache_dir"]),
        "{runtime_artifact_path}": str(Path(str(request["runner_output_root"])) / "unused.json"),
    }
    runner_argv = [replacements.get(item, item) for item in argv[3:]]
    runner = importlib.import_module(
        "scripts.line_graph.evaluate_interpbench_baseline_runtime"
    )
    previous_argv = sys.argv
    sys.argv = [protocol.OFFICIAL_BASELINE_RUNNER, *runner_argv]
    try:
        args = runner.parse_args()
    finally:
        sys.argv = previous_argv
    resolution = runner.resolve_staged_maintained_interpbench_eval_contract(
        raw_case_ids=args.case_ids,
        eval_contract=args.interpbench_eval_contract,
        require_curated_atb=bool(args.require_curated_atb),
    )
    config = runner.config_from_args(args, resolution)
    if config.methods != (cell.get("method_id"),) or config.case_ids != (
        cell.get("case_id"),
    ):
        raise ValueError("Official worker command identity differs from its plan cell.")
    payload = runner.run_config(config, eval_resolution=resolution)
    timings = _required_mapping(
        _required_mapping(
            _required_mapping(
                payload.get("runtime_timings_by_method"),
                "runtime_timings_by_method",
            ).get(str(cell["method_id"])),
            "method timings",
        ).get(str(cell["case_id"])),
        "case timings",
    )
    test_timing = _required_mapping(timings.get("test"), "test timing")
    official_seconds = _finite_nonnegative_float(
        test_timing.get("total_s"), "official runner seconds"
    )
    return {
        "supplemental_stages": {
            "prediction_s": {
                "seconds": official_seconds,
                "cuda_synchronized": True,
            }
        },
        "result_artifact": payload,
    }


def _capture_evaluator_runtime_identity(
    *,
    source_root: Path,
    plan: Mapping[str, object],
) -> dict[str, object]:
    evaluator = _required_mapping(plan.get("official_evaluator"), "official_evaluator")
    module_name = str(evaluator.get("module", ""))
    source_path = source_root / "src" / Path(*module_name.split("."))
    source_path = source_path.with_suffix(".py").resolve()
    if not source_path.is_file() or not _path_is_within(source_path, source_root):
        raise ValueError("Official evaluator source path is unavailable.")
    return {
        "module": module_name,
        "callable": str(evaluator.get("callable", "")),
        "source_path": str(source_path),
        "source_sha256": _sha256_file(source_path),
        "spec_sha256": _require_sha256(
            evaluator.get("spec_sha256"), "official evaluator spec_sha256"
        ),
    }


def _verify_evaluator_runtime_identity(request: Mapping[str, object]) -> None:
    expected = _required_mapping(
        request.get("evaluator_runtime_identity"), "evaluator_runtime_identity"
    )
    source_path = Path(str(expected.get("source_path", ""))).resolve()
    if not source_path.is_file() or _sha256_file(source_path) != expected.get(
        "source_sha256"
    ):
        raise ValueError("Official evaluator source differs at execution time.")
    module = importlib.import_module(str(expected.get("module", "")))
    if Path(str(getattr(module, "__file__", ""))).resolve() != source_path:
        raise ValueError("Imported official evaluator has a different source path.")
    callable_object = getattr(module, str(expected.get("callable", "")), None)
    callable_path = inspect.getsourcefile(callable_object) if callable(callable_object) else None
    if callable_path is None or Path(callable_path).resolve() != source_path:
        raise ValueError("Official evaluator callable has a different source path.")
    if getattr(module, "OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256", None) != (
        expected.get("spec_sha256")
    ):
        raise ValueError("Official evaluator specification differs at execution time.")


def _run_learned_worker(request: Mapping[str, object]) -> dict[str, object]:
    cell = _required_mapping(request.get("cell"), "cell")
    command = _required_mapping(cell.get("command_template"), "command_template")
    adapter = _required_mapping(command.get("runtime_adapter"), "runtime_adapter")
    checkpoint = _required_mapping(
        command.get("checkpoint_identity"), "checkpoint_identity"
    )
    checkpoint_path = Path(str(checkpoint.get("path", ""))).resolve()
    if (
        not checkpoint_path.is_file()
        or checkpoint_path.stat().st_size
        != _positive_int(checkpoint.get("size_bytes"), "checkpoint size_bytes")
        or _sha256_file(checkpoint_path)
        != _require_sha256(checkpoint.get("sha256"), "checkpoint sha256")
    ):
        raise ValueError("Learned checkpoint identity differs at execution time.")
    adapter_path = Path(str(adapter.get("source_path", ""))).resolve()
    adapter_sha256 = _require_sha256(
        adapter.get("source_sha256"), "runtime adapter source_sha256"
    )
    if not adapter_path.is_file() or _sha256_file(adapter_path) != adapter_sha256:
        raise ValueError("Learned runtime adapter source differs at execution time.")
    module = importlib.import_module(str(adapter["module"]))
    module_path = Path(str(getattr(module, "__file__", ""))).resolve()
    if module_path != adapter_path:
        raise ValueError("Imported learned runtime adapter has a different source path.")
    callable_object = getattr(module, str(adapter["callable"]), None)
    if not callable(callable_object):
        raise ValueError("Learned runtime adapter callable is unavailable.")
    callable_path = inspect.getsourcefile(callable_object)
    if callable_path is None or Path(callable_path).resolve() != adapter_path:
        raise ValueError("Learned runtime adapter callable has a different source path.")
    official_evaluator = dict(
        _required_mapping(
            _required_mapping(request.get("study_plan"), "study_plan").get(
                "official_evaluator"
            ),
            "official_evaluator",
        )
    )
    result = callable_object(
        case_id=str(cell["case_id"]),
        checkpoint_identity=dict(checkpoint),
        device="cuda:0",
        cache_namespace=Path(str(request["cache_namespace"])),
        output_root=Path(str(request["runner_output_root"])),
        official_evaluator=official_evaluator,
    )
    payload = _required_mapping(result, "learned runtime adapter result")
    stages = _required_mapping(payload.get("supplemental_stages"), "supplemental_stages")
    if not stages:
        raise ValueError("Learned runtime adapter returned no stage timing evidence.")
    official_evaluation = _required_mapping(
        payload.get("official_evaluation"), "official_evaluation"
    )
    if set(official_evaluation) != {"raw_graph", "score_vector", "config"}:
        raise ValueError(
            "Learned runtime adapter must return exact official-evaluation inputs."
        )
    evaluator_module = importlib.import_module(str(official_evaluator["module"]))
    evaluator_callable = getattr(
        evaluator_module,
        str(official_evaluator["callable"]),
        None,
    )
    if not callable(evaluator_callable):
        raise ValueError("Bound official evaluator callable is unavailable.")
    evaluation_result = evaluator_callable(
        raw_graph=official_evaluation["raw_graph"],
        score_vector=official_evaluation["score_vector"],
        config=official_evaluation["config"],
    )
    evaluation_payload = _required_mapping(
        evaluation_result,
        "official evaluation artifact",
    )
    output_path = Path(
        str(getattr(official_evaluation["config"], "output_path", ""))
    ).resolve()
    output_root = Path(str(request["runner_output_root"])).resolve()
    if (
        output_path.is_symlink()
        or not output_path.is_file()
        or not _path_is_within(output_path, output_root)
    ):
        raise ValueError(
            "Official evaluation artifact must be a regular file in the runner output."
        )
    persisted_payload = _load_json_mapping(output_path)
    if _canonical_json(persisted_payload) != _canonical_json(evaluation_payload):
        raise ValueError("Official evaluation artifact bytes differ from its result.")
    artifact_validator = getattr(
        evaluator_module,
        "require_official_interpbench_evaluation_artifact",
        None,
    )
    if not callable(artifact_validator):
        raise ValueError("Official evaluation artifact validator is unavailable.")
    artifact_validator(evaluation_payload, artifact_path=output_path)
    if str(evaluation_payload.get("case_id", "")) != str(cell["case_id"]):
        raise ValueError("Official evaluation artifact names a different case.")
    return {
        "supplemental_stages": dict(stages),
        "result_artifact": {
            "official_evaluation": {
                "relative_path": output_path.relative_to(output_root).as_posix(),
                "sha256": _sha256_file(output_path),
                "size_bytes": output_path.stat().st_size,
                "payload": dict(evaluation_payload),
            }
        },
    }


def _worker_resources(
    torch: Any,
    preflight: Mapping[str, object],
    *,
    partial: bool = False,
) -> dict[str, object]:
    host: dict[str, object] = {}
    try:
        resource = importlib.import_module("resource")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        scale = 1 if sys.platform == "darwin" else 1024
        host = {
            "peak_rss_bytes": max(0, int(usage.ru_maxrss) * scale),
            "cpu_user_time_s": max(0.0, float(usage.ru_utime)),
            "cpu_system_time_s": max(0.0, float(usage.ru_stime)),
        }
    except (ImportError, AttributeError, OSError, ValueError):
        if not partial:
            raise RuntimeError("Host resource accounting is unavailable.")
    device = _required_mapping(preflight.get("device"), "preflight.device")
    uuid = _required_string_sequence(device.get("uuids"), "device.uuids")[0]
    cuda: list[dict[str, object]] = []
    try:
        allocated = int(torch.cuda.max_memory_allocated(torch.device("cuda:0")))
        reserved = int(torch.cuda.max_memory_reserved(torch.device("cuda:0")))
        cuda = [
            {
                "uuid": uuid,
                "peak_allocated_bytes": max(0, allocated),
                "peak_reserved_bytes": max(0, reserved),
            }
        ]
    except (RuntimeError, ValueError, TypeError):
        if not partial:
            raise RuntimeError("CUDA resource accounting is unavailable.")
    result: dict[str, object] = {}
    if host:
        result["host"] = host
    if cuda:
        result["cuda_devices"] = cuda
    return result


def _build_observation(
    *,
    plan: Mapping[str, object],
    cell: Mapping[str, object],
    package: Mapping[str, object],
    authorization: Mapping[str, object],
    worker: Mapping[str, object],
    preflight: Mapping[str, object],
    cache: Mapping[str, object],
    allocation_elapsed_seconds: float,
) -> dict[str, object]:
    state = str(worker.get("state", "failed"))
    success = state == "succeeded"
    measured = cell.get("cell_role") == "measured"
    source_identity = _required_mapping(plan.get("source_identity"), "source_identity")
    source_git = _required_mapping(source_identity.get("git"), "source_identity.git")
    source_digest = _required_mapping(
        source_identity.get("source_tree_digest"), "source_tree_digest"
    )
    environment = dict(
        _required_mapping(preflight.get("environment"), "preflight.environment")
    )
    device = dict(_required_mapping(preflight.get("device"), "preflight.device"))
    provenance = {
        "source": {
            "commit": source_git["commit"],
            "tree": source_git["tree"],
            "source_tree_sha256": source_digest["sha256"],
            "dependency_gitlinks": dict(
                _required_mapping(
                    source_identity.get("dependency_gitlinks"),
                    "source_identity.dependency_gitlinks",
                )
            ),
        },
        "package": dict(package),
        "authorization": dict(authorization),
        "environment": environment,
        "model": _model_provenance(plan=plan, cell=cell),
        "device": device,
        "cache": {
            "regime": cell["cache_regime"],
            "policy": dict(_required_mapping(cache.get("policy"), "cache.policy")),
            "namespace_sha256": cache["namespace_sha256"],
            "state_manifest_sha256": cache["state_manifest_sha256"],
            "entry_count": cache["entry_count"],
            "access_mode": cache["access_mode"],
        },
        "evaluator": dict(
            _required_mapping(plan.get("official_evaluator"), "official_evaluator")
        ),
        "scheduling": dict(
            _required_mapping(
                _required_mapping(plan.get("scheduling"), "scheduling").get(
                    "full_runtime"
                ),
                "scheduling.full_runtime",
            )
        ),
    }
    payload: dict[str, object] = {
        "schema_version": protocol.HELDOUT_RUNTIME_OBSERVATION_SCHEMA_VERSION,
        "cell_id": cell["cell_id"],
        "state": state,
        "headline": None,
        "supplemental_stages": dict(
            _required_mapping(
                worker.get("supplemental_stages", {}), "supplemental_stages"
            )
        ),
        "resources": dict(
            _required_mapping(worker.get("resources", {}), "resources")
        ),
        "gpu_cost": {
            "allocation_elapsed_seconds": allocation_elapsed_seconds,
            "allocated_gpu_count": 1,
            "exclusive_to_cell": True,
            "includes_process_startup_and_teardown": True,
        },
        "provenance": provenance,
    }
    if success and measured:
        payload["headline"] = {
            "field": protocol.HEADLINE_FIELD,
            "scope": protocol.HEADLINE_SCOPE,
            "seconds": _finite_nonnegative_float(
                worker.get("headline_seconds"), "worker.headline_seconds"
            ),
            "cuda_synchronized": True,
            "includes_fresh_process_and_model_or_checkpoint_startup": True,
            "method_boundary": "identical",
        }
    elif not success:
        payload["failure"] = dict(
            _required_mapping(worker.get("failure"), "worker.failure")
        )
    if "result_artifact" in worker:
        payload["method_artifact"] = worker["result_artifact"]
    return payload


def _model_provenance(
    *,
    plan: Mapping[str, object],
    cell: Mapping[str, object],
) -> dict[str, object]:
    if cell.get("method_family") == protocol.OFFICIAL_BASELINE_FAMILY:
        contract = _required_mapping(
            plan.get("official_model_contract"), "official_model_contract"
        )
        files = _required_mapping(
            _required_mapping(contract.get("sha256_by_case"), "sha256_by_case").get(
                str(cell["case_id"])
            ),
            "official model files",
        )
        return {
            "kind": "official_interpbench_model",
            "repository": contract["repository"],
            "revision": contract["revision"],
            "case_id": cell["case_id"],
            "files": dict(files),
        }
    binding_id = str(cell.get("binding_id", ""))
    bindings = _required_sequence(
        plan.get("learned_checkpoint_bindings"), "learned_checkpoint_bindings"
    )
    matches = [
        _required_mapping(item, "learned binding")
        for item in bindings
        if isinstance(item, Mapping) and item.get("binding_id") == binding_id
    ]
    if len(matches) != 1:
        raise ValueError("Learned runtime cell has no exact checkpoint binding.")
    binding = matches[0]
    promotion = _required_mapping(binding.get("promotion"), "binding.promotion")
    return {
        "kind": "promoted_circuit_learning_checkpoint",
        "binding_id": binding_id,
        "checkpoint_identity": dict(
            _required_mapping(binding.get("checkpoint_identity"), "checkpoint_identity")
        ),
        "promotion_manifest_sha256": promotion["promotion_manifest_sha256"],
        "campaign_manifest_sha256": promotion["campaign_manifest_sha256"],
        "runtime_adapter": dict(
            _required_mapping(binding.get("runtime_adapter"), "runtime_adapter")
        ),
        "model_identity": dict(
            _required_mapping(binding.get("model_identity"), "model_identity")
        ),
    }


def _validate_executable_cell(cell: Mapping[str, object]) -> None:
    if cell.get("cell_state") != EXECUTABLE_CELL_STATE:
        raise RuntimeError(
            "Runtime cell remains blocked; both external execution gates must be "
            "resolved before this executor may run it."
        )
    expected_reportable = cell.get("cell_role") == "measured"
    if (
        cell.get("blockers") not in ([], ())
        or cell.get("reportable") is not expected_reportable
    ):
        raise ValueError("Executable runtime cell gate metadata is inconsistent.")
    _positive_int(
        cell.get("application_timeout_seconds"),
        "cell.application_timeout_seconds",
    )
    if cell.get("method_family") not in {
        protocol.OFFICIAL_BASELINE_FAMILY,
        protocol.CIRCUIT_LEARNING_FAMILY,
    }:
        raise ValueError("Only official or Circuit Learning runtime cells are executable.")


def _validate_preflight(
    preflight: Mapping[str, object],
    *,
    plan: Mapping[str, object],
) -> None:
    environment = _required_mapping(preflight.get("environment"), "preflight.environment")
    if _canonical_json(
        _required_mapping(environment.get("lock_files"), "environment.lock_files")
    ) != _canonical_json(
        _required_mapping(plan.get("environment_lock_files"), "environment_lock_files")
    ):
        raise ValueError("CUDA preflight environment locks differ from the plan.")
    device = _required_mapping(preflight.get("device"), "preflight.device")
    if len(_required_string_sequence(device.get("uuids"), "device.uuids")) != 1:
        raise ValueError("CUDA preflight must expose exactly one device UUID.")
    scheduling = _required_mapping(
        _required_mapping(plan.get("scheduling"), "scheduling").get("full_runtime"),
        "scheduling.full_runtime",
    )
    if scheduling != {
        "device_type": "cuda",
        "allocated_gpu_count": 1,
        "cpu_fallback": False,
    }:
        raise ValueError("Runtime scheduling is not the locked single-CUDA contract.")


def _validate_worker_response(
    worker: Mapping[str, object],
    *,
    cell: Mapping[str, object],
    preflight: Mapping[str, object],
    required: bool,
) -> None:
    if not required:
        return
    if worker.get("schema_version") != WORKER_SCHEMA_VERSION:
        raise ValueError("Runtime worker response has an unsupported schema.")
    if worker.get("cell_id") != cell.get("cell_id"):
        raise ValueError("Runtime worker response names a different cell.")
    if worker.get("preflight_sha256") != _sha256_json(preflight):
        raise ValueError("Runtime worker response does not bind the CUDA preflight.")
    state = str(worker.get("state", ""))
    if state not in {"succeeded", *protocol._FAILURE_STATES}:
        raise ValueError("Runtime worker response has an invalid state.")
    if state != "succeeded":
        _required_mapping(worker.get("failure"), "worker.failure")


def _canonical_failure_worker(
    *,
    state: str,
    failure_type: str,
    message: str,
    cell: Mapping[str, object],
    preflight: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema_version": WORKER_SCHEMA_VERSION,
        "cell_id": cell["cell_id"],
        "preflight_sha256": _sha256_json(preflight),
        "state": state,
        "failure": {"type": failure_type, "message": message},
        "supplemental_stages": {},
        "resources": {},
    }


def _prepare_cache_namespace(
    *,
    plan: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
    cell: Mapping[str, object],
    package: Mapping[str, object],
    authorization: Mapping[str, object],
    preflight: Mapping[str, object],
    cache_root: Path,
    observations_root: Path,
) -> dict[str, object]:
    cache_root.mkdir(parents=True, exist_ok=True)
    read_only_modes: dict[str, int] = {}
    regime = str(cell["cache_regime"])
    policy = _cache_policy(plan, regime)
    if regime == protocol.COLD_CACHE_REGIME:
        path = cache_root / "cold" / str(cell["cell_id"])
        access_mode = "isolated_read_write"
    elif regime == protocol.WARM_CACHE_REGIME:
        key = _sha256_json(
            {
                "method_id": cell["method_id"],
                "case_id": cell["case_id"],
                "regime": regime,
            }
        )
        path = cache_root / "warm" / key
        access_mode = (
            "prime_read_write"
            if cell.get("cell_role") == "warmup"
            else "measured_read_only"
        )
    else:
        raise ValueError("Runtime cell has an unsupported cache regime.")
    if cell.get("cell_role") == "warmup" or regime == protocol.COLD_CACHE_REGIME:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Runtime cache namespace must start absent: {path}")
        path.mkdir(parents=True)
        before = _cache_manifest(path)
        if before["entry_count"] != 0:
            raise RuntimeError("Fresh runtime cache namespace is not empty.")
    else:
        if not path.is_dir() or path.is_symlink():
            raise FileNotFoundError("Measured warm-cache cell lacks its prime namespace.")
        prime_cells = [
            candidate
            for candidate in cells
            if candidate.get("method_id") == cell.get("method_id")
            and candidate.get("case_id") == cell.get("case_id")
            and candidate.get("cache_regime") == protocol.WARM_CACHE_REGIME
            and candidate.get("cell_role") == "warmup"
        ]
        if len(prime_cells) != 1:
            raise ValueError("Warm-cache lineage has no unique prime cell.")
        prime_path = observations_root / f"{prime_cells[0]['cell_id']}.json"
        prime = protocol.validate_runtime_observation(
            _load_json_mapping(prime_path),
            plan=plan,
            cell=prime_cells[0],
            package_identity=package,
            authorization_identity=authorization,
        )
        if prime.get("state") != "succeeded":
            raise RuntimeError("Warm-cache prime observation did not succeed.")
        prime_provenance = _required_mapping(
            prime.get("provenance"), "prime.provenance"
        )
        prime_device = _required_mapping(
            prime_provenance.get("device"), "prime device"
        )
        current_device = _required_mapping(
            preflight.get("device"), "preflight.device"
        )
        if prime_device.get("hardware_class_key") != current_device.get(
            "hardware_class_key"
        ):
            raise RuntimeError("Warm-cache prime used a different hardware class.")
        prime_cache = _required_mapping(
            prime_provenance.get("cache"),
            "prime.provenance.cache",
        )
        before = _cache_manifest(path)
        if (
            prime_cache.get("namespace_sha256") != _sha256_text(str(path.resolve()))
            or prime_cache.get("state_manifest_sha256") != before["sha256"]
        ):
            raise RuntimeError("Warm-cache prime state does not match its observation.")
        read_only_modes = _make_tree_read_only(path)
    return {
        "path": path,
        "policy": policy,
        "before": before,
        "namespace_sha256": _sha256_text(str(path.resolve())),
        "access_mode": access_mode,
        "read_only_modes": read_only_modes,
    }


def _finalize_cache_namespace(cache: Mapping[str, object]) -> dict[str, object]:
    path = Path(str(cache["path"]))
    after = _cache_manifest(path)
    before = _required_mapping(cache.get("before"), "cache.before")
    read_only = cache.get("access_mode") == "measured_read_only"
    result = {
        **cache,
        "state_manifest_sha256": after["sha256"],
        "entry_count": after["entry_count"],
        "state_mismatch": read_only and after["sha256"] != before.get("sha256"),
    }
    _restore_tree_modes(
        _required_mapping(cache.get("read_only_modes", {}), "read_only_modes")
    )
    result.pop("read_only_modes", None)
    return result


def _cache_policy(plan: Mapping[str, object], regime: str) -> dict[str, object]:
    measurement = _required_mapping(plan.get("measurement"), "measurement")
    regimes = _required_sequence(measurement.get("cache_regimes"), "cache_regimes")
    matches = [
        _required_mapping(item, "cache regime")
        for item in regimes
        if isinstance(item, Mapping) and item.get("id") == regime
    ]
    if len(matches) != 1:
        raise ValueError("Runtime plan has no unique cache policy for the cell.")
    return dict(matches[0])


def _cache_manifest(root: Path) -> dict[str, object]:
    resolved_root = root.resolve(strict=True)
    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except OSError as error:
                raise ValueError("Runtime cache contains a broken symbolic link.") from error
            if not _path_is_within(target, resolved_root):
                raise ValueError(
                    "Runtime cache symbolic links must resolve within the cache root."
                )
            if not target.is_file():
                raise ValueError(
                    "Runtime cache symbolic links must resolve to regular files."
                )
            data = target.read_bytes()
            rows.append(
                {
                    "path": relative,
                    "kind": "symbolic_link",
                    "target": target.relative_to(resolved_root).as_posix(),
                    "target_size_bytes": len(data),
                    "target_sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            continue
        resolved = path.resolve(strict=True)
        if not _path_is_within(resolved, resolved_root):
            raise ValueError("Runtime cache entry resolves outside the cache root.")
        if path.is_dir():
            rows.append({"path": relative, "kind": "directory"})
        elif path.is_file():
            data = path.read_bytes()
            rows.append(
                {
                    "path": relative,
                    "kind": "file",
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        else:
            raise ValueError("Runtime cache namespace contains a special file.")
    return {"entry_count": len(rows), "sha256": _sha256_json(rows)}


def _make_tree_read_only(root: Path) -> dict[str, int]:
    resolved_root = root.resolve(strict=True)
    discovered = [root, *sorted(root.rglob("*"), key=lambda item: item.as_posix())]
    paths: list[Path] = []
    for path in discovered:
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except OSError as error:
                raise ValueError("Model cache contains a broken symbolic link.") from error
            if not _path_is_within(target, resolved_root):
                raise ValueError(
                    "Model cache symbolic links must resolve within the cache root."
                )
            continue
        resolved = path.resolve(strict=True)
        if not _path_is_within(resolved, resolved_root):
            raise ValueError("Model cache entry resolves outside the cache root.")
        paths.append(path)
    original_modes = {
        str(path): stat.S_IMODE(path.stat().st_mode)
        for path in paths
    }
    for path in reversed(paths):
        mode = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
        if path.is_dir():
            mode |= stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        path.chmod(mode)
    return original_modes


def _restore_tree_modes(modes: Mapping[str, object]) -> None:
    for raw_path, raw_mode in sorted(
        modes.items(),
        key=lambda item: len(Path(item[0]).parts),
    ):
        path = Path(raw_path)
        if path.exists() or path.is_symlink():
            path.chmod(int(raw_mode))


def _prepare_model_cache(
    *,
    plan: Mapping[str, object],
    cell: Mapping[str, object],
    model_cache_dir: Path,
) -> dict[str, object] | None:
    return _official_model_cache_identity(
        plan=plan,
        cell=cell,
        model_cache_dir=model_cache_dir,
    )


def _official_model_cache_identity(
    *,
    plan: Mapping[str, object],
    cell: Mapping[str, object],
    model_cache_dir: Path,
) -> dict[str, object] | None:
    if cell.get("method_family") != protocol.OFFICIAL_BASELINE_FAMILY:
        return None
    contract = _required_mapping(
        plan.get("official_model_contract"), "official_model_contract"
    )
    repository = str(contract.get("repository", ""))
    revision = str(contract.get("revision", ""))
    case_id = str(cell.get("case_id", ""))
    expected = _required_mapping(
        _required_mapping(contract.get("sha256_by_case"), "sha256_by_case").get(
            case_id
        ),
        "official model files",
    )
    snapshot_root = (
        model_cache_dir
        / f"models--{repository.replace('/', '--')}"
        / "snapshots"
        / revision
        / case_id
    )
    observed: dict[str, dict[str, object]] = {}
    for role, filename in OFFICIAL_INTERPBENCH_MODEL_FILES.items():
        path = snapshot_root / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Prematerialized official model cache lacks {case_id}/{filename}."
            )
        resolved = path.resolve(strict=True)
        if not _path_is_within(resolved, model_cache_dir):
            raise ValueError("Official model cache file resolves outside its root.")
        digest = _sha256_file(resolved)
        if digest != expected.get(role):
            raise ValueError("Official model cache bytes differ from the plan.")
        observed[role] = {
            "relative_path": path.relative_to(model_cache_dir).as_posix(),
            "sha256": digest,
            "size_bytes": resolved.stat().st_size,
        }
    return {
        "repository": repository,
        "revision": revision,
        "case_id": case_id,
        "files": observed,
    }


def _resolve_execution_roots(
    *,
    source_root: Path,
    observations_root: str | Path,
    scratch_root: str | Path,
    cache_root: str | Path,
    runner_output_root: str | Path,
    model_cache_dir: str | Path,
) -> dict[str, Path]:
    roots = {
        "observations": Path(observations_root).resolve(),
        "scratch": Path(scratch_root).resolve(),
        "cache": Path(cache_root).resolve(),
        "runner_output": Path(runner_output_root).resolve(),
        "model_cache": Path(model_cache_dir).resolve(),
    }
    for name, path in roots.items():
        if _path_is_within(path, source_root):
            raise ValueError(f"Runtime {name} root must be outside the source tree.")
    resolved = list(roots.items())
    for index, (left_name, left) in enumerate(resolved):
        for right_name, right in resolved[index + 1 :]:
            if _paths_overlap(left, right):
                raise ValueError(
                    f"Runtime roots must be disjoint: {left_name} and {right_name}."
                )
    roots["scratch"].mkdir(parents=True, exist_ok=True)
    roots["runner_output"].mkdir(parents=True, exist_ok=True)
    if not roots["model_cache"].is_dir():
        raise FileNotFoundError("Validated official model cache directory is missing.")
    return roots


def _validate_artifact_root_isolation(
    *,
    immutable_paths: Sequence[Path],
    mutable_roots: Sequence[str | Path],
) -> None:
    for mutable_root in mutable_roots:
        mutable = Path(mutable_root).resolve()
        for immutable in immutable_paths:
            if _paths_overlap(mutable, immutable):
                raise ValueError(
                    "Mutable execution roots must be disjoint from authenticated artifacts."
                )


def _worker_main(request_path: Path, response_path: Path) -> int:
    if response_path.exists() or response_path.is_symlink():
        raise FileExistsError(f"Worker response already exists: {response_path}")
    request = _load_json_mapping(request_path)
    raw_started_ns = os.environ.get(WORKER_START_NS_ENV, "")
    if not raw_started_ns.isdigit() or int(raw_started_ns) <= 0:
        raise RuntimeError("Worker lacks the parent process-start timestamp.")
    result = _worker_execute(request, started_ns=int(raw_started_ns))
    _atomic_write_json(response_path, result)
    return 0 if result.get("state") == "succeeded" else 1


def _classify_failure_state(error: BaseException) -> str:
    message = f"{type(error).__name__}: {error}".lower()
    if "out of memory" in message or "cuda oom" in message:
        return "out_of_memory"
    if "source" in message and "mismatch" in message:
        return "source_mismatch"
    if "device" in message or "cuda" in message:
        return "device_mismatch"
    if "cache" in message:
        return "cache_mismatch"
    if "evaluator" in message:
        return "evaluator_mismatch"
    if "model" in message or "checkpoint" in message:
        return "model_mismatch"
    return "failed"


def _load_json_mapping(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON artifact {path}: {error}") from error
    return dict(_required_mapping(raw, str(path)))


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Temporary JSON path already exists: {temporary}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _required_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping.")
    return value


def _required_sequence(value: object, context: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{context} must be a sequence.")
    return value


def _required_string_sequence(value: object, context: str) -> list[str]:
    sequence = _required_sequence(value, context)
    if any(not isinstance(item, str) or not item for item in sequence):
        raise ValueError(f"{context} must contain nonempty strings.")
    return list(sequence)


def _positive_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context} must be a positive integer.")
    return value


def _finite_nonnegative_float(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be a finite nonnegative number.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{context} must be a finite nonnegative number.")
    return normalized


def _finite_float(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be a finite number.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{context} must be a finite number.")
    return normalized


def _require_sha256(value: object, context: str) -> str:
    normalized = str(value or "")
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{context} must be a lowercase SHA-256 digest.")
    return normalized


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _paths_overlap(left: Path, right: Path) -> bool:
    return _path_is_within(left, right) or _path_is_within(right, left)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--worker-request", type=Path, required=True)
    parser.add_argument("--worker-response", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise SystemExit(_worker_main(args.worker_request, args.worker_response))


if __name__ == "__main__":
    main()


__all__ = [
    "EXECUTABLE_CELL_STATE",
    "EXECUTOR_SCHEMA_VERSION",
    "WORKER_SCHEMA_VERSION",
    "capture_cuda_preflight",
    "execute_packaged_runtime_cell",
    "execute_runtime_cell",
]
