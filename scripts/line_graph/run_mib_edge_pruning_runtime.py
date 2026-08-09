"""Run Edge Pruning through the MIB submodule's own scripts and time it.

Timings are recorded per subprocess, so they are coarse.
Pass --normalize-output to convert the resulting pickles into a runtime-comparison artifact.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Sequence

from mi.data.mib import list_mib_task_ids, list_quick_mib_task_ids, parse_task_id
from mi.data.mib_protocol import MIB_EVAL_SUPPORT_SIZE
from mi.evaluation.runtime_timing import (
    METRICS_STAGE,
    PREDICTION_STAGE,
    PREPROCESS_STAGE,
    RuntimeTimingRecorder,
)
from mi.file_io import atomic_write_json, sha256_file
from scripts.line_graph.line_graph_eval_utils import canonical_mib_task_ids
from scripts.line_graph.normalize_mib_edge_pruning_runtime import (
    DEFAULT_NATIVE_METHOD_DIR,
    DEFAULT_NATIVE_METHOD_NAME,
    METHOD_ID,
    METHOD_LABEL,
    NATIVE_METRIC_ABSOLUTE_MODES,
    TIMING_MANIFEST_SCHEMA_VERSION,
    TIMING_MANIFEST_SCOPE,
    TIMING_RECORD_SCOPE,
    MIBEdgePruningNormalizationConfig,
    NATIVE_EDGE_PRUNING_SUPPORTED_MODELS,
    NativeSplit,
    build_payload as build_normalized_payload,
    default_native_edge_pruning_task_ids,
    native_result_path,
    parse_splits,
    render_markdown,
    validate_native_edge_pruning_task_ids,
    validate_native_mib_repo,
    validate_native_method_dir,
)
from scripts.line_graph.run_mib_edge_pruning_train_discovery import (
    CANONICAL_DISCOVERY_BUDGET,
    DISCOVERY_ADAPTER_ID,
    DISCOVERY_SPLIT,
    EXPECTED_NATIVE_MIB_COMMIT,
    EXPECTED_RUN_EP_SHA256,
    NATIVE_MIB_REPOSITORY,
)
from scripts.line_graph.utils import safe_task_name


DEFAULT_RUNTIME_MANIFEST_NAME = "mib_edge_pruning_native_runtime_manifest.json"
DEFAULT_RUNTIME_OUTPUT_NAME = "mib_edge_pruning_native_runtime.json"
DEFAULT_RESULTS_DIR = "native_edge_pruning_results"
DEFAULT_LOG_DIR = "native_edge_pruning_logs"
METRICS_QUERY_SIZE_FULL = "full"
TRAIN_DISCOVERY_RUNNER = Path(__file__).with_name(
    "run_mib_edge_pruning_train_discovery.py"
).resolve()
if CANONICAL_DISCOVERY_BUDGET != MIB_EVAL_SUPPORT_SIZE:
    raise RuntimeError(
        "Native Edge Pruning adapter and MIB protocol discovery budgets disagree."
    )


@dataclass(frozen=True)
class NativeEdgePruningHyperparameters:
    """Native Edge Pruning hyperparameters threaded through to ``run_ep.py``."""

    max_steps: int = 3000
    prediction_batch_size: int = 32
    metrics_batch_size: int = 20
    num_cmd_examples: int = MIB_EVAL_SUPPORT_SIZE
    edge_learning_rate: float = 0.8
    layer_learning_rate: float = 0.8
    reg_edge_learning_rate: float = 0.8
    reg_layer_learning_rate: float = 0.8
    start_edge_sp: float = 0.0
    target_edge_sp: float = 0.99
    start_layer_sp: float = 0.0
    target_layer_sp: float = 0.68
    warmup_steps: int = 2500


@dataclass(frozen=True)
class MIBEdgePruningRuntimeConfig:
    """Configuration for the native MIB Edge Pruning runtime adapter."""

    output_dir: Path
    native_repo: Path
    task_ids: tuple[str, ...]
    splits: tuple[NativeSplit, ...]
    support_size: int
    metrics_num_examples: int | None
    device: str
    cache_dir: str | None
    native_method_name: str
    native_method_dir: str
    normalize_output: bool
    runtime_manifest_path: Path
    normalized_output_path: Path
    markdown_output_path: Path | None
    wandb_mode: str
    hyperparameters: NativeEdgePruningHyperparameters

    @property
    def native_results_root(self) -> Path:
        return self.output_dir / DEFAULT_RESULTS_DIR

    @property
    def log_root(self) -> Path:
        return self.output_dir / DEFAULT_LOG_DIR


def validate_runtime_config(
    config: MIBEdgePruningRuntimeConfig,
) -> MIBEdgePruningRuntimeConfig:
    """Fail closed on noncanonical native Option-A execution contracts."""
    if not isinstance(config, MIBEdgePruningRuntimeConfig):
        raise TypeError("Expected a MIBEdgePruningRuntimeConfig instance.")
    if config.device != "cuda":
        raise ValueError(
            "Native MIB Edge Pruning runtime accepts device='cuda' only. Use "
            "CUDA_VISIBLE_DEVICES or the scheduler allocation to choose the "
            "physical GPU, because upstream evaluation does not reliably honor "
            "cuda:N placement."
        )
    if not config.task_ids or len(config.task_ids) != len(set(config.task_ids)):
        raise ValueError("Native MIB Edge Pruning runtime requires unique task IDs.")
    validate_native_edge_pruning_task_ids(
        config.task_ids,
        surface="Native MIB Edge Pruning runtime",
    )
    validate_native_mib_repo(config.native_repo)
    validate_native_method_dir(config.native_method_dir)
    if not config.native_method_name.strip():
        raise ValueError("Native MIB Edge Pruning method name must be non-empty.")
    if len(config.splits) != 1:
        raise ValueError(
            "Native MIB Edge Pruning runtime accepts exactly one split per run."
        )
    if config.splits[0].name != "val":
        raise ValueError(
            "Canonical native MIB Edge Pruning evaluation requires split='val'."
        )
    if type(config.support_size) is not int or config.support_size != MIB_EVAL_SUPPORT_SIZE:
        raise ValueError(
            "Canonical native MIB Edge Pruning discovery requires support_size=100."
        )
    if config.metrics_num_examples is not None:
        raise ValueError(
            "Canonical native MIB Edge Pruning evaluation requires the full filtered "
            "validation split; metrics_num_examples must be None."
        )
    if (
        type(config.hyperparameters.num_cmd_examples) is not int
        or config.hyperparameters.num_cmd_examples != config.support_size
    ):
        raise ValueError(
            "Canonical native MIB Edge Pruning discovery requires "
            "num_cmd_examples to equal the flat support budget of 100."
        )
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--native-repo", default="submodules/mib-circuit-track")
    parser.add_argument("--task-id", dest="task_ids", action="append")
    parser.add_argument("--splits", default="val")
    parser.add_argument("--support-size", type=int, default=MIB_EVAL_SUPPORT_SIZE)
    parser.add_argument("--metrics-num-examples", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--native-method-name", default=DEFAULT_NATIVE_METHOD_NAME)
    parser.add_argument("--native-method-dir", default=DEFAULT_NATIVE_METHOD_DIR)
    parser.add_argument(
        "--absolute",
        action="store_true",
        help=(
            "Rejected. A faithful run evaluates at both abs-False and abs-True, "
            "so this flag cannot be honoured."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--prediction-batch-size", type=int, default=32)
    parser.add_argument("--metrics-batch-size", type=int, default=20)
    parser.add_argument(
        "--num-cmd-examples",
        type=int,
        default=MIB_EVAL_SUPPORT_SIZE,
        help=(
            "Examples used for CMD and CPR during discovery. "
            "Must match --support-size."
        ),
    )
    parser.add_argument("--edge-learning-rate", type=float, default=0.8)
    parser.add_argument("--layer-learning-rate", type=float, default=0.8)
    parser.add_argument("--reg-edge-learning-rate", type=float, default=0.8)
    parser.add_argument("--reg-layer-learning-rate", type=float, default=0.8)
    parser.add_argument("--start-edge-sp", type=float, default=0.0)
    parser.add_argument("--target-edge-sp", type=float, default=0.99)
    parser.add_argument("--start-layer-sp", type=float, default=0.0)
    parser.add_argument("--target-layer-sp", type=float, default=0.68)
    parser.add_argument("--warmup-steps", type=int, default=2500)
    parser.add_argument(
        "--runtime-manifest-output",
        default="",
        help="Output path for the native timing manifest.",
    )
    parser.add_argument(
        "--normalized-output",
        default="",
        help="Output path for the normalized runtime artifact.",
    )
    parser.add_argument("--markdown-output", default="")
    parser.add_argument(
        "--normalize-output",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--wandb-mode",
        default="offline",
        help="WANDB_MODE used for the native training subprocess.",
    )
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> MIBEdgePruningRuntimeConfig:
    """Build a validated runtime adapter config from parsed CLI args."""
    if int(args.support_size) <= 0:
        raise ValueError("--support-size must be positive.")
    if args.metrics_num_examples is not None and int(args.metrics_num_examples) <= 0:
        raise ValueError("--metrics-num-examples must be positive when provided.")
    if not str(args.device).startswith("cuda"):
        raise ValueError(
            "Native MIB Edge Pruning runtime currently supports CUDA timing only. "
            "The upstream evaluation script ignores its --device argument, so CPU "
            "timing would not be trustworthy."
        )
    if str(args.device) != "cuda":
        raise ValueError(
            "Native MIB Edge Pruning runtime accepts --device cuda only. Use "
            "CUDA_VISIBLE_DEVICES or the scheduler allocation to choose the "
            "physical GPU, because upstream evaluation does not reliably honor "
            "cuda:N placement."
        )
    if bool(args.absolute):
        raise ValueError(
            "--absolute is not a valid runtime mode here. Benchmark-faithful MIB "
            "Edge Pruning timing must run both abs-False and abs-True native "
            "evaluation modes."
        )
    output_dir = Path(args.output_dir).resolve()
    native_repo = validate_native_mib_repo(Path(args.native_repo))
    task_ids = tuple(
        validate_native_edge_pruning_task_ids(
            canonical_mib_task_ids(
                task_ids=args.task_ids
                or default_native_edge_pruning_task_ids(list_quick_mib_task_ids()),
                benchmark_task_ids=list_mib_task_ids(),
                surface="Native MIB Edge Pruning runtime",
            ),
            surface="Native MIB Edge Pruning runtime",
        )
    )
    splits = parse_splits(args.splits)
    if len(splits) != 1:
        raise ValueError(
            "Native MIB Edge Pruning runtime accepts exactly one split per run. "
            "The upstream Edge Pruning training step is not split-specific, so "
            "multi-split runs would either duplicate training or produce ambiguous "
            "runtime records."
        )
    if splits[0].name != "val":
        raise ValueError(
            "Canonical native MIB Edge Pruning evaluation requires --splits=val."
        )
    if int(args.support_size) != MIB_EVAL_SUPPORT_SIZE:
        raise ValueError(
            "Canonical native MIB Edge Pruning discovery requires --support-size=100."
        )
    if args.metrics_num_examples is not None:
        raise ValueError(
            "Canonical native MIB Edge Pruning evaluation requires the full filtered "
            "validation split; omit --metrics-num-examples."
        )
    if int(args.num_cmd_examples) != int(args.support_size):
        raise ValueError(
            "Canonical native MIB Edge Pruning discovery requires "
            "--num-cmd-examples to equal --support-size=100."
        )
    native_method_dir = validate_native_method_dir(args.native_method_dir)
    native_method_name = str(args.native_method_name).strip()
    if not native_method_name:
        raise ValueError("--native-method-name must be non-empty.")
    runtime_manifest_path = (
        Path(args.runtime_manifest_output).resolve()
        if args.runtime_manifest_output
        else output_dir / DEFAULT_RUNTIME_MANIFEST_NAME
    )
    normalized_output_path = (
        Path(args.normalized_output).resolve()
        if args.normalized_output
        else output_dir / DEFAULT_RUNTIME_OUTPUT_NAME
    )
    markdown_output_path = (
        Path(args.markdown_output).resolve() if args.markdown_output else None
    )
    config = MIBEdgePruningRuntimeConfig(
        output_dir=output_dir,
        native_repo=native_repo,
        task_ids=task_ids,
        splits=splits,
        support_size=int(args.support_size),
        metrics_num_examples=(
            None
            if args.metrics_num_examples is None
            else int(args.metrics_num_examples)
        ),
        device=str(args.device),
        cache_dir=(
            None if args.cache_dir is None else str(Path(args.cache_dir).resolve())
        ),
        native_method_name=native_method_name,
        native_method_dir=native_method_dir,
        normalize_output=bool(args.normalize_output),
        runtime_manifest_path=runtime_manifest_path,
        normalized_output_path=normalized_output_path,
        markdown_output_path=markdown_output_path,
        wandb_mode=str(args.wandb_mode),
        hyperparameters=NativeEdgePruningHyperparameters(
            max_steps=int(args.max_steps),
            prediction_batch_size=int(args.prediction_batch_size),
            metrics_batch_size=int(args.metrics_batch_size),
            num_cmd_examples=int(args.num_cmd_examples),
            edge_learning_rate=float(args.edge_learning_rate),
            layer_learning_rate=float(args.layer_learning_rate),
            reg_edge_learning_rate=float(args.reg_edge_learning_rate),
            reg_layer_learning_rate=float(args.reg_layer_learning_rate),
            start_edge_sp=float(args.start_edge_sp),
            target_edge_sp=float(args.target_edge_sp),
            start_layer_sp=float(args.start_layer_sp),
            target_layer_sp=float(args.target_layer_sp),
            warmup_steps=int(args.warmup_steps),
        ),
    )
    return validate_runtime_config(config)


def run_config(config: MIBEdgePruningRuntimeConfig) -> dict[str, object]:
    """Run the configured native tasks and write manifest plus normalized outputs."""
    validate_runtime_config(config)
    records: list[dict[str, object]] = []
    failures: list[tuple[str, str, str]] = []
    for task_id in config.task_ids:
        for split in config.splits:
            record = run_task_split(config, task_id=task_id, split=split)
            records.append(record)
            if record.get("status") != "success":
                failures.append(
                    (
                        task_id,
                        split.name,
                        str(record.get("error", {}).get("message", "unknown")),
                    )
                )
    manifest = build_runtime_manifest(config, records=records)
    atomic_write_json(config.runtime_manifest_path, manifest, sort_keys=True)
    if failures:
        formatted = ", ".join(
            f"{task_id}/{split}: {message}" for task_id, split, message in failures
        )
        raise RuntimeError(f"Native MIB Edge Pruning runtime failed: {formatted}")
    if config.normalize_output:
        payload = build_normalized_payload(
            MIBEdgePruningNormalizationConfig(
                native_results_root=config.native_results_root,
                native_method_dir=config.native_method_dir,
                native_repo=config.native_repo,
                task_ids=config.task_ids,
                splits=config.splits,
                trust_native_pickle=True,
            ),
            runtime_manifest=manifest,
            runtime_manifest_path=config.runtime_manifest_path,
        )
        atomic_write_json(config.normalized_output_path, payload, sort_keys=True)
        if config.markdown_output_path is not None:
            config.markdown_output_path.parent.mkdir(parents=True, exist_ok=True)
            config.markdown_output_path.write_text(
                render_markdown(payload),
                encoding="utf-8",
            )
    return manifest


def run_task_split(
    config: MIBEdgePruningRuntimeConfig,
    *,
    task_id: str,
    split: NativeSplit,
) -> dict[str, object]:
    """Run native Edge Pruning prediction and evaluation for one task and split."""
    model_name, task_name = parse_task_id(task_id)
    run_root = _task_split_run_root(config, task_id=task_id, split=split)
    log_dir = config.log_root / safe_task_name(task_id) / split.name
    log_dir.mkdir(parents=True, exist_ok=True)
    timing = RuntimeTimingRecorder(
        device=_timing_device(config.device),
        metadata={
            "method_id": METHOD_ID,
            "method_label": METHOD_LABEL,
            "benchmark": "mib",
            "task_id": task_id,
            "split": split.name,
            "native_split": split.native_name,
            "native_timing_granularity": "subprocess",
            "native_support_feature_stage_embedded_in_prediction": True,
            "native_model_loading_embedded_in_prediction_and_metrics": True,
        },
    )
    status = "success"
    error: dict[str, object] | None = None
    circuit_file = native_circuit_importances_path(
        config,
        task_id=task_id,
        run_root=run_root,
    )
    relative_result_path = native_result_path(
        config.native_results_root,
        native_method_dir=config.native_method_dir,
        task_id=task_id,
        split=split,
        absolute=False,
    )
    absolute_result_path = native_result_path(
        config.native_results_root,
        native_method_dir=config.native_method_dir,
        task_id=task_id,
        split=split,
        absolute=True,
    )
    try:
        _unlink_if_exists(circuit_file)
        with timing.stage(PREDICTION_STAGE):
            _run_native_subprocess(
                build_run_ep_command(
                    config,
                    model_name=model_name,
                    task_name=task_name,
                    run_root=run_root,
                ),
                config=config,
                log_path=log_dir / "run_ep.log",
            )
        with timing.stage(PREPROCESS_STAGE):
            if not circuit_file.is_file():
                raise FileNotFoundError(
                    "Native Edge Pruning did not write the expected importances "
                    f"file: {circuit_file}"
                )
        with timing.stage(METRICS_STAGE):
            for absolute_mode, result_path in _native_metric_result_paths(
                relative_result_path,
                absolute_result_path,
            ):
                _unlink_if_exists(result_path)
                _run_native_subprocess(
                    build_run_evaluation_command(
                        config,
                        model_name=model_name,
                        task_name=task_name,
                        split=split,
                        circuit_file=circuit_file,
                        absolute=absolute_mode,
                    ),
                    config=config,
                    log_path=(
                        log_dir
                        / f"run_evaluation_{split.name}_abs-{absolute_mode}.log"
                    ),
                )
        with timing.stage(PREPROCESS_STAGE):
            for result_path in (relative_result_path, absolute_result_path):
                if not result_path.is_file():
                    raise FileNotFoundError(
                        "Native MIB evaluation did not write the expected result "
                        f"pickle: {result_path}"
                    )
    except Exception as exc:  # pragma: no cover - exercised through caller tests.
        status = "failed"
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
    timing_payload = timing.to_dict()
    record: dict[str, object] = {
        "method_id": METHOD_ID,
        "benchmark": "mib",
        "native_method_dir": config.native_method_dir,
        "native_metric_absolute_modes": list(NATIVE_METRIC_ABSOLUTE_MODES),
        "native_dependency_commit": EXPECTED_NATIVE_MIB_COMMIT,
        "native_discovery_adapter": DISCOVERY_ADAPTER_ID,
        "native_run_ep_sha256": EXPECTED_RUN_EP_SHA256,
        "timing_scope": TIMING_RECORD_SCOPE,
        "status": status,
        "task_id": task_id,
        "model_name": model_name,
        "task_name": task_name,
        "split": split.native_name,
        "repo_split": split.name,
        "stages": timing_payload["stages"],
        "runtime_timing": timing_payload,
        "artifacts": {
            "circuit_file": _manifest_file_identity(circuit_file)
            if status == "success"
            else {"filename": circuit_file.name},
            "result_files": {
                "relative": (
                    _manifest_file_identity(relative_result_path)
                    if status == "success"
                    else {"filename": relative_result_path.name}
                ),
                "absolute": (
                    _manifest_file_identity(absolute_result_path)
                    if status == "success"
                    else {"filename": absolute_result_path.name}
                ),
            },
            "run_ep_log": "run_ep.log",
            "run_evaluation_logs": {
                "relative": f"run_evaluation_{split.name}_abs-False.log",
                "absolute": f"run_evaluation_{split.name}_abs-True.log",
            },
        },
    }
    if error is not None:
        record["error"] = error
    return record


def build_run_ep_command(
    config: MIBEdgePruningRuntimeConfig,
    *,
    model_name: str,
    task_name: str,
    run_root: Path,
) -> list[str]:
    """Return the train-only adapter command for one native model-task."""
    hparams = config.hyperparameters
    command = [
        sys.executable,
        str(TRAIN_DISCOVERY_RUNNER),
        "--native-repo",
        str(config.native_repo),
        "--support-size",
        str(config.support_size),
        "--",
        "--models",
        model_name,
        "--tasks",
        task_name,
        "--device",
        config.device,
        "--output_root",
        str(run_root / "checkpoints"),
        "--circuit-dir",
        str(run_root / "circuits"),
        "--num-examples",
        str(config.support_size),
        "--max_steps",
        str(hparams.max_steps),
        "--batch_size",
        str(hparams.prediction_batch_size),
        "--num_cmd_examples",
        str(hparams.num_cmd_examples),
        "--edge_learning_rate",
        str(hparams.edge_learning_rate),
        "--layer_learning_rate",
        str(hparams.layer_learning_rate),
        "--reg_edge_learning_rate",
        str(hparams.reg_edge_learning_rate),
        "--reg_layer_learning_rate",
        str(hparams.reg_layer_learning_rate),
        "--start_edge_sp",
        str(hparams.start_edge_sp),
        "--target_edge_sp",
        str(hparams.target_edge_sp),
        "--start_layer_sp",
        str(hparams.start_layer_sp),
        "--target_layer_sp",
        str(hparams.target_layer_sp),
        "--warmup_steps",
        str(hparams.warmup_steps),
    ]
    if config.cache_dir:
        command.extend(["--cache_dir", config.cache_dir])
    return command


def build_run_evaluation_command(
    config: MIBEdgePruningRuntimeConfig,
    *,
    model_name: str,
    task_name: str,
    split: NativeSplit,
    circuit_file: Path,
    absolute: bool,
) -> list[str]:
    """Return the native ``run_evaluation.py`` command for one model-task."""
    command = [
        sys.executable,
        str(config.native_repo / "scripts" / "run_evaluation.py"),
        "--models",
        model_name,
        "--tasks",
        task_name,
        "--split",
        split.native_name,
        "--level",
        "edge",
        "--ablation",
        "patching",
        "--method",
        config.native_method_name,
        "--batch_size",
        str(config.hyperparameters.metrics_batch_size),
        "--circuit_dir",
        str(_native_circuit_root_from_file(circuit_file)),
        "--circuit_files",
        str(circuit_file),
        "--output_dir",
        str(config.native_results_root),
        "--device",
        config.device,
    ]
    if absolute:
        command.append("--absolute")
    if config.metrics_num_examples is not None:
        command.extend(["--num_examples", str(config.metrics_num_examples)])
    if config.cache_dir:
        command.extend(["--cache_dir", config.cache_dir])
    return command


def build_runtime_manifest(
    config: MIBEdgePruningRuntimeConfig,
    *,
    records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Build the native timing manifest consumed by the normalizer."""
    validate_runtime_config(config)
    return {
        "schema_version": TIMING_MANIFEST_SCHEMA_VERSION,
        "method_id": METHOD_ID,
        "method_label": METHOD_LABEL,
        "benchmark": "mib",
        "native_method_name": config.native_method_name,
        "native_method_dir": config.native_method_dir,
        "native_metric_absolute_modes": list(NATIVE_METRIC_ABSOLUTE_MODES),
        "native_dependency": {
            "repository": NATIVE_MIB_REPOSITORY,
            "git_commit": EXPECTED_NATIVE_MIB_COMMIT,
            "run_ep_sha256": EXPECTED_RUN_EP_SHA256,
        },
        "native_discovery_adapter": DISCOVERY_ADAPTER_ID,
        "timing_scope": TIMING_MANIFEST_SCOPE,
        "task_ids": list(config.task_ids),
        "splits": [split.name for split in config.splits],
        "native_split_names": {
            split.name: split.native_name for split in config.splits
        },
        "records": [dict(record) for record in records],
        "protocol": {
            "comparison_target_prediction_support_scope": (
                "first_min_100_filtered_train_examples"
            ),
            "comparison_target_prediction_support_size": int(config.support_size),
            "comparison_target_metrics_query_scope": (
                "full_filtered_validation_query_behavior"
            ),
            "native_prediction_example_scope": (
                "first_min_100_filtered_train_examples_only"
            ),
            "native_prediction_num_examples": int(config.support_size),
            "native_discovery_internal_evaluation_split": DISCOVERY_SPLIT,
            "native_discovery_internal_cmd_cpr_split": DISCOVERY_SPLIT,
            "native_discovery_internal_num_examples": int(config.support_size),
            "native_discovery_adapter": DISCOVERY_ADAPTER_ID,
            "native_dependency_commit": EXPECTED_NATIVE_MIB_COMMIT,
            "native_run_ep_sha256": EXPECTED_RUN_EP_SHA256,
            "native_metrics_split_names": [split.name for split in config.splits],
            "native_metrics_num_examples": (
                METRICS_QUERY_SIZE_FULL
                if config.metrics_num_examples is None
                else int(config.metrics_num_examples)
            ),
            "native_prediction_support_split_exact": True,
            "native_metrics_filter_excludes_support_exact": True,
            "native_evaluation_device_cli_exact": False,
            "native_metrics_absolute_modes": list(NATIVE_METRIC_ABSOLUTE_MODES),
            "native_supported_models": list(NATIVE_EDGE_PRUNING_SUPPORTED_MODELS),
            "native_api_limitation": (
                "The hash-checked adapter delegates to pinned run_ep.py while "
                "redirecting its discovery-time evaluation dataset and CMD/CPR "
                "callback from validation to the same budgeted filtered-train pool. "
                "The unchanged run_evaluation.py evaluates the full filtered "
                "validation split when num_examples is omitted. It parses --device "
                "but loads the model through an upstream helper that does not consume "
                "that CLI value."
            ),
        },
    }


def native_circuit_importances_path(
    config: MIBEdgePruningRuntimeConfig,
    *,
    task_id: str,
    run_root: Path,
) -> Path:
    """Return the importances path written by native ``run_ep.py``."""
    model_name, task_name = parse_task_id(task_id)
    task_label = f"{task_name}_{model_name}"
    return (
        run_root
        / "circuits"
        / config.native_method_dir
        / task_label
        / native_model_config_dir(config.hyperparameters)
        / "importances.json"
    )


def native_model_config_dir(hparams: NativeEdgePruningHyperparameters) -> str:
    """Return the model-config directory name used by native ``run_ep.py``."""
    return (
        f"elr{hparams.edge_learning_rate}_"
        f"llr{hparams.layer_learning_rate}_"
        f"relr{hparams.reg_edge_learning_rate}_"
        f"rllr{hparams.reg_layer_learning_rate}_"
        f"tesp{hparams.target_edge_sp}_"
        f"tlsp{hparams.target_layer_sp}_"
        f"wm{hparams.warmup_steps}"
    )


def _native_circuit_root_from_file(circuit_file: Path) -> Path:
    if len(circuit_file.parents) < 4:
        return circuit_file.parent
    return circuit_file.parents[3]


def _run_native_subprocess(
    command: Sequence[str],
    *,
    config: MIBEdgePruningRuntimeConfig,
    log_path: Path,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = _native_environment(config)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n\n")
        handle.flush()
        subprocess.run(
            list(command),
            cwd=config.native_repo,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
            text=True,
        )


def _native_environment(config: MIBEdgePruningRuntimeConfig) -> dict[str, str]:
    env = dict(os.environ)
    native_paths = [
        str(config.native_repo),
        str(config.native_repo / "EAP-IG" / "src"),
    ]
    existing_pythonpath = env.get("PYTHONPATH", "")
    if existing_pythonpath:
        native_paths.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(native_paths)
    env["WANDB_MODE"] = config.wandb_mode
    env["WANDB_SILENT"] = "true"
    return env


def _task_split_run_root(
    config: MIBEdgePruningRuntimeConfig,
    *,
    task_id: str,
    split: NativeSplit,
) -> Path:
    return config.output_dir / "native_edge_pruning_runs" / safe_task_name(task_id) / split.name


def _timing_device(device: str) -> str:
    if str(device) == "cuda":
        return "cuda:0"
    return str(device)


def _native_metric_result_paths(
    relative_result_path: Path,
    absolute_result_path: Path,
) -> tuple[tuple[bool, Path], ...]:
    return tuple(
        (absolute_mode, absolute_result_path if absolute_mode else relative_result_path)
        for absolute_mode in NATIVE_METRIC_ABSOLUTE_MODES
    )


def _manifest_file_identity(path: Path) -> dict[str, object]:
    """Return path-free identity metadata for a native output file."""
    return {
        "filename": path.name,
        "sha256": sha256_file(path),
        "num_bytes": int(path.stat().st_size),
    }


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return


def main() -> None:
    config = config_from_args(parse_args())
    run_config(config)


if __name__ == "__main__":
    main()
