"""Evaluate a named set of trained checkpoints on one MIB task."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path

import torch

from config.line_graph_hpo import LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
from mi.data import list_mib_task_ids
from mi.data.feature_bank import (
    FeatureBankLayout,
    feature_bank_case_content_hash,
)
from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.data.mib_localization_identity import (
    repository_localization_source_identity,
)
from mi.data.mib_protocol import (
    validate_mib_localization_manifest,
    validate_mib_reported_metrics,
)
from mi.evaluation.mib_submission import (
    build_mib_artifact_evaluation_contexts,
    mib_importances_output_path,
)
from mi.evaluation.runtime_timing import (
    ExecutionObservation,
    LOAD_STAGE,
    RuntimeTimingRecorder,
)
from mi.file_io import atomic_write_json, sha256_file
from mi.importance.training.line_graph_experiment import (
    build_mib_task_validation_contexts,
    evaluate_line_graph_case_store,
    load_line_graph_backend_setup_from_checkpoint,
    required_mib_eval_feature_bank_pools,
    select_case_stores,
)
from mi.utils.memory_profile import profile_mark
from scripts.line_graph.resources import tl_model_parallel_n_devices_for_feature_bank


@dataclass(frozen=True)
class MIBCheckpointSpec:
    """One explicitly named checkpoint in the selected MIB arm set."""

    arm_name: str
    path: Path


def _parse_checkpoint_spec(value: str) -> MIBCheckpointSpec:
    raw_arm_name, separator, raw_path = str(value).partition("=")
    arm_name = raw_arm_name.strip()
    path_text = raw_path.strip()
    if not separator or not arm_name or not path_text:
        raise argparse.ArgumentTypeError(
            "MIB checkpoints must use ARM_NAME=PATH."
        )
    return MIBCheckpointSpec(arm_name=arm_name, path=Path(path_text))


def _configure_observability(
    *,
    memory_profile: bool | None,
    progress_log: bool | None,
    output_dir: Path,
    task_id: str,
) -> Path | None:
    if memory_profile is not None:
        os.environ["MI_MEMORY_PROFILE"] = "1" if memory_profile else "0"
    if progress_log is not None:
        os.environ["MI_PROGRESS_LOG"] = "1" if progress_log else "0"
    profile_values = (
        os.getenv("MI_MEMORY_PROFILE", ""),
        os.getenv("MI_PROFILE", ""),
        os.getenv("MI_PROFILE_EVENTS", ""),
        os.getenv("MI_PROFILE_JSONL", ""),
        os.getenv("MI_PROFILE_PATH", ""),
    )
    if not any(
        value.strip().lower() not in {"", "0", "false", "no"}
        for value in profile_values
    ):
        return None

    profile_path = os.getenv("MI_PROFILE_JSONL", "").strip()
    if not profile_path and not os.getenv("MI_PROFILE_PATH", "").strip():
        worker_parts = []
        for name, label in (
            ("SLURM_JOB_ID", "job"),
            ("SLURM_ARRAY_TASK_ID", "array"),
            ("SLURM_PROCID", "proc"),
            ("RANK", "rank"),
        ):
            value = os.getenv(name, "").strip()
            if value.isdecimal():
                worker_parts.append(f"{label}-{value}")
        worker_parts.append(f"pid-{os.getpid()}")
        resolved_path = (
            output_dir
            / task_id
            / "_profiles"
            / ("_".join(worker_parts) + ".jsonl")
        ).resolve()
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path = str(resolved_path)
        os.environ["MI_PROFILE_JSONL"] = profile_path

    if not os.getenv("MI_PROFILE_STDOUT", "").strip():
        os.environ["MI_PROFILE_STDOUT"] = "0"
    if not os.getenv("MI_PROFILE_MAX_DEPTH", "").strip():
        os.environ["MI_PROFILE_MAX_DEPTH"] = "1"
    interval_keys = (
        "MI_PROFILE_STAGE_INTERVAL_S",
        "MI_PROFILE_SAMPLE_INTERVAL_S",
        "MI_PROFILE_INTERVAL_S",
    )
    if not any(os.getenv(name, "").strip() for name in interval_keys):
        os.environ["MI_PROFILE_STAGE_INTERVAL_S"] = "60"
    return Path(
        profile_path or os.environ["MI_PROFILE_PATH"].strip()
    ).resolve()


def _configure_feature_attention_execution_observation(
    setup: object,
) -> Callable[[], ExecutionObservation] | None:
    model = getattr(setup, "model", None)
    configure = getattr(
        model,
        "configure_eval_feature_attention_observation",
        None,
    )
    read = getattr(model, "eval_feature_attention_observation", None)
    if configure is None and read is None:
        return None
    if not callable(configure) or not callable(read):
        raise TypeError(
            "FeatureAttention execution observation requires callable configure/read methods."
        )
    configure(enabled=True)

    def _read_observation() -> ExecutionObservation:
        payload = read()
        if not isinstance(payload, Mapping):
            raise TypeError("FeatureAttention execution observation must be a mapping.")
        expected = {
            "realized_chunk_count",
            "realized_item_count",
            "realized_bytes",
        }
        if set(payload) != expected:
            raise ValueError(
                "FeatureAttention execution observation must contain exactly "
                f"{sorted(expected)}."
            )
        observation = ExecutionObservation(
            realized_chunk_count=payload["realized_chunk_count"],
            realized_item_count=payload["realized_item_count"],
            realized_bytes=payload["realized_bytes"],
        )
        profile_mark(
            "mib feature-attention execution observation",
            **observation.to_dict(),
        )
        return observation

    return _read_observation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load one task-local MIB feature bank, predict complete edge scores "
            "with an explicit checkpoint arm set, and run the official MIB "
            "evaluator for every selected arm."
        )
    )
    parser.add_argument("--feature-bank-root", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument(
        "--selected-arm",
        dest="selected_arms",
        action="append",
        required=True,
        help=(
            "One arm name from the selected set. "
            "Repeat for every arm in the set, including arms already evaluated."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        dest="checkpoints",
        action="append",
        type=_parse_checkpoint_spec,
        required=True,
        metavar="ARM_NAME=PATH",
        help=(
            "One checkpoint to evaluate in this invocation. "
            "Repeat for any currently ready subset of --selected-arm."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-devices", type=int, default=None)
    parser.add_argument(
        "--max-context-edges-per-batch",
        type=int,
        default=None,
        help=(
            "Cap the edges streamed per batch during evaluation. "
            "Omit to use the checkpoint's own setting."
        ),
    )
    parser.add_argument(
        "--operator-factor-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Cache the raw operator factors during evaluation. "
            "Disable to run in less memory; the scores are unchanged."
        ),
    )
    parser.add_argument(
        "--memory-profile",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--progress-log",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser.parse_args()


def _resolve_task_id(task_id: str) -> str:
    requested = str(task_id).strip()
    available = set(list_mib_task_ids())
    if requested not in available:
        raise ValueError(
            f"Unknown MIB task {requested!r}; choose one of {sorted(available)}."
        )
    return requested


def _known_arm_selections() -> dict[str, object]:
    known: dict[str, object] = {}
    duplicates: set[str] = set()
    selection_owners: dict[object, str] = {}
    duplicate_selections: set[tuple[str, str]] = set()
    for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES:
        if entry.name in known:
            duplicates.add(entry.name)
        known[entry.name] = entry.modular_selection
        existing_owner = selection_owners.get(entry.modular_selection)
        if existing_owner is not None and existing_owner != entry.name:
            duplicate_selections.add((existing_owner, entry.name))
        selection_owners[entry.modular_selection] = entry.name
    if duplicates:
        raise RuntimeError(
            "Maintained executable LoG arm names are not unique: "
            f"{sorted(duplicates)}."
        )
    if duplicate_selections:
        raise RuntimeError(
            "Maintained executable LoG arm selections are not unique: "
            f"{sorted(duplicate_selections)}."
        )
    return known


def _validate_selected_arm_set(
    selected_arms: Sequence[str],
) -> tuple[str, ...]:
    if not selected_arms:
        raise ValueError("MIB evaluation requires at least one selected arm.")
    known = _known_arm_selections()
    resolved: list[str] = []
    seen: set[str] = set()
    for raw_arm_name in selected_arms:
        if not isinstance(raw_arm_name, str):
            raise TypeError("MIB selected-arm inputs must be strings.")
        arm_name = raw_arm_name.strip()
        if arm_name not in known:
            raise ValueError(
                f"Unknown selected MIB arm {arm_name!r}; expected one of "
                f"{sorted(known)}."
            )
        if arm_name in seen:
            raise ValueError(
                f"MIB selected arm {arm_name!r} was provided more than once."
            )
        seen.add(arm_name)
        resolved.append(arm_name)
    return tuple(resolved)


def _validate_checkpoint_set(
    checkpoints: Sequence[MIBCheckpointSpec],
) -> tuple[MIBCheckpointSpec, ...]:
    if not checkpoints:
        raise ValueError("MIB evaluation requires at least one checkpoint arm.")
    known = _known_arm_selections()
    resolved: list[MIBCheckpointSpec] = []
    seen_arms: set[str] = set()
    seen_paths: set[Path] = set()
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, MIBCheckpointSpec):
            raise TypeError(
                "MIB checkpoint inputs must be parsed ARM_NAME=PATH records."
            )
        arm_name = checkpoint.arm_name.strip()
        if arm_name not in known:
            raise ValueError(
                f"Unknown MIB checkpoint arm {arm_name!r}; expected one of "
                f"{sorted(known)}."
            )
        if arm_name in seen_arms:
            raise ValueError(
                f"MIB checkpoint arm {arm_name!r} was provided more than once."
            )
        path = checkpoint.path.resolve()
        if path in seen_paths:
            raise ValueError(
                f"MIB checkpoint path {path} was assigned to more than one arm."
            )
        if not path.is_file():
            raise FileNotFoundError(f"MIB checkpoint does not exist: {path}")
        seen_arms.add(arm_name)
        seen_paths.add(path)
        resolved.append(MIBCheckpointSpec(arm_name=arm_name, path=path))
    return tuple(resolved)


def _validate_checkpoint_arm_identity(
    checkpoint: Mapping[str, object],
    *,
    setup: object,
    expected_arm_name: str,
) -> None:
    expected_selection = _known_arm_selections()[expected_arm_name]
    observed_selection = getattr(setup, "modular_selection", None)
    if observed_selection != expected_selection:
        raise ValueError(
            f"Checkpoint arm {expected_arm_name!r} has modular selection "
            f"{getattr(observed_selection, 'to_dict', lambda: observed_selection)()!r}; "
            "it does not match the maintained arm identity."
        )
    promotion = checkpoint.get("log_post_hpo_promotion")
    if isinstance(promotion, Mapping) and "arm_name" in promotion:
        promoted_arm_name = str(promotion["arm_name"]).strip()
        if promoted_arm_name != expected_arm_name:
            raise ValueError(
                f"Checkpoint promotion names arm {promoted_arm_name!r}, "
                f"but the provided set names {expected_arm_name!r}."
            )


def _apply_evaluation_context_edge_budget(
    setup: object,
    *,
    max_context_edges_per_batch: int | None,
) -> tuple[int, int] | None:
    """Apply a memory-only evaluation chunk budget after checkpoint validation."""
    if max_context_edges_per_batch is None:
        return None
    requested = int(max_context_edges_per_batch)
    if requested <= 0:
        raise ValueError(
            "--max-context-edges-per-batch must be positive when provided."
        )
    model = getattr(setup, "model", None)
    graph_learner = getattr(model, "graph_learner", None)
    config_owner = graph_learner
    config = getattr(config_owner, "config", None)
    if config is None:
        config_owner = getattr(graph_learner, "backbone", None)
        config = getattr(config_owner, "config", None)
    if config is None or not hasattr(config, "max_context_edges_per_batch"):
        raise TypeError(
            "The loaded MIB checkpoint does not expose the maintained "
            "evaluation context-edge budget."
        )
    checkpoint_value = int(config.max_context_edges_per_batch)
    config_owner.config = replace(
        config,
        max_context_edges_per_batch=requested,
    )
    return checkpoint_value, requested


def _configure_evaluation_operator_factor_cache(
    setup: object,
    *,
    enabled: bool,
) -> bool | None:
    """Select the maintained cached or lower-memory evaluation path."""
    if not isinstance(enabled, bool):
        raise TypeError("operator-factor-cache must be a boolean.")
    model = getattr(setup, "model", None)
    configure = getattr(
        model,
        "configure_eval_raw_operator_factor_cache",
        None,
    )
    if configure is None:
        if not enabled:
            raise TypeError(
                "The loaded MIB checkpoint does not expose the maintained "
                "raw operator-factor cache control."
            )
        return None
    configure(enabled=enabled)
    return enabled


def _arm_evaluation_path(
    output_dir: Path,
    *,
    task_id: str,
    arm_name: str,
) -> Path:
    return output_dir / task_id / arm_name / "evaluation.json"


def _mib_feature_bank_content_identity(
    layout: FeatureBankLayout,
    *,
    task_id: str,
) -> dict[str, str]:
    content_hash = feature_bank_case_content_hash(layout, "mib", task_id)
    identity: dict[str, str] = {}
    for key in ("manifest_sha256", "content_sha256"):
        value = content_hash.get(key)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(
                f"MIB feature-bank content identity has invalid {key}."
            )
        identity[key] = value
    return identity


def _mib_consumer_source_identity() -> dict[str, str]:
    """Return the clean evaluator source independently from the bank producer."""
    commit, tree, mib_gitlink = repository_localization_source_identity()
    return {
        "commit": commit,
        "tree": tree,
        "mib_gitlink": mib_gitlink,
    }


def _validated_completed_arm_evaluation(
    output_path: Path,
    *,
    task_id: str,
    arm_name: str,
    selected_arms: Sequence[str],
    feature_bank_path: Path,
    feature_bank_content_identity: Mapping[str, str],
    consumer_source_identity: Mapping[str, str],
    localization_examples: int,
) -> str:
    surface = f"MIB arm evaluation {output_path}"
    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{surface} is not valid readable JSON.") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{surface} must contain a JSON object.")
    schema_version = payload.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != 1
    ):
        raise ValueError(f"{surface} must use schema_version 1.")
    if payload.get("status") != "complete":
        raise ValueError(f"{surface} must have status='complete'.")
    if payload.get("task_id") != task_id:
        raise ValueError(f"{surface} does not match task {task_id!r}.")
    if payload.get("arm_name") != arm_name:
        raise ValueError(f"{surface} does not match arm {arm_name!r}.")
    if payload.get("selected_arms") != list(selected_arms):
        raise ValueError(f"{surface} does not match the selected arm set.")
    expected_selection = _known_arm_selections()[arm_name].to_dict()
    if payload.get("modular_selection") != expected_selection:
        raise ValueError(
            f"{surface} does not match the maintained modular selection."
        )
    raw_feature_bank = payload.get("feature_bank")
    if not isinstance(raw_feature_bank, str) or not raw_feature_bank.strip():
        raise ValueError(f"{surface} must identify its feature bank.")
    if Path(raw_feature_bank).resolve() != feature_bank_path.resolve():
        raise ValueError(f"{surface} does not match the current feature bank.")
    if (
        payload.get("feature_bank_content_identity")
        != dict(feature_bank_content_identity)
    ):
        raise ValueError(
            f"{surface} does not match the current feature-bank content."
        )
    if payload.get("consumer_source") != dict(consumer_source_identity):
        raise ValueError(
            f"{surface} does not match the current evaluator consumer source."
        )
    if payload.get("localization_examples") != localization_examples:
        raise ValueError(
            f"{surface} does not match the current localization count."
        )

    for role, path_key, digest_key in (
        ("checkpoint", "checkpoint", "checkpoint_sha256"),
        ("importances", "importances_json", "importances_sha256"),
    ):
        raw_path = payload.get(path_key)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"{surface} must identify its {role} file.")
        artifact_path = Path(raw_path).resolve()
        if not artifact_path.is_file():
            raise ValueError(
                f"{surface} {role} file does not exist: {artifact_path}."
            )
        expected_digest = payload.get(digest_key)
        if (
            not isinstance(expected_digest, str)
            or sha256_file(artifact_path) != expected_digest
        ):
            raise ValueError(f"{surface} {role} SHA-256 does not match.")

    num_edges = payload.get("num_edges")
    if isinstance(num_edges, bool) or not isinstance(num_edges, int):
        raise ValueError(f"{surface} num_edges must be an integer.")
    if num_edges <= 0:
        raise ValueError(f"{surface} num_edges must be positive.")
    validate_mib_reported_metrics(
        payload.get("metrics"),
        task_id=task_id,
        surface=f"{surface} metrics",
    )
    return str(output_path.resolve())


def _timing_devices(
    task_id: str,
    device: str,
    n_devices: int | None,
) -> str | list[str]:
    if not str(device).startswith("cuda"):
        return device
    count = (
        int(n_devices)
        if n_devices is not None
        else tl_model_parallel_n_devices_for_feature_bank(task_id, device)
    )
    return device if count <= 1 else [f"cuda:{index}" for index in range(count)]


def run_mib_line_graph_task(args: argparse.Namespace) -> None:
    """Run one validated task-local MIB checkpoint subset."""
    task_id = _resolve_task_id(args.task_id)
    selected_arms = _validate_selected_arm_set(args.selected_arms)
    checkpoints = _validate_checkpoint_set(args.checkpoints)
    selected_arm_set = set(selected_arms)
    unselected_checkpoint_arms = sorted(
        checkpoint.arm_name
        for checkpoint in checkpoints
        if checkpoint.arm_name not in selected_arm_set
    )
    if unselected_checkpoint_arms:
        raise ValueError(
            "MIB checkpoint arms must belong to the selected final arm set: "
            f"{unselected_checkpoint_arms}."
        )
    output_paths = {
        checkpoint.arm_name: _arm_evaluation_path(
            args.output_dir,
            task_id=task_id,
            arm_name=checkpoint.arm_name,
        )
        for checkpoint in checkpoints
    }
    completion_path = args.output_dir / task_id / "evaluation_set.json"
    expected_outputs = [completion_path]
    for output_path in output_paths.values():
        expected_outputs.extend(
            (
                output_path,
                mib_importances_output_path(
                    output_path,
                    LineGraphSplit.TEST,
                ),
            )
        )
    existing = [path for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "MIB evaluation does not overwrite existing outputs: "
            + ", ".join(str(path) for path in existing)
        )
    _configure_observability(
        memory_profile=args.memory_profile,
        progress_log=args.progress_log,
        output_dir=args.output_dir,
        task_id=task_id,
    )

    layout = FeatureBankLayout(args.feature_bank_root)
    feature_bank_path = layout.case_dir("mib", task_id).resolve()
    splits = (LineGraphSplit.TEST,)
    store = select_case_stores(
        layout,
        benchmark="mib",
        case_ids=[task_id],
        required_pools=required_mib_eval_feature_bank_pools(splits),
    )[task_id]
    localization_examples = validate_mib_localization_manifest(store.manifest)
    feature_bank_content_identity = _mib_feature_bank_content_identity(
        layout,
        task_id=task_id,
    )
    consumer_source_identity = _mib_consumer_source_identity()
    n_devices = (
        int(args.n_devices)
        if args.n_devices is not None
        else tl_model_parallel_n_devices_for_feature_bank(task_id, args.device)
    )
    timing_devices = _timing_devices(task_id, args.device, n_devices)

    context_timing = RuntimeTimingRecorder(
        device=timing_devices,
        metadata={"stage_scope": "mib_context", "task_id": task_id},
    )
    with context_timing.stage(LOAD_STAGE):
        contexts = build_mib_task_validation_contexts(
            store,
            splits=splits,
            batch_size=args.batch_size,
            device=args.device,
            n_devices=n_devices,
        )

    for checkpoint_spec in checkpoints:
        arm_name = checkpoint_spec.arm_name
        output_path = output_paths[arm_name]
        checkpoint_sha256 = sha256_file(checkpoint_spec.path)
        checkpoint_timing = RuntimeTimingRecorder(
            device=timing_devices,
            metadata={
                "stage_scope": "checkpoint",
                "task_id": task_id,
                "arm_name": arm_name,
            },
        )
        with checkpoint_timing.stage(LOAD_STAGE):
            checkpoint, setup = load_line_graph_backend_setup_from_checkpoint(
                checkpoint_spec.path,
                device=args.device,
            )
        _validate_checkpoint_arm_identity(
            checkpoint,
            setup=setup,
            expected_arm_name=arm_name,
        )
        context_edge_budget = _apply_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=args.max_context_edges_per_batch,
        )
        if context_edge_budget is not None:
            checkpoint_budget, evaluation_budget = context_edge_budget
            print(
                "[mib-eval] evaluation context-edge budget "
                f"checkpoint={checkpoint_budget} evaluation={evaluation_budget}"
            )
        operator_factor_cache_enabled = (
            _configure_evaluation_operator_factor_cache(
                setup,
                enabled=args.operator_factor_cache,
            )
        )
        if operator_factor_cache_enabled is not None:
            print(
                "[mib-eval] raw operator-factor cache "
                f"enabled={str(operator_factor_cache_enabled).lower()}"
            )
        execution_observation = (
            _configure_feature_attention_execution_observation(setup)
        )

        split_timings: dict[str, dict[str, object]] = {}
        artifact_contexts = build_mib_artifact_evaluation_contexts(
            contexts,
            evaluation_path=output_path,
        )
        results = evaluate_line_graph_case_store(
            setup,
            store,
            split_contexts=artifact_contexts,
            device=args.device,
            runtime_timings=split_timings,
        )
        if execution_observation is not None:
            split_timing = split_timings.get(LineGraphSplit.TEST.value)
            if not isinstance(split_timing, dict):
                raise RuntimeError(
                    "MIB FeatureAttention execution observation requires test runtime timing."
                )
            if "execution_observation" in split_timing:
                raise RuntimeError(
                    "MIB test runtime timing already contains an execution observation."
                )
            split_timing["execution_observation"] = (
                execution_observation().to_dict()
            )
        artifact = artifact_contexts[LineGraphSplit.TEST].artifact
        if artifact is None:
            raise RuntimeError(
                f"MIB evaluation for arm {arm_name!r} produced no "
                "importances.json."
            )
        metrics = results[LineGraphSplit.TEST.value]
        validate_mib_reported_metrics(
            metrics,
            task_id=task_id,
            surface=f"MIB arm {arm_name!r} official metrics",
        )
        if sha256_file(artifact.path) != artifact.sha256:
            raise RuntimeError(
                f"MIB score artifact for arm {arm_name!r} changed after "
                "official evaluation."
            )
        if sha256_file(checkpoint_spec.path) != checkpoint_sha256:
            raise RuntimeError(
                f"MIB checkpoint for arm {arm_name!r} changed during "
                "evaluation."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            output_path,
            {
                "schema_version": 1,
                "status": "complete",
                "task_id": task_id,
                "arm_name": arm_name,
                "selected_arms": list(selected_arms),
                "checkpoint": str(checkpoint_spec.path.resolve()),
                "checkpoint_sha256": checkpoint_sha256,
                "feature_bank": str(feature_bank_path),
                "feature_bank_content_identity": feature_bank_content_identity,
                "consumer_source": consumer_source_identity,
                "backend": setup.backend,
                "feature_metadata": setup.feature_metadata.to_metadata_dict(),
                "modular_selection": setup.modular_selection.to_dict(),
                "localization_examples": localization_examples,
                "importances_json": str(artifact.path.resolve()),
                "importances_sha256": artifact.sha256,
                "num_edges": artifact.num_edges,
                "metrics": metrics,
                "runtime_timings": split_timings,
                "context_load_timing": context_timing.to_dict(),
                "checkpoint_load_timing": checkpoint_timing.to_dict(),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        metric_text = " ".join(
            f"{name}={float(value):.4f}"
            for name, value in sorted(metrics.items())
        )
        print(
            f"[mib-eval] task={task_id} arm={arm_name} {metric_text}"
        )
        print(f"Saved {output_path}")

    if (
        _mib_feature_bank_content_identity(layout, task_id=task_id)
        != feature_bank_content_identity
    ):
        raise RuntimeError("MIB feature-bank content changed during evaluation.")
    if _mib_consumer_source_identity() != consumer_source_identity:
        raise RuntimeError("MIB evaluator consumer source changed during evaluation.")
    completed: dict[str, str] = {}
    missing_arms: list[str] = []
    for arm_name in selected_arms:
        output_path = _arm_evaluation_path(
            args.output_dir,
            task_id=task_id,
            arm_name=arm_name,
        )
        if not output_path.is_file():
            missing_arms.append(arm_name)
            continue
        completed[arm_name] = _validated_completed_arm_evaluation(
            output_path,
            task_id=task_id,
            arm_name=arm_name,
            selected_arms=selected_arms,
            feature_bank_path=feature_bank_path,
            feature_bank_content_identity=feature_bank_content_identity,
            consumer_source_identity=consumer_source_identity,
            localization_examples=localization_examples,
        )
    if missing_arms:
        print(
            f"[mib-eval] task={task_id} status=incomplete "
            f"missing_arms={missing_arms}"
        )
        return

    atomic_write_json(
        completion_path,
        {
            "schema_version": 1,
            "status": "complete",
            "task_id": task_id,
            "selected_arms": list(selected_arms),
            "selected_arm_count": len(selected_arms),
            "completed_arm_count": len(completed),
            "consumer_source": consumer_source_identity,
            "evaluations": completed,
        },
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    print(f"Saved {completion_path}")


def main() -> None:
    run_mib_line_graph_task(parse_args())


if __name__ == "__main__":
    main()
