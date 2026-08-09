#!/usr/bin/env python3
"""Run one retraining, held-out evaluation, or aggregation task from the job array."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from mi.evaluation.runtime_timing import (
    METRICS_STAGE,
    PREDICTION_STAGE,
    RUNTIME_TIMING_SCHEMA_VERSION,
    STAGE_TIMING_FILENAME,
    SUPPORT_FEATURE_STAGE,
)
from scripts.line_graph.aggregate_log_post_hpo import (
    aggregate,
    build_paper_16_feature_identities,
    current_evaluator_source_identity,
    load_official_case_artifact,
    load_row_summary,
)
from scripts.line_graph.log_post_hpo_contract import (
    EXPECTED_POST_HPO_ARM_COUNT,
    PROMOTION_SUMMARY_FIELDS,
    canonical_paper_16_case_ids,
    load_evaluation_plan,
    load_json_mapping,
    load_plan,
    plan_array_row,
    promotion_metadata,
)


class LogPostHPOWorkerError(RuntimeError):
    """Raised when a post-HPO task cannot complete."""


_PROMOTION_MODULAR_ARGUMENTS = (
    ("feature_creation", "--feature-creation"),
    ("feature_alignment", "--feature-alignment"),
    ("graph_transformation", "--graph-transformation"),
    ("graph_connectivity", "--graph-connectivity"),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument(
        "--phase",
        required=True,
        choices=("promotion", "evaluation", "merge"),
    )
    return parser


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _array_index(phase: str, *, task_count: int) -> int | None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise LogPostHPOWorkerError(
            "Post-HPO work must run inside a scheduler allocation."
        )
    raw_index = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    if phase == "merge":
        if raw_index:
            raise LogPostHPOWorkerError("The merge phase is not an array task.")
        return None
    if not raw_index.isdigit():
        raise LogPostHPOWorkerError("GPU phases require an array task index.")
    array_index = int(raw_index)
    if not 0 <= array_index < task_count:
        raise LogPostHPOWorkerError(
            "Array task index is outside the planned row set."
        )
    visible_devices = [
        item
        for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if item.strip()
    ]
    if visible_devices and len(visible_devices) != 1:
        raise LogPostHPOWorkerError(
            "Promotion and evaluation require one visible GPU."
        )
    return array_index


def _run(command: Sequence[str], *, surface: str) -> None:
    completed = subprocess.run(list(command), check=False)
    if completed.returncode != 0:
        raise LogPostHPOWorkerError(
            f"{surface} failed with exit code {completed.returncode}."
        )


def _write_new_json(path: Path, payload: Mapping[str, object]) -> None:
    if path.exists():
        raise LogPostHPOWorkerError(f"Refusing to overwrite artifact {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _checkpoint_path(train_output_dir: Path) -> Path:
    checkpoints = sorted(train_output_dir.glob("*.pt"))
    if len(checkpoints) != 1 or not checkpoints[0].is_file():
        raise LogPostHPOWorkerError(
            f"Expected one promoted checkpoint in {train_output_dir}."
        )
    return checkpoints[0]


def _promotion_training_argv(row: Mapping[str, object]) -> list[str]:
    raw_argv = row.get("train_argv")
    modular_selection = row.get("modular_selection")
    backend = row.get("backend")
    expected_selection_fields = {
        "feature_creation",
        "feature_alignment",
        "graph_transformation",
        "graph_learning",
        "graph_connectivity",
    }
    if (
        not isinstance(raw_argv, list)
        or not all(isinstance(token, str) and token for token in raw_argv)
        or not isinstance(modular_selection, Mapping)
        or set(modular_selection) != expected_selection_fields
        or not isinstance(backend, str)
        or not backend
        or modular_selection.get("graph_learning") != backend
        or raw_argv.count("--backend") != 1
    ):
        raise LogPostHPOWorkerError(
            "Promotion command or modular selection is malformed."
        )
    backend_index = raw_argv.index("--backend")
    if (
        backend_index + 1 >= len(raw_argv)
        or raw_argv[backend_index + 1] != backend
        or any(
            option in raw_argv
            for _field, option in _PROMOTION_MODULAR_ARGUMENTS
        )
    ):
        raise LogPostHPOWorkerError(
            "Promotion command differs from its modular selection."
        )
    selected_row = row.get("selected_hpo_row")
    selected_config = (
        selected_row.get("config") if isinstance(selected_row, Mapping) else None
    )
    selected_convolution = (
        selected_config.get("dirgnn_convolution")
        if isinstance(selected_config, Mapping)
        else None
    )
    if selected_convolution is not None:
        option = "--dirgnn-convolution"
        if (
            raw_argv.count(option) != 1
            or raw_argv.index(option) + 1 >= len(raw_argv)
            or raw_argv[raw_argv.index(option) + 1] != selected_convolution
        ):
            raise LogPostHPOWorkerError(
                "Promotion command differs from its selected DirGNN operator."
            )
    argv = list(raw_argv)
    for field, option in _PROMOTION_MODULAR_ARGUMENTS:
        value = modular_selection.get(field)
        if not isinstance(value, str) or not value:
            raise LogPostHPOWorkerError(
                "Promotion modular selection contains an invalid value."
            )
        argv.extend((option, value))
    return argv


def _metric(payload: Mapping[str, object], key: str) -> float:
    curve = payload.get("curve")
    value = curve.get(key) if isinstance(curve, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LogPostHPOWorkerError(f"Official evaluation has invalid {key}.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise LogPostHPOWorkerError(f"Official evaluation has invalid {key}.")
    return result


def _nonnegative_finite_float(value: object, *, surface: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LogPostHPOWorkerError(f"{surface} must be numeric.")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise LogPostHPOWorkerError(f"{surface} must be finite and non-negative.")
    return result


def _nonnegative_int(value: object, *, surface: str) -> int:
    if type(value) is not int or value < 0:
        raise LogPostHPOWorkerError(f"{surface} must be a non-negative integer.")
    return value


def _validate_runtime_timing_record(
    payload: object,
    *,
    surface: str,
    expected_stages: set[str],
) -> tuple[float, dict[str, float], Mapping[str, object]]:
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "total_s",
        "stages",
        "metadata",
    }:
        raise LogPostHPOWorkerError(f"{surface} has a noncanonical field set.")
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != RUNTIME_TIMING_SCHEMA_VERSION
    ):
        raise LogPostHPOWorkerError(f"{surface} has an unsupported schema version.")
    stages = payload.get("stages")
    metadata = payload.get("metadata")
    if not isinstance(stages, Mapping) or set(stages) != expected_stages:
        raise LogPostHPOWorkerError(f"{surface} has unexpected timing stages.")
    if not isinstance(metadata, Mapping):
        raise LogPostHPOWorkerError(f"{surface} lacks timing metadata.")
    stage_values = {
        str(name): _nonnegative_finite_float(
            elapsed_s,
            surface=f"{surface} stage {name!r}",
        )
        for name, elapsed_s in stages.items()
    }
    total_s = _nonnegative_finite_float(
        payload.get("total_s"),
        surface=f"{surface} total_s",
    )
    if not math.isclose(
        total_s,
        sum(stage_values.values()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise LogPostHPOWorkerError(f"{surface} total differs from its stages.")
    return total_s, stage_values, metadata


def _validate_materialization_timing(
    payload: object,
    *,
    surface: str,
    case_id: str | None = None,
    expected_case_count: int | None = None,
) -> tuple[float, int, int]:
    total_s, _stages, metadata = _validate_runtime_timing_record(
        payload,
        surface=surface,
        expected_stages={"runtime_case_materialization_s"},
    )
    expected_metadata = (
        {"case_id", "materialization_count", "cache_hit_count"}
        if case_id is not None
        else {"case_count", "materialization_count", "cache_hit_count"}
    )
    if set(metadata) != expected_metadata:
        raise LogPostHPOWorkerError(f"{surface} has unexpected timing metadata.")
    if case_id is not None and metadata.get("case_id") != case_id:
        raise LogPostHPOWorkerError(f"{surface} belongs to a different case.")
    if expected_case_count is not None:
        observed_case_count = _nonnegative_int(
            metadata.get("case_count"),
            surface=f"{surface} case_count",
        )
        if observed_case_count != expected_case_count:
            raise LogPostHPOWorkerError(f"{surface} has an unexpected case count.")
    materialization_count = _nonnegative_int(
        metadata.get("materialization_count"),
        surface=f"{surface} materialization_count",
    )
    cache_hit_count = _nonnegative_int(
        metadata.get("cache_hit_count"),
        surface=f"{surface} cache_hit_count",
    )
    return total_s, materialization_count, cache_hit_count


def _validate_prediction_evaluation_timing(
    payload: object,
    *,
    surface: str,
    case_id: str | None = None,
    expected_case_count: int | None = None,
) -> tuple[float, dict[str, float]]:
    total_s, stages, metadata = _validate_runtime_timing_record(
        payload,
        surface=surface,
        expected_stages={SUPPORT_FEATURE_STAGE, PREDICTION_STAGE, METRICS_STAGE},
    )
    if case_id is not None:
        if set(metadata) != {"case_id"} or metadata.get("case_id") != case_id:
            raise LogPostHPOWorkerError(f"{surface} belongs to a different case.")
    elif (
        set(metadata) != {"operation", "case_count"}
        or metadata.get("operation") != "prediction_and_official_evaluation"
        or type(metadata.get("case_count")) is not int
        or metadata.get("case_count") != expected_case_count
    ):
        raise LogPostHPOWorkerError(f"{surface} has unexpected timing metadata.")
    return total_s, stages


def _load_stage_timing(
    path: Path,
    *,
    row: Mapping[str, object],
    expected_case_ids: Sequence[str],
) -> dict[str, object]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        payload = json.loads(lines[0]) if len(lines) == 1 else None
    except (OSError, json.JSONDecodeError) as exc:
        raise LogPostHPOWorkerError("Stage timing is unreadable.") from exc
    if not isinstance(payload, dict):
        raise LogPostHPOWorkerError(
            "Stage timing must contain one JSONL record."
        )
    if set(payload) != {
        "schema_version",
        "scope",
        "task_index",
        "arm_name",
        "seed",
        "case_count",
        "outer_interval",
        "outer_elapsed_s",
        "runtime_case_materialization",
        "prediction_evaluation",
        "cases",
    }:
        raise LogPostHPOWorkerError("Stage timing has a noncanonical field set.")
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or payload.get("scope") != "log_post_hpo_paper_16_evaluation"
        or payload.get("outer_interval")
        != "main_entry_through_paper_16_evaluation"
    ):
        raise LogPostHPOWorkerError("Stage timing has an unexpected contract.")
    for field in ("task_index", "arm_name", "seed"):
        observed = payload.get(field)
        expected = row.get(field)
        if type(observed) is not type(expected) or observed != expected:
            raise LogPostHPOWorkerError(
                f"Stage timing field {field!r} differs from its row."
            )
    case_ids = tuple(str(case_id) for case_id in expected_case_ids)
    if (
        type(payload.get("case_count")) is not int
        or payload.get("case_count") != len(case_ids)
    ):
        raise LogPostHPOWorkerError("Stage timing has an unexpected case count.")
    _nonnegative_finite_float(
        payload.get("outer_elapsed_s"),
        surface="Stage timing outer_elapsed_s",
    )
    cases = payload.get("cases")
    if not isinstance(cases, Mapping) or set(cases) != set(case_ids):
        raise LogPostHPOWorkerError("Stage timing does not cover exact paper_16 cases.")

    case_materialization_total = 0.0
    case_materialization_count = 0
    case_cache_hit_count = 0
    case_prediction_stage_totals = {
        SUPPORT_FEATURE_STAGE: 0.0,
        PREDICTION_STAGE: 0.0,
        METRICS_STAGE: 0.0,
    }
    for case_id in case_ids:
        case_payload = cases[case_id]
        if not isinstance(case_payload, Mapping) or set(case_payload) != {
            "outer_elapsed_s",
            "runtime_case_materialization",
            "prediction_evaluation",
        }:
            raise LogPostHPOWorkerError(
                f"Stage timing case {case_id!r} has a noncanonical field set."
            )
        _nonnegative_finite_float(
            case_payload.get("outer_elapsed_s"),
            surface=f"Stage timing case {case_id!r} outer_elapsed_s",
        )
        materialization_total, materialization_count, cache_hit_count = (
            _validate_materialization_timing(
                case_payload.get("runtime_case_materialization"),
                surface=f"Stage timing case {case_id!r} materialization",
                case_id=case_id,
            )
        )
        _prediction_total, prediction_stages = _validate_prediction_evaluation_timing(
            case_payload.get("prediction_evaluation"),
            surface=f"Stage timing case {case_id!r} prediction/evaluation",
            case_id=case_id,
        )
        case_materialization_total += materialization_total
        case_materialization_count += materialization_count
        case_cache_hit_count += cache_hit_count
        for stage, elapsed_s in prediction_stages.items():
            case_prediction_stage_totals[stage] += elapsed_s

    summary_materialization_total, summary_materialization_count, summary_cache_hits = (
        _validate_materialization_timing(
            payload.get("runtime_case_materialization"),
            surface="Stage timing materialization summary",
            expected_case_count=len(case_ids),
        )
    )
    _summary_prediction_total, summary_prediction_stages = (
        _validate_prediction_evaluation_timing(
            payload.get("prediction_evaluation"),
            surface="Stage timing prediction/evaluation summary",
            expected_case_count=len(case_ids),
        )
    )
    if (
        not math.isclose(
            summary_materialization_total,
            case_materialization_total,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or summary_materialization_count != case_materialization_count
        or summary_cache_hits != case_cache_hit_count
        or any(
            not math.isclose(
                summary_prediction_stages[stage],
                case_prediction_stage_totals[stage],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            for stage in case_prediction_stage_totals
        )
    ):
        raise LogPostHPOWorkerError(
            "Stage timing summaries differ from their case records."
        )
    return payload


def _run_promotion(
    plan: Mapping[str, object],
    array_index: int,
) -> None:
    row = plan_array_row(plan, array_index)
    task_index = int(row["task_index"])
    summary_path = Path(str(row["promotion_summary_path"]))
    train_output = Path(str(row["train_output_dir"]))
    if summary_path.exists() or train_output.exists():
        try:
            validate_promotion_summary(plan, row)
        except (OSError, ValueError, LogPostHPOWorkerError) as exc:
            raise LogPostHPOWorkerError(
                f"Existing promotion artifacts for task {task_index} do not "
                "match its plan."
            ) from exc
        return
    argv = _promotion_training_argv(row)
    _run(argv, surface=f"Promotion task {task_index}")
    checkpoint = _checkpoint_path(train_output)
    _write_new_json(
        summary_path,
        {
            "schema_version": 1,
            "status": "complete",
            "task_index": task_index,
            "arm_name": row["arm_name"],
            "backend": row["backend"],
            "seed": row["seed"],
            "selected_config_idx": row["selected_config_idx"],
            "selected_common_step": row["selected_common_step"],
            "promotion_metadata": promotion_metadata(plan, row),
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": _sha256_file(checkpoint),
        },
    )


def validate_promotion_summary(
    plan: Mapping[str, object],
    row: Mapping[str, object],
) -> dict[str, object]:
    payload = load_json_mapping(
        row["promotion_summary_path"],
        surface="Promotion summary",
    )
    if set(payload) != PROMOTION_SUMMARY_FIELDS:
        raise LogPostHPOWorkerError("Promotion summary has a noncanonical field set.")
    for field in (
        "task_index",
        "arm_name",
        "backend",
        "seed",
        "selected_config_idx",
        "selected_common_step",
    ):
        observed = payload.get(field)
        expected = row.get(field)
        if type(observed) is not type(expected) or observed != expected:
            raise LogPostHPOWorkerError(
                f"Promotion summary field {field!r} differs from its row."
            )
    if payload.get("schema_version") != 1 or payload.get("status") != "complete":
        raise LogPostHPOWorkerError("Promotion did not complete.")
    if payload.get("promotion_metadata") != promotion_metadata(plan, row):
        raise LogPostHPOWorkerError(
            "Promotion summary provenance differs from its plan."
        )
    checkpoint = Path(str(payload.get("checkpoint_path", "")))
    if (
        checkpoint != _checkpoint_path(Path(str(row["train_output_dir"])))
        or payload.get("checkpoint_sha256") != _sha256_file(checkpoint)
    ):
        raise LogPostHPOWorkerError(
            "Promoted checkpoint changed before evaluation."
        )
    return payload


def _run_evaluation(
    plan: Mapping[str, object],
    plan_path: Path,
    array_index: int,
) -> None:
    row = plan_array_row(plan, array_index)
    task_index = int(row["task_index"])
    summary_path = Path(str(row["evaluation_summary_path"]))
    output_dir = Path(str(row["evaluation_output_dir"]))
    raw_graph_dir = Path(str(row["raw_graph_output_dir"]))
    if summary_path.exists() or output_dir.exists() or raw_graph_dir.exists():
        try:
            load_row_summary(
                row,
                plan=plan,
                feature_identities=build_paper_16_feature_identities(),
                evaluator_source_identity=current_evaluator_source_identity(),
            )
        except (OSError, ValueError) as exc:
            raise LogPostHPOWorkerError(
                f"Existing evaluation artifacts for task {task_index} do not "
                "match its plan."
            ) from exc
        return
    promotion = validate_promotion_summary(plan, row)
    execution = plan["execution_identity"]
    assert isinstance(execution, Mapping)
    feature = execution["feature_contract"]
    storage = execution["storage"]
    assert isinstance(feature, Mapping)
    assert isinstance(storage, Mapping)
    command = [
        str(execution["python_executable"]),
        "-u",
        "-m",
        "scripts.line_graph.evaluate_log_interpbench_checkpoint",
        "--plan",
        str(plan_path),
        "--task-index",
        str(task_index),
        "--checkpoint",
        str(promotion["checkpoint_path"]),
        "--output-dir",
        str(output_dir),
        "--raw-graph-dir",
        str(raw_graph_dir),
        "--model-cache-dir",
        str(storage["persistent_model_cache_root"]),
        "--device",
        "cuda:0",
        "--runtime-feature-device",
        "cuda:0",
        "--support-materialize-batch-size",
        str(feature["runtime_feature_batch_size"]),
    ]
    _run(command, surface=f"paper_16 evaluation task {task_index}")
    case_ids = list(canonical_paper_16_case_ids())
    stage_timing = _load_stage_timing(
        output_dir / STAGE_TIMING_FILENAME,
        row=row,
        expected_case_ids=case_ids,
    )
    evaluator_source_identity = current_evaluator_source_identity()
    cases: dict[str, dict[str, object]] = {}
    for case_id in case_ids:
        output_path = output_dir / f"{case_id}.json"
        raw_graph_path = raw_graph_dir / f"{case_id}.pt"
        payload = load_official_case_artifact(
            output_path,
            case_id=case_id,
            raw_graph_path=raw_graph_path,
            evaluator_source_identity=evaluator_source_identity,
        )
        if (
            payload.get("case_id") != case_id
            or payload.get("benchmark") != "interpbench"
            or not raw_graph_path.is_file()
        ):
            raise LogPostHPOWorkerError(
                f"Official case {case_id} is incomplete."
            )
        cases[case_id] = {
            "output_path": str(output_path),
            "raw_graph_path": str(raw_graph_path),
            "auroc": _metric(payload, "auroc"),
            "average_precision": _metric(payload, "average_precision"),
        }
    _write_new_json(
        summary_path,
        {
            "schema_version": 1,
            "status": "complete",
            "task_index": task_index,
            "arm_name": row["arm_name"],
            "backend": row["backend"],
            "seed": row["seed"],
            "selected_config_idx": row["selected_config_idx"],
            "selected_common_step": row["selected_common_step"],
            "checkpoint_path": promotion["checkpoint_path"],
            "checkpoint_sha256": promotion["checkpoint_sha256"],
            "evaluation_contract": "paper_16",
            "case_ids": case_ids,
            "macro_metrics": {
                "auroc": sum(cases[item]["auroc"] for item in case_ids) / 16,
                "average_precision": sum(
                    cases[item]["average_precision"] for item in case_ids
                )
                / 16,
            },
            "stage_timing": stage_timing,
            "cases": cases,
        },
    )


def _run_merge(plan: Mapping[str, object]) -> None:
    execution = plan["execution_identity"]
    assert isinstance(execution, Mapping)
    storage = execution["storage"]
    assert isinstance(storage, Mapping)
    science = plan["science_identity"]
    assert isinstance(science, Mapping)
    winners = science["winners"]
    assert isinstance(winners, list)
    arm_indices = [int(row["arm_index"]) for row in plan["rows"][::5]]
    output_root = Path(str(storage["persistent_output_root"]))
    output = (
        output_root / "paper_16_aggregate.json"
        if len(winners) == EXPECTED_POST_HPO_ARM_COUNT
        else output_root
        / "aggregates"
        / (
            "paper_16_arms_"
            + "-".join(f"{index:02d}" for index in arm_indices)
            + ".json"
        )
    )
    _write_new_json(output, aggregate(plan))


def run_worker(plan_path: Path, phase: str) -> None:
    plan = (
        load_plan(plan_path)
        if phase == "promotion"
        else load_evaluation_plan(plan_path)
    )
    rows = plan.get("rows")
    assert isinstance(rows, list)
    array_index = _array_index(phase, task_count=len(rows))
    if phase == "promotion":
        assert array_index is not None
        _run_promotion(plan, array_index)
    elif phase == "evaluation":
        assert array_index is not None
        _run_evaluation(plan, plan_path, array_index)
    else:
        _run_merge(plan)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_worker(Path(args.plan), args.phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
