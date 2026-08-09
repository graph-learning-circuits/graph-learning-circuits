"""Shared constants and validation for MIB experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


MIBQuerySize = int | None
MIB_FULL_QUERY_SIZE = "full"

MIB_CIRCUIT_DISCOVERY_BUDGET = 100
MIB_EVAL_SUPPORT_SIZE = MIB_CIRCUIT_DISCOVERY_BUDGET
MIB_LOCALIZATION_CONTEXT_BUDGET = 100
MIB_DEFAULT_TRAIN_QUERY_SIZE = 32
MIB_DEFAULT_VAL_QUERY_SIZE: MIBQuerySize = None
MIB_DEFAULT_TEST_QUERY_SIZE: MIBQuerySize = None

# Native Edge Pruning uses the organizer's train/validation protocol.
MIB_DISCOVERY_SPLIT = "train"
MIB_EVALUATION_SPLIT = "validation"
MIB_EVALUATION_ARTIFACT_SPLIT = "val"
MIB_CANONICAL_SUPPORT_DEFINITION = "first_min_100_filtered_train_examples"
MIB_PRIMARY_METRICS = ("cpr", "cmd")
MIB_SECONDARY_METRICS = ("cmd_minus_cpr",)

# Supervised Circuit Learning localizes from at most 100 public-test examples.
MIB_LOCALIZATION_SPLIT = "test"
MIB_OFFICIAL_EVALUATION_ARTIFACT_SPLIT = "test"
MIB_GROUND_TRUTH_METRICS = ("auroc",)
MIB_BEHAVIOR_METRICS = ("cpr", "cmd")


def normalize_mib_query_size(value: int | str | None) -> MIBQuerySize:
    """Return ``None`` for a full split or a positive explicit query count."""
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == MIB_FULL_QUERY_SIZE:
            return None
        if not normalized:
            raise ValueError("MIB query size must be a positive integer or 'full'.")
        value = normalized
    query_size = int(value)
    if query_size <= 0:
        raise ValueError(
            "MIB query size must be a positive integer or 'full', "
            f"got {value!r}."
        )
    return query_size


def format_mib_query_size(value: MIBQuerySize) -> str:
    """Return the command-line spelling for a query-size value."""
    return MIB_FULL_QUERY_SIZE if value is None else str(int(value))


def mib_query_size_metadata_value(value: MIBQuerySize) -> int | str:
    """Return the JSON spelling for a query-size value."""
    return MIB_FULL_QUERY_SIZE if value is None else int(value)


def mib_task_has_ground_truth(task_id: str) -> bool:
    """Whether the task has a reference circuit, and so a structural metric."""
    return str(task_id) == "interpbench_ioi"


def mib_metric_roles(task_id: str) -> dict[str, list[str]]:
    """Return the official metrics for one MIB task."""
    metrics = (
        MIB_GROUND_TRUTH_METRICS
        if mib_task_has_ground_truth(task_id)
        else MIB_BEHAVIOR_METRICS
    )
    return {"primary": list(metrics), "secondary": []}


def validate_supervised_mib_evaluation_splits(splits: Sequence[object]) -> None:
    """Require the single public-test result produced by the MIB task runner."""
    names = tuple(str(getattr(split, "value", split)).strip() for split in splits)
    if names != (MIB_OFFICIAL_EVALUATION_ARTIFACT_SPLIT,):
        raise ValueError("Supervised MIB evaluation requires exactly --splits=test.")


def validate_canonical_mib_evaluation_splits(splits: Sequence[object]) -> None:
    """Require the organizer validation split used by native Edge Pruning."""
    names = tuple(str(getattr(split, "value", split)).strip() for split in splits)
    if names != (MIB_EVALUATION_ARTIFACT_SPLIT,):
        raise ValueError("Native MIB evaluation requires exactly --splits=val.")


def validate_mib_localization_manifest(manifest: Any) -> int:
    """Validate the task-local public-test feature bank and return its size."""
    from mi.data.feature_bank import FeatureBankPool
    from mi.data.mib_localization_identity import (
        require_mib_localization_identity,
    )

    if str(getattr(manifest, "benchmark", "")) != "mib":
        raise ValueError("MIB evaluation requires a MIB feature-bank manifest.")
    task_id = str(getattr(manifest, "case_id", "<unknown>"))
    shards = tuple(getattr(manifest, "shards", ()))
    if len(shards) != 1 or getattr(shards[0], "pool", None) is not FeatureBankPool.TEST_SUPPORT:
        raise ValueError(
            f"MIB feature bank {task_id!r} must contain only test_support."
        )
    count = getattr(shards[0], "example_count", None)
    if type(count) is not int or not 1 <= count <= MIB_LOCALIZATION_CONTEXT_BUDGET:
        raise ValueError(
            f"MIB feature bank {task_id!r} must contain 1 to "
            f"{MIB_LOCALIZATION_CONTEXT_BUDGET} localization examples."
        )
    metadata = getattr(manifest, "metadata", None)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"MIB feature bank {task_id!r} has no metadata.")
    identity = require_mib_localization_identity(metadata)
    if identity.task_id != task_id:
        raise ValueError(
            f"MIB feature bank {task_id!r} identity names task "
            f"{identity.task_id!r}."
        )
    if count != identity.realized_count:
        raise ValueError(
            f"MIB feature bank {task_id!r} contains {count} localization "
            f"examples, but its authenticated identity requires "
            f"{identity.realized_count}."
        )
    expected = {
        "model_name": str(metadata.get("model_name", "")).strip(),
        "task_name": str(metadata.get("task_name", "")).strip(),
        "localization_split": MIB_LOCALIZATION_SPLIT,
        "localization_max_examples": MIB_LOCALIZATION_CONTEXT_BUDGET,
        "localization_examples": count,
    }
    if not expected["model_name"] or not expected["task_name"]:
        raise ValueError(f"MIB feature bank {task_id!r} must identify its model and task.")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f"MIB feature bank {task_id!r} records {key}={metadata.get(key)!r}; "
                f"expected {value!r}."
            )
    return count


def validate_mib_reported_metrics(
    metrics: object,
    *,
    task_id: str | None = None,
    surface: str,
) -> None:
    """Require finite official metrics."""
    if not isinstance(metrics, Mapping):
        raise ValueError(f"{surface} must contain a metric mapping.")
    expected = (
        MIB_BEHAVIOR_METRICS
        if task_id is None
        else tuple(mib_metric_roles(task_id)["primary"])
    )
    allowed = set(expected)
    if task_id is None:
        allowed.add("cmd_minus_cpr")
    if not set(expected).issubset(metrics) or not set(metrics).issubset(allowed):
        raise ValueError(f"{surface} must contain {list(expected)}.")
    for name in expected:
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{surface} metric {name!r} must be numeric.")
        if not math.isfinite(float(value)):
            raise ValueError(f"{surface} metric {name!r} must be finite.")
    if task_id is None and "cmd_minus_cpr" in metrics:
        observed = float(metrics["cmd_minus_cpr"])
        expected_difference = float(metrics["cmd"]) - float(metrics["cpr"])
        if not math.isclose(observed, expected_difference, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(
                f"{surface} metric 'cmd_minus_cpr' must equal CMD minus CPR."
            )


__all__ = [
    "MIB_BEHAVIOR_METRICS",
    "MIB_CANONICAL_SUPPORT_DEFINITION",
    "MIB_CIRCUIT_DISCOVERY_BUDGET",
    "MIB_DEFAULT_TEST_QUERY_SIZE",
    "MIB_DEFAULT_TRAIN_QUERY_SIZE",
    "MIB_DEFAULT_VAL_QUERY_SIZE",
    "MIB_DISCOVERY_SPLIT",
    "MIB_EVALUATION_ARTIFACT_SPLIT",
    "MIB_EVALUATION_SPLIT",
    "MIB_EVAL_SUPPORT_SIZE",
    "MIB_FULL_QUERY_SIZE",
    "MIB_GROUND_TRUTH_METRICS",
    "MIB_LOCALIZATION_CONTEXT_BUDGET",
    "MIB_LOCALIZATION_SPLIT",
    "MIB_OFFICIAL_EVALUATION_ARTIFACT_SPLIT",
    "MIB_PRIMARY_METRICS",
    "MIB_SECONDARY_METRICS",
    "MIBQuerySize",
    "format_mib_query_size",
    "mib_metric_roles",
    "mib_query_size_metadata_value",
    "mib_task_has_ground_truth",
    "normalize_mib_query_size",
    "validate_canonical_mib_evaluation_splits",
    "validate_mib_localization_manifest",
    "validate_mib_reported_metrics",
    "validate_supervised_mib_evaluation_splits",
]
