"""Training and held-out evaluation, with nothing that reports InterpBench results."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_DEFERRED_EXPORTS = {
    "LineGraphTrainResult": (
        "mi.importance.training.line_graph_trainer",
        "LineGraphTrainResult",
    ),
    "LineGraphTrainer": (
        "mi.importance.training.line_graph_trainer",
        "LineGraphTrainer",
    ),
    "LineGraphTrainerConfig": (
        "mi.importance.training.line_graph_trainer",
        "LineGraphTrainerConfig",
    ),
    "ValidationSnapshot": (
        "mi.importance.training.line_graph_trainer",
        "ValidationSnapshot",
    ),
    "predict_support_logits": (
        "mi.importance.training.line_graph_trainer",
        "predict_support_logits",
    ),
    "predict_dense_support_logits": (
        "mi.importance.training.line_graph_trainer",
        "predict_dense_support_logits",
    ),
    "CHECKPOINT_POLICY_BEST": (
        "mi.importance.training.line_graph_experiment",
        "CHECKPOINT_POLICY_BEST",
    ),
    "CHECKPOINT_POLICY_CHOICES": (
        "mi.importance.training.line_graph_experiment",
        "CHECKPOINT_POLICY_CHOICES",
    ),
    "CHECKPOINT_POLICY_NONE": (
        "mi.importance.training.line_graph_experiment",
        "CHECKPOINT_POLICY_NONE",
    ),
    "LineGraphBackendSetup": (
        "mi.importance.training.line_graph_experiment",
        "LineGraphBackendSetup",
    ),
    "LineGraphRunArtifacts": (
        "mi.importance.training.line_graph_experiment",
        "LineGraphRunArtifacts",
    ),
    "build_line_graph_backend": (
        "mi.importance.training.line_graph_experiment",
        "build_line_graph_backend",
    ),
    "create_line_graph_trainer": (
        "mi.importance.training.line_graph_experiment",
        "create_line_graph_trainer",
    ),
    "default_train_case_ids": (
        "mi.importance.training.line_graph_experiment",
        "default_train_case_ids",
    ),
    "normalize_checkpoint_policy": (
        "mi.importance.training.line_graph_experiment",
        "normalize_checkpoint_policy",
    ),
    "prewarm_support_pool_caches": (
        "mi.importance.training.line_graph_experiment",
        "prewarm_support_pool_caches",
    ),
    "save_line_graph_run": (
        "mi.importance.training.line_graph_experiment",
        "save_line_graph_run",
    ),
    "select_case_stores": (
        "mi.importance.training.line_graph_experiment",
        "select_case_stores",
    ),
    "selection_metric_direction": (
        "mi.importance.training.selection_metrics",
        "selection_metric_direction",
    ),
    "selection_metric_higher_is_better": (
        "mi.importance.training.selection_metrics",
        "selection_metric_higher_is_better",
    ),
}


def __getattr__(name: str) -> Any:
    if name not in _DEFERRED_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _DEFERRED_EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = list(_DEFERRED_EXPORTS)
