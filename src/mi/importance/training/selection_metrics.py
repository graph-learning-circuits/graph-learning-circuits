"""Directions and lookup names of the validation metrics used for model selection."""

from __future__ import annotations

import math
from collections.abc import Mapping

from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)

_SELECTION_METRIC_HIGHER_IS_BETTER = {
    "auroc": True,
    "val_auroc": True,
    "f1": True,
    "val_f1": True,
    "cpr": True,
    "cmd": False,
    "cmd_minus_cpr": False,
    "bce": False,
    "val_bce": False,
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: True,
}

_SELECTION_METRIC_ALIASES = {
    "auroc": ("val_auroc", "auroc"),
    "val_auroc": ("val_auroc", "auroc"),
    "f1": ("val_f1", "f1"),
    "val_f1": ("val_f1", "f1"),
    "bce": ("val_bce", "bce"),
    "val_bce": ("val_bce", "bce"),
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: (
        OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    ),
}


def selection_metric_higher_is_better(metric_name: str) -> bool:
    try:
        return _SELECTION_METRIC_HIGHER_IS_BETTER[metric_name]
    except KeyError as exc:
        raise KeyError(
            f"Unknown selection metric {metric_name!r}. Expected one of: "
            f"{', '.join(_SELECTION_METRIC_HIGHER_IS_BETTER)}."
        ) from exc


def selection_metric_direction(metric_name: str) -> str:
    """Return ``'max'`` or ``'min'`` for one selection metric."""
    return "max" if selection_metric_higher_is_better(metric_name) else "min"


def selection_metric_aliases(metric_name: str) -> tuple[str, ...]:
    """Return the metric names to look up for ``metric_name``, in order."""
    return _SELECTION_METRIC_ALIASES.get(metric_name, (metric_name,))


def resolve_selection_metric_value(
    metrics: Mapping[str, object],
    metric_name: str,
) -> float | None:
    """Return the value of the first name for ``metric_name`` that is present and finite, or ``None``."""
    for candidate in selection_metric_aliases(metric_name):
        value = metrics.get(candidate)
        if value is None:
            continue
        try:
            resolved = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(resolved):
            return resolved
    return None
