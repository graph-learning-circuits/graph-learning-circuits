"""Selection-metric direction helpers for training and HPO."""

from __future__ import annotations

from typing import Mapping


_SELECTION_METRIC_HIGHER_IS_BETTER = {
    "auroc": True,
    "val_auroc": True,
    "auprc": True,
    "val_auprc": True,
    "f1": True,
    "val_f1": True,
    "cpr": True,
    "cmd": False,
    "cmd_minus_cpr": False,
    "bce": False,
    "val_bce": False,
}

_SELECTION_METRIC_ALIASES = {
    "auroc": ("val_auroc", "auroc"),
    "val_auroc": ("val_auroc", "auroc"),
    "auprc": ("val_auprc", "auprc"),
    "val_auprc": ("val_auprc", "auprc"),
    "f1": ("val_f1", "f1"),
    "val_f1": ("val_f1", "f1"),
    "bce": ("val_bce", "bce"),
    "val_bce": ("val_bce", "bce"),
}


def selection_metric_higher_is_better(metric_name: str) -> bool:
    try:
        return _SELECTION_METRIC_HIGHER_IS_BETTER[metric_name]
    except KeyError as exc:
        raise KeyError(
            f"Unknown selection metric {metric_name!r}. "
            "Add it to mi.importance.training.selection_metrics."
        ) from exc


def selection_metric_direction(metric_name: str) -> str:
    """Return ``'max'`` or ``'min'`` for one selection metric."""
    return "max" if selection_metric_higher_is_better(metric_name) else "min"


def selection_metric_aliases(metric_name: str) -> tuple[str, ...]:
    """Return the preferred lookup order for one metric name."""
    return _SELECTION_METRIC_ALIASES.get(metric_name, (metric_name,))


def resolve_selection_metric_value(
    metrics: Mapping[str, object],
    metric_name: str,
) -> float | None:
    """Return the first alias of ``metric_name`` present and finite, else ``None``."""
    for candidate in selection_metric_aliases(metric_name):
        value = metrics.get(candidate)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


__all__ = [
    "selection_metric_direction",
    "selection_metric_aliases",
    "selection_metric_higher_is_better",
    "resolve_selection_metric_value",
]
