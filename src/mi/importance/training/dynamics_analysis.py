"""Reusable training-dynamics analysis for line-graph runs and HPO sweeps."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import math
import statistics

from mi.importance.training.selection_metrics import (
    resolve_selection_metric_value,
    selection_metric_direction,
)


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _std(values: Sequence[float]) -> float | None:
    return statistics.pstdev(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def _extremum(values: Sequence[float], *, direction: str) -> float | None:
    if not values:
        return None
    return max(values) if direction == "max" else min(values)


def _is_better(candidate: float, incumbent: float | None, *, direction: str) -> bool:
    if incumbent is None:
        return True
    return candidate > incumbent if direction == "max" else candidate < incumbent


def _directional_improvement(
    previous_value: float,
    current_value: float,
    *,
    direction: str,
) -> float:
    if direction == "max":
        return current_value - previous_value
    return previous_value - current_value


def _regret_to_best(
    best_value: float,
    final_value: float,
    *,
    direction: str,
) -> float:
    if direction == "max":
        return best_value - final_value
    return final_value - best_value


def _tail_directional_slope(
    validation_points: Sequence[tuple[int, float]],
    *,
    direction: str,
    tail_points: int,
) -> float | None:
    if len(validation_points) < 2:
        return None
    points = list(validation_points[-tail_points:])
    if len(points) < 2:
        return None
    first_step, first_value = points[0]
    last_step, last_value = points[-1]
    if last_step == first_step:
        return None
    raw_slope = (last_value - first_value) / float(last_step - first_step)
    return raw_slope if direction == "max" else -raw_slope


def _max_prefixed_metric(
    history: Sequence[Mapping[str, Any]],
    *,
    prefix: str,
) -> dict[str, float]:
    peaks: dict[str, float] = {}
    for item in history:
        metrics = item.get("metrics")
        if not isinstance(metrics, Mapping):
            continue
        for key, value in metrics.items():
            if not isinstance(key, str) or not key.startswith(prefix):
                continue
            numeric = _as_float(value)
            if numeric is None:
                continue
            current = peaks.get(key)
            if current is None or numeric > current:
                peaks[key] = numeric
    return peaks


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _history_series(
    history: Sequence[Mapping[str, Any]],
    metric_key: str,
) -> list[tuple[int, float]]:
    series: list[tuple[int, float]] = []
    for item in history:
        if not isinstance(item, Mapping):
            continue
        step = int(item.get("step", 0))
        metrics = item.get("metrics", {})
        if not isinstance(metrics, Mapping):
            continue
        value = resolve_selection_metric_value(metrics, metric_key)
        if value is None:
            continue
        series.append((step, value))
    return series


def _weighted_mean(
    rows: Sequence[tuple[float, float]],
) -> float | None:
    numerator = 0.0
    denominator = 0.0
    for value, weight in rows:
        resolved_weight = float(weight)
        if resolved_weight <= 0.0:
            continue
        numerator += float(value) * resolved_weight
        denominator += resolved_weight
    if denominator <= 0.0:
        return None
    return numerator / denominator


def _weighted_bool_rate(
    rows: Sequence[tuple[bool, float]],
) -> float | None:
    return _weighted_mean(
        [(1.0 if value else 0.0, weight) for value, weight in rows]
    )


def _weighted_dict_mean(
    rows: Sequence[tuple[Mapping[str, Any], float]],
) -> dict[str, float]:
    keys = sorted(
        {
            str(key)
            for mapping, _weight in rows
            for key in mapping
        }
    )
    aggregated: dict[str, float] = {}
    for key in keys:
        value = _weighted_mean(
            [
                (numeric, weight)
                for mapping, weight in rows
                for numeric in [_as_float(mapping.get(key))]
                if numeric is not None
            ]
        )
        if value is not None:
            aggregated[key] = value
    return aggregated


def _max_metric_dicts(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    peaks: dict[str, float] = {}
    for row in rows:
        for key, value in row.items():
            numeric = _as_float(value)
            if numeric is None:
                continue
            current = peaks.get(str(key))
            if current is None or numeric > current:
                peaks[str(key)] = numeric
    return peaks


def _summarize_grouped_cv_trial(
    *,
    fold_runs: Sequence[Mapping[str, Any]],
    selection_metric: str,
    tail_points: int,
    run: Mapping[str, Any],
) -> dict[str, Any]:
    fold_summaries: list[tuple[dict[str, Any], float]] = []
    for fold_run in fold_runs:
        metrics_path = fold_run.get("metrics_path")
        if not metrics_path:
            continue
        try:
            metrics_payload = load_json(metrics_path)
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        diagnostics = fold_run.get("diagnostics", {})
        if isinstance(diagnostics, Mapping) and "n_val_exact_classes" in diagnostics:
            raise ValueError(
                "Grouped-CV fold diagnostics use stale exact-circuit vocabulary "
                "`n_val_exact_classes`; use `n_val_leakage_groups`."
            )
        fold_weight = _as_float(
            diagnostics.get("n_val_leakage_groups")
            if isinstance(diagnostics, Mapping)
            else None
        )
        if fold_weight is None or fold_weight <= 0.0:
            fold_weight = 1.0
        fold_summaries.append(
            (
                summarize_training_run(
                    metrics_payload,
                    selection_metric=selection_metric,
                    tail_points=tail_points,
                ),
                fold_weight,
            )
        )
    if not fold_summaries:
        return _missing_run_dynamics(
            selection_metric=selection_metric,
            run=run,
            best_metric=_as_float(run.get("best_metric")),
            error="No readable fold metrics artifacts found for grouped-CV HPO trial.",
        )

    available = [summary for summary, _weight in fold_summaries]
    weighted = lambda key: _weighted_mean(
        [
            (numeric, weight)
            for summary, weight in fold_summaries
            for numeric in [_as_float(summary.get(key))]
            if numeric is not None
        ]
    )
    weighted_bool = lambda key: _weighted_bool_rate(
        [
            (bool(summary.get(key)), weight)
            for summary, weight in fold_summaries
            if summary.get(key) is not None
        ]
    )
    late_best_rate = weighted_bool("late_best")
    best_at_last_validation_rate = weighted_bool("best_at_last_validation")
    nonfinite_rate = weighted_bool("has_nonfinite_train_metric")
    unstable_rate = weighted_bool("has_extreme_train_spike")
    return {
        "backend": run.get("backend"),
        "selection_metric": selection_metric,
        "selection_metric_direction": selection_metric_direction(selection_metric),
        "n_train_steps": weighted("n_train_steps"),
        "n_validation_points": weighted("n_validation_points"),
        "best_step": _as_float(run.get("best_step")) or weighted("best_step"),
        "best_step_fraction": weighted("best_step_fraction"),
        "best_metric": _as_float(run.get("best_metric")) or weighted("best_metric"),
        "final_metric": weighted("final_metric"),
        "initial_validation_metric": weighted("initial_validation_metric"),
        "final_validation_metric": weighted("final_validation_metric"),
        "best_validation_metric": weighted("best_validation_metric"),
        "improvement_from_initial": weighted("improvement_from_initial"),
        "regret_to_best": weighted("regret_to_best"),
        "best_at_last_validation": (
            None
            if best_at_last_validation_rate is None
            else best_at_last_validation_rate >= 0.5
        ),
        "late_best": None if late_best_rate is None else late_best_rate >= 0.5,
        "tail_directional_slope": weighted("tail_directional_slope"),
        "train_bce_start": weighted("train_bce_start"),
        "train_bce_final": weighted("train_bce_final"),
        "train_bce_min": weighted("train_bce_min"),
        "max_train_bce": max(
            (
                float(value)
                for summary in available
                for value in [_as_float(summary.get("max_train_bce"))]
                if value is not None
            ),
            default=None,
        ),
        "final_train_grad_norm": weighted("final_train_grad_norm"),
        "max_train_grad_norm": max(
            (
                float(value)
                for summary in available
                for value in [_as_float(summary.get("max_train_grad_norm"))]
                if value is not None
            ),
            default=None,
        ),
        "median_train_grad_norm": weighted("median_train_grad_norm"),
        "train_bce_spike_ratio": weighted("train_bce_spike_ratio"),
        "grad_norm_spike_ratio": weighted("grad_norm_spike_ratio"),
        "has_nonfinite_train_metric": None if nonfinite_rate is None else nonfinite_rate > 0.0,
        "has_extreme_train_spike": None if unstable_rate is None else unstable_rate > 0.0,
        "initial_val_bce": weighted("initial_val_bce"),
        "best_val_bce": weighted("best_val_bce"),
        "final_val_bce": weighted("final_val_bce"),
        "train_val_weighted_bce_gap_at_best": weighted("train_val_weighted_bce_gap_at_best"),
        "train_val_weighted_bce_gap_final": weighted("train_val_weighted_bce_gap_final"),
        "validation_metric_std": weighted("validation_metric_std"),
        "validation_worse_move_rate": weighted("validation_worse_move_rate"),
        "mean_timings": _weighted_dict_mean(
            [
                (summary.get("mean_timings", {}), weight)
                for summary, weight in fold_summaries
                if isinstance(summary.get("mean_timings"), Mapping)
            ]
        ),
        "mean_validation_timings": _weighted_dict_mean(
            [
                (summary.get("mean_validation_timings", {}), weight)
                for summary, weight in fold_summaries
                if isinstance(summary.get("mean_validation_timings"), Mapping)
            ]
        ),
        "max_validation_runtime_s": max(
            (
                float(value)
                for summary in available
                for value in [_as_float(summary.get("max_validation_runtime_s"))]
                if value is not None
            ),
            default=None,
        ),
        "max_validation_callback_build_s": max(
            (
                float(value)
                for summary in available
                for value in [_as_float(summary.get("max_validation_callback_build_s"))]
                if value is not None
            ),
            default=None,
        ),
        "mean_validation_selection_std": weighted("mean_validation_selection_std"),
        "peak_host_metrics": _max_metric_dicts(
            [
                summary.get("peak_host_metrics", {})
                for summary in available
                if isinstance(summary.get("peak_host_metrics"), Mapping)
            ]
        ),
        "peak_cuda_metrics": _max_metric_dicts(
            [
                summary.get("peak_cuda_metrics", {})
                for summary in available
                if isinstance(summary.get("peak_cuda_metrics"), Mapping)
            ]
        ),
        "peak_validation_host_metrics": _max_metric_dicts(
            [
                summary.get("peak_validation_host_metrics", {})
                for summary in available
                if isinstance(summary.get("peak_validation_host_metrics"), Mapping)
            ]
        ),
        "peak_validation_cuda_metrics": _max_metric_dicts(
            [
                summary.get("peak_validation_cuda_metrics", {})
                for summary in available
                if isinstance(summary.get("peak_validation_cuda_metrics"), Mapping)
            ]
        ),
        "error": None,
    }


def _missing_run_dynamics(
    *,
    selection_metric: str,
    run: Mapping[str, Any],
    best_metric: float | None,
    error: str,
) -> dict[str, Any]:
    """Return a conservative placeholder when per-run metrics artifacts are missing."""
    return {
        "selection_metric": selection_metric,
        "selection_metric_direction": selection_metric_direction(selection_metric),
        "n_train_steps": None,
        "n_validation_points": None,
        "best_step": int(run.get("best_step", 0) or 0),
        "best_step_fraction": None,
        "best_metric": best_metric,
        "final_metric": None,
        "initial_validation_metric": None,
        "final_validation_metric": None,
        "best_validation_metric": None,
        "improvement_from_initial": None,
        "regret_to_best": None,
        "best_at_last_validation": None,
        "late_best": None,
        "tail_directional_slope": None,
        "train_bce_start": None,
        "train_bce_final": None,
        "train_bce_min": None,
        "max_train_bce": None,
        "final_train_grad_norm": None,
        "max_train_grad_norm": None,
        "median_train_grad_norm": None,
        "train_bce_spike_ratio": None,
        "grad_norm_spike_ratio": None,
        "has_nonfinite_train_metric": None,
        "has_extreme_train_spike": None,
        "initial_val_bce": None,
        "best_val_bce": None,
        "final_val_bce": None,
        "train_val_weighted_bce_gap_at_best": None,
        "train_val_weighted_bce_gap_final": None,
        "validation_metric_std": None,
        "validation_worse_move_rate": None,
        "mean_timings": {},
        "mean_validation_timings": {},
        "max_validation_runtime_s": None,
        "max_validation_callback_build_s": None,
        "mean_validation_selection_std": None,
        "peak_host_metrics": {},
        "peak_cuda_metrics": {},
        "peak_validation_host_metrics": {},
        "peak_validation_cuda_metrics": {},
        "error": error,
    }


def _summarize_config_dynamics(
    row_payload: Mapping[str, Any],
    *,
    selection_metric: str,
    tail_points: int,
) -> dict[str, Any]:
    """Summarize per-seed dynamics for one aggregated HPO config row."""
    per_run: list[dict[str, Any]] = []
    for run in row_payload.get("runs", []):
        fold_metrics_paths = run.get("fold_metrics_paths")
        result_path = run.get("result_path")
        metrics_path = run.get("metrics_path")
        if isinstance(fold_metrics_paths, Sequence) and fold_metrics_paths and not isinstance(
            fold_metrics_paths,
            (str, bytes),
        ):
            dynamics = _summarize_grouped_cv_trial(
                fold_runs=[
                    {"metrics_path": path}
                    for path in fold_metrics_paths
                ],
                selection_metric=selection_metric,
                tail_points=tail_points,
                run=run,
            )
        elif result_path:
            try:
                result_payload = load_json(result_path)
            except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
                dynamics = _missing_run_dynamics(
                    selection_metric=selection_metric,
                    run=run,
                    best_metric=_as_float(run.get("best_metric")),
                    error=str(exc),
                )
            else:
                fold_runs = result_payload.get("fold_runs", [])
                if isinstance(fold_runs, Sequence) and fold_runs and not isinstance(
                    fold_runs,
                    (str, bytes),
                ):
                    dynamics = _summarize_grouped_cv_trial(
                        fold_runs=fold_runs,
                        selection_metric=selection_metric,
                        tail_points=tail_points,
                        run=result_payload,
                    )
                else:
                    dynamics = summarize_training_run(
                        result_payload,
                        selection_metric=selection_metric,
                        tail_points=tail_points,
                    )
        elif not metrics_path:
            dynamics = _missing_run_dynamics(
                selection_metric=selection_metric,
                run=run,
                best_metric=_as_float(run.get("best_metric")),
                error="Missing metrics_path in HPO result payload.",
            )
        else:
            try:
                metrics_payload = load_json(metrics_path)
            except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
                dynamics = _missing_run_dynamics(
                    selection_metric=selection_metric,
                    run=run,
                    best_metric=_as_float(run.get("best_metric")),
                    error=str(exc),
                )
            else:
                dynamics = summarize_training_run(
                    metrics_payload,
                    selection_metric=selection_metric,
                    tail_points=tail_points,
                )
        per_run.append(
            {
                "seed": run.get("seed"),
                "best_metric": _as_float(run.get("best_metric")),
                "best_step": int(run.get("best_step", 0) or 0),
                "dynamics": dynamics,
            }
        )
    available = [item for item in per_run if item["dynamics"].get("error") is None]
    best_step_fractions = [
        float(item["dynamics"]["best_step_fraction"])
        for item in available
        if item["dynamics"].get("best_step_fraction") is not None
    ]
    regrets = [
        float(item["dynamics"]["regret_to_best"])
        for item in available
        if item["dynamics"].get("regret_to_best") is not None
    ]
    worse_move_rates = [
        float(item["dynamics"]["validation_worse_move_rate"])
        for item in available
        if item["dynamics"].get("validation_worse_move_rate") is not None
    ]
    final_bce_gaps = [
        float(item["dynamics"]["train_val_weighted_bce_gap_final"])
        for item in available
        if item["dynamics"].get("train_val_weighted_bce_gap_final") is not None
    ]
    mean_validation_runtime = [
        float(item["dynamics"]["mean_validation_timings"]["val_runtime_s"])
        for item in available
        if item["dynamics"].get("mean_validation_timings", {}).get("val_runtime_s") is not None
    ]
    mean_callback_build = [
        float(item["dynamics"]["mean_validation_timings"]["val_callback_build_s"])
        for item in available
        if item["dynamics"].get("mean_validation_timings", {}).get("val_callback_build_s")
        is not None
    ]
    max_callback_build = [
        float(item["dynamics"]["max_validation_callback_build_s"])
        for item in available
        if item["dynamics"].get("max_validation_callback_build_s") is not None
    ]
    validation_selection_std = [
        float(item["dynamics"]["mean_validation_selection_std"])
        for item in available
        if item["dynamics"].get("mean_validation_selection_std") is not None
    ]
    unstable_seed_rate = _mean(
        [
            1.0 if item["dynamics"].get("has_extreme_train_spike") else 0.0
            for item in available
        ]
    )
    return {
        "selection_metric": selection_metric,
        "selection_metric_direction": selection_metric_direction(selection_metric),
        "n_runs": len(per_run),
        "n_dynamics_available": len(available),
        "run_summaries": per_run,
        "best_step": _mean(
            [float(item["best_step"]) for item in per_run if item.get("best_step") is not None]
        ),
        "best_step_fraction": _mean(best_step_fractions),
        "best_step_fraction_std": _std(best_step_fractions),
        "regret_to_best": _mean(regrets),
        "regret_to_best_std": _std(regrets),
        "validation_worse_move_rate": _mean(worse_move_rates),
        "validation_worse_move_rate_std": _std(worse_move_rates),
        "train_val_weighted_bce_gap_final": _mean(final_bce_gaps),
        "train_val_weighted_bce_gap_final_std": _std(final_bce_gaps),
        "mean_validation_runtime_s": _mean(mean_validation_runtime),
        "mean_validation_runtime_s_std": _std(mean_validation_runtime),
        "mean_validation_callback_build_s": _mean(mean_callback_build),
        "max_validation_callback_build_s": _mean(max_callback_build),
        "mean_validation_selection_std": _mean(validation_selection_std),
        "unstable_seed_rate": unstable_seed_rate,
        "any_unstable_seed": any(
            item["dynamics"].get("has_extreme_train_spike") for item in available
        )
        if available
        else None,
        "late_best": _mean(
            [1.0 if item["dynamics"].get("late_best") else 0.0 for item in available]
        ),
        "error": None if available else "No readable per-seed metrics artifacts found.",
    }


def summarize_training_run(
    metrics_payload: Mapping[str, Any],
    *,
    selection_metric: str = "auroc",
    tail_points: int = 3,
    late_best_fraction: float = 0.8,
) -> dict[str, Any]:
    """Summarize one canonical line-graph metrics JSON."""
    direction = selection_metric_direction(selection_metric)
    train_history = list(metrics_payload.get("train_history", []))
    validation_history = list(metrics_payload.get("validation_history", []))
    validation_points = _history_series(validation_history, selection_metric)
    validation_bce_points = _history_series(validation_history, "val_bce")
    validation_runtime_points = _history_series(validation_history, "val_runtime_s")
    validation_callback_build_points = _history_series(validation_history, "val_callback_build_s")
    validation_selection_std_points = _history_series(
        validation_history,
        "val_selection_metric_std",
    )
    max_step = 0
    if train_history:
        max_step = max(int(item.get("step", 0)) for item in train_history if isinstance(item, Mapping))
    if max_step <= 0:
        max_step = len(metrics_payload.get("losses", []))
    best_step = int(metrics_payload.get("best_step", 0))
    best_metric = _as_float(metrics_payload.get("best_metric"))
    final_metrics = metrics_payload.get("final_metrics", {})
    final_metric = (
        resolve_selection_metric_value(final_metrics, selection_metric)
        if isinstance(final_metrics, Mapping)
        else None
    )
    initial_validation_metric = validation_points[0][1] if validation_points else None
    final_validation_metric = validation_points[-1][1] if validation_points else None
    best_validation_metric = _extremum(
        [value for _, value in validation_points],
        direction=direction,
    )
    if best_metric is None:
        best_metric = best_validation_metric
    regret_to_best = None
    if best_metric is not None and final_metric is not None:
        regret_to_best = _regret_to_best(
            best_metric,
            final_metric,
            direction=direction,
        )
    improvement_from_initial = None
    if initial_validation_metric is not None and best_metric is not None:
        improvement_from_initial = _directional_improvement(
            initial_validation_metric,
            best_metric,
            direction=direction,
        )
    best_step_fraction = (
        float(best_step) / float(max_step)
        if max_step > 0
        else None
    )
    train_bce_points = _history_series(train_history, "train/bce")
    train_bce_series = [value for _, value in train_bce_points]
    train_grad_points = _history_series(train_history, "train/grad_norm")
    train_grad_series = [value for _, value in train_grad_points]
    train_bce_by_step = dict(train_bce_points)
    validation_bce_weighted_points = _history_series(validation_history, "val_bce_weighted")
    validation_bce_by_step = dict(validation_bce_weighted_points)
    initial_val_bce = validation_bce_points[0][1] if validation_bce_points else None
    final_val_bce = validation_bce_points[-1][1] if validation_bce_points else None
    best_val_bce = None
    if validation_bce_points:
        best_val_bce = min(value for _, value in validation_bce_points)
    final_train_bce = train_bce_series[-1] if train_bce_series else None
    train_val_weighted_bce_gap_at_best = None
    if best_step in train_bce_by_step and best_step in validation_bce_by_step:
        train_val_weighted_bce_gap_at_best = (
            validation_bce_by_step[best_step] - train_bce_by_step[best_step]
        )
    final_val_bce_weighted = (
        validation_bce_weighted_points[-1][1]
        if validation_bce_weighted_points
        else None
    )
    train_val_weighted_bce_gap_final = None
    if final_train_bce is not None and final_val_bce_weighted is not None:
        train_val_weighted_bce_gap_final = final_val_bce_weighted - final_train_bce
    max_train_bce = max(train_bce_series) if train_bce_series else None
    max_train_grad_norm = max(train_grad_series) if train_grad_series else None
    median_train_grad_norm = _median(train_grad_series)
    final_train_grad_norm = train_grad_series[-1] if train_grad_series else None
    train_bce_spike_ratio = None
    if max_train_bce is not None and train_bce_series:
        train_bce_spike_ratio = max_train_bce / max(min(train_bce_series), 1e-12)
    grad_norm_spike_ratio = None
    if max_train_grad_norm is not None and median_train_grad_norm is not None:
        grad_norm_spike_ratio = max_train_grad_norm / max(median_train_grad_norm, 1e-12)
    finite_values = train_bce_series + train_grad_series
    has_nonfinite_train_metric = any(not math.isfinite(value) for value in finite_values)
    has_extreme_train_spike = bool(
        has_nonfinite_train_metric
        or (max_train_bce is not None and max_train_bce >= 100.0)
        or (train_bce_spike_ratio is not None and train_bce_spike_ratio >= 1e3)
        or (max_train_grad_norm is not None and max_train_grad_norm >= 1e5)
        or (grad_norm_spike_ratio is not None and grad_norm_spike_ratio >= 1e3)
    )
    timing_keys = (
        "train/step_s",
        "train/support_load_s",
        "train/loss_s",
        "train/backward_s",
        "train/optimizer_s",
    )
    mean_timings = {
        key: _mean(
            [
                numeric
                for item in train_history
                if isinstance(item, Mapping)
                for numeric in [_as_float(item.get("metrics", {}).get(key))]
                if numeric is not None
            ]
        )
        for key in timing_keys
    }
    validation_timing_keys = (
        "val_runtime_s",
        "val_support_load_s",
        "val_support_load_mean_s",
        "val_predict_s",
        "val_predict_mean_s",
        "val_behavior_eval_s",
        "val_behavior_eval_mean_s",
        "val_callback_build_s",
        "val_callback_build_mean_s",
        "val_case_count",
    )
    mean_validation_timings = {
        key: _mean(
            [
                numeric
                for item in validation_history
                if isinstance(item, Mapping)
                for numeric in [_as_float(item.get("metrics", {}).get(key))]
                if numeric is not None
            ]
        )
        for key in validation_timing_keys
    }
    tail_directional_slope = _tail_directional_slope(
        validation_points,
        direction=direction,
        tail_points=tail_points,
    )
    validation_metric_std = _std([value for _, value in validation_points])
    validation_worse_move_rate = None
    if len(validation_points) >= 2:
        worse_moves = 0
        for (_, previous), (_, current) in zip(validation_points, validation_points[1:]):
            if previous == current:
                continue
            if not _is_better(current, previous, direction=direction):
                worse_moves += 1
        validation_worse_move_rate = worse_moves / float(len(validation_points) - 1)
    return {
        "backend": metrics_payload.get("backend"),
        "selection_metric": selection_metric,
        "selection_metric_direction": direction,
        "n_train_steps": max_step,
        "n_validation_points": len(validation_points),
        "best_step": best_step,
        "best_step_fraction": best_step_fraction,
        "best_metric": best_metric,
        "final_metric": final_metric,
        "initial_validation_metric": initial_validation_metric,
        "final_validation_metric": final_validation_metric,
        "best_validation_metric": best_validation_metric,
        "improvement_from_initial": improvement_from_initial,
        "regret_to_best": regret_to_best,
        "best_at_last_validation": bool(validation_points) and best_step == validation_points[-1][0],
        "late_best": best_step_fraction is not None and best_step_fraction >= late_best_fraction,
        "tail_directional_slope": tail_directional_slope,
        "train_bce_start": train_bce_series[0] if train_bce_series else None,
        "train_bce_final": final_train_bce,
        "train_bce_min": min(train_bce_series) if train_bce_series else None,
        "max_train_bce": max_train_bce,
        "final_train_grad_norm": final_train_grad_norm,
        "max_train_grad_norm": max_train_grad_norm,
        "median_train_grad_norm": median_train_grad_norm,
        "train_bce_spike_ratio": train_bce_spike_ratio,
        "grad_norm_spike_ratio": grad_norm_spike_ratio,
        "has_nonfinite_train_metric": has_nonfinite_train_metric,
        "has_extreme_train_spike": has_extreme_train_spike,
        "initial_val_bce": initial_val_bce,
        "best_val_bce": best_val_bce,
        "final_val_bce": final_val_bce,
        "final_val_bce_weighted": final_val_bce_weighted,
        "train_val_weighted_bce_gap_at_best": train_val_weighted_bce_gap_at_best,
        "train_val_weighted_bce_gap_final": train_val_weighted_bce_gap_final,
        "validation_metric_std": validation_metric_std,
        "validation_worse_move_rate": validation_worse_move_rate,
        "mean_timings": {key: value for key, value in mean_timings.items() if value is not None},
        "mean_validation_timings": {
            key: value
            for key, value in mean_validation_timings.items()
            if value is not None
        },
        "max_validation_runtime_s": max(
            (value for _, value in validation_runtime_points),
            default=None,
        ),
        "max_validation_callback_build_s": max(
            (value for _, value in validation_callback_build_points),
            default=None,
        ),
        "mean_validation_selection_std": _mean(
            [value for _, value in validation_selection_std_points]
        ),
        "peak_host_metrics": _max_prefixed_metric(train_history, prefix="system/host/"),
        "peak_cuda_metrics": _max_prefixed_metric(train_history, prefix="system/cuda:"),
        "peak_validation_host_metrics": _max_prefixed_metric(
            validation_history,
            prefix="system/host/",
        ),
        "peak_validation_cuda_metrics": _max_prefixed_metric(
            validation_history,
            prefix="system/cuda:",
        ),
    }


def summarize_training_runs(
    metrics_paths: Sequence[str | Path],
    *,
    selection_metric: str = "auroc",
    tail_points: int = 3,
) -> dict[str, Any]:
    """Summarize a list of canonical line-graph metrics JSON files."""
    runs = []
    for metrics_path in metrics_paths:
        payload = load_json(metrics_path)
        run_summary = summarize_training_run(
            payload,
            selection_metric=selection_metric,
            tail_points=tail_points,
        )
        run_summary["metrics_path"] = str(metrics_path)
        runs.append(run_summary)
    direction = selection_metric_direction(selection_metric)
    best_run = None
    for run in runs:
        metric = _as_float(run.get("best_metric"))
        if metric is None:
            continue
        if best_run is None or _is_better(metric, _as_float(best_run.get("best_metric")), direction=direction):
            best_run = run
    return {
        "selection_metric": selection_metric,
        "selection_metric_direction": direction,
        "n_runs": len(runs),
        "runs": runs,
        "best_run": best_run,
    }


def _group_hpo_rows_by_value(
    rows: Sequence[dict[str, Any]],
    *,
    hyperparameter: str,
    direction: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    by_value: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_value[row["config"][hyperparameter]].append(row)
    for value, value_rows in sorted(by_value.items(), key=lambda item: str(item[0])):
        metrics = [float(row["mean_best_metric"]) for row in value_rows]
        grouped[str(value)] = {
            "value": value,
            "n_configs": len(value_rows),
            "mean_best_metric": _mean(metrics),
            "best_best_metric": _extremum(metrics, direction=direction),
            "mean_best_step_fraction": _mean(
                [
                    float(row["dynamics"]["best_step_fraction"])
                    for row in value_rows
                    if row["dynamics"].get("best_step_fraction") is not None
                ]
            ),
            "mean_regret_to_best": _mean(
                [
                    float(row["dynamics"]["regret_to_best"])
                    for row in value_rows
                    if row["dynamics"].get("regret_to_best") is not None
                ]
            ),
            "late_best_rate": _mean(
                [
                    1.0 if row["dynamics"].get("late_best") else 0.0
                    for row in value_rows
                ]
            ),
        }
    return grouped


def _matched_hpo_comparisons(
    rows: Sequence[dict[str, Any]],
    *,
    hyperparameter: str,
    direction: str,
    min_groups: int = 2,
) -> dict[str, Any]:
    if not rows:
        return {
            "matched_groups": 0,
            "pairwise_records": [],
            "dominated_values": [],
        }
    config_keys = tuple(sorted(rows[0]["config"].keys()))
    pairwise: dict[tuple[Any, Any], dict[str, int]] = defaultdict(
        lambda: {"matched_groups": 0, "wins": 0, "losses": 0, "ties": 0}
    )
    matched_groups = 0
    groups: dict[tuple[tuple[str, Any], ...], dict[Any, float]] = {}
    for row in rows:
        config = row["config"]
        other_key = tuple(
            (key, config[key])
            for key in config_keys
            if key != hyperparameter
        )
        groups.setdefault(other_key, {})[config[hyperparameter]] = float(row["mean_best_metric"])
    for value_map in groups.values():
        if len(value_map) < 2:
            continue
        matched_groups += 1
        values = sorted(value_map)
        for left in values:
            for right in values:
                if left == right:
                    continue
                stats = pairwise[(left, right)]
                stats["matched_groups"] += 1
                left_metric = value_map[left]
                right_metric = value_map[right]
                if left_metric == right_metric:
                    stats["ties"] += 1
                elif _is_better(left_metric, right_metric, direction=direction):
                    stats["wins"] += 1
                else:
                    stats["losses"] += 1
    records = []
    for (left, right), stats in sorted(pairwise.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        records.append(
            {
                "left_value": left,
                "right_value": right,
                **stats,
            }
        )
    dominated_values = []
    for value in sorted({row["config"][hyperparameter] for row in rows}, key=str):
        for other in sorted({row["config"][hyperparameter] for row in rows}, key=str):
            if value == other:
                continue
            stats = pairwise.get((other, value))
            if stats is None or stats["matched_groups"] < min_groups:
                continue
            if stats["losses"] == 0 and stats["wins"] > 0:
                dominated_values.append(
                    {
                        "value": value,
                        "dominated_by": other,
                        "matched_groups": stats["matched_groups"],
                        "wins_for_dominator": stats["wins"],
                        "ties": stats["ties"],
                    }
                )
                break
    return {
        "matched_groups": matched_groups,
        "pairwise_records": records,
        "dominated_values": dominated_values,
    }


def _select_hpo_evidence_rows(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Prefer seed-complete rows when comparing HPO evidence."""
    complete_rows = [row for row in rows if bool(row.get("is_complete"))]
    if complete_rows:
        return complete_rows, "complete_only"
    return list(rows), "all_rows_fallback"


def summarize_hpo_dynamics(
    hpo_summary_payload: Mapping[str, Any],
    *,
    top_n: int = 10,
    tail_points: int = 3,
    min_dominance_groups: int = 2,
) -> dict[str, Any]:
    """Summarize one aggregated HPO root in terms of training dynamics."""
    payload = dict(hpo_summary_payload)
    backend_summaries = payload.get("summaries", {})
    result = {
        "search_profile": payload.get("search_profile"),
        "expected_n_seeds": payload.get("expected_n_seeds"),
        "backends": {},
    }
    for backend, backend_summary in sorted(backend_summaries.items()):
        rows_payload = list(backend_summary.get("results", []))
        if not rows_payload:
            result["backends"][backend] = {
                "selection_metric": backend_summary.get("selection_metric", "cmd_minus_cpr"),
                "selection_metric_direction": selection_metric_direction(
                    backend_summary.get("selection_metric", "cmd_minus_cpr")
                ),
                "n_configs": 0,
                "error": backend_summary.get("error"),
            }
            continue
        selection_metric = str(backend_summary.get("selection_metric", "cmd_minus_cpr"))
        direction = selection_metric_direction(selection_metric)
        rows: list[dict[str, Any]] = []
        for row_payload in rows_payload:
            dynamics = _summarize_config_dynamics(
                row_payload,
                selection_metric=selection_metric,
                tail_points=tail_points,
            )
            rows.append(
                {
                    "config_idx": row_payload["config_idx"],
                    "mean_best_metric": float(row_payload["mean_best_metric"]),
                    "std_best_metric": (
                        _as_float(row_payload.get("std_best_metric"))
                        if row_payload.get("std_best_metric") is not None
                        else (0.0 if int(row_payload.get("n_seeds", 0) or 0) <= 1 else None)
                    ),
                    "min_best_metric": _as_float(row_payload.get("min_best_metric")),
                    "max_best_metric": _as_float(row_payload.get("max_best_metric")),
                    "mean_best_step": _as_float(row_payload.get("mean_best_step")),
                    "std_best_step": (
                        _as_float(row_payload.get("std_best_step"))
                        if row_payload.get("std_best_step") is not None
                        else (0.0 if int(row_payload.get("n_seeds", 0) or 0) <= 1 else None)
                    ),
                    "config": row_payload["config"],
                    "n_seeds": row_payload["n_seeds"],
                    "is_complete": bool(row_payload["is_complete"]),
                    "runs": row_payload["runs"],
                    "dynamics": dynamics,
                }
            )
        rows_with_dynamics = [
            row
            for row in rows
            if row["dynamics"].get("error") is None
        ]
        evidence_rows, evidence_scope = _select_hpo_evidence_rows(rows)
        evidence_rows_with_dynamics = [
            row
            for row in evidence_rows
            if row["dynamics"].get("error") is None
        ]
        top_rows = sorted(
            evidence_rows,
            key=lambda item: item["mean_best_metric"],
            reverse=(direction == "max"),
        )[:top_n]
        hyperparameter_groups = {
            key: _group_hpo_rows_by_value(
                evidence_rows,
                hyperparameter=key,
                direction=direction,
            )
            for key in sorted(evidence_rows[0]["config"].keys())
        }
        matched_comparisons = {
            key: _matched_hpo_comparisons(
                evidence_rows,
                hyperparameter=key,
                direction=direction,
                min_groups=min_dominance_groups,
            )
            for key in sorted(evidence_rows[0]["config"].keys())
        }
        result["backends"][backend] = {
            "selection_metric": selection_metric,
            "selection_metric_direction": direction,
            "n_configs": len(rows),
            "n_complete_configs": sum(1 for row in rows if row["is_complete"]),
            "n_partial_configs": sum(1 for row in rows if not row["is_complete"]),
            "evidence_scope": evidence_scope,
            "n_evidence_configs": len(evidence_rows),
            "n_dynamics_available": len(rows_with_dynamics),
            "n_evidence_dynamics_available": len(evidence_rows_with_dynamics),
            "top_configs": top_rows,
            "hyperparameter_groups": hyperparameter_groups,
            "matched_comparisons": matched_comparisons,
            "dynamics_overview": {
                "late_best_rate": _mean(
                    [
                        1.0 if row["dynamics"].get("late_best") else 0.0
                        for row in evidence_rows_with_dynamics
                    ]
                ),
                "mean_best_step_fraction": _mean(
                    [
                        float(row["dynamics"]["best_step_fraction"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("best_step_fraction") is not None
                    ]
                ),
                "mean_regret_to_best": _mean(
                    [
                        float(row["dynamics"]["regret_to_best"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("regret_to_best") is not None
                    ]
                ),
                "unstable_seed_rate": _mean(
                    [
                        float(row["dynamics"]["unstable_seed_rate"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("unstable_seed_rate") is not None
                    ]
                ),
                "mean_validation_worse_move_rate": _mean(
                    [
                        float(row["dynamics"]["validation_worse_move_rate"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("validation_worse_move_rate") is not None
                    ]
                ),
                "mean_final_train_val_weighted_bce_gap": _mean(
                    [
                        float(row["dynamics"]["train_val_weighted_bce_gap_final"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("train_val_weighted_bce_gap_final") is not None
                    ]
                ),
                "mean_std_best_metric": _mean(
                    [
                        float(row["std_best_metric"])
                        for row in evidence_rows_with_dynamics
                        if row.get("std_best_metric") is not None
                    ]
                ),
                "mean_std_best_step": _mean(
                    [
                        float(row["std_best_step"])
                        for row in evidence_rows_with_dynamics
                        if row.get("std_best_step") is not None
                    ]
                ),
                "mean_validation_runtime_s": _mean(
                    [
                        float(row["dynamics"]["mean_validation_runtime_s"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("mean_validation_runtime_s") is not None
                    ]
                ),
                "mean_validation_callback_build_s": _mean(
                    [
                        float(row["dynamics"]["mean_validation_callback_build_s"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("mean_validation_callback_build_s") is not None
                    ]
                ),
                "mean_validation_selection_std": _mean(
                    [
                        float(row["dynamics"]["mean_validation_selection_std"])
                        for row in evidence_rows_with_dynamics
                        if row["dynamics"].get("mean_validation_selection_std") is not None
                    ]
                ),
            },
        }
    return result


def render_hpo_dynamics_markdown(summary: Mapping[str, Any]) -> str:
    """Render one HPO-dynamics summary as concise Markdown."""
    lines = [
        "# Line-Graph Training Dynamics",
        "",
    ]
    search_profile = summary.get("search_profile")
    if search_profile:
        lines.append(f"- search profile: `{search_profile}`")
    expected_n_seeds = summary.get("expected_n_seeds")
    if expected_n_seeds is not None:
        lines.append(f"- expected seeds per config: `{expected_n_seeds}`")
    lines.append("")
    for backend, backend_summary in sorted(summary.get("backends", {}).items()):
        lines.append(f"## {backend}")
        if backend_summary.get("error"):
            lines.append(f"- error: {backend_summary['error']}")
            lines.append("")
            continue
        lines.append(
            f"- selection metric: `{backend_summary['selection_metric']}` "
            f"({backend_summary['selection_metric_direction']})"
        )
        lines.append(f"- observed configs: `{backend_summary['n_configs']}`")
        n_complete_configs = backend_summary.get("n_complete_configs")
        if n_complete_configs is not None:
            lines.append(f"- seed-complete configs: `{n_complete_configs}`")
        n_partial_configs = backend_summary.get("n_partial_configs")
        if n_partial_configs is not None:
            lines.append(f"- seed-incomplete configs: `{n_partial_configs}`")
        evidence_scope = backend_summary.get("evidence_scope")
        if evidence_scope == "complete_only":
            lines.append("- evidence scope: `seed-complete configs only`")
        elif evidence_scope == "all_rows_fallback":
            lines.append("- evidence scope: `all observed configs (no seed-complete rows yet)`")
        if backend_summary.get("n_dynamics_available") is not None:
            lines.append(f"- configs with metrics artifacts: `{backend_summary['n_dynamics_available']}`")
        if backend_summary.get("n_evidence_dynamics_available") is not None:
            lines.append(
                "- evidence configs with metrics artifacts: "
                f"`{backend_summary['n_evidence_dynamics_available']}`"
            )
        overview = backend_summary.get("dynamics_overview", {})
        late_best_rate = overview.get("late_best_rate")
        if late_best_rate is not None:
            lines.append(f"- late-best rate: `{late_best_rate:.3f}`")
        mean_best_step_fraction = overview.get("mean_best_step_fraction")
        if mean_best_step_fraction is not None:
            lines.append(f"- mean best-step fraction: `{mean_best_step_fraction:.3f}`")
        mean_regret = overview.get("mean_regret_to_best")
        if mean_regret is not None:
            lines.append(f"- mean regret-to-best: `{mean_regret:.4f}`")
        unstable_seed_rate = overview.get("unstable_seed_rate")
        if unstable_seed_rate is not None:
            lines.append(f"- unstable-seed rate: `{unstable_seed_rate:.3f}`")
        mean_worse_move_rate = overview.get("mean_validation_worse_move_rate")
        if mean_worse_move_rate is not None:
            lines.append(f"- mean validation worse-move rate: `{mean_worse_move_rate:.3f}`")
        mean_gap = overview.get("mean_final_train_val_weighted_bce_gap")
        if mean_gap is not None:
            lines.append(
                "- mean final weighted train-vs-weighted validation BCE gap: "
                f"`{mean_gap:.4f}`"
            )
        mean_std_best_metric = overview.get("mean_std_best_metric")
        if mean_std_best_metric is not None:
            lines.append(f"- mean seed std(best metric): `{mean_std_best_metric:.4f}`")
        mean_std_best_step = overview.get("mean_std_best_step")
        if mean_std_best_step is not None:
            lines.append(f"- mean seed std(best step): `{mean_std_best_step:.2f}`")
        mean_val_runtime = overview.get("mean_validation_runtime_s")
        if mean_val_runtime is not None:
            lines.append(f"- mean validation runtime: `{mean_val_runtime:.2f}s`")
        mean_callback_build = overview.get("mean_validation_callback_build_s")
        if mean_callback_build is not None:
            lines.append(f"- mean validation callback build: `{mean_callback_build:.2f}s`")
        mean_selection_std = overview.get("mean_validation_selection_std")
        if mean_selection_std is not None:
            lines.append(f"- mean validation selection std: `{mean_selection_std:.4f}`")
        lines.append("")
        lines.append("### Top Configs")
        for row in backend_summary.get("top_configs", []):
            dynamics = row["dynamics"]
            best_step = dynamics.get("best_step")
            best_step_fraction = dynamics.get("best_step_fraction")
            regret_to_best = dynamics.get("regret_to_best")
            std_best_metric = row.get("std_best_metric")
            std_best_step = row.get("std_best_step")
            unstable_seed_rate = dynamics.get("unstable_seed_rate")
            step_fraction_str = (
                f"`best_step_fraction={float(best_step_fraction):.3f}`"
                if best_step_fraction is not None
                else "`best_step_fraction=NA`"
            )
            regret_str = (
                f"`regret_to_best={float(regret_to_best):.4f}`"
                if regret_to_best is not None
                else "`regret_to_best=NA`"
            )
            metric_str = (
                f"`best={float(row['mean_best_metric']):.4f}±{float(std_best_metric):.4f}`"
                if std_best_metric is not None
                else f"`best={float(row['mean_best_metric']):.4f}`"
            )
            best_step_str = (
                f"`best_step={float(best_step):.1f}±{float(std_best_step):.1f}`"
                if best_step is not None and std_best_step is not None
                else f"`best_step={int(best_step) if best_step is not None else 'NA'}`"
            )
            lines.append(
                "- "
                f"`config_{int(row['config_idx']):03d}` "
                f"{metric_str} "
                f"{best_step_str} "
                f"{step_fraction_str} "
                f"{regret_str}"
            )
            if unstable_seed_rate is not None:
                lines.append(f"  - unstable seed rate: `{float(unstable_seed_rate):.3f}`")
            mean_validation_runtime = dynamics.get("mean_validation_runtime_s")
            if mean_validation_runtime is not None:
                lines.append(
                    f"  - mean validation runtime: `{float(mean_validation_runtime):.2f}s`"
                )
            mean_callback_build = dynamics.get("mean_validation_callback_build_s")
            if mean_callback_build is not None:
                lines.append(
                    f"  - mean validation callback build: `{float(mean_callback_build):.2f}s`"
                )
            mean_selection_std = dynamics.get("mean_validation_selection_std")
            if mean_selection_std is not None:
                lines.append(
                    f"  - mean validation selection std: `{float(mean_selection_std):.4f}`"
                )
            if dynamics.get("error") is not None:
                lines.append(f"  - dynamics unavailable: `{dynamics['error']}`")
        lines.append("")
        lines.append("### Matched Comparisons")
        for hyperparameter, comparison in backend_summary.get("matched_comparisons", {}).items():
            dominated = comparison.get("dominated_values", [])
            if not dominated:
                continue
            lines.append(f"- `{hyperparameter}` dominated values:")
            for item in dominated:
                lines.append(
                    "  "
                    f"`{item['value']}` dominated by `{item['dominated_by']}` "
                    f"across `{item['matched_groups']}` matched groups"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "load_json",
    "render_hpo_dynamics_markdown",
    "summarize_hpo_dynamics",
    "summarize_training_run",
    "summarize_training_runs",
]
