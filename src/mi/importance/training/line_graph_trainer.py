"""Training one edge predictor across many benchmark cases at once.

Episodes are read from cached feature banks rather than by running the
benchmark models, so no benchmark weights are resident during optimization.
A case's support examples yield one edge mask for the whole task, not one per
prompt.

Optimizer steps are balanced across cases, so a case contributing many
examples does not dominate one contributing few.
Validation compares predicted edges against ground-truth circuits by default.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from numbers import Real
import os
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mi.data.feature_bank import build_case_balanced_step_plan
from mi.data.line_graph_feature_bank import (
    DensePromptPool,
    FeatureBankCaseStore,
    LineGraphEpisode,
    LineGraphSplit,
    RawPromptPool,
)
from mi.importance.feature_alignment import (
    FeatureAlignmentSpec,
    resolve_dense_top_k_for_alignment,
)
from mi.graphs.connectivity_controls import GRAPH_CONNECTIVITY_OBSERVED
from mi.importance.learned.backends.directed_graph_adapter import DirectedGraphConvCore
from mi.importance.training.internal_edge_metrics import compute_edge_metrics
from mi.importance.training.selection_metrics import resolve_selection_metric_value
from mi.utils.memory_profile import (
    cuda_telemetry_snapshot,
    host_telemetry_snapshot,
    profile_events_enabled,
    profile_mark,
    profiled_stage,
    reset_cuda_peak_memory_stats,
)
from mi.utils.run_tracking import DisabledTracker, RunTracker


def build_line_graph_optimizer_param_groups(
    model: nn.Module,
    *,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Partition parameters into weight-decayed and decay-free optimizer groups.

    The SMPNN learnable residual scalars ``alpha1``/``alpha2`` on every
    ``DirectedGraphConvCore`` (arXiv:2411.00835 Section 3.1) go into a
    ``weight_decay=0.0`` group so the identity-style residual scaling is not
    pulled toward zero by the optimizer; every other parameter keeps the
    configured weight decay.
    Membership is decided by parameter identity,
    collected from the ``DirectedGraphConvCore`` modules themselves, rather than
    by fragile parameter-name matching.

    When the model contains no such core the
    decay-free group is omitted, leaving a single group equivalent to passing
    ``model.parameters()`` directly.
    """
    residual_scalar_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, DirectedGraphConvCore):
            residual_scalar_ids.add(id(module.alpha1))
            residual_scalar_ids.add(id(module.alpha2))
    decayed: list[nn.Parameter] = []
    residual_scalars: list[nn.Parameter] = []
    for parameter in model.parameters():
        if id(parameter) in residual_scalar_ids:
            residual_scalars.append(parameter)
        else:
            decayed.append(parameter)
    param_groups: list[dict[str, Any]] = [
        {"params": decayed, "weight_decay": float(weight_decay)}
    ]
    if residual_scalars:
        param_groups.append({"params": residual_scalars, "weight_decay": 0.0})
    return param_groups


class LineGraphPredictFn(Protocol):
    """Prediction interface for one cached line-graph episode."""

    def __call__(
        self,
        model: nn.Module,
        episode: LineGraphEpisode,
        *,
        support_reduce: str,
    ) -> Tensor:
        """Return one logit per line-graph node."""


class LineGraphValidationFn(Protocol):
    """Behavioral validation callback for one case."""

    def __call__(self, edge_scores: Tensor) -> Mapping[str, float]:
        """Evaluate one case-level edge score vector."""


@dataclass(frozen=True)
class LineGraphTrainerConfig:
    """Optimization config for cached line-graph training."""

    max_steps: int = 1000
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    cases_per_step: int = 1
    feature_alignment_spec: FeatureAlignmentSpec | None = None
    top_k: int | None = 8
    support_reduce: str = "mean"
    eval_every_steps: int = 50
    patience_evals: int = 10
    early_stopping_min_delta: float = 0.0
    selection_metric: str = "auroc"
    selection_higher_is_better: bool = True
    positive_weight_floor: float = 1.0
    edge_loss_weight: float = 0.0
    seed: int = 0
    telemetry_every_steps: int = 0
    validation_interpbench_example_count: int | None = None
    support_example_limit: int | None = None
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED
    materialize_complete_dag: bool = True


@dataclass(frozen=True)
class ValidationSnapshot:
    """Validation metrics aggregated over the held-out case pool."""

    step: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class ValidationCaseSnapshot:
    """Validation diagnostics for one case and stage within a validation pass."""

    step: int
    case_id: str
    case_index: int
    case_count: int
    phase: str
    metrics: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainSnapshot:
    """Per-step training metrics."""

    step: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class LineGraphTrainResult:
    """Training summary for a global cached-feature run."""

    losses: list[float]
    train_history: list[TrainSnapshot]
    validation_history: list[ValidationSnapshot]
    best_step: int
    best_metric: float
    final_loss: float
    best_metrics: dict[str, float] = field(default_factory=dict)
    final_metrics: dict[str, float] = field(default_factory=dict)


def predict_support_logits(
    model: nn.Module,
    episode: LineGraphEpisode,
    *,
    support_reduce: str,
) -> Tensor:
    """Default support->mask prediction for dense or ragged prompt pools."""
    support = episode.support
    if not hasattr(model, "forward_prompt_pool"):
        raise TypeError(
            f"Model {type(model).__name__} does not expose forward_prompt_pool(), "
            "which is required by the default line-graph predictor."
        )
    logits, _ = model.forward_prompt_pool(support, reduce=support_reduce)
    squeezed = logits.squeeze(-1)
    if squeezed.ndim != 1:
        raise ValueError(
            "Expected one logit per line-graph node after squeezing, "
            f"got shape {tuple(squeezed.shape)}."
        )
    return squeezed


def predict_dense_support_logits(
    model: nn.Module,
    episode: LineGraphEpisode,
    *,
    support_reduce: str,
) -> Tensor:
    """Dense-only support->mask prediction used by the DAGformer backend."""
    support = episode.support
    if not isinstance(support, DensePromptPool):
        raise TypeError(
            "predict_dense_support_logits requires DensePromptPool support episodes; "
            f"got {type(support).__name__}."
        )
    return predict_support_logits(model, episode, support_reduce=support_reduce)


def _clone_state_dict(module: nn.Module) -> dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def _macro_average(metric_dicts: list[Mapping[str, float]]) -> dict[str, float]:
    if not metric_dicts:
        return {}
    keys = sorted({key for metrics in metric_dicts for key in metrics})
    averaged: dict[str, float] = {}
    for key in keys:
        values = [float(metrics[key]) for metrics in metric_dicts if key in metrics]
        if values:
            averaged[key] = sum(values) / len(values)
    return averaged


def _grouped_macro_average(
    case_metrics_by_group: Mapping[str, Sequence[Mapping[str, float]]],
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Average metrics within groups, then macro-average over groups."""
    group_metrics = [
        _macro_average(list(metric_dicts))
        for _group_id, metric_dicts in sorted(case_metrics_by_group.items())
        if metric_dicts
    ]
    return _macro_average(group_metrics), group_metrics


def _validation_fn_stats_snapshot(
    validation_fns: Mapping[str, LineGraphValidationFn] | None,
) -> dict[str, float] | None:
    """Best-effort stats snapshot for validation callback maps."""
    if validation_fns is None:
        return None
    snapshot_fn = getattr(validation_fns, "stats_snapshot", None)
    if not callable(snapshot_fn):
        return None
    snapshot = snapshot_fn()
    if not isinstance(snapshot, Mapping):
        return None
    return {
        str(key): float(value)
        for key, value in snapshot.items()
        if isinstance(key, str) and isinstance(value, (int, float))
    }


def _std(values: list[float]) -> float:
    """Return the population standard deviation of numeric values."""
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(max(variance, 0.0))


def _ensure_finite_tensor(tensor: Tensor, *, context: str) -> None:
    if torch.isfinite(tensor).all():
        return
    raise RuntimeError(f"{context} produced non-finite tensor values.")


def _ensure_finite_metrics(metrics: Mapping[str, float], *, context: str) -> None:
    non_finite = {
        key: float(value)
        for key, value in metrics.items()
        if not math.isfinite(float(value))
    }
    if non_finite:
        raise RuntimeError(f"{context} produced non-finite metrics: {non_finite}.")


def _gradient_tensor_summary(name: str, grad: Tensor) -> dict[str, object]:
    finite_mask = torch.isfinite(grad)
    finite_count = int(finite_mask.sum().item())
    numel = int(grad.numel())
    finite_max_abs: float | None = None
    if finite_count > 0:
        finite_max_abs = float(grad.detach()[finite_mask].abs().max().item())
    return {
        "name": name,
        "shape": list(grad.shape),
        "dtype": str(grad.dtype),
        "device": str(grad.device),
        "numel": numel,
        "finite_count": finite_count,
        "nonfinite_count": numel - finite_count,
        "nan_count": int(torch.isnan(grad).sum().item()),
        "posinf_count": int(torch.isposinf(grad).sum().item()),
        "neginf_count": int(torch.isneginf(grad).sum().item()),
        "finite_max_abs": finite_max_abs,
    }


def _nonfinite_gradient_summaries(model: nn.Module) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if bool(torch.isfinite(grad).all().item()):
            continue
        summaries.append(_gradient_tensor_summary(name, grad))
    return summaries


def _largest_gradient_summaries(
    model: nn.Module,
    *,
    limit: int = 8,
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None or int(grad.numel()) == 0:
            continue
        summaries.append(_gradient_tensor_summary(name, grad))
    summaries.sort(
        key=lambda item: float(item["finite_max_abs"] or 0.0),
        reverse=True,
    )
    return summaries[:limit]


def _max_metric_with_suffix(
    metrics: Mapping[str, float],
    suffix: str,
) -> float | None:
    values = [
        float(value)
        for key, value in metrics.items()
        if str(key).endswith(suffix) and isinstance(value, (int, float))
    ]
    return max(values) if values else None


def _telemetry_diagnostics(
    model: nn.Module,
) -> dict[str, object]:
    host = host_telemetry_snapshot()
    cuda = cuda_telemetry_snapshot(model)
    payload: dict[str, object] = {
        "host": host,
        "cuda": cuda,
    }
    cuda_peak_alloc = _max_metric_with_suffix(cuda, "/peak_alloc_gib")
    cuda_peak_reserved = _max_metric_with_suffix(cuda, "/peak_reserved_gib")
    cuda_alloc = _max_metric_with_suffix(cuda, "/alloc_gib")
    cuda_reserved = _max_metric_with_suffix(cuda, "/reserved_gib")
    if cuda_peak_alloc is not None:
        payload["cuda_peak_alloc_gib_max"] = cuda_peak_alloc
    if cuda_peak_reserved is not None:
        payload["cuda_peak_reserved_gib_max"] = cuda_peak_reserved
    if cuda_alloc is not None:
        payload["cuda_alloc_gib_max"] = cuda_alloc
    if cuda_reserved is not None:
        payload["cuda_reserved_gib_max"] = cuda_reserved
    return payload


def _evaluation_context_batch_diagnostics(model: nn.Module) -> dict[str, int]:
    """Return active component evaluation batching diagnostics, if exposed."""
    candidates = (model, getattr(model, "graph_learner", None))
    for candidate in candidates:
        diagnostics_fn = getattr(
            candidate,
            "evaluation_context_batch_diagnostics",
            None,
        )
        if diagnostics_fn is None:
            continue
        diagnostics = diagnostics_fn()
        if diagnostics:
            return {str(key): int(value) for key, value in diagnostics.items()}
    return {}


def _combine_case_peak_diagnostics(
    *snapshots: Mapping[str, object],
) -> dict[str, float]:
    combined: dict[str, float] = {}
    for key in (
        "cuda_peak_alloc_gib_max",
        "cuda_peak_reserved_gib_max",
        "cuda_alloc_gib_max",
        "cuda_reserved_gib_max",
    ):
        values = [
            float(snapshot[key])
            for snapshot in snapshots
            if isinstance(snapshot.get(key), (int, float))
        ]
        if values:
            combined[key] = max(values)
    return combined


def _episode_support_diagnostics(episode: LineGraphEpisode) -> dict[str, object]:
    """Return JSON-friendly support-pool shape metadata for diagnostics."""
    support = episode.support
    fields: dict[str, object] = {
        "benchmark": episode.benchmark,
        "case_id": episode.case_id,
        "split": episode.split.value,
        "support_type": type(support).__name__,
        "num_examples": int(support.num_examples),
    }
    if isinstance(support, DensePromptPool):
        fields.update(
            {
                "dense_shape": list(support.dense_features.shape),
                "valid_contexts": int(support.position_mask.sum().item()),
                "total_contexts": int(support.position_mask.numel()),
                "line_nodes": int(support.line_graph.num_nodes),
                "line_edges": int(support.line_graph.edge_index.shape[1]),
                "graph_connectivity": support.line_graph.graph_connectivity,
                "original_edges": int(support.original_edge_index.shape[1]),
            }
        )
    elif isinstance(support, RawPromptPool):
        fields.update(
            {
                "valid_contexts": int(support.position_mask.sum().item()),
                "total_contexts": int(support.position_mask.numel()),
                "raw_nodes": int(support.raw_graph.num_nodes),
                "raw_edges": int(support.raw_graph.edge_index.shape[1]),
                "line_nodes": int(support.line_graph.num_nodes),
                "line_edges": int(support.line_graph.edge_index.shape[1]),
                "graph_connectivity": support.line_graph.graph_connectivity,
                "num_groups": len(support.group_payloads),
            }
        )
    return fields


def _positive_int_from_mapping(
    diagnostics: Mapping[str, object],
    key: str,
) -> int | None:
    value = diagnostics.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float) and value.is_integer():
        int_value = int(value)
        return int_value if int_value > 0 else None
    return None


def _nonnegative_int_from_mapping(
    diagnostics: Mapping[str, object],
    key: str,
) -> int | None:
    value = diagnostics.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer():
        int_value = int(value)
        return int_value if int_value >= 0 else None
    return None


def _model_feature_attention_max_batch_size(model: nn.Module) -> int | None:
    batch_sizes: list[int] = []
    for attr_name in ("aligner",):
        aligner = getattr(model, attr_name, None)
        config = getattr(aligner, "config", None)
        max_batch_size = getattr(config, "max_batch_size", None)
        if isinstance(max_batch_size, bool):
            continue
        try:
            resolved = int(max_batch_size)
        except (TypeError, ValueError):
            continue
        if resolved > 0:
            batch_sizes.append(resolved)
    if not batch_sizes:
        return None
    return min(batch_sizes)


def _validation_predict_plan_diagnostics(
    model: nn.Module,
    support_diagnostics: Mapping[str, object],
) -> dict[str, object]:
    """Return pre-prediction cardinalities that expose validation call explosions."""
    context_count = (
        _positive_int_from_mapping(support_diagnostics, "valid_contexts")
        or _positive_int_from_mapping(support_diagnostics, "num_examples")
    )
    line_nodes = _positive_int_from_mapping(support_diagnostics, "line_nodes")
    line_edges = _nonnegative_int_from_mapping(support_diagnostics, "line_edges")
    original_edges = _positive_int_from_mapping(support_diagnostics, "original_edges")
    raw_nodes = _positive_int_from_mapping(support_diagnostics, "raw_nodes")
    raw_edges = _positive_int_from_mapping(support_diagnostics, "raw_edges")
    raw_objects = (
        raw_nodes + raw_edges
        if raw_nodes is not None and raw_edges is not None
        else None
    )
    group_count = _positive_int_from_mapping(support_diagnostics, "num_groups")
    prediction_output_count = line_nodes or original_edges or raw_objects
    diagnostics: dict[str, object] = {
        "planned_prediction_contexts": int(context_count or 0),
    }
    graph_connectivity = support_diagnostics.get("graph_connectivity")
    if isinstance(graph_connectivity, str) and graph_connectivity:
        diagnostics["planned_prediction_graph_connectivity"] = graph_connectivity
    if line_nodes is not None:
        diagnostics["planned_prediction_line_nodes"] = int(line_nodes)
    if line_edges is not None:
        diagnostics["planned_prediction_line_edges"] = int(line_edges)
    if original_edges is not None:
        diagnostics["planned_prediction_original_edges"] = int(original_edges)
    if raw_nodes is not None:
        diagnostics["planned_prediction_raw_nodes"] = int(raw_nodes)
    if raw_edges is not None:
        diagnostics["planned_prediction_raw_edges"] = int(raw_edges)
    if raw_objects is not None:
        diagnostics["planned_prediction_raw_objects"] = int(raw_objects)
    if prediction_output_count is not None:
        diagnostics["planned_prediction_output_count"] = int(prediction_output_count)
    if context_count is not None and prediction_output_count is not None:
        diagnostics["planned_prediction_items"] = (
            int(context_count) * int(prediction_output_count)
        )
    if context_count is not None and line_edges is not None:
        diagnostics["estimated_repeated_line_edges"] = (
            int(context_count) * int(line_edges)
        )
    if (
        context_count is not None
        and line_edges is not None
        and line_nodes is not None
    ):
        diagnostics["estimated_repeated_line_edges_with_self_loops"] = (
            int(context_count) * (int(line_edges) + int(line_nodes))
        )
    max_batch_size = _model_feature_attention_max_batch_size(model)
    feature_attention_object_count = raw_objects or line_nodes or original_edges
    if (
        max_batch_size is not None
        and context_count is not None
        and feature_attention_object_count is not None
    ):
        resolved_group_count = int(group_count or 1)
        estimated_items = (
            int(context_count)
            * int(feature_attention_object_count)
            * resolved_group_count
        )
        diagnostics["estimated_feature_attention_contexts"] = int(context_count)
        diagnostics["estimated_feature_attention_object_count"] = int(
            feature_attention_object_count
        )
        diagnostics["estimated_feature_attention_group_count"] = resolved_group_count
        diagnostics["estimated_feature_attention_independent_items"] = estimated_items
        diagnostics["estimated_feature_attention_max_batch_size"] = max_batch_size
        diagnostics["estimated_feature_attention_item_batches"] = int(
            math.ceil(estimated_items / max(1, max_batch_size))
        )
        diagnostics["estimated_feature_attention_basis"] = (
            "support-shape estimate; adapter profile events are authoritative "
            "for exact internal chunking"
        )
    return diagnostics


def _profile_episode_support(tag: str, episode: LineGraphEpisode) -> None:
    """Emit reusable support-pool shape metadata for profiling."""
    if not profile_events_enabled():
        return
    support = episode.support
    base_fields = {
        "benchmark": episode.benchmark,
        "case_id": episode.case_id,
        "split": episode.split.value,
        "support_type": type(support).__name__,
        "num_examples": int(support.num_examples),
    }
    if isinstance(support, DensePromptPool):
        profile_mark(
            tag,
            support.dense_features,
            support.position_mask,
            support.line_graph.edge_index,
            **base_fields,
            dense_shape=tuple(support.dense_features.shape),
            valid_contexts=int(support.position_mask.sum().item()),
            total_contexts=int(support.position_mask.numel()),
            line_nodes=int(support.line_graph.num_nodes),
            line_edges=int(support.line_graph.edge_index.shape[1]),
            graph_connectivity=support.line_graph.graph_connectivity,
            original_edges=int(support.original_edge_index.shape[1]),
        )
        return
    if isinstance(support, RawPromptPool):
        profile_mark(
            tag,
            support.position_mask,
            support.raw_graph.edge_index,
            support.line_graph.edge_index,
            **base_fields,
            valid_contexts=int(support.position_mask.sum().item()),
            total_contexts=int(support.position_mask.numel()),
            raw_nodes=int(support.raw_graph.num_nodes),
            raw_edges=int(support.raw_graph.edge_index.shape[1]),
            line_nodes=int(support.line_graph.num_nodes),
            line_edges=int(support.line_graph.edge_index.shape[1]),
            graph_connectivity=support.line_graph.graph_connectivity,
            num_groups=len(support.group_payloads),
        )


def profile_episode_support(tag: str, episode: LineGraphEpisode) -> None:
    """Emit support-pool shape metadata for trainer and held-out diagnostics."""
    _profile_episode_support(tag, episode)


class LineGraphTrainer:
    """Train one shared line-graph model over many cached benchmark cases."""

    def __init__(
        self,
        model: nn.Module,
        config: LineGraphTrainerConfig,
        *,
        device: str | torch.device,
        predict_fn: LineGraphPredictFn | None = None,
        tracker: RunTracker | None = None,
    ) -> None:
        if (
            isinstance(config.early_stopping_min_delta, bool)
            or not isinstance(config.early_stopping_min_delta, Real)
            or not math.isfinite(float(config.early_stopping_min_delta))
            or float(config.early_stopping_min_delta) < 0.0
        ):
            raise ValueError(
                "early_stopping_min_delta must be finite and non-negative."
            )
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.predict_fn = predict_fn or predict_support_logits
        self.tracker = tracker or DisabledTracker()
        self.model.to(self.device)

    def _should_log_telemetry(self, step: int, *, should_eval: bool) -> bool:
        if should_eval or step == 1:
            return True
        return (
            self.config.telemetry_every_steps > 0
            and step % self.config.telemetry_every_steps == 0
        )

    def _episode_logits(self, episode: LineGraphEpisode) -> Tensor:
        return self.predict_fn(
            self.model,
            episode,
            support_reduce=self.config.support_reduce,
        )

    def _episode_labels(self, episode: LineGraphEpisode) -> Tensor:
        support = episode.support
        if isinstance(support, DensePromptPool):
            node_labels = support.node_labels
        elif isinstance(support, RawPromptPool):
            node_labels = support.node_labels
        else:
            raise TypeError(
                "Unsupported support pool type for supervised training: "
                f"{type(support).__name__}."
            )
        if node_labels is None:
            raise ValueError(f"Case {episode.case_id!r} does not provide node labels.")
        return node_labels.to(device=self.device, dtype=torch.float32)

    def _positive_class_weight(self, labels: Tensor) -> float:
        """Return the positive-class weight used for weighted BCE diagnostics."""
        n_pos = float(labels.sum().item())
        n_total = float(labels.numel())
        n_neg = max(n_total - n_pos, 0.0)
        return max(
            self.config.positive_weight_floor,
            n_neg / max(n_pos, 1.0),
        )

    def _compute_episode_loss(
        self,
        episode: LineGraphEpisode,
    ) -> tuple[Tensor, dict[str, float]]:
        profile_mark(
            "line_graph train episode loss start",
            self.model,
            benchmark=episode.benchmark,
            case_id=episode.case_id,
            split=episode.split.value,
            support_type=type(episode.support).__name__,
        )
        logits = self._episode_logits(episode)
        _ensure_finite_tensor(logits, context=f"train logits case={episode.case_id}")
        profile_mark(
            "line_graph train episode logits",
            logits,
            benchmark=episode.benchmark,
            case_id=episode.case_id,
            num_logits=int(logits.numel()),
        )
        labels = self._episode_labels(episode)
        if profile_events_enabled():
            profile_mark(
                "line_graph train episode labels",
                labels,
                benchmark=episode.benchmark,
                case_id=episode.case_id,
                num_labels=int(labels.numel()),
                positives=float(labels.detach().sum().item()),
            )
        pos_weight = self._positive_class_weight(labels)
        loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=torch.tensor(pos_weight, device=self.device, dtype=logits.dtype),
        )
        _ensure_finite_tensor(loss.reshape(1), context=f"train loss case={episode.case_id}")
        profile_mark(
            "line_graph train episode loss value",
            loss,
            benchmark=episode.benchmark,
            case_id=episode.case_id,
            pos_weight=float(pos_weight),
        )
        scores = logits.detach()
        edge_metrics = compute_edge_metrics(scores, labels)
        metrics = {
            "bce": float(loss.detach().item()),
            "auroc": float(edge_metrics.auroc) if edge_metrics.auroc is not None else 0.5,
            "auprc": (
                float(edge_metrics.auprc)
                if edge_metrics.auprc is not None
                else float(labels.mean().item())
            ),
            "f1": float(edge_metrics.f1),
        }
        _ensure_finite_metrics(metrics, context=f"train metrics case={episode.case_id}")
        return loss, metrics

    def _validate_case(
        self,
        case_id: str,
        store: FeatureBankCaseStore,
        *,
        validation_fns: Mapping[str, LineGraphValidationFn] | None = None,
        step: int = 0,
        case_index: int = 0,
        case_count: int = 0,
        validation_case_progress_callback: Callable[[ValidationCaseSnapshot], None] | None = None,
    ) -> tuple[dict[str, float], float, float, float, dict[str, object]]:
        """Validate one case and release support tensors when the helper returns."""
        current_stage = "setup"
        support_diagnostics: dict[str, object] = {}
        stage_diagnostics: dict[str, object] = {}

        def emit_case_progress(
            phase: str,
            *,
            metrics: Mapping[str, float] | None = None,
            diagnostics: Mapping[str, object] | None = None,
        ) -> None:
            if validation_case_progress_callback is None:
                return
            validation_case_progress_callback(
                ValidationCaseSnapshot(
                    step=int(step),
                    case_id=case_id,
                    case_index=int(case_index),
                    case_count=int(case_count),
                    phase=phase,
                    metrics={
                        str(key): float(value)
                        for key, value in (metrics or {}).items()
                        if isinstance(value, (int, float))
                    },
                    diagnostics=dict(diagnostics or {}),
                )
            )

        support_top_k = resolve_dense_top_k_for_alignment(
            feature_alignment_spec=self.config.feature_alignment_spec,
            top_k=self.config.top_k,
        )
        support_kwargs = {}
        support_scope = "support_example_limit"
        if (
            self.config.validation_interpbench_example_count is not None
            and getattr(getattr(store, "manifest", None), "benchmark", None)
            == "interpbench"
        ):
            support_kwargs["interpbench_eval_example_count"] = (
                self.config.validation_interpbench_example_count
            )
            support_scope = "sampled_eval"
        elif self.config.support_example_limit is not None:
            support_kwargs["support_example_limit"] = self.config.support_example_limit
        if not self.config.materialize_complete_dag:
            support_kwargs["materialize_complete_dag"] = False
        start_diagnostics = {
            "stage": current_stage,
            "store_type": type(store).__name__,
            "store_benchmark": getattr(getattr(store, "manifest", None), "benchmark", None),
            "support_top_k": support_top_k,
            "support_scope": support_scope,
            "support_kwargs": dict(support_kwargs),
        }
        emit_case_progress("start", diagnostics=start_diagnostics)
        reset_cuda_peak_memory_stats(self.model)
        load_start = time.perf_counter()
        try:
            current_stage = "load_support"
            with profiled_stage(
                f"line_graph validate load_support case={case_id}",
                self.model,
            ):
                episode = store.load_support_episode(
                    LineGraphSplit.VAL,
                    alignment_spec=self.config.feature_alignment_spec,
                    top_k=support_top_k,
                    device=self.device,
                    graph_connectivity=self.config.graph_connectivity,
                    **support_kwargs,
                )
            _profile_episode_support(
                "line_graph validate support episode",
                episode,
            )
            support_load_s = time.perf_counter() - load_start
            support_diagnostics = _episode_support_diagnostics(episode)
            load_diagnostics = {
                **start_diagnostics,
                **support_diagnostics,
                "stage": current_stage,
                "support_load_s": support_load_s,
                **_telemetry_diagnostics(self.model),
            }
            stage_diagnostics["load"] = load_diagnostics
            emit_case_progress(
                "load_end",
                metrics={"support_load_s": support_load_s},
                diagnostics=load_diagnostics,
            )

            reset_cuda_peak_memory_stats(self.model)
            current_stage = "predict"
            predict_start_diagnostics = {
                **support_diagnostics,
                **_validation_predict_plan_diagnostics(
                    self.model,
                    support_diagnostics,
                ),
                "stage": current_stage,
                **_telemetry_diagnostics(self.model),
            }
            stage_diagnostics["predict_start"] = predict_start_diagnostics
            emit_case_progress(
                "predict_start",
                diagnostics=predict_start_diagnostics,
            )
            predict_start = time.perf_counter()
            with profiled_stage(
                f"line_graph validate predict case={case_id}",
                self.model,
                episode.support,
            ):
                logits = self._episode_logits(episode)
                _ensure_finite_tensor(logits, context=f"val logits case={case_id}")
                profile_mark(
                    "line_graph validate logits",
                    logits,
                    benchmark=episode.benchmark,
                    case_id=episode.case_id,
                    num_logits=int(logits.numel()),
                )
                labels = self._episode_labels(episode)
                if profile_events_enabled():
                    profile_mark(
                        "line_graph validate labels",
                        labels,
                        benchmark=episode.benchmark,
                        case_id=episode.case_id,
                        num_labels=int(labels.numel()),
                        positives=float(labels.detach().sum().item()),
                    )
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                weighted_loss = F.binary_cross_entropy_with_logits(
                    logits,
                    labels,
                    pos_weight=torch.tensor(
                        self._positive_class_weight(labels),
                        device=self.device,
                        dtype=logits.dtype,
                    ),
                )
                _ensure_finite_tensor(loss.reshape(1), context=f"val loss case={case_id}")
                _ensure_finite_tensor(
                    weighted_loss.reshape(1),
                    context=f"val weighted loss case={case_id}",
                )
                profile_mark(
                    "line_graph validate losses",
                    loss,
                    weighted_loss,
                    benchmark=episode.benchmark,
                    case_id=episode.case_id,
                )
                edge_metrics = compute_edge_metrics(logits, labels)
            predict_s = time.perf_counter() - predict_start
            metrics = {
                "val_bce": float(loss.item()),
                "bce": float(loss.item()),
                "val_bce_weighted": float(weighted_loss.item()),
                "auroc": (
                    float(edge_metrics.auroc) if edge_metrics.auroc is not None else 0.5
                ),
                "val_auroc": (
                    float(edge_metrics.auroc) if edge_metrics.auroc is not None else 0.5
                ),
                "auprc": (
                    float(edge_metrics.auprc)
                    if edge_metrics.auprc is not None
                    else float(labels.mean().item())
                ),
                "val_auprc": (
                    float(edge_metrics.auprc)
                    if edge_metrics.auprc is not None
                    else float(labels.mean().item())
                ),
                "f1": float(edge_metrics.f1),
                "val_f1": float(edge_metrics.f1),
            }
            predict_diagnostics = {
                **support_diagnostics,
                "stage": current_stage,
                "predict_s": predict_s,
                "num_logits": int(logits.numel()),
                "num_labels": int(labels.numel()),
                "positive_labels": float(labels.detach().sum().item()),
                **_evaluation_context_batch_diagnostics(self.model),
                **_telemetry_diagnostics(self.model),
            }
            stage_diagnostics["predict"] = predict_diagnostics
            emit_case_progress(
                "predict_end",
                metrics={**metrics, "predict_s": predict_s},
                diagnostics=predict_diagnostics,
            )

            behavior_s = 0.0
            if validation_fns is not None and case_id in validation_fns:
                reset_cuda_peak_memory_stats(self.model)
                validation_fn = validation_fns[case_id]
                behavior_start = time.perf_counter()
                current_stage = "behavior"
                with profiled_stage(
                    f"line_graph validate behavior case={case_id}",
                    self.model,
                    logits,
                ):
                    behavior_metrics = validation_fn(logits.detach())
                behavior_s = time.perf_counter() - behavior_start
                for key, value in behavior_metrics.items():
                    metrics[str(key)] = float(value)
                behavior_diagnostics = {
                    **support_diagnostics,
                    "stage": current_stage,
                    "behavior_s": behavior_s,
                    **_telemetry_diagnostics(self.model),
                }
                stage_diagnostics["behavior"] = behavior_diagnostics
                emit_case_progress(
                    "behavior_end",
                    metrics={
                        str(key): float(value)
                        for key, value in behavior_metrics.items()
                    }
                    | {"behavior_s": behavior_s},
                    diagnostics=behavior_diagnostics,
                )
            _ensure_finite_metrics(metrics, context=f"validation metrics case={case_id}")
            case_peak_diagnostics = _combine_case_peak_diagnostics(
                *(value for value in stage_diagnostics.values() if isinstance(value, Mapping))
            )
            case_diagnostics: dict[str, object] = {
                **support_diagnostics,
                **case_peak_diagnostics,
                "support_load_s": support_load_s,
                "predict_s": predict_s,
                "behavior_s": behavior_s,
                "stage_diagnostics": stage_diagnostics,
            }
            emit_case_progress(
                "end",
                metrics={
                    **metrics,
                    "support_load_s": support_load_s,
                    "predict_s": predict_s,
                    "behavior_s": behavior_s,
                },
                diagnostics=case_diagnostics,
            )
            return metrics, support_load_s, predict_s, behavior_s, case_diagnostics
        except Exception as exc:
            case_peak_diagnostics = _combine_case_peak_diagnostics(
                *(value for value in stage_diagnostics.values() if isinstance(value, Mapping))
            )
            exception_diagnostics = {
                **start_diagnostics,
                **support_diagnostics,
                **case_peak_diagnostics,
                "stage": current_stage,
                "stage_diagnostics": stage_diagnostics,
                "error_type": type(exc).__name__,
                "error": str(exc),
                **_telemetry_diagnostics(self.model),
            }
            emit_case_progress(
                "exception",
                diagnostics=exception_diagnostics,
            )
            raise

    def validate(
        self,
        val_stores: Mapping[str, FeatureBankCaseStore],
        *,
        validation_fns: Mapping[str, LineGraphValidationFn] | None = None,
        validation_group_ids: Mapping[str, str] | None = None,
        step: int = 0,
        validation_case_progress_callback: Callable[[ValidationCaseSnapshot], None] | None = None,
    ) -> dict[str, float]:
        """Run macro validation across the held-out per-case pools."""
        self.model.eval()
        case_metrics: list[dict[str, float]] = []
        case_metrics_by_group: dict[str, list[dict[str, float]]] = {}
        case_diagnostics: list[dict[str, object]] = []
        support_load_total_s = 0.0
        predict_total_s = 0.0
        behavior_total_s = 0.0
        callback_stats_before = _validation_fn_stats_snapshot(validation_fns)
        with torch.no_grad():
            sorted_stores = tuple(sorted(val_stores.items()))
            for case_offset, (case_id, store) in enumerate(sorted_stores):
                (
                    metrics,
                    support_load_s,
                    predict_s,
                    behavior_s,
                    diagnostics,
                ) = self._validate_case(
                    case_id,
                    store,
                    validation_fns=validation_fns,
                    step=step,
                    case_index=case_offset + 1,
                    case_count=len(sorted_stores),
                    validation_case_progress_callback=validation_case_progress_callback,
                )
                support_load_total_s += support_load_s
                predict_total_s += predict_s
                behavior_total_s += behavior_s
                case_metrics.append(metrics)
                case_diagnostics.append(diagnostics)
                group_id = (
                    str(validation_group_ids.get(case_id, case_id))
                    if validation_group_ids is not None
                    else case_id
                )
                case_metrics_by_group.setdefault(group_id, []).append(metrics)
        aggregated, group_metrics = _grouped_macro_average(case_metrics_by_group)
        aggregated["val_support_load_s"] = support_load_total_s
        aggregated["val_predict_s"] = predict_total_s
        aggregated["val_behavior_callback_wall_s"] = behavior_total_s
        aggregated["val_behavior_eval_s"] = behavior_total_s
        aggregated["val_group_count"] = float(len(group_metrics))
        if case_metrics:
            case_count = float(len(case_metrics))
            aggregated["val_support_load_mean_s"] = support_load_total_s / case_count
            aggregated["val_predict_mean_s"] = predict_total_s / case_count
            aggregated["val_behavior_callback_wall_mean_s"] = (
                behavior_total_s / case_count
            )
            aggregated["val_behavior_eval_mean_s"] = behavior_total_s / case_count
        for diagnostic_key, metric_key in (
            ("cuda_peak_alloc_gib_max", "val_case_peak_alloc_gib_max"),
            ("cuda_peak_reserved_gib_max", "val_case_peak_reserved_gib_max"),
            ("cuda_alloc_gib_max", "val_case_alloc_gib_max"),
            ("cuda_reserved_gib_max", "val_case_reserved_gib_max"),
            ("valid_contexts", "val_max_valid_contexts"),
            ("total_contexts", "val_max_total_contexts"),
            ("line_nodes", "val_max_line_nodes"),
            ("line_edges", "val_max_line_edges"),
            ("raw_nodes", "val_max_raw_nodes"),
            ("raw_edges", "val_max_raw_edges"),
            ("num_groups", "val_max_group_count"),
        ):
            values = [
                float(diagnostics[diagnostic_key])
                for diagnostics in case_diagnostics
                if isinstance(diagnostics.get(diagnostic_key), (int, float))
            ]
            if values:
                aggregated[metric_key] = max(values)
        selection_values = [
            value
            for metrics in group_metrics
            for value in [resolve_selection_metric_value(metrics, self.config.selection_metric)]
            if value is not None
        ]
        if selection_values:
            selection_std = _std(selection_values)
            aggregated["val_selection_metric_std"] = selection_std
            specific_key = (
                f"{self.config.selection_metric}_std"
                if self.config.selection_metric.startswith("val_")
                else f"val_{self.config.selection_metric}_std"
            )
            aggregated[specific_key] = selection_std
        callback_stats_after = _validation_fn_stats_snapshot(validation_fns)
        if callback_stats_before is not None and callback_stats_after is not None:
            callbacks_built = max(
                0.0,
                callback_stats_after.get("callbacks_built", 0.0)
                - callback_stats_before.get("callbacks_built", 0.0),
            )
            callback_build_s = max(
                0.0,
                callback_stats_after.get("callback_build_s", 0.0)
                - callback_stats_before.get("callback_build_s", 0.0),
            )
            aggregated["val_callbacks_built"] = callbacks_built
            aggregated["val_callback_build_s"] = callback_build_s
            behavior_eval_s = max(0.0, behavior_total_s - callback_build_s)
            aggregated["val_behavior_eval_s"] = behavior_eval_s
            if case_metrics:
                case_count = float(len(case_metrics))
                aggregated["val_callback_build_mean_s"] = callback_build_s / case_count
                aggregated["val_behavior_eval_mean_s"] = behavior_eval_s / case_count
        return aggregated

    def train(
        self,
        train_stores: Mapping[str, FeatureBankCaseStore],
        *,
        val_stores: Mapping[str, FeatureBankCaseStore] | None = None,
        validation_fns: Mapping[str, LineGraphValidationFn] | None = None,
        validation_group_ids: Mapping[str, str] | None = None,
        validation_progress_callback: Callable[[ValidationSnapshot], None] | None = None,
        validation_case_progress_callback: Callable[[ValidationCaseSnapshot], None] | None = None,
    ) -> LineGraphTrainResult:
        """Optimize the shared line-graph model over cached episodes."""
        if not train_stores:
            raise ValueError("LineGraphTrainer.train requires at least one training case.")
        optimizer = torch.optim.AdamW(
            build_line_graph_optimizer_param_groups(
                self.model,
                weight_decay=self.config.weight_decay,
            ),
            lr=self.config.learning_rate,
        )

        losses: list[float] = []
        train_history: list[TrainSnapshot] = []
        history: list[ValidationSnapshot] = []
        case_ids = tuple(sorted(train_stores))
        step_plan: list[tuple[str, ...]] = []
        plan_index = 0

        best_metric = (
            -math.inf if self.config.selection_higher_is_better else math.inf
        )
        best_step = 0
        best_state = _clone_state_dict(self.model)
        stale_evals = 0
        best_metrics: dict[str, float] = {}
        final_metrics: dict[str, float] = {}

        for step in range(1, self.config.max_steps + 1):
            if plan_index >= len(step_plan):
                step_plan = build_case_balanced_step_plan(
                    case_ids,
                    cases_per_step=self.config.cases_per_step,
                    cycles=1,
                    seed=self.config.seed + step,
                )
                plan_index = 0
            case_batch = step_plan[plan_index]
            plan_index += 1

            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            batch_loss_total = 0.0
            step_start = time.perf_counter()
            support_load_s = 0.0
            loss_s = 0.0
            backward_s = 0.0
            step_case_metrics: list[dict[str, float]] = []
            case_count = len(case_batch)
            for case_id in case_batch:
                reset_cuda_peak_memory_stats(self.model)
                load_start = time.perf_counter()
                with profiled_stage(
                    f"line_graph train load_support step={step} case={case_id}",
                    self.model,
                ):
                    support_top_k = resolve_dense_top_k_for_alignment(
                        feature_alignment_spec=self.config.feature_alignment_spec,
                        top_k=self.config.top_k,
                    )
                    episode = train_stores[case_id].load_support_episode(
                        LineGraphSplit.TRAIN,
                        alignment_spec=self.config.feature_alignment_spec,
                        top_k=support_top_k,
                        device=self.device,
                        graph_connectivity=self.config.graph_connectivity,
                        **(
                            {"materialize_complete_dag": False}
                            if not self.config.materialize_complete_dag
                            else {}
                        ),
                        **(
                            {"support_example_limit": self.config.support_example_limit}
                            if self.config.support_example_limit is not None
                            else {}
                        ),
                    )
                _profile_episode_support(
                    "line_graph train support episode",
                    episode,
                )
                support_load_s += time.perf_counter() - load_start
                anomaly_context = (
                    torch.autograd.detect_anomaly(check_nan=True)
                    if os.environ.get("MI_TORCH_ANOMALY", "").lower()
                    in {"1", "true", "yes", "on"}
                    else nullcontext()
                )
                with anomaly_context:
                    reset_cuda_peak_memory_stats(self.model)
                    loss_start = time.perf_counter()
                    with profiled_stage(
                        f"line_graph train loss step={step} case={case_id}",
                        self.model,
                        episode.support,
                    ):
                        case_loss, case_metrics = self._compute_episode_loss(episode)
                    loss_s += time.perf_counter() - loss_start
                    step_case_metrics.append(case_metrics)
                    batch_loss_total += float(case_loss.detach().item())
                    scaled_case_loss = case_loss / case_count
                    reset_cuda_peak_memory_stats(self.model)
                    backward_start = time.perf_counter()
                    with profiled_stage(
                        f"line_graph train backward step={step} case={case_id}",
                        self.model,
                        scaled_case_loss,
                    ):
                        scaled_case_loss.backward()
                backward_s += time.perf_counter() - backward_start
                del episode, case_loss, scaled_case_loss
            batch_loss_value = batch_loss_total / case_count
            batch_loss = torch.tensor(
                batch_loss_value,
                device=self.device,
                dtype=torch.float32,
            )
            _ensure_finite_tensor(batch_loss.reshape(1), context=f"train batch_loss step={step}")
            profile_mark(
                "line_graph train batch loss",
                batch_loss,
                step=step,
                case_batch=tuple(case_batch),
                cases_per_step=len(case_batch),
            )
            profile_mark(
                "line_graph train backward done",
                self.model,
                step=step,
                case_batch=tuple(case_batch),
            )
            optimizer_start = time.perf_counter()
            nonfinite_gradients = _nonfinite_gradient_summaries(self.model)
            if nonfinite_gradients:
                profile_mark(
                    "line_graph train nonfinite gradients",
                    self.model,
                    step=step,
                    case_batch=tuple(case_batch),
                    gradients=nonfinite_gradients[:16],
                )
                raise RuntimeError(
                    "Non-finite parameter gradients before clipping at training "
                    f"step {step}: {nonfinite_gradients[:4]}."
                )
            largest_gradients = _largest_gradient_summaries(self.model)
            reset_cuda_peak_memory_stats(self.model)
            with profiled_stage(f"line_graph train optimizer step={step}", self.model):
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )
                grad_norm_value = float(
                    grad_norm.item() if isinstance(grad_norm, Tensor) else grad_norm
                )
                if not math.isfinite(grad_norm_value):
                    profile_mark(
                        "line_graph train nonfinite gradient norm",
                        self.model,
                        step=step,
                        case_batch=tuple(case_batch),
                        grad_norm=grad_norm_value,
                        largest_gradients=largest_gradients,
                    )
                    raise RuntimeError(
                        "Gradient norm became non-finite at training "
                        f"step {step}: {grad_norm_value}. "
                        f"Largest finite gradients before clipping: {largest_gradients}."
                    )
                optimizer.step()
            profile_mark(
                "line_graph train optimizer done",
                self.model,
                step=step,
                grad_norm=grad_norm_value,
                case_batch=tuple(case_batch),
            )
            optimizer_s = time.perf_counter() - optimizer_start
            losses.append(batch_loss_value)
            macro_train_metrics = _macro_average(step_case_metrics)

            should_eval = (
                step == self.config.max_steps
                or (val_stores is not None and self.config.eval_every_steps > 0 and step % self.config.eval_every_steps == 0)
            )
            train_metrics = {
                "train/bce": batch_loss_value,
                "train/auroc": float(macro_train_metrics.get("auroc", 0.5)),
                "train/auprc": float(macro_train_metrics.get("auprc", 0.0)),
                "train/f1": float(macro_train_metrics.get("f1", 0.0)),
                "train/grad_norm": grad_norm_value,
                "train/lr": float(optimizer.param_groups[0]["lr"]),
                "train/case_count": float(len(case_batch)),
                "train/support_load_s": support_load_s,
                "train/loss_s": loss_s,
                "train/backward_s": backward_s,
                "train/optimizer_s": optimizer_s,
                "train/step_s": time.perf_counter() - step_start,
            }
            _ensure_finite_metrics(train_metrics, context=f"train step={step}")
            if self._should_log_telemetry(step, should_eval=should_eval):
                train_metrics.update(
                    {
                        f"system/{key}": value
                        for key, value in host_telemetry_snapshot().items()
                    }
                )
                train_metrics.update(
                    {
                        f"system/{key}": value
                        for key, value in cuda_telemetry_snapshot(self.model).items()
                    }
                )
            train_history.append(TrainSnapshot(step=step, metrics=dict(train_metrics)))
            self.tracker.log_metrics(train_metrics, step=step)
            if not should_eval or val_stores is None:
                continue

            validation_start = time.perf_counter()
            reset_cuda_peak_memory_stats(self.model)
            validate_kwargs: dict[str, object] = {
                "validation_fns": validation_fns,
                "validation_group_ids": validation_group_ids,
            }
            if validation_case_progress_callback is not None:
                validate_kwargs["step"] = step
                validate_kwargs["validation_case_progress_callback"] = (
                    validation_case_progress_callback
                )
            final_metrics = self.validate(
                val_stores,
                **validate_kwargs,
            )
            final_metrics = dict(final_metrics)
            final_metrics["val_runtime_s"] = time.perf_counter() - validation_start
            final_metrics["val_case_count"] = float(len(val_stores))
            if self._should_log_telemetry(step, should_eval=True):
                final_metrics.update(
                    {
                        f"system/{key}": value
                        for key, value in host_telemetry_snapshot().items()
                    }
                )
                final_metrics.update(
                    {
                        f"system/{key}": value
                        for key, value in cuda_telemetry_snapshot(self.model).items()
                    }
                )
            selection_metric = resolve_selection_metric_value(
                final_metrics,
                self.config.selection_metric,
            )
            if selection_metric is None:
                raise RuntimeError(
                    "Validation metrics did not contain the requested selection metric "
                    f"{self.config.selection_metric!r} at step {step}. "
                    "Refusing to fall back to val_bce because maintained train and HPO "
                    "selection metrics must remain explicit."
                )
            final_metrics["val_selection_metric_value"] = float(selection_metric)
            final_metrics["val_selection_metric_missing"] = 0.0
            final_metrics["val_selection_metric_fallback_to_bce"] = 0.0
            _ensure_finite_metrics(final_metrics, context=f"validation step={step}")
            snapshot = ValidationSnapshot(step=step, metrics=dict(final_metrics))
            history.append(snapshot)
            if validation_progress_callback is not None:
                validation_progress_callback(snapshot)
            improved = (
                selection_metric
                > best_metric + float(self.config.early_stopping_min_delta)
                if self.config.selection_higher_is_better
                else selection_metric
                < best_metric - float(self.config.early_stopping_min_delta)
            )
            self.tracker.log_metrics(
                {
                    f"val/{key[4:]}" if key.startswith("val_") else f"val/{key}": float(value)
                    for key, value in final_metrics.items()
                },
                step=step,
            )
            if improved:
                best_metric = selection_metric
                best_step = step
                best_state = _clone_state_dict(self.model)
                best_metrics = dict(final_metrics)
                stale_evals = 0
                self.tracker.log_metrics(
                    {
                        "best/step": float(best_step),
                        f"best/{self.config.selection_metric}": float(best_metric),
                    },
                    step=step,
                )
            else:
                stale_evals += 1

            metrics_str = " ".join(
                f"{name}={value:.4f}" for name, value in sorted(final_metrics.items())
            )
            status = "improved" if improved else f"stale={stale_evals}"
            print(
                "[line-graph-train] "
                f"step={step} train_bce={batch_loss_value:.4f} "
                f"{self.config.selection_metric}={selection_metric:.4f} "
                f"{status} {metrics_str}",
                flush=True,
            )

            if (
                self.config.patience_evals > 0
                and stale_evals >= self.config.patience_evals
            ):
                print(
                    "[line-graph-train] "
                    f"early_stop step={step} best_step={best_step} "
                    f"best_{self.config.selection_metric}={best_metric:.4f}",
                    flush=True,
                )
                break

        if val_stores is not None:
            self.model.load_state_dict(best_state)
        else:
            best_metric = float("nan")
            best_step = len(losses)
        final_loss = losses[-1] if losses else float("nan")
        return LineGraphTrainResult(
            losses=losses,
            train_history=train_history,
            validation_history=history,
            best_step=best_step,
            best_metric=float(best_metric),
            final_loss=final_loss,
            best_metrics=best_metrics,
            final_metrics=final_metrics,
        )


__all__ = [
    "LineGraphPredictFn",
    "LineGraphTrainResult",
    "LineGraphTrainer",
    "LineGraphTrainerConfig",
    "LineGraphValidationFn",
    "TrainSnapshot",
    "ValidationCaseSnapshot",
    "ValidationSnapshot",
    "predict_dense_support_logits",
]
