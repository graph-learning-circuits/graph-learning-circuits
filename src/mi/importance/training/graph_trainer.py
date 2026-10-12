"""Train one graph learner across cases.

The model predicts the edge scores of a case from the features of its support examples.
Training goes through the cases in shuffled cycles, and each cycle visits every case once.
Validation measures how well the predicted scores recover the ground-truth circuit.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mi.data.feature_bank import build_case_balanced_step_plan
from mi.data.feature_bank_dataset import (
    FeatureBankCaseStore,
    FeatureBankEpisode,
    FeatureBankSplit,
    RawPromptPool,
)
from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    OfficialInterpBenchPromotedEdgeGroups,
    build_official_interpbench_promoted_edge_groups,
    promote_interpbench_logits_and_labels,
)
from mi.graphs.connectivity_controls import GRAPH_CONNECTIVITY_OBSERVED
from mi.graphs.raw_graph_artifact import RawGraphArtifact, raw_graph_artifact_hash
from mi.importance.feature_alignment import (
    FeatureAlignmentSpec,
)
from mi.importance.learned.backends.directed_graph_adapter import DirectedGraphConvCore
from mi.importance.training.selection_metrics import resolve_selection_metric_value
from mi.utils.memory import (
    cuda_telemetry_snapshot,
    host_telemetry_snapshot,
    reset_cuda_peak_memory_stats,
)


def select_interpbench_supervised_values(
    values: Tensor,
    labels: Tensor,
    groups: OfficialInterpBenchPromotedEdgeGroups,
    *,
    qkv_targets: str,
) -> tuple[Tensor, Tensor]:
    """Return the logits and labels used for supervision.

    With ``qkv_targets="pooled"``, the function applies InterpBench's head-promotion rule, which merges an attention head's query, key, and value edges.
    With ``qkv_targets="separate"``, it keeps each query, key, and value edge and drops the edges that InterpBench removes.
    """

    if qkv_targets == "pooled":
        return promote_interpbench_logits_and_labels(values, labels, groups)
    if qkv_targets == "separate":
        constituent_indices = tuple(
            index for indices in groups.constituent_edge_indices for index in indices
        )
        index = torch.tensor(
            constituent_indices,
            device=values.device,
            dtype=torch.long,
        )
        return values.index_select(0, index), labels.index_select(0, index)
    raise ValueError(f"Unsupported training_qkv_targets {qkv_targets!r}.")


def positive_class_weight(labels: Tensor, *, floor: float) -> float:
    """Return ``max(floor, negatives / max(positives, 1))`` as the positive class weight for binary cross-entropy."""

    if not math.isfinite(float(floor)) or float(floor) <= 0.0:
        raise ValueError("positive_weight_floor must be finite and positive.")
    n_pos = float(labels.sum().item())
    n_total = float(labels.numel())
    n_neg = max(n_total - n_pos, 0.0)
    return max(float(floor), n_neg / max(n_pos, 1.0))


def build_line_graph_optimizer_param_groups(
    model: nn.Module,
    *,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Return AdamW parameter groups that exclude the SMPNN residual scalars from weight decay.

    The residual scalars are the ``alpha1`` and ``alpha2`` parameters of each ``DirectedGraphConvCore``.
    All other parameters use ``weight_decay``.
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
    """Protocol for a function that predicts the edge logits of one episode."""

    def __call__(
        self,
        model: nn.Module,
        episode: FeatureBankEpisode,
        *,
        support_reduce: str,
    ) -> Tensor:
        """Return one logit per line graph node."""


class LineGraphValidationFn(Protocol):
    """Protocol for a callback that evaluates the edge scores of one case."""

    def __call__(self, edge_scores: Tensor) -> Mapping[str, float]:
        """Return evaluation metrics for the edge scores of one case."""


TRAINING_QKV_TARGETS_POOLED = "pooled"
TRAINING_QKV_TARGETS_SEPARATE = "separate"
TRAINING_QKV_TARGETS_CHOICES = (
    TRAINING_QKV_TARGETS_POOLED,
    TRAINING_QKV_TARGETS_SEPARATE,
)


@dataclass(frozen=True)
class LineGraphTrainerConfig:
    """Training settings for :class:`LineGraphTrainer`."""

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
    # "pooled" applies InterpBench's head-promotion rule to the training targets.
    # "separate" trains on each query, key, and value edge.
    # Validation always applies the head-promotion rule.
    training_qkv_targets: str = TRAINING_QKV_TARGETS_POOLED


@dataclass(frozen=True)
class ValidationSnapshot:
    """Validation metrics at one training step."""

    step: int
    metrics: dict[str, float]
    case_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    case_group_ids: dict[str, str] = field(default_factory=dict)


class _ValidationMetrics(dict[str, float]):
    """Averaged validation metrics with the per-case metrics and group IDs behind them."""

    def __init__(
        self,
        metrics: Mapping[str, float],
        *,
        case_metrics: Mapping[str, Mapping[str, float]],
        case_group_ids: Mapping[str, str],
    ) -> None:
        super().__init__((str(key), float(value)) for key, value in metrics.items())
        self.case_metrics = {
            str(case_id): {str(key): float(value) for key, value in values.items()}
            for case_id, values in case_metrics.items()
        }
        self.case_group_ids = {
            str(case_id): str(group_id) for case_id, group_id in case_group_ids.items()
        }


@dataclass(frozen=True)
class TrainSnapshot:
    """Per-step training metrics."""

    step: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class LineGraphTrainResult:
    """Training histories and metrics of one training run."""

    losses: list[float]
    train_history: list[TrainSnapshot]
    validation_history: list[ValidationSnapshot]
    best_step: int
    best_metric: float
    final_loss: float
    best_metrics: dict[str, float] = field(default_factory=dict)
    final_metrics: dict[str, float] = field(default_factory=dict)
    best_case_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    final_case_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    validation_case_group_ids: dict[str, str] = field(default_factory=dict)
    # Largest CUDA memory allocated and reserved at any point in the run, in GiB.
    peak_alloc_gib_max: float = 0.0
    peak_reserved_gib_max: float = 0.0


def predict_support_logits(
    model: nn.Module,
    episode: FeatureBankEpisode,
    *,
    support_reduce: str,
) -> Tensor:
    """Predict edge logits from an episode's support pool."""
    support = episode.support
    if not hasattr(model, "forward_prompt_pool"):
        raise TypeError(
            f"Model {type(model).__name__} does not define forward_prompt_pool()."
        )
    logits, _ = model.forward_prompt_pool(support, reduce=support_reduce)
    squeezed = logits.squeeze(-1)
    if squeezed.ndim != 1:
        raise ValueError(
            "Expected one logit per line graph node after squeezing, "
            f"got shape {tuple(squeezed.shape)}."
        )
    return squeezed


def _clone_state_dict(module: nn.Module) -> dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone() for key, value in module.state_dict().items()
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
    """Return the numeric values of the ``stats_snapshot`` of ``validation_fns``.

    Returns ``None`` if no snapshot is available and an empty dict if the snapshot has no numeric values.
    """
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


@torch.no_grad()
def _clip_grad_norm_l2_with_float64_fallback(
    parameters: Sequence[nn.Parameter],
    max_norm: float,
    *,
    largest_gradients: Sequence[Mapping[str, object]],
) -> tuple[float, bool]:
    """Clip the gradient norm, computing the L2 norm in float64 when the gradient dtype could overflow.

    The function calls :func:`torch.nn.utils.clip_grad_norm_` when an upper bound on the squared norm is at most a quarter of the largest finite value of the gradient dtype.
    Returns the total norm and whether the function used float64.
    """

    gradient_parameters = tuple(
        parameter for parameter in parameters if parameter.grad is not None
    )
    if not gradient_parameters:
        return 0.0, False

    total_numel = sum(int(parameter.grad.numel()) for parameter in gradient_parameters)
    max_abs = (
        float(largest_gradients[0].get("finite_max_abs") or 0.0)
        if largest_gradients
        else 0.0
    )
    finite_gradient_dtypes = {
        parameter.grad.dtype
        for parameter in gradient_parameters
        if parameter.grad.is_floating_point()
    }
    smallest_finite_max = min(
        float(torch.finfo(dtype).max) for dtype in finite_gradient_dtypes
    )
    # The factor of four leaves a margin for rounding errors in the sum.
    native_reduction_is_safe = (
        max_abs * max_abs * float(total_numel) <= smallest_finite_max / 4.0
    )
    if native_reduction_is_safe:
        native_norm = torch.nn.utils.clip_grad_norm_(
            gradient_parameters,
            max_norm,
        )
        return (
            float(
                native_norm.item() if isinstance(native_norm, Tensor) else native_norm
            ),
            False,
        )

    total_norm = 0.0
    for parameter in gradient_parameters:
        tensor_norm = torch.linalg.vector_norm(
            parameter.grad.detach(),
            ord=2,
            dtype=torch.float64,
        )
        total_norm = math.hypot(total_norm, float(tensor_norm.item()))
    clip_coefficient = min(float(max_norm) / (total_norm + 1.0e-6), 1.0)
    for parameter in gradient_parameters:
        parameter.grad.mul_(clip_coefficient)
    return total_norm, True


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


class LineGraphTrainer:
    """Train one graph learner across cases."""

    def __init__(
        self,
        model: nn.Module,
        config: LineGraphTrainerConfig,
        *,
        device: str | torch.device,
        predict_fn: LineGraphPredictFn | None = None,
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
        self._interpbench_promotion_groups: dict[
            str,
            OfficialInterpBenchPromotedEdgeGroups,
        ] = {}
        self.peak_alloc_gib_max = 0.0
        self.peak_reserved_gib_max = 0.0
        self.model.to(self.device)
        reset_cuda_peak_memory_stats(self.model)

    def _observe_cuda_peaks(self, cuda: Mapping[str, object]) -> None:
        """Update the run's CUDA peaks from one memory snapshot."""
        alloc = _max_metric_with_suffix(cuda, "/peak_alloc_gib")
        reserved = _max_metric_with_suffix(cuda, "/peak_reserved_gib")
        if alloc is not None:
            self.peak_alloc_gib_max = max(self.peak_alloc_gib_max, alloc)
        if reserved is not None:
            self.peak_reserved_gib_max = max(self.peak_reserved_gib_max, reserved)

    def _cuda_telemetry(self) -> dict[str, float]:
        """Return a CUDA memory snapshot and update the run peaks from it."""
        cuda = cuda_telemetry_snapshot(self.model)
        self._observe_cuda_peaks(cuda)
        return cuda

    def _should_log_telemetry(self, step: int, *, should_eval: bool) -> bool:
        if should_eval or step == 1:
            return True
        return (
            self.config.telemetry_every_steps > 0
            and step % self.config.telemetry_every_steps == 0
        )

    def _episode_logits(self, episode: FeatureBankEpisode) -> Tensor:
        return self.predict_fn(
            self.model,
            episode,
            support_reduce=self.config.support_reduce,
        )

    def _episode_labels(self, episode: FeatureBankEpisode) -> Tensor:
        support = episode.support
        if isinstance(support, RawPromptPool):
            node_labels = support.node_labels
        else:
            raise TypeError(
                "Unsupported support pool type for supervised training: "
                f"{type(support).__name__}."
            )
        if node_labels is None:
            raise ValueError(f"Case {episode.case_id!r} does not provide node labels.")
        return node_labels.to(device=self.device, dtype=torch.float32)

    def _interpbench_raw_graph(self, episode: FeatureBankEpisode) -> RawGraphArtifact:
        raw_graph = getattr(episode.support, "raw_graph", None)
        if not isinstance(raw_graph, RawGraphArtifact):
            raise ValueError(
                f"InterpBench case {episode.case_id!r} has no raw graph, which "
                "InterpBench's head-promotion rule requires."
            )
        return raw_graph

    def _interpbench_groups(
        self,
        episode: FeatureBankEpisode,
    ) -> OfficialInterpBenchPromotedEdgeGroups:
        raw_graph = self._interpbench_raw_graph(episode)
        structure_hash = raw_graph_artifact_hash(
            replace(raw_graph, ground_truth_mask=None)
        )
        groups = self._interpbench_promotion_groups.get(structure_hash)
        if groups is None:
            groups = build_official_interpbench_promoted_edge_groups(raw_graph)
            self._interpbench_promotion_groups[structure_hash] = groups
        return groups

    def _supervised_logits_and_labels(
        self,
        episode: FeatureBankEpisode,
        logits: Tensor,
        labels: Tensor,
        *,
        qkv_targets: str = TRAINING_QKV_TARGETS_POOLED,
    ) -> tuple[Tensor, Tensor, OfficialInterpBenchPromotedEdgeGroups | None]:
        """Return the logits and labels used for the loss, and the promoted edge groups.

        For InterpBench cases, the default applies InterpBench's head-promotion rule.
        With ``qkv_targets="separate"``, the function keeps each query, key, and value edge.
        For other benchmarks, the function returns the inputs unchanged and ``None``.
        """
        if str(episode.benchmark).lower() != "interpbench":
            return logits, labels, None
        if qkv_targets not in TRAINING_QKV_TARGETS_CHOICES:
            raise ValueError(
                "training_qkv_targets must be one of "
                f"{TRAINING_QKV_TARGETS_CHOICES}, got {qkv_targets!r}."
            )
        groups = self._interpbench_groups(episode)
        supervised_logits, supervised_labels = select_interpbench_supervised_values(
            logits,
            labels,
            groups,
            qkv_targets=qkv_targets,
        )
        return supervised_logits, supervised_labels, groups

    def _positive_class_weight(self, labels: Tensor) -> float:
        return positive_class_weight(
            labels,
            floor=self.config.positive_weight_floor,
        )

    def _compute_episode_loss(
        self,
        episode: FeatureBankEpisode,
    ) -> tuple[Tensor, dict[str, float]]:
        logits = self._episode_logits(episode)
        _ensure_finite_tensor(logits, context=f"train logits case={episode.case_id}")
        labels = self._episode_labels(episode)
        supervised_logits, supervised_labels, promotion_groups = (
            self._supervised_logits_and_labels(
                episode,
                logits,
                labels,
                qkv_targets=self.config.training_qkv_targets,
            )
        )
        pos_weight = self._positive_class_weight(supervised_labels)
        loss = F.binary_cross_entropy_with_logits(
            supervised_logits,
            supervised_labels,
            pos_weight=torch.tensor(
                pos_weight,
                device=self.device,
                dtype=supervised_logits.dtype,
            ),
        )
        _ensure_finite_tensor(
            loss.reshape(1), context=f"train loss case={episode.case_id}"
        )
        metrics = {
            "bce": float(loss.detach().item()),
            "supervised_edge_count": float(supervised_labels.numel()),
        }
        if promotion_groups is not None:
            metrics["raw_factorized_edge_count"] = float(logits.numel())
            metrics["official_dropped_edge_count"] = float(
                len(promotion_groups.dropped_edge_indices)
            )
        _ensure_finite_metrics(metrics, context=f"train metrics case={episode.case_id}")
        return loss, metrics

    def _validate_case(
        self,
        case_id: str,
        store: FeatureBankCaseStore,
        *,
        validation_fns: Mapping[str, LineGraphValidationFn] | None = None,
    ) -> tuple[dict[str, float], float, float, float]:
        """Return the validation metrics of one case and its load, prediction, and evaluation times."""
        support_kwargs = {}
        if (
            self.config.validation_interpbench_example_count is not None
            and getattr(getattr(store, "manifest", None), "benchmark", None)
            == "interpbench"
        ):
            support_kwargs["interpbench_eval_example_count"] = (
                self.config.validation_interpbench_example_count
            )
        elif self.config.support_example_limit is not None:
            support_kwargs["support_example_limit"] = self.config.support_example_limit
        load_start = time.perf_counter()
        episode = store.load_support_episode(
            FeatureBankSplit.VAL,
            alignment_spec=self.config.feature_alignment_spec,
            device=self.device,
            graph_connectivity=self.config.graph_connectivity,
            **support_kwargs,
        )
        support_load_s = time.perf_counter() - load_start
        predict_start = time.perf_counter()
        logits = self._episode_logits(episode)
        _ensure_finite_tensor(logits, context=f"val logits case={case_id}")
        labels = self._episode_labels(episode)
        supervised_logits, supervised_labels, promotion_groups = (
            self._supervised_logits_and_labels(episode, logits, labels)
        )
        loss = F.binary_cross_entropy_with_logits(
            supervised_logits,
            supervised_labels,
        )
        weighted_loss = F.binary_cross_entropy_with_logits(
            supervised_logits,
            supervised_labels,
            pos_weight=torch.tensor(
                self._positive_class_weight(supervised_labels),
                device=self.device,
                dtype=supervised_logits.dtype,
            ),
        )
        _ensure_finite_tensor(loss.reshape(1), context=f"val loss case={case_id}")
        _ensure_finite_tensor(
            weighted_loss.reshape(1),
            context=f"val weighted loss case={case_id}",
        )
        predict_s = time.perf_counter() - predict_start
        metrics = {
            "val_bce": float(loss.item()),
            "bce": float(loss.item()),
            "val_bce_weighted": float(weighted_loss.item()),
            "supervised_edge_count": float(supervised_labels.numel()),
        }
        if promotion_groups is not None:
            metrics["raw_factorized_edge_count"] = float(logits.numel())
            metrics["official_dropped_edge_count"] = float(
                len(promotion_groups.dropped_edge_indices)
            )

        evaluation_s = 0.0
        is_interpbench = str(episode.benchmark).lower() == "interpbench"
        if is_interpbench and (validation_fns is None or case_id not in validation_fns):
            raise RuntimeError(
                "InterpBench validation requires an evaluation callback for case "
                f"{case_id!r}."
            )
        if validation_fns is not None and case_id in validation_fns:
            validation_fn = validation_fns[case_id]
            evaluation_start = time.perf_counter()
            evaluation_metrics = validation_fn(logits.detach())
            evaluation_s = time.perf_counter() - evaluation_start
            if is_interpbench:
                official_value = evaluation_metrics.get(
                    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
                )
                if official_value is None or not math.isfinite(float(official_value)):
                    raise RuntimeError(
                        "InterpBench evaluation callback for case "
                        f"{case_id!r} did not return a finite "
                        f"{OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC!r}."
                    )
            for key, value in evaluation_metrics.items():
                metrics[str(key)] = float(value)
        _ensure_finite_metrics(metrics, context=f"validation metrics case={case_id}")
        return (
            metrics,
            support_load_s,
            predict_s,
            evaluation_s,
        )

    def validate(
        self,
        val_stores: Mapping[str, FeatureBankCaseStore],
        *,
        validation_fns: Mapping[str, LineGraphValidationFn] | None = None,
        validation_group_ids: Mapping[str, str] | None = None,
    ) -> dict[str, float]:
        """Evaluate the model on the validation cases.

        Returns metrics averaged with equal weight per group of related cases.
        A case without an entry in ``validation_group_ids`` uses its case ID as its group ID.
        """
        self.model.eval()
        case_metrics: list[dict[str, float]] = []
        case_metrics_by_case: dict[str, dict[str, float]] = {}
        case_group_ids: dict[str, str] = {}
        case_metrics_by_group: dict[str, list[dict[str, float]]] = {}
        support_load_total_s = 0.0
        predict_total_s = 0.0
        evaluation_total_s = 0.0
        callback_stats_before = _validation_fn_stats_snapshot(validation_fns)
        with torch.no_grad():
            sorted_stores = tuple(sorted(val_stores.items()))
            for case_id, store in sorted_stores:
                (
                    metrics,
                    support_load_s,
                    predict_s,
                    evaluation_s,
                ) = self._validate_case(
                    case_id,
                    store,
                    validation_fns=validation_fns,
                )
                support_load_total_s += support_load_s
                predict_total_s += predict_s
                evaluation_total_s += evaluation_s
                case_metrics.append(metrics)
                case_metrics_by_case[case_id] = dict(metrics)
                group_id = (
                    str(validation_group_ids.get(case_id, case_id))
                    if validation_group_ids is not None
                    else case_id
                )
                case_group_ids[case_id] = group_id
                case_metrics_by_group.setdefault(group_id, []).append(metrics)
        aggregated, group_metrics = _grouped_macro_average(case_metrics_by_group)
        aggregated["val_support_load_s"] = support_load_total_s
        aggregated["val_predict_s"] = predict_total_s
        aggregated["val_official_evaluation_wall_s"] = evaluation_total_s
        aggregated["val_official_evaluation_s"] = evaluation_total_s
        aggregated["val_group_count"] = float(len(group_metrics))
        if case_metrics:
            case_count = float(len(case_metrics))
            aggregated["val_support_load_mean_s"] = support_load_total_s / case_count
            aggregated["val_predict_mean_s"] = predict_total_s / case_count
            aggregated["val_official_evaluation_wall_mean_s"] = (
                evaluation_total_s / case_count
            )
            aggregated["val_official_evaluation_mean_s"] = (
                evaluation_total_s / case_count
            )
        selection_values = [
            value
            for metrics in group_metrics
            for value in [
                resolve_selection_metric_value(metrics, self.config.selection_metric)
            ]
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
            official_evaluation_s = max(
                0.0,
                evaluation_total_s - callback_build_s,
            )
            aggregated["val_official_evaluation_s"] = official_evaluation_s
            if case_metrics:
                case_count = float(len(case_metrics))
                aggregated["val_callback_build_mean_s"] = callback_build_s / case_count
                aggregated["val_official_evaluation_mean_s"] = (
                    official_evaluation_s / case_count
                )
        return _ValidationMetrics(
            aggregated,
            case_metrics=case_metrics_by_case,
            case_group_ids=case_group_ids,
        )

    def train(
        self,
        train_stores: Mapping[str, FeatureBankCaseStore],
        *,
        val_stores: Mapping[str, FeatureBankCaseStore] | None = None,
        validation_fns: Mapping[str, LineGraphValidationFn] | None = None,
        validation_group_ids: Mapping[str, str] | None = None,
        select_validation_checkpoint: bool = True,
        validation_progress_callback: Callable[[ValidationSnapshot], None]
        | None = None,
    ) -> LineGraphTrainResult:
        """Train the model and return its training history and metrics.

        If ``val_stores`` is not ``None``, the method validates every ``eval_every_steps`` steps and at the last step.
        With ``select_validation_checkpoint``, it restores the weights from the last validation that improved the selection metric by more than ``early_stopping_min_delta``.
        It then also stops after ``patience_evals`` validations without improvement if ``patience_evals`` is positive.
        """
        if not train_stores:
            raise ValueError(
                "LineGraphTrainer.train requires at least one training case."
            )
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

        best_metric = -math.inf if self.config.selection_higher_is_better else math.inf
        best_step = 0
        best_state = _clone_state_dict(self.model)
        stale_evals = 0
        best_metrics: dict[str, float] = {}
        final_metrics: dict[str, float] = {}
        best_case_metrics: dict[str, dict[str, float]] = {}
        final_case_metrics: dict[str, dict[str, float]] = {}
        validation_case_group_ids: dict[str, str] = {}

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
                load_start = time.perf_counter()
                episode = train_stores[case_id].load_support_episode(
                    FeatureBankSplit.TRAIN,
                    alignment_spec=self.config.feature_alignment_spec,
                    device=self.device,
                    graph_connectivity=self.config.graph_connectivity,
                    **(
                        {"support_example_limit": self.config.support_example_limit}
                        if self.config.support_example_limit is not None
                        else {}
                    ),
                )
                support_load_s += time.perf_counter() - load_start
                anomaly_context = (
                    torch.autograd.detect_anomaly(check_nan=True)
                    if os.environ.get("MI_TORCH_ANOMALY", "").lower()
                    in {"1", "true", "yes", "on"}
                    else nullcontext()
                )
                with anomaly_context:
                    loss_start = time.perf_counter()
                    case_loss, case_metrics = self._compute_episode_loss(episode)
                    loss_s += time.perf_counter() - loss_start
                    step_case_metrics.append(case_metrics)
                    batch_loss_total += float(case_loss.detach().item())
                    scaled_case_loss = case_loss / case_count
                    backward_start = time.perf_counter()
                    scaled_case_loss.backward()
                backward_s += time.perf_counter() - backward_start
                del episode, case_loss, scaled_case_loss
            batch_loss_value = batch_loss_total / case_count
            batch_loss = torch.tensor(
                batch_loss_value,
                device=self.device,
                dtype=torch.float32,
            )
            _ensure_finite_tensor(
                batch_loss.reshape(1), context=f"train batch_loss step={step}"
            )
            optimizer_start = time.perf_counter()
            nonfinite_gradients = _nonfinite_gradient_summaries(self.model)
            if nonfinite_gradients:
                raise RuntimeError(
                    "Non-finite parameter gradients before clipping at training "
                    f"step {step}: {nonfinite_gradients[:4]}."
                )
            largest_gradients = _largest_gradient_summaries(self.model)
            grad_norm_value, used_float64_grad_norm = (
                _clip_grad_norm_l2_with_float64_fallback(
                    tuple(self.model.parameters()),
                    self.config.max_grad_norm,
                    largest_gradients=largest_gradients,
                )
            )
            if not math.isfinite(grad_norm_value):
                raise RuntimeError(
                    "Gradient norm became non-finite at training "
                    f"step {step}: {grad_norm_value}. "
                    f"Largest finite gradients before clipping: {largest_gradients}."
                )
            optimizer.step()
            optimizer_s = time.perf_counter() - optimizer_start
            losses.append(batch_loss_value)
            macro_train_metrics = _macro_average(step_case_metrics)

            should_eval = step == self.config.max_steps or (
                val_stores is not None
                and self.config.eval_every_steps > 0
                and step % self.config.eval_every_steps == 0
            )
            train_metrics = {
                "train/bce": batch_loss_value,
                "train/supervised_edge_count": float(
                    macro_train_metrics.get("supervised_edge_count", 0.0)
                ),
                "train/grad_norm": grad_norm_value,
                "train/grad_norm_float64_fallback": float(used_float64_grad_norm),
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
                        for key, value in self._cuda_telemetry().items()
                    }
                )
            train_history.append(TrainSnapshot(step=step, metrics=dict(train_metrics)))
            if not should_eval or val_stores is None:
                continue

            validation_start = time.perf_counter()
            validation_result = self.validate(
                val_stores,
                validation_fns=validation_fns,
                validation_group_ids=validation_group_ids,
            )
            final_case_metrics = {
                str(case_id): {str(key): float(value) for key, value in metrics.items()}
                for case_id, metrics in getattr(
                    validation_result,
                    "case_metrics",
                    {},
                ).items()
            }
            validation_case_group_ids = {
                str(case_id): str(group_id)
                for case_id, group_id in getattr(
                    validation_result,
                    "case_group_ids",
                    {},
                ).items()
            }
            final_metrics = dict(validation_result)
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
                        for key, value in self._cuda_telemetry().items()
                    }
                )
            selection_metric = resolve_selection_metric_value(
                final_metrics,
                self.config.selection_metric,
            )
            if selection_metric is None:
                raise RuntimeError(
                    f"Validation metrics at step {step} do not contain the selection "
                    f"metric {self.config.selection_metric!r}."
                )
            final_metrics["val_selection_metric_value"] = float(selection_metric)
            final_metrics["val_selection_metric_missing"] = 0.0
            final_metrics["val_selection_metric_fallback_to_bce"] = 0.0
            _ensure_finite_metrics(final_metrics, context=f"validation step={step}")
            snapshot = ValidationSnapshot(
                step=step,
                metrics=dict(final_metrics),
                case_metrics={
                    case_id: dict(metrics)
                    for case_id, metrics in final_case_metrics.items()
                },
                case_group_ids=dict(validation_case_group_ids),
            )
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
            if improved or not select_validation_checkpoint:
                best_metric = selection_metric
                best_step = step
                if select_validation_checkpoint:
                    best_state = _clone_state_dict(self.model)
                best_metrics = dict(final_metrics)
                best_case_metrics = {
                    case_id: dict(metrics)
                    for case_id, metrics in final_case_metrics.items()
                }
                stale_evals = 0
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
                select_validation_checkpoint
                and self.config.patience_evals > 0
                and stale_evals >= self.config.patience_evals
            ):
                print(
                    "[line-graph-train] "
                    f"early_stop step={step} best_step={best_step} "
                    f"best_{self.config.selection_metric}={best_metric:.4f}",
                    flush=True,
                )
                break

        if val_stores is not None and select_validation_checkpoint:
            self.model.load_state_dict(best_state)
        elif val_stores is None:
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
            best_case_metrics=best_case_metrics,
            final_case_metrics=final_case_metrics,
            validation_case_group_ids=validation_case_group_ids,
            peak_alloc_gib_max=float(self.peak_alloc_gib_max),
            peak_reserved_gib_max=float(self.peak_reserved_gib_max),
        )
