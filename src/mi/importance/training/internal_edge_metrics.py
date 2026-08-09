"""Edge diagnostics scored against the factorized labels used in training.

These are not InterpBench results and are not comparable to them.
InterpBench promotes the query, key, and value inputs of an attention head into
the head itself, while these diagnostics score each as its own edge, so the two
count different quantities.
They are reported only to select between models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np
import torch
from torch_geometric.data import Data as PyGData


class SupportsImportanceScores(Protocol):
    """Object with optional edge and node scores."""

    edge_importance: Optional[torch.Tensor]
    node_importance: Optional[torch.Tensor]


@dataclass
class MetricResult:
    """Scores for one set of predictions against one ground-truth mask.

    Precision, recall, F1, and accuracy are all taken at ``threshold``.
    ``auroc`` and ``auprc`` are threshold-free but need both classes present,
    and are ``None`` otherwise.
    """

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    accuracy: float = 0.0
    auroc: Optional[float] = None
    auprc: Optional[float] = None
    num_predicted: int = 0
    num_ground_truth: int = 0
    threshold: float = 0.5
    curve_data: Optional[Dict] = None

    def to_dict(self) -> Dict[str, float]:
        result = {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "num_predicted": float(self.num_predicted),
            "num_ground_truth": float(self.num_ground_truth),
        }
        if self.auroc is not None:
            result["auroc"] = self.auroc
        if self.auprc is not None:
            result["auprc"] = self.auprc
        return result


def compute_metrics(
    result: SupportsImportanceScores,
    ground_truth: Optional[torch.Tensor] = None,
    graph: Optional[PyGData] = None,
    threshold: float = 0.5,
    compute_curves: bool = False,
) -> Dict[str, MetricResult]:
    """Score whichever of edge and node importance ``result`` carries.

    The returned mapping holds only the keys that were scorable, so a result
    with neither kind of score yields an empty mapping rather than an error.
    """
    metrics = {}

    if result.edge_importance is not None:
        edge_gt = ground_truth
        if edge_gt is None and graph is not None and hasattr(graph, "y"):
            edge_gt = graph.y

        if edge_gt is not None:
            metrics["edge"] = compute_edge_metrics(
                result.edge_importance,
                edge_gt,
                threshold=threshold,
                compute_curves=compute_curves,
            )

    if result.node_importance is not None:
        node_gt = None
        if graph is not None and hasattr(graph, "node_labels"):
            node_gt = graph.node_labels

        if node_gt is not None:
            metrics["node"] = compute_node_metrics(
                result.node_importance,
                node_gt,
                threshold=threshold,
                compute_curves=compute_curves,
            )

    return metrics


def compute_edge_metrics(
    edge_scores: torch.Tensor,
    ground_truth: torch.Tensor,
    threshold: float = 0.5,
    compute_curves: bool = False,
) -> MetricResult:
    """Score edge predictions in ``[0, 1]`` against a binary circuit mask.

    Both tensors are flattened and moved onto one device first, so their
    shapes need only agree in total size.
    """
    with torch.no_grad():
        scores = edge_scores.detach().float()
        gt = ground_truth.detach().float()

        if scores.device != gt.device:
            scores = scores.to(gt.device)

        scores = scores.flatten()
        gt = gt.flatten()

        pred_binary = (scores > threshold).float()

        true_pos = (pred_binary * gt).sum().item()
        false_pos = (pred_binary * (1 - gt)).sum().item()
        false_neg = ((1 - pred_binary) * gt).sum().item()
        true_neg = ((1 - pred_binary) * (1 - gt)).sum().item()

        precision = true_pos / (true_pos + false_pos + 1e-8)
        recall = true_pos / (true_pos + false_neg + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        accuracy = (true_pos + true_neg) / (len(gt) + 1e-8)

        result = MetricResult(
            precision=precision,
            recall=recall,
            f1=f1,
            accuracy=accuracy,
            num_predicted=int(pred_binary.sum().item()),
            num_ground_truth=int(gt.sum().item()),
            threshold=threshold,
        )

        # Both curves are undefined unless both classes appear.
        if gt.sum() > 0 and gt.sum() < len(gt):
            scores_np = scores.cpu().numpy()
            gt_np = gt.cpu().numpy()

            result.auroc = _compute_auroc(scores_np, gt_np)
            result.auprc = _compute_auprc(scores_np, gt_np)

            if compute_curves:
                result.curve_data = _compute_curves(scores_np, gt_np)

        return result


def compute_node_metrics(
    node_scores: torch.Tensor,
    ground_truth: torch.Tensor,
    threshold: float = 0.5,
    compute_curves: bool = False,
) -> MetricResult:
    return compute_edge_metrics(
        node_scores,
        ground_truth,
        threshold=threshold,
        compute_curves=compute_curves,
    )


def compute_metrics_at_thresholds(
    scores: torch.Tensor,
    ground_truth: torch.Tensor,
    thresholds: Optional[List[float]] = None,
) -> Dict[str, List[float]]:
    """Sweep thresholds, scoring the predictions at each.

    The result holds four parallel lists, under ``thresholds``,
    ``precisions``, ``recalls``, and ``f1s``.
    """
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    precisions = []
    recalls = []
    f1s = []

    for t in thresholds:
        result = compute_edge_metrics(scores, ground_truth, threshold=t)
        precisions.append(result.precision)
        recalls.append(result.recall)
        f1s.append(result.f1)

    return {
        "thresholds": thresholds,
        "precisions": precisions,
        "recalls": recalls,
        "f1s": f1s,
    }


def find_optimal_threshold(
    scores: torch.Tensor,
    ground_truth: torch.Tensor,
    metric: str = "f1",
    num_thresholds: int = 100,
) -> Tuple[float, float]:
    """Return the ``(threshold, value)`` maximizing ``metric`` over a linear sweep.

    ``metric`` is one of ``"f1"``, ``"precision"``, or ``"recall"``.
    Selecting a threshold on the same data the metric is read from overstates
    that metric.
    """
    thresholds = np.linspace(0.01, 0.99, num_thresholds).tolist()
    results = compute_metrics_at_thresholds(scores, ground_truth, thresholds)

    if metric == "f1":
        values = results["f1s"]
    elif metric == "precision":
        values = results["precisions"]
    elif metric == "recall":
        values = results["recalls"]
    else:
        raise ValueError(f"Unknown metric: {metric}")

    best_idx = np.argmax(values)
    return thresholds[best_idx], values[best_idx]


def _compute_auroc(scores: np.ndarray, ground_truth: np.ndarray) -> float:
    """Return ROC AUC, or ``0.5`` when the ground truth holds a single class."""
    from sklearn.metrics import roc_auc_score

    if ground_truth.sum() == 0 or ground_truth.sum() == len(ground_truth):
        return 0.5
    return float(roc_auc_score(ground_truth, scores))


def _compute_auprc(scores: np.ndarray, ground_truth: np.ndarray) -> float:
    """Return the area under the precision-recall curve."""
    from sklearn.metrics import average_precision_score

    if ground_truth.sum() == 0:
        return 0.0
    return float(average_precision_score(ground_truth, scores))


def _compute_curves(
    scores: np.ndarray,
    ground_truth: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return ``fpr``, ``tpr``, ``precision``, ``recall``, and ``thresholds``.

    The curves are sampled at each distinct score, plus one point above the
    maximum where nothing is predicted positive.
    A ground truth with only one class has no curve, and yields an empty
    mapping.
    """
    sorted_indices = np.argsort(-scores)
    sorted_scores = scores[sorted_indices]

    n_pos = ground_truth.sum()
    n_neg = len(ground_truth) - n_pos

    if n_pos == 0 or n_neg == 0:
        return {}

    unique_scores = np.unique(sorted_scores)[::-1]
    thresholds = np.concatenate([[unique_scores[0] + 1e-6], unique_scores])

    tprs = []
    fprs = []
    precisions = []
    recalls = []

    for t in thresholds:
        pred = (scores > t).astype(float)
        tp = (pred * ground_truth).sum()
        fp = (pred * (1 - ground_truth)).sum()
        tpr = tp / (n_pos + 1e-8)
        fpr = fp / (n_neg + 1e-8)
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (n_pos + 1e-8)

        tprs.append(tpr)
        fprs.append(fpr)
        precisions.append(prec)
        recalls.append(rec)

    return {
        "fpr": np.array(fprs),
        "tpr": np.array(tprs),
        "precision": np.array(precisions),
        "recall": np.array(recalls),
        "thresholds": thresholds,
    }




def precision_recall_f1(
    scores: torch.Tensor,
    ground_truth: torch.Tensor,
    threshold: float = 0.5,
) -> Tuple[float, float, float]:
    result = compute_edge_metrics(scores, ground_truth, threshold)
    return result.precision, result.recall, result.f1


def auroc(scores: torch.Tensor, ground_truth: torch.Tensor) -> float:
    result = compute_edge_metrics(scores, ground_truth, compute_curves=False)
    return result.auroc if result.auroc is not None else 0.5


def evaluate_edge_pruning(
    log_alpha: torch.Tensor,
    gt_mask: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Score learned log_alpha mask parameters against a binary circuit mask.

    A sigmoid maps the log_alphas into gate values, and edges are then ranked
    by magnitude, following the MIB convention.
    ``signs`` is applied before that magnitude is taken, so a tensor of plus
    and minus ones leaves every metric unchanged.
    """
    scores = torch.sigmoid(log_alpha)

    if signs is not None:
        scores = scores * signs

    result = compute_edge_metrics(scores.abs(), gt_mask, compute_curves=False)

    return {
        "auroc": result.auroc if result.auroc is not None else 0.5,
        "auprc": result.auprc
        if result.auprc is not None
        else gt_mask.float().mean().item(),
        "f1": result.f1,
    }
