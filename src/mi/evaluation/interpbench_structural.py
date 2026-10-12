"""Compute edge ROC curves over the circuits at the ten MIB sparsity levels or over all circuits.

All circuits means the circuits above every score threshold of an edge ranking, or the
16 circuits of an ACDC or Subnetwork Probing sweep.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from functools import cache

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

from mi.evaluation.interpbench_pessimistic_auc import make_monotonically_increasing
from mi.evaluation.official_mib_api import (
    MIB_OFFICIAL_PERCENTAGES,
    _load_canonical_module,
)

EDGE_ROC_CURVES = ("sparsity-levels", "all-circuits")


def add_edge_roc_argument(parser: argparse.ArgumentParser) -> None:
    """Add the option that selects the circuits of the edge ROC curve."""
    parser.add_argument(
        "--edge-roc",
        choices=EDGE_ROC_CURVES,
        default=EDGE_ROC_CURVES[0],
        help="Build the edge ROC curve from the circuits at the ten MIB sparsity "
        "levels, or from the circuits above every score threshold and the 16 "
        "circuits of each ACDC or Subnetwork Probing sweep.",
    )


@cache
def _mib_integrator() -> Callable[[Sequence[float], Sequence[float]], float]:
    return _load_canonical_module(
        "MIB area_under_curve", "print_results.py"
    ).area_under_curve


def _prepared_indices(rates: np.ndarray, native_acdc: bool) -> list[int]:
    if not native_acdc:
        return list(range(len(rates)))
    fpr, tpr = rates.T
    retained_fpr, retained_tpr, _, _ = make_monotonically_increasing(fpr, tpr)
    retained = set(zip(retained_fpr, retained_tpr))
    return [
        int(index)
        for index in np.lexsort((tpr, fpr))
        if tuple(rates[index]) in retained
    ]


def circuit_precision(edges: Mapping[str, int]) -> float:
    """Return the precision of a circuit from its edge counts, or 0 for an empty circuit."""
    selected = edges["true_positive_count"] + edges["false_positive_count"]
    return edges["true_positive_count"] / selected if selected else 0.0


def summarize_circuit_curve(
    points: Sequence[Mapping[str, object]], *, native_acdc: bool = False
) -> dict[str, object]:
    """Return the AUROC and average precision of circuits at the ten MIB sparsity levels.

    The AUROC comes from MIB's ``area_under_curve``, which divides by the final FPR.
    The AUROC is None when the final FPR is 0.
    If ``native_acdc`` is True, the function first sorts and filters the points
    as InterpBench does for ACDC.
    """
    if [point.get("fraction") for point in points] != list(MIB_OFFICIAL_PERCENTAGES):
        raise ValueError("Expected circuits at the ten MIB sparsity levels in order.")
    rates = np.asarray([(point["fpr"], point["tpr"]) for point in points], dtype=float)
    if not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("Edge FPR and TPR must be finite rates in [0, 1].")
    prepared_indices = _prepared_indices(rates, native_acdc)
    prepared = rates[prepared_indices]
    if np.any(np.diff(prepared, axis=0) < 0):
        raise ValueError("Edge FPR and TPR must be nondecreasing.")
    fpr, tpr = prepared.T
    precisions = [
        circuit_precision(points[index]["official_evaluation"]["edges"])
        for index in prepared_indices
    ]
    average_precision = float(np.dot(np.diff(np.r_[0.0, tpr]), precisions))
    final_fpr = float(fpr[-1])
    trapezoidal_auroc = None
    if final_fpr > 0:
        trapezoidal_auroc = float(_mib_integrator()(fpr, tpr))
    return {
        "average_precision": average_precision,
        "trapezoidal_auroc": trapezoidal_auroc,
        "prepared_indices": prepared_indices,
        "removed_indices": [
            index for index in range(len(points)) if index not in prepared_indices
        ],
        "final_fpr": final_fpr,
    }


def _roc_areas(fpr, tpr):
    widths = np.diff(fpr)
    return {
        "trapezoidal_auroc": float(np.dot(widths, (tpr[:-1] + tpr[1:]) / 2)),
        "rectangular_auroc": float(np.dot(widths, tpr[:-1])),
    }


def complete_ranking_curve(labels, scores):
    """Return the ROC curve, AUROC, and average precision of a ranking of all edges.

    Edges with equal scores share one threshold.
    The summary also gives the precision and recall of the largest circuit above a
    threshold with at most as many edges as the ground-truth circuit, with precision
    0 for an empty circuit.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or set(labels) != {0, 1}:
        raise ValueError(
            "Expected one-dimensional labels and scores of equal length with both classes."
        )
    if not np.isfinite(scores).all():
        raise ValueError("Ranking scores must be finite.")
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    limit = int(labels.sum())
    selected = scores > np.sort(scores)[-limit - 1]
    true_positives = int(labels[selected].sum())
    return {
        "protocol": "complete_ranking_after_InterpBench_promotion",
        "budget_unit": "promoted_edge",
        "rounding": "score_threshold",
        "points": [
            {
                "fpr": float(x),
                "tpr": float(y),
                "threshold": float(threshold) if np.isfinite(threshold) else None,
            }
            for x, y, threshold in zip(fpr, tpr, thresholds, strict=True)
        ],
        "summary": {
            **_roc_areas(fpr, tpr),
            "average_precision": float(average_precision_score(labels, scores)),
            "precision_at_ground_truth_size": true_positives
            / max(int(selected.sum()), 1),
            "recall_at_ground_truth_size": true_positives / limit,
        },
    }


def _binary_point(run):
    edges = run["official_evaluation"]["edges"]
    tp, fp, fn, tn = (
        edges.get(name + "_count", len(edges.get(name, [])))
        for name in (
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
        )
    )
    if min(tp, fp, fn, tn) < 0 or tp + fn == 0 or fp + tn == 0:
        raise ValueError(
            "Expected nonnegative edge counts with positive and negative edges."
        )
    return (
        {
            "fpr": fp / (fp + tn),
            "tpr": tp / (tp + fn),
            "precision": tp / (tp + fp) if tp + fp else 1.0,
        },
        (tp + fn, fp + tn),
        tp + fp,
    )


def binary_sweep_curve(runs: Sequence[Mapping[str, object]]):
    """Return the ROC curve, AUROC, and average precision of the 16 circuits of an ACDC or Subnetwork Probing sweep.

    The edge counts follow InterpBench's head-promotion rule.
    The function filters the points as InterpBench does and adds the points
    (0, 0) and (1, 1).
    The summary also gives the precision and recall of the largest circuit with at
    most as many promoted edges as the ground-truth circuit.
    Ties go to the lower setting index.
    Both values are 0 if no nonempty circuit is small enough.
    """
    if len(runs) != 16:
        raise ValueError("Expected the 16 runs of an ACDC or Subnetwork Probing sweep.")
    points, universes, sizes = [], set(), []
    for run in runs:
        point, universe, size = _binary_point(run)
        points.append(point)
        universes.add(universe)
        sizes.append(size)
    if len(universes) != 1:
        raise ValueError(
            "Expected the same numbers of positive and negative edges in every circuit."
        )
    positives, negatives = universes.pop()
    index = max(
        (i for i, size in enumerate(sizes) if 0 < size <= positives),
        key=sizes.__getitem__,
        default=None,
    )
    largest = {"precision": 0.0, "tpr": 0.0} if index is None else points[index]
    retained_fpr, retained_tpr, _, _ = make_monotonically_increasing(
        [point["fpr"] for point in points], [point["tpr"] for point in points]
    )
    retained = set(zip(retained_fpr, retained_tpr))
    kept = [point for point in points if (point["fpr"], point["tpr"]) in retained]
    prepared = [
        {"fpr": 0.0, "tpr": 0.0, "precision": 1.0},
        *kept,
        {"fpr": 1.0, "tpr": 1.0, "precision": positives / (positives + negatives)},
    ]
    roc = sorted(prepared, key=lambda point: (point["fpr"], point["tpr"]))
    ap = sorted(
        prepared, key=lambda point: (point["tpr"], point["fpr"], -point["precision"])
    )
    return {
        "protocol": "sixteen_setting_InterpBench_binary_family",
        "budget_unit": "promoted_edge",
        "rounding": "producer_setting",
        "points": roc,
        "summary": {
            **_roc_areas(
                np.array([point["fpr"] for point in roc]),
                np.array([point["tpr"] for point in roc]),
            ),
            "average_precision": float(
                sum(
                    (right["tpr"] - left["tpr"]) * right["precision"]
                    for left, right in zip(ap, ap[1:])
                )
            ),
            "precision_at_ground_truth_size": largest["precision"],
            "recall_at_ground_truth_size": largest["tpr"],
        },
    }
