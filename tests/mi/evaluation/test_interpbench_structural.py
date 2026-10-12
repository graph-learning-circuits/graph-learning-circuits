from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from mi.evaluation.interpbench_structural import (
    binary_sweep_curve,
    complete_ranking_curve,
    summarize_circuit_curve,
)
from mi.evaluation.official_mib_api import MIB_OFFICIAL_PERCENTAGES


def _points(coordinates: list[tuple[float, float]]) -> list[dict[str, object]]:
    return [
        {
            "fraction": fraction,
            "fpr": fpr,
            "tpr": tpr,
            "selected_raw_edge_indices": [index],
            "official_evaluation": {
                "edges": {
                    "true_positive_count": round(20 * tpr),
                    "false_positive_count": round(20 * fpr),
                }
            },
        }
        for index, (fraction, (fpr, tpr)) in enumerate(
            zip(MIB_OFFICIAL_PERCENTAGES, coordinates, strict=True)
        )
    ]


def test_areas_use_measured_interval_final_fpr_and_duplicate_points() -> None:
    points = _points([(0.2, 0.3), (0.4, 0.7)] + [(0.6, 0.9)] * 8)
    original = deepcopy(points)

    result = summarize_circuit_curve(points)

    assert result["trapezoidal_auroc"] == pytest.approx(13 / 30)
    assert result["average_precision"] == pytest.approx(61 / 110)
    assert result["final_fpr"] == 0.6
    assert result["prepared_indices"] == list(range(10))
    assert result["removed_indices"] == []
    assert points == original


def test_acdc_prepares_order_and_filter_without_dropping_duplicates() -> None:
    points = _points(
        [
            (0.4, 0.8),
            (0.2, 0.2),
            (0.4, 0.4),
            (0.6, 0.5),
            (0.4, 0.8),
            (0.1, 0.3),
            (0.2, 0.1),
            (0.8, 0.9),
            (0.7, 0.7),
            (0.9, 0.95),
        ]
    )

    result = summarize_circuit_curve(points, native_acdc=True)

    assert result["prepared_indices"] == [5, 2, 0, 4, 7, 9]
    assert result["removed_indices"] == [1, 3, 6, 8]
    assert result["trapezoidal_auroc"] == pytest.approx(0.5375 / 0.9)
    assert result["average_precision"] == pytest.approx(
        0.3 * 6 / 8 + 0.1 * 8 / 16 + 0.4 * 16 / 24 + 0.1 * 18 / 34 + 0.05 * 19 / 37
    )
    with pytest.raises(ValueError, match="nondecreasing"):
        summarize_circuit_curve(points)


def test_zero_final_fpr_retains_points_and_reports_undefined_areas() -> None:
    points = _points([(0.0, index / 10) for index in range(10)])

    result = summarize_circuit_curve(points)

    assert result["trapezoidal_auroc"] is None
    assert result["average_precision"] == pytest.approx(0.9)
    assert result["prepared_indices"] == list(range(10))


def test_perfect_first_circuit_receives_full_average_precision() -> None:
    points = _points([(0.0, 1.0)] + [(index / 10, 1.0) for index in range(1, 10)])
    assert summarize_circuit_curve(points)["average_precision"] == 1.0


def test_empty_first_circuit_and_duplicate_recall_add_no_precision() -> None:
    points = _points([(0.0, 0.0), (0.0, 0.5)] + [(0.1, 0.5)] * 8)
    assert summarize_circuit_curve(points)["average_precision"] == 0.5


def test_curve_requires_the_ten_budget_fractions() -> None:
    points = _points([(1.0, 1.0)] * 10)
    with pytest.raises(ValueError, match="ten MIB sparsity levels"):
        summarize_circuit_curve(points[:-1])
    points[0]["fraction"] = 0.0
    with pytest.raises(ValueError, match="ten MIB sparsity levels"):
        summarize_circuit_curve(points)


@pytest.mark.parametrize("rate", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_rates_are_rejected(rate: float) -> None:
    points = _points([(1.0, 1.0)] * 10)
    points[0]["fpr"] = rate
    with pytest.raises(ValueError, match="finite rates"):
        summarize_circuit_curve(points)


@pytest.mark.parametrize("scores", [[0, 0, 0, 0], [2, 1, 1, -1], [0.8, 0.2, 0.2, 0.1]])
def test_ranking_matches_all_binary_thresholds(scores):
    labels = np.array([1, 0, 1, 0])
    result = complete_ranking_curve(labels, scores)
    assert result["summary"]["trapezoidal_auroc"] == pytest.approx(
        roc_auc_score(labels, scores)
    )
    assert result["summary"]["average_precision"] == pytest.approx(
        average_precision_score(labels, scores)
    )
    for point in result["points"]:
        selected = (
            np.zeros(len(scores), dtype=bool)
            if point["threshold"] is None
            else np.asarray(scores) >= point["threshold"]
        )
        assert point["tpr"] == pytest.approx(selected[labels == 1].mean())
        assert point["fpr"] == pytest.approx(selected[labels == 0].mean())


def test_ranking_keeps_the_largest_threshold_circuit_within_the_ground_truth_size():
    labels = np.array([1, 0, 1, 0, 0])
    summary = complete_ranking_curve(labels, [3, 2, 1, 1, 0])["summary"]
    assert summary["precision_at_ground_truth_size"] == 0.5
    assert summary["recall_at_ground_truth_size"] == 0.5
    summary = complete_ranking_curve(labels, [0, 1, 1, 1, 0])["summary"]
    assert summary["precision_at_ground_truth_size"] == 0.0
    assert summary["recall_at_ground_truth_size"] == 0.0


def test_binary_sweep_handles_non_nested_memberships():
    def runs_from(points):
        return [
            {
                "official_evaluation": {
                    "edges": {
                        "true_positive_count": tp,
                        "false_positive_count": fp,
                        "false_negative_count": 2 - tp,
                        "true_negative_count": 2 - fp,
                    }
                }
            }
            for tp, fp in points
        ]

    result = binary_sweep_curve(runs_from([(1, 1), (2, 0), (1, 2), (2, 2)] * 4))
    assert result["summary"]["trapezoidal_auroc"] == 1
    assert result["summary"]["average_precision"] == 1
    assert result["summary"]["precision_at_ground_truth_size"] == 0.5
    assert result["summary"]["recall_at_ground_truth_size"] == 0.5
    result = binary_sweep_curve(runs_from([(0, 0)] * 4 + [(2, 2)] * 12))
    assert result["summary"]["precision_at_ground_truth_size"] == 0.0
    assert result["summary"]["recall_at_ground_truth_size"] == 0.0
