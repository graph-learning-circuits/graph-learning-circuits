"""Tests for the selection of a hyperparameter setting by validation AUROC."""

from __future__ import annotations

import math
import statistics

import pytest

from mi.importance.hpo.selection_rules import (
    case_scores,
    fold_weighted_mean,
    select_configuration,
)


def _case(case_id: str, fold: int, group: str, auroc: float) -> dict[str, object]:
    return {
        "case_id": case_id,
        "fold_index": fold,
        "group_id": group,
        "step": 500,
        "auroc": auroc,
    }


# Fold 0 has group "a" with two cases and group "b" with one case.
# Fold 1 has group "c" with two cases.
CASES = [
    _case("1", 0, "a", 0.6),
    _case("2", 0, "a", 0.8),
    _case("3", 0, "b", 1.0),
    _case("4", 1, "c", 0.4),
    _case("5", 1, "c", 0.5),
]


def test_fold_weighted_mean_averages_groups_within_folds_and_weights_folds_by_groups() -> (
    None
):
    # Fold 0 has group means 0.7 and 1.0, so its mean is 0.85 with weight 2.
    # Fold 1 has one group with mean 0.45 and weight 1.
    expected = (2 * 0.85 + 1 * 0.45) / 3
    assert math.isclose(fold_weighted_mean(CASES), expected)
    # The result equals the mean of the three group means.
    assert math.isclose(fold_weighted_mean(CASES), statistics.fmean([0.7, 1.0, 0.45]))


def test_fold_weighted_mean_differs_from_the_plain_mean_when_groups_are_uneven() -> (
    None
):
    assert not math.isclose(
        fold_weighted_mean(CASES),
        statistics.fmean(float(case["auroc"]) for case in CASES),
    )
    assert math.isclose(
        statistics.fmean(float(case["auroc"]) for case in CASES),
        statistics.fmean([0.6, 0.8, 1.0, 0.4, 0.5]),
    )


def test_selection_takes_the_highest_statistic_and_breaks_ties_on_the_lowest_index() -> (
    None
):
    low = [_case("1", 0, "a", 0.5)]
    high = [_case("1", 0, "a", 0.9)]
    assert select_configuration({7: low, 3: high, 12: high}) == (3, 0.9)
    assert select_configuration({12: high, 3: high}) == (3, 0.9)
    with pytest.raises(ValueError, match="at least one hyperparameter setting"):
        select_configuration({})


def test_case_scores_read_the_candidate_summary_records() -> None:
    results = [
        {
            "case_id": "42",
            "fold_index": 3,
            "validation_group_id": "42",
            "step": 750,
            "metrics": {
                "official_interpbench_promoted_edge_auroc": 0.75,
            },
        }
    ]

    assert case_scores(results) == [
        {"case_id": "42", "fold_index": 3, "group_id": "42", "step": 750, "auroc": 0.75}
    ]


def test_selection_refuses_an_empty_case_list() -> None:
    with pytest.raises(ValueError, match="at least one case score"):
        fold_weighted_mean([])
