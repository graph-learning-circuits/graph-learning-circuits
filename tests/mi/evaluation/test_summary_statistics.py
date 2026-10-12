"""Test the case averages and seed standard deviations in the summary statistics."""

from __future__ import annotations

import math

import pytest

from mi.evaluation.summary_statistics import (
    boxplot_statistics,
    per_case_statistics,
    replicate_statistics,
)


@pytest.mark.parametrize("step_count", [1, 2])
def test_adjacent_floats_keep_ordered_quartiles_and_nonempty_whiskers(
    step_count: int,
) -> None:
    upper = 0.9486832980505138
    lower = upper
    for _ in range(step_count):
        lower = math.nextafter(lower, -math.inf)

    summary = boxplot_statistics([upper, lower])

    assert lower <= summary["q1"] <= summary["median"] <= summary["q3"] <= upper
    assert summary["iqr"] >= 0.0
    assert summary["whisker_low"] == lower
    assert summary["whisker_high"] == upper
    assert summary["outliers"] == []


def test_whiskers_stop_at_the_tukey_fences_and_outliers_are_reported() -> None:
    # q1 = 2, q3 = 4, iqr = 2, so the fences are -1 and 7.
    summary = boxplot_statistics([1.0, 2.0, 3.0, 4.0, 5.0, 20.0])

    assert summary["outliers"] == [20.0]
    assert summary["whisker_high"] == 5.0
    assert summary["max"] == 20.0
    assert summary["whisker_low"] == summary["min"] == 1.0


def test_whiskers_are_the_extremes_when_nothing_lies_outside_a_fence() -> None:
    summary = boxplot_statistics([0.80, 0.85, 0.90, 0.95])

    assert summary["outliers"] == []
    assert summary["whisker_low"] == summary["min"]
    assert summary["whisker_high"] == summary["max"]


def test_identical_values_give_a_zero_width_box_and_no_outliers() -> None:
    summary = boxplot_statistics([0.5, 0.5, 0.5])

    assert summary["iqr"] == 0.0
    assert summary["outliers"] == []
    assert summary["whisker_low"] == summary["whisker_high"] == 0.5


def test_a_single_value_is_its_own_median_and_quartiles() -> None:
    summary = boxplot_statistics([0.42])

    assert summary["median"] == summary["q1"] == summary["q3"] == 0.42
    assert summary["outliers"] == []


def test_seeds_are_averaged_within_a_case_before_the_summary() -> None:
    """Averaging in the other order would let a case count once per seed."""
    per_case = per_case_statistics({"3": [1.0, 0.0], "4": [0.5, 0.5], "8": [0.6, 0.4]})

    assert per_case["case_values"] == {"3": 0.5, "4": 0.5, "8": 0.5}
    assert per_case["case_count"] == 3
    # Every case averages to 0.5, so the spread across cases is zero even though
    # the values of the individual seeds range over the whole interval.
    assert per_case["median"] == 0.5
    assert per_case["iqr"] == 0.0
    assert per_case["min"] == per_case["max"] == 0.5


def test_per_case_statistics_records_the_seed_counts_it_averaged() -> None:
    per_case = per_case_statistics({"3": [0.9, 0.7, 0.8], "4": [0.6, 0.6]})

    assert per_case["seed_count_min"] == 2
    assert per_case["seed_count_max"] == 3


def test_per_case_statistics_reports_case_count_once() -> None:
    per_case = per_case_statistics({"3": [0.9], "4": [0.6]})

    assert per_case["case_count"] == 2
    assert "count" not in per_case


def test_per_case_statistics_rejects_no_cases_and_a_case_without_values() -> None:
    with pytest.raises(ValueError, match="at least one case"):
        per_case_statistics({})
    with pytest.raises(ValueError, match="no values to average"):
        per_case_statistics({"3": []})


def test_replicate_sd_is_computed_after_each_seeds_case_statistic() -> None:
    result = replicate_statistics({"a": [0.0, 0.9], "b": [0.3, 0.2], "c": [0.6, 0.1]})
    assert result["median"] == pytest.approx(0.35)
    sd = result["seed_statistic_sample_sd"]
    assert sd["median"] == pytest.approx(0.1 / math.sqrt(2))
    assert sd["min"] == pytest.approx(0.1 / math.sqrt(2))
    assert sd["max"] == pytest.approx(0.3 / math.sqrt(2))


def test_replicate_sd_requires_matched_replicates_and_preserves_unknown_sd() -> None:
    with pytest.raises(ValueError, match="same number of seeds"):
        replicate_statistics({"a": [0.0], "b": [0.1, 0.2]})
    result = replicate_statistics({"a": [0.0], "b": [0.1]})
    assert all(value is None for value in result["seed_statistic_sample_sd"].values())
