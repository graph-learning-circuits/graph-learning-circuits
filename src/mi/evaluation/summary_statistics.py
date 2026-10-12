"""Compute summary statistics over cases and seeds for the result tables."""

import statistics
from collections.abc import Mapping, Sequence

from matplotlib.cbook import boxplot_stats


def boxplot_statistics(values: Sequence[float]) -> dict[str, object]:
    """Return the mean, quartiles, Tukey whiskers, outliers, and extremes of a sample."""
    if not len(values):
        raise ValueError("Expected a nonempty sample.")
    result = boxplot_stats(values)[0]
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": float(result["med"]),
        **{name: float(result[name]) for name in ("q1", "q3", "iqr")},
        "min": float(min(values)),
        "max": float(max(values)),
        "whisker_low": float(result["whislo"]),
        "whisker_high": float(result["whishi"]),
        "outliers": sorted(result["fliers"].tolist()),
    }


def per_case_statistics(
    values_by_case: Mapping[str, Sequence[float]],
) -> dict[str, object]:
    """Average seeds within each case, then summarize the case averages."""
    if not values_by_case:
        raise ValueError("Expected at least one case.")
    if any(not len(values) for values in values_by_case.values()):
        raise ValueError("A case has no values to average.")
    case_values = {
        str(case): statistics.fmean(values_by_case[case])
        for case in sorted(values_by_case)
    }
    summary = boxplot_statistics(list(case_values.values()))
    summary.pop("count")
    return {
        "case_count": len(case_values),
        "seed_count_min": min(map(len, values_by_case.values())),
        "seed_count_max": max(map(len, values_by_case.values())),
        "case_values": case_values,
        **summary,
    }


def replicate_statistics(
    values_by_case: Mapping[str, Sequence[float]],
) -> dict[str, object]:
    """Return ``per_case_statistics`` with standard deviations over seeds.

    For each seed, the function computes the mean, median, quartiles, minimum, and
    maximum across cases. It reports the sample standard deviation of each of these
    statistics across seeds.
    """
    summary = per_case_statistics(values_by_case)
    if summary["seed_count_min"] != summary["seed_count_max"]:
        raise ValueError("Every case must have the same number of seeds.")
    by_seed = [boxplot_statistics(values) for values in zip(*values_by_case.values())]
    summary["seed_statistic_sample_sd"] = {
        name: statistics.stdev(row[name] for row in by_seed)
        if len(by_seed) > 1
        else None
        for name in ("mean", "median", "q1", "q3", "min", "max")
    }
    return summary
