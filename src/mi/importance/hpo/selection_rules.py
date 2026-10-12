"""Select a hyperparameter setting by validation AUROC over groups of related cases."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)

DEFAULT_SELECTION_RULE = "fold_weighted_mean"

CaseScore = Mapping[str, object]


def case_scores(
    validation_case_results: Sequence[Mapping[str, object]],
    *,
    metric_name: str = OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
) -> list[dict[str, object]]:
    """Return one record per validation case with its fold, group, step, and AUROC."""
    return [
        {
            "case_id": str(item["case_id"]),
            "fold_index": int(item["fold_index"]),
            "group_id": str(item["validation_group_id"]),
            "step": int(item["step"]),
            "auroc": float(item["metrics"][metric_name]),
        }
        for item in validation_case_results
    ]


def fold_weighted_mean(cases: Sequence[CaseScore]) -> float:
    """Return the mean AUROC with equal weight for each group of related cases.

    The function averages the AUROC within each group of each fold, then
    averages the group means of all folds with equal weight.
    """
    if not cases:
        raise ValueError("Expected at least one case score.")
    groups_by_fold: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for case in cases:
        groups_by_fold[int(case["fold_index"])][str(case["group_id"])].append(
            float(case["auroc"])
        )
    weighted_total = 0.0
    total_weight = 0.0
    for groups in groups_by_fold.values():
        group_means = [statistics.fmean(values) for values in groups.values()]
        weighted_total += len(group_means) * statistics.fmean(group_means)
        total_weight += len(group_means)
    return weighted_total / total_weight


def select_configuration(
    scores_by_config: Mapping[int, Sequence[CaseScore]],
) -> tuple[int, float]:
    """Return the index and value of the highest ``fold_weighted_mean``.

    Ties go to the lower index.
    """
    if not scores_by_config:
        raise ValueError("Expected at least one hyperparameter setting.")
    ranked = sorted(
        (
            (-fold_weighted_mean(cases), int(config_idx))
            for config_idx, cases in scores_by_config.items()
        )
    )
    negated_value, config_idx = ranked[0]
    return config_idx, -negated_value
