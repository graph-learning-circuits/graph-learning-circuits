from __future__ import annotations

import pytest

from mi.importance.pg_explainer.selection import (
    evaluate_grouped_recipe_selection,
    group_weighted_mean,
)


def test_group_weighted_mean_does_not_overweight_large_families():
    scores = {"a1": 0.0, "a2": 0.0, "b1": 1.0}
    groups = {"a1": "a", "a2": "a", "b1": "b"}

    assert group_weighted_mean(scores, groups, tuple(scores)) == pytest.approx(0.5)


def test_five_fold_selection_excludes_each_held_out_fold():
    case_ids = [f"case-{index}" for index in range(5)]
    folds = {case_id: index for index, case_id in enumerate(case_ids)}
    groups = {case_id: f"group-{index}" for index, case_id in enumerate(case_ids)}
    scores = {
        0: {
            "case-0": 0.0,
            "case-1": 0.8,
            "case-2": 0.8,
            "case-3": 0.8,
            "case-4": 0.8,
        },
        1: {
            "case-0": 1.0,
            "case-1": 0.1,
            "case-2": 0.1,
            "case-3": 0.1,
            "case-4": 0.1,
        },
    }
    densities = {
        0: {case_id: 0.4 for case_id in case_ids},
        1: {case_id: 0.2 for case_id in case_ids},
    }

    result = evaluate_grouped_recipe_selection(
        scores_by_config=scores,
        densities_by_config=densities,
        case_to_group=groups,
        fold_by_case=folds,
    )

    assert len(result.folds) == 5
    assert result.folds[0].selected_config_index == 0
    assert result.folds[0].held_out_group_weighted_auroc == pytest.approx(0.0)
    assert result.folds[0].held_out_group_weighted_density == pytest.approx(0.4)
    assert result.final_config_index == 0


def test_exact_auroc_tie_prefers_lower_observed_density():
    scores = {
        5: {"a": 0.5, "b": 0.5},
        2: {"a": 0.5, "b": 0.5},
    }
    result = evaluate_grouped_recipe_selection(
        scores_by_config=scores,
        densities_by_config={
            5: {"a": 0.2, "b": 0.2},
            2: {"a": 0.4, "b": 0.4},
        },
        case_to_group={"a": "ga", "b": "gb"},
        fold_by_case={"a": 0, "b": 1},
    )
    assert result.final_config_index == 5
    assert result.final_group_weighted_density == pytest.approx(0.2)


def test_exact_auroc_and_density_tie_prefers_lower_config_index():
    scores = {
        5: {"a": 0.5, "b": 0.5},
        2: {"a": 0.5, "b": 0.5},
    }
    densities = {
        5: {"a": 0.2, "b": 0.2},
        2: {"a": 0.2, "b": 0.2},
    }
    result = evaluate_grouped_recipe_selection(
        scores_by_config=scores,
        densities_by_config=densities,
        case_to_group={"a": "ga", "b": "gb"},
        fold_by_case={"a": 0, "b": 1},
    )
    assert result.final_config_index == 2


def test_split_structural_family_is_rejected():
    with pytest.raises(ValueError, match="remain within one fold"):
        evaluate_grouped_recipe_selection(
            scores_by_config={0: {"a": 0.1, "b": 0.2}},
            densities_by_config={0: {"a": 0.5, "b": 0.5}},
            case_to_group={"a": "same", "b": "same"},
            fold_by_case={"a": 0, "b": 1},
        )


def test_non_rectangular_score_matrix_is_rejected():
    with pytest.raises(ValueError, match="non-rectangular"):
        evaluate_grouped_recipe_selection(
            scores_by_config={
                0: {"a": 0.1, "b": 0.2},
                1: {"a": 0.3},
            },
            densities_by_config={
                0: {"a": 0.5, "b": 0.5},
                1: {"a": 0.5, "b": 0.5},
            },
            case_to_group={"a": "ga", "b": "gb"},
            fold_by_case={"a": 0, "b": 1},
        )


@pytest.mark.parametrize(
    ("scores", "densities", "message"),
    [
        (
            {0: {"a": 1.1, "b": 0.5}},
            {0: {"a": 0.2, "b": 0.2}},
            "AUROC",
        ),
        (
            {0: {"a": 0.6, "b": 0.5}},
            {0: {"a": -0.1, "b": 0.2}},
            "density",
        ),
    ],
)
def test_selection_rejects_metrics_outside_unit_interval(
    scores,
    densities,
    message,
):
    with pytest.raises(ValueError, match=message):
        evaluate_grouped_recipe_selection(
            scores_by_config=scores,
            densities_by_config=densities,
            case_to_group={"a": "ga", "b": "gb"},
            fold_by_case={"a": 0, "b": 1},
        )
