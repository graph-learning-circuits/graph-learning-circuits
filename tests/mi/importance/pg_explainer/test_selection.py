from __future__ import annotations

import pytest

from mi.evaluation.structural_selection import PIPELINES, pipeline_metric
from mi.importance.pg_explainer.selection import (
    evaluate_grouped_recipe_selection,
    group_weighted_mean,
)


def _pipeline_scores(scores):
    return {
        index: {
            case: {pipeline_metric(*pipeline): value for pipeline in PIPELINES}
            for case, value in cases.items()
        }
        for index, cases in scores.items()
    }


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
        scores_by_config=_pipeline_scores(scores),
        densities_by_config=densities,
        case_to_group=groups,
        fold_by_case=folds,
    )

    assert len(result.folds) == 5
    assert result.folds[0].selected_config_index == 0
    assert result.folds[0].held_out_group_weighted_metric == pytest.approx(0.0)
    assert result.folds[0].held_out_group_weighted_density == pytest.approx(0.4)
    assert result.final_config_index == 0


def test_exact_auroc_tie_prefers_lower_observed_density():
    scores = {
        5: {"a": 0.5, "b": 0.5},
        2: {"a": 0.5, "b": 0.5},
    }
    result = evaluate_grouped_recipe_selection(
        scores_by_config=_pipeline_scores(scores),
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
        scores_by_config=_pipeline_scores(scores),
        densities_by_config=densities,
        case_to_group={"a": "ga", "b": "gb"},
        fold_by_case={"a": 0, "b": 1},
    )
    assert result.final_config_index == 2


def test_split_structural_family_is_rejected():
    with pytest.raises(ValueError, match="remain within one fold"):
        evaluate_grouped_recipe_selection(
            scores_by_config=_pipeline_scores({0: {"a": 0.1, "b": 0.2}}),
            densities_by_config={0: {"a": 0.5, "b": 0.5}},
            case_to_group={"a": "same", "b": "same"},
            fold_by_case={"a": 0, "b": 1},
        )


def test_non_rectangular_score_matrix_is_rejected():
    with pytest.raises(ValueError, match="different set of cases"):
        evaluate_grouped_recipe_selection(
            scores_by_config=_pipeline_scores(
                {
                    0: {"a": 0.1, "b": 0.2},
                    1: {"a": 0.3},
                }
            ),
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
            "invalid AUROC",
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
            scores_by_config=_pipeline_scores(scores),
            densities_by_config=densities,
            case_to_group={"a": "ga", "b": "gb"},
            fold_by_case={"a": 0, "b": 1},
        )


def test_pipeline_is_global_and_selected_without_the_held_out_fold():
    scores = {
        0: {
            "a": {pipeline_metric(*pipeline): 0.0 for pipeline in PIPELINES},
            "b": {pipeline_metric(*pipeline): 0.0 for pipeline in PIPELINES},
        }
    }
    scores[0]["a"][pipeline_metric("identity", "top_k")] = 0.9
    scores[0]["b"][pipeline_metric("identity", "top_k")] = 0.1
    scores[0]["a"][pipeline_metric("absolute", "greedy")] = 0.1
    scores[0]["b"][pipeline_metric("absolute", "greedy")] = 0.9
    result = evaluate_grouped_recipe_selection(
        scores_by_config=scores,
        densities_by_config={0: {"a": 0.5, "b": 0.5}},
        case_to_group={"a": "ga", "b": "gb"},
        fold_by_case={"a": 0, "b": 1},
    )
    assert (result.final_score_transform, result.final_sampler) == ("identity", "top_k")
    assert result.final_group_weighted_metric == pytest.approx(0.5)
    assert [
        (fold.selected_score_transform, fold.selected_sampler) for fold in result.folds
    ] == [("absolute", "greedy"), ("identity", "top_k")]
    assert [
        fold.held_out_group_weighted_metric for fold in result.folds
    ] == pytest.approx([0.1, 0.1])


def test_recipe_selection_compares_the_best_global_pipeline_per_configuration():
    scores = _pipeline_scores({0: {"a": 0.7, "b": 0.7}, 1: {"a": 0.4, "b": 0.4}})
    for case in ("a", "b"):
        scores[1][case][pipeline_metric("absolute", "greedy")] = 0.8
    result = evaluate_grouped_recipe_selection(
        scores_by_config=scores,
        densities_by_config={0: {"a": 0.1, "b": 0.1}, 1: {"a": 0.2, "b": 0.2}},
        case_to_group={"a": "ga", "b": "gb"},
        fold_by_case={"a": 0, "b": 1},
    )
    assert (
        result.final_config_index,
        result.final_score_transform,
        result.final_sampler,
    ) == (1, "absolute", "greedy")
    assert result.final_group_weighted_metric == pytest.approx(0.8)
