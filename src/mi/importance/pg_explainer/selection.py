"""Grouped recipe-selection analysis over completed target-local fits."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Mapping, Sequence


@dataclass(frozen=True)
class FoldRecipeSelection:
    """Configuration selected without one fold and evaluated on that fold."""

    fold_index: int
    selected_config_index: int
    training_group_weighted_auroc: float
    training_group_weighted_density: float
    held_out_group_weighted_auroc: float
    held_out_group_weighted_density: float
    num_training_cases: int
    num_held_out_cases: int
    num_training_groups: int
    num_held_out_groups: int


@dataclass(frozen=True)
class GroupedRecipeSelection:
    """Outer-fold stability results and the final all-development recipe."""

    folds: tuple[FoldRecipeSelection, ...]
    final_config_index: int
    final_group_weighted_auroc: float
    final_group_weighted_density: float


def group_weighted_mean(
    case_scores: Mapping[str, float],
    case_to_group: Mapping[str, str],
    case_ids: Sequence[str],
) -> float:
    """Average cases within each structural family, then weight families equally."""
    if not case_ids:
        raise ValueError("case_ids must not be empty.")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("case_ids must not contain duplicates.")
    grouped: dict[str, list[float]] = {}
    for case_id in case_ids:
        if case_id not in case_scores:
            raise ValueError(f"missing score for case {case_id!r}.")
        if case_id not in case_to_group:
            raise ValueError(f"missing group for case {case_id!r}.")
        score = float(case_scores[case_id])
        if not isfinite(score):
            raise ValueError(f"score for case {case_id!r} is non-finite.")
        group_id = case_to_group[case_id]
        if not group_id:
            raise ValueError(f"group for case {case_id!r} is empty.")
        grouped.setdefault(group_id, []).append(score)

    group_means = [
        fsum(group_scores) / len(group_scores)
        for _, group_scores in sorted(grouped.items())
    ]
    return fsum(group_means) / len(group_means)


def _validate_metric_matrix(
    *,
    name: str,
    values_by_config: Mapping[int, Mapping[str, float]],
    minimum: float,
    maximum: float,
) -> tuple[tuple[int, ...], set[str]]:
    if not values_by_config:
        raise ValueError(f"{name}_by_config must not be empty.")
    raw_config_indices = tuple(values_by_config)
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in raw_config_indices
    ):
        raise ValueError("configuration indices must be non-negative integers.")
    config_indices = tuple(sorted(raw_config_indices))

    first_cases = set(values_by_config[config_indices[0]])
    if not first_cases:
        raise ValueError(f"each configuration must contain case {name} values.")
    if any(not isinstance(case_id, str) or not case_id for case_id in first_cases):
        raise ValueError("case identifiers must be non-empty strings.")
    for config_index in config_indices:
        config_cases = set(values_by_config[config_index])
        if config_cases != first_cases:
            missing = sorted(first_cases - config_cases)
            extra = sorted(config_cases - first_cases)
            raise ValueError(
                f"configuration {config_index} has a non-rectangular {name} "
                f"case set; missing={missing}, extra={extra}."
            )
        for case_id, value in values_by_config[config_index].items():
            numeric_value = float(value)
            if not isfinite(numeric_value) or not minimum <= numeric_value <= maximum:
                raise ValueError(
                    f"configuration {config_index}, case {case_id!r} has invalid "
                    f"{name} {value!r}; expected [{minimum}, {maximum}]."
                )
    return config_indices, first_cases


def _validate_selection_inputs(
    scores_by_config: Mapping[int, Mapping[str, float]],
    densities_by_config: Mapping[int, Mapping[str, float]],
    case_to_group: Mapping[str, str],
    fold_by_case: Mapping[str, int],
) -> tuple[tuple[int, ...], tuple[str, ...], tuple[int, ...]]:
    config_indices, score_cases = _validate_metric_matrix(
        name="AUROC",
        values_by_config=scores_by_config,
        minimum=0.0,
        maximum=1.0,
    )
    density_config_indices, density_cases = _validate_metric_matrix(
        name="density",
        values_by_config=densities_by_config,
        minimum=0.0,
        maximum=1.0,
    )
    if density_config_indices != config_indices:
        raise ValueError(
            "scores_by_config and densities_by_config must contain the same "
            "configuration indices."
        )
    if density_cases != score_cases:
        raise ValueError(
            "scores_by_config and densities_by_config must contain the same cases."
        )

    if set(case_to_group) != score_cases:
        raise ValueError("case_to_group must exactly match the score matrix cases.")
    if set(fold_by_case) != score_cases:
        raise ValueError("fold_by_case must exactly match the score matrix cases.")

    raw_fold_indices = tuple(fold_by_case.values())
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in raw_fold_indices
    ):
        raise ValueError("fold indices must be non-negative integers.")
    fold_indices = tuple(sorted(set(raw_fold_indices)))
    if len(fold_indices) < 2 or fold_indices != tuple(range(len(fold_indices))):
        raise ValueError("fold indices must be contiguous from zero with at least two folds.")

    group_folds: dict[str, set[int]] = {}
    for case_id in score_cases:
        group_id = case_to_group[case_id]
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(
                f"group for case {case_id!r} must be a non-empty string."
            )
        fold_index = fold_by_case[case_id]
        group_folds.setdefault(group_id, set()).add(fold_index)
    split_groups = sorted(
        group_id for group_id, folds in group_folds.items() if len(folds) != 1
    )
    if split_groups:
        raise ValueError(
            "structural-family groups must remain within one fold; "
            f"split groups={split_groups}."
        )

    return config_indices, tuple(sorted(score_cases)), fold_indices


def _select_config(
    *,
    scores_by_config: Mapping[int, Mapping[str, float]],
    densities_by_config: Mapping[int, Mapping[str, float]],
    config_indices: Sequence[int],
    case_to_group: Mapping[str, str],
    case_ids: Sequence[str],
) -> tuple[int, float, float]:
    selected_index = config_indices[0]
    selected_score = group_weighted_mean(
        scores_by_config[selected_index],
        case_to_group,
        case_ids,
    )
    selected_density = group_weighted_mean(
        densities_by_config[selected_index],
        case_to_group,
        case_ids,
    )
    for config_index in config_indices[1:]:
        score = group_weighted_mean(
            scores_by_config[config_index],
            case_to_group,
            case_ids,
        )
        density = group_weighted_mean(
            densities_by_config[config_index],
            case_to_group,
            case_ids,
        )
        if score > selected_score or (
            score == selected_score and density < selected_density
        ):
            selected_index = config_index
            selected_score = score
            selected_density = density
    return selected_index, selected_score, selected_density


def evaluate_grouped_recipe_selection(
    *,
    scores_by_config: Mapping[int, Mapping[str, float]],
    densities_by_config: Mapping[int, Mapping[str, float]],
    case_to_group: Mapping[str, str],
    fold_by_case: Mapping[str, int],
) -> GroupedRecipeSelection:
    """Evaluate cross-case recipe selection without retraining any PG scorer.

    Every configuration-by-case fit is computed once.
    Each outer fold selects a global recipe using only the other folds and then
    evaluates that recipe on the held-out structural families.
    """
    config_indices, case_ids, fold_indices = _validate_selection_inputs(
        scores_by_config,
        densities_by_config,
        case_to_group,
        fold_by_case,
    )

    fold_results: list[FoldRecipeSelection] = []
    for fold_index in fold_indices:
        training_cases = tuple(
            case_id for case_id in case_ids if fold_by_case[case_id] != fold_index
        )
        held_out_cases = tuple(
            case_id for case_id in case_ids if fold_by_case[case_id] == fold_index
        )
        if not training_cases or not held_out_cases:
            raise ValueError(f"fold {fold_index} has an empty train or held-out side.")

        selected_index, training_score, training_density = _select_config(
            scores_by_config=scores_by_config,
            densities_by_config=densities_by_config,
            config_indices=config_indices,
            case_to_group=case_to_group,
            case_ids=training_cases,
        )
        held_out_score = group_weighted_mean(
            scores_by_config[selected_index],
            case_to_group,
            held_out_cases,
        )
        held_out_density = group_weighted_mean(
            densities_by_config[selected_index],
            case_to_group,
            held_out_cases,
        )
        fold_results.append(
            FoldRecipeSelection(
                fold_index=fold_index,
                selected_config_index=selected_index,
                training_group_weighted_auroc=training_score,
                training_group_weighted_density=training_density,
                held_out_group_weighted_auroc=held_out_score,
                held_out_group_weighted_density=held_out_density,
                num_training_cases=len(training_cases),
                num_held_out_cases=len(held_out_cases),
                num_training_groups=len({case_to_group[case] for case in training_cases}),
                num_held_out_groups=len({case_to_group[case] for case in held_out_cases}),
            )
        )

    final_index, final_score, final_density = _select_config(
        scores_by_config=scores_by_config,
        densities_by_config=densities_by_config,
        config_indices=config_indices,
        case_to_group=case_to_group,
        case_ids=case_ids,
    )
    return GroupedRecipeSelection(
        folds=tuple(fold_results),
        final_config_index=final_index,
        final_group_weighted_auroc=final_score,
        final_group_weighted_density=final_density,
    )
