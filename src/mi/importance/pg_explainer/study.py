"""Hyperparameter search plans and selection for PGExplainer."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path

from mi.data.interpbench_program_analysis import (
    validate_structural_program_split_record,
)
from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.evaluation.structural_selection import (
    PIPELINES,
    SAMPLED_STRUCTURAL_METRIC_SPEC,
    pipeline_metric,
    sampled_structural_metric_spec_is_compatible,
)
from mi.file_io import atomic_write_json
from mi.importance.pg_explainer.artifacts import load_pg_fit_result
from mi.importance.pg_explainer.config import (
    PGExplainerGridPoint,
    build_pgexplainer_grid,
    compute_reference_edge_count,
    serialize_pgexplainer_grid_point,
)
from mi.importance.pg_explainer.selection import (
    evaluate_grouped_recipe_selection,
)
from mi.utils.structural_splits import structural_split_record_identity

PG_HPO_PLAN_SCHEMA_VERSION = 4
PG_HPO_SELECTION_SCHEMA_VERSION = 5
PG_METHOD = "target_local_pgexplainer"
PG_HPO_SEED = 0
PG_FINAL_SEEDS = (0, 1, 2, 3, 4)
PG_HPO_FOLD_COUNT = 5
PG_GRID_SIZE = 18
HPO_STUDY = "hpo"
HELDOUT_STUDY = "heldout"


def runtime_case_edge_counts(
    case_ids: Iterable[str],
    *,
    device: str = "cpu",
) -> dict[str, int]:
    """Return the number of edges in the graph of each case."""
    from mi.importance.pg_explainer.data import (
        load_interpbench_case_graph_context,
    )

    counts: dict[str, int] = {}
    for case_id in case_ids:
        resolved = str(case_id)
        context = load_interpbench_case_graph_context(resolved, device=device)
        counts[resolved] = int(context.raw_graph.num_edges)
    return counts


def build_hpo_plan(
    *,
    split_record: Mapping[str, object],
    edge_counts: Mapping[str, int],
) -> dict[str, object]:
    """Return the hyperparameter search plan for the cross-validation cases of a split."""
    split = validate_structural_program_split_record(split_record)
    case_ids = [str(case_id) for case_id in split.trainval_case_ids]
    if split.n_folds != PG_HPO_FOLD_COUNT:
        raise ValueError(
            f"PGExplainer hyperparameter search requires 5 folds, got {split.n_folds}."
        )
    resolved_edge_counts = {
        str(case_id): int(count) for case_id, count in edge_counts.items()
    }
    missing = [case_id for case_id in case_ids if case_id not in resolved_edge_counts]
    if missing:
        raise ValueError(
            f"Edge counts are missing for cross-validation cases {missing}."
        )
    if any(count <= 0 for count in resolved_edge_counts.values()):
        raise ValueError("Every cross-validation case must have a positive edge count.")

    fold_by_case: dict[str, int] = {}
    for fold in split.folds:
        for case_id in fold.val_case_ids:
            if case_id in fold_by_case:
                raise ValueError(f"Case {case_id!r} appears in multiple folds.")
            fold_by_case[str(case_id)] = int(fold.fold_index)
    if set(fold_by_case) != set(case_ids):
        raise ValueError("The folds do not cover the cross-validation cases exactly.")

    reference_edge_count = compute_reference_edge_count(
        resolved_edge_counts[case_id] for case_id in case_ids
    )
    grid = build_pgexplainer_grid(reference_edge_count)
    if len(grid) != PG_GRID_SIZE:
        raise ValueError(
            f"The PGExplainer grid must contain {PG_GRID_SIZE} hyperparameter settings."
        )
    return {
        "schema_version": PG_HPO_PLAN_SCHEMA_VERSION,
        "method": PG_METHOD,
        "hpo_seed": PG_HPO_SEED,
        "final_seeds": list(PG_FINAL_SEEDS),
        "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "case_ids": case_ids,
        "test_case_ids": [str(case_id) for case_id in split.test_case_ids],
        "case_to_leakage_group": {
            case_id: split.case_to_leakage_group[case_id] for case_id in case_ids
        },
        "fold_by_case": fold_by_case,
        "folds": [fold.to_dict() for fold in split.folds],
        "edge_counts": {case_id: resolved_edge_counts[case_id] for case_id in case_ids},
        "reference_edge_count": reference_edge_count,
        "grid": [serialize_pgexplainer_grid_point(point) for point in grid],
        "num_fits": len(case_ids) * len(grid),
    }


def write_hpo_plan(path: Path | str, plan: Mapping[str, object]) -> Path:
    """Write a plan as JSON and return its path."""
    return atomic_write_json(
        path,
        dict(plan),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )


def _load_json_object(path: Path | str, *, surface: str) -> dict[str, object]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load {surface} {source}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{surface} must contain one JSON object.")
    return payload


def load_hpo_plan(path: Path | str) -> dict[str, object]:
    """Load one plan and check that it has the expected structure."""
    payload = _load_json_object(path, surface="PGExplainer hyperparameter search plan")
    case_ids = payload.get("case_ids")
    grid = payload.get("grid")
    if (
        payload.get("schema_version") != PG_HPO_PLAN_SCHEMA_VERSION
        or payload.get("method") != PG_METHOD
        or payload.get("hpo_seed") != PG_HPO_SEED
        or payload.get("selection_metric") != OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
        or not isinstance(case_ids, list)
        or not case_ids
        or not isinstance(grid, list)
        or len(grid) != PG_GRID_SIZE
        or payload.get("num_fits") != len(case_ids) * len(grid)
    ):
        raise ValueError(
            "PGExplainer hyperparameter search plan does not have the expected structure."
        )
    fold_by_case = payload.get("fold_by_case")
    edge_counts = payload.get("edge_counts")
    if (
        not isinstance(fold_by_case, Mapping)
        or set(fold_by_case) != {str(case_id) for case_id in case_ids}
        or not isinstance(edge_counts, Mapping)
        or set(edge_counts) != {str(case_id) for case_id in case_ids}
    ):
        raise ValueError(
            "The folds or edge counts of the PGExplainer hyperparameter search plan do not cover its cases."
        )
    return payload


def grid_point_from_plan(
    plan: Mapping[str, object],
    config_index: int,
) -> PGExplainerGridPoint:
    """Rebuild one hyperparameter setting and check it against the plan."""
    reference_edge_count = float(plan["reference_edge_count"])
    grid = build_pgexplainer_grid(reference_edge_count)
    index = int(config_index)
    if index < 0 or index >= len(grid):
        raise ValueError(f"config_index must be in [0, {len(grid) - 1}].")
    point = grid[index]
    rows = plan.get("grid")
    if not isinstance(rows, list) or rows[index] != serialize_pgexplainer_grid_point(
        point
    ):
        raise ValueError(
            "The hyperparameter setting in the PGExplainer plan differs from the rebuilt hyperparameter setting."
        )
    return point


def plan_config_indices(plan: Mapping[str, object]) -> tuple[int, ...]:
    """Return the hyperparameter setting indices of the plan in order."""
    rows = plan.get("grid")
    if not isinstance(rows, list):
        raise ValueError(
            "PGExplainer hyperparameter search plan has no hyperparameter settings."
        )
    indices: list[int] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(
                "PGExplainer hyperparameter settings in the plan must be mappings."
            )
        indices.append(int(row["config_index"]))
    return tuple(indices)


def require_development_case(plan: Mapping[str, object], case_id: str) -> str:
    """Return ``case_id`` as a string if it is a cross-validation case of the plan."""
    resolved = str(case_id)
    if resolved not in {str(item) for item in plan["case_ids"]}:
        raise ValueError(
            f"Case {resolved!r} is not a cross-validation case of this plan."
        )
    return resolved


def require_heldout_case(plan: Mapping[str, object], case_id: str) -> str:
    """Return ``case_id`` as a string if it is a held-out case of the plan."""
    resolved = str(case_id)
    test_case_ids = {str(item) for item in plan["test_case_ids"]}
    if resolved not in test_case_ids:
        raise ValueError(f"Case {resolved!r} is not a held-out case of this plan.")
    return resolved


def load_hpo_selection(path: Path | str) -> dict[str, object]:
    """Load one selection record and check that it has the expected structure."""
    payload = _load_json_object(path, surface="PGExplainer hyperparameter selection")
    selected_index = payload.get("selected_config_index")
    if (
        payload.get("schema_version") != PG_HPO_SELECTION_SCHEMA_VERSION
        or payload.get("method") != PG_METHOD
        or payload.get("selection_metric") != OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
        or payload.get("split_identity_sha256") != structural_split_record_identity()
        or not sampled_structural_metric_spec_is_compatible(
            payload.get("validation_metric_spec")
        )
        or (payload.get("selected_score_transform"), payload.get("selected_sampler"))
        not in PIPELINES
        or isinstance(selected_index, bool)
        or not isinstance(selected_index, int)
    ):
        raise ValueError(
            "PGExplainer hyperparameter selection does not have the expected structure."
        )
    return payload


def _iter_result_paths(results_root: Path | str, *, study: str) -> list[Path]:
    """Return the paths of all fit result files of one study below ``results_root``.

    The function finds files below ``<root>/<study>/`` and below
    ``<root>/<run-id>/<study>/``, where unpacking a result archive puts them.
    """
    root = Path(results_root)
    patterns = (
        f"{study}/case_*/config_*_seed_*.json",
        f"*/{study}/case_*/config_*_seed_*.json",
    )
    found: dict[Path, None] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            found.setdefault(path.resolve(), None)
    return list(found)


def _fit_result_key(result: Mapping[str, object]) -> tuple[str, int, int]:
    return (
        str(result["case_id"]),
        int(result["config_index"]),
        int(result["training_seed"]),
    )


def load_study_results(
    results_root: Path | str,
    *,
    study: str,
) -> dict[tuple[str, int, int], dict[str, object]]:
    """Load every fit result of one study, keyed by case, hyperparameter setting index, and seed."""
    results: dict[tuple[str, int, int], dict[str, object]] = {}
    for path in _iter_result_paths(results_root, study=study):
        result = load_pg_fit_result(path)
        if result.get("study") != study:
            continue
        key = _fit_result_key(result)
        if key in results:
            raise ValueError(f"Duplicate PGExplainer {study} result for {key}.")
        results[key] = result
    return results


def aggregate_hpo_results(
    *,
    plan: Mapping[str, object],
    results_root: Path | str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Select one hyperparameter setting for all cases from the search results.

    Returns the selection record and the validation AUROC values of the selected setting.
    """
    case_ids = [str(case_id) for case_id in plan["case_ids"]]
    config_indices = plan_config_indices(plan)
    results = load_study_results(results_root, study=HPO_STUDY)
    expected = {
        (case, index, PG_HPO_SEED) for case in case_ids for index in config_indices
    }
    if set(results) != expected:
        raise ValueError(
            "PGExplainer hyperparameter search results must contain exactly one fit at seed 0 for each case and hyperparameter setting of the plan."
        )
    split_identity = structural_split_record_identity()
    scores_by_config: dict[int, dict[str, dict[str, float]]] = {}
    densities_by_config: dict[int, dict[str, float]] = {}
    for config_index in config_indices:
        point = serialize_pgexplainer_grid_point(
            grid_point_from_plan(plan, config_index)
        )
        scores_by_config[config_index] = {}
        densities_by_config[config_index] = {}
        for case_id in case_ids:
            key = (case_id, config_index, PG_HPO_SEED)
            result = results[key]
            if (
                result.get("grid_point") != point
                or result.get("num_edges") != plan["edge_counts"][case_id]
                or result.get("split_identity_sha256") != split_identity
                or result.get("score_semantics") != "keep_logit"
                or not sampled_structural_metric_spec_is_compatible(
                    result.get("validation_metric_spec")
                )
            ):
                raise ValueError(
                    f"PGExplainer hyperparameter search result for {key} does not match the plan or the evaluation settings."
                )
            metrics = result["evaluation_metrics"]
            try:
                scores_by_config[config_index][case_id] = {
                    pipeline_metric(transform, sampler): float(
                        metrics[pipeline_metric(transform, sampler)]
                    )
                    for transform, sampler in PIPELINES
                }
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"PGExplainer hyperparameter search result for {key} lacks one of its four AUROC values."
                ) from exc
            densities_by_config[config_index][case_id] = float(result["mean_density"])

    selection = evaluate_grouped_recipe_selection(
        scores_by_config=scores_by_config,
        densities_by_config=densities_by_config,
        case_to_group={
            str(case_id): str(group_id)
            for case_id, group_id in dict(plan["case_to_leakage_group"]).items()
        },
        fold_by_case={
            str(case_id): int(fold_index)
            for case_id, fold_index in dict(plan["fold_by_case"]).items()
        },
    )
    selected_point = grid_point_from_plan(plan, selection.final_config_index)
    selected = {
        "schema_version": PG_HPO_SELECTION_SCHEMA_VERSION,
        "method": PG_METHOD,
        "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "reference_edge_count": plan["reference_edge_count"],
        "selected_config_index": selection.final_config_index,
        "selected_score_transform": selection.final_score_transform,
        "selected_sampler": selection.final_sampler,
        "validation_metric_spec": dict(SAMPLED_STRUCTURAL_METRIC_SPEC),
        "split_identity_sha256": split_identity,
        "selected_grid_point": serialize_pgexplainer_grid_point(selected_point),
        "final_group_weighted_metric": selection.final_group_weighted_metric,
        "final_group_weighted_density": selection.final_group_weighted_density,
        "folds": [asdict(fold) for fold in selection.folds],
    }
    observations = []
    for case_id in case_ids:
        result = results[case_id, selection.final_config_index, PG_HPO_SEED]
        producer = {
            "config_index": selection.final_config_index,
            "training_seed": PG_HPO_SEED,
            "grid_point": selected["selected_grid_point"],
            "checkpoint_name": result["checkpoint_filename"],
            "split_identity_sha256": split_identity,
            "selected_score_transform": selection.final_score_transform,
            "selected_sampler": selection.final_sampler,
        }
        for transform, sampler in PIPELINES:
            observations.append(
                {
                    "method_id": PG_METHOD,
                    "case_id": case_id,
                    "seed": PG_HPO_SEED,
                    "score_transform": transform,
                    "sampler": sampler,
                    "evaluation_split": "validation",
                    "criterion": "auroc",
                    "score_semantics": "keep_logit",
                    "value": scores_by_config[selection.final_config_index][case_id][
                        pipeline_metric(transform, sampler)
                    ],
                    "producer": producer,
                }
            )
    return selected, observations
