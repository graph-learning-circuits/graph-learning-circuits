"""The compact 50-case HPO and paper_16 study geometry for PGExplainer."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Mapping

from mi.data.feature_bank import FeatureBankLayout, list_feature_bank_manifests
from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS,
)
from mi.file_io import atomic_write_json
from mi.importance.pg_explainer.artifacts import (
    fit_artifact_paths,
    load_pg_fit_result,
)
from mi.importance.pg_explainer.config import (
    PGExplainerGridPoint,
    build_pgexplainer_grid,
    compute_reference_edge_count,
)
from mi.importance.pg_explainer.selection import (
    evaluate_grouped_recipe_selection,
)


PG_HPO_PLAN_SCHEMA_VERSION = 1
PG_HPO_SELECTION_SCHEMA_VERSION = 1
PG_HPO_SEED = 0
PG_FINAL_SEEDS = (0, 1, 2, 3, 4)
PG_HPO_CASE_COUNT = 50
PG_HPO_GROUP_COUNT = 31
PG_HPO_FOLD_COUNT = 5


def build_hpo_plan(
    *,
    feature_bank_root: Path | str,
    source_commit: str,
) -> dict[str, object]:
    """Resolve the canonical development inventory, folds, edge counts, and grid."""
    from scripts.line_graph.interpbench_case_selection import (
        default_staged_maintained_case_bank_and_structural_split,
    )

    resolved_case_bank, split = (
        default_staged_maintained_case_bank_and_structural_split(
            include_ioi=False,
            require_curated_atb=True,
            n_folds=PG_HPO_FOLD_COUNT,
        )
    )
    trainval_case_ids = set(split.trainval_case_ids)
    case_ids = [
        case_id
        for case_id in resolved_case_bank
        if case_id in trainval_case_ids
    ]
    if set(case_ids) != trainval_case_ids:
        raise ValueError(
            "The staged maintained case bank does not cover the structural "
            "train/CV inventory."
        )
    if len(case_ids) != PG_HPO_CASE_COUNT or split.n_folds != PG_HPO_FOLD_COUNT:
        raise ValueError(
            "PG HPO requires exactly 50 development cases and five folds; "
            f"got {len(case_ids)} cases and {split.n_folds} folds."
        )
    group_ids = {
        split.case_to_leakage_group[case_id]
        for case_id in case_ids
    }
    if len(group_ids) != PG_HPO_GROUP_COUNT:
        raise ValueError(
            f"PG HPO requires 31 leakage groups, got {len(group_ids)}."
        )

    layout = FeatureBankLayout(Path(feature_bank_root))
    manifests = {
        manifest.case_id: manifest
        for manifest in list_feature_bank_manifests(
            layout,
            benchmark="interpbench",
        )
    }
    missing = [case_id for case_id in case_ids if case_id not in manifests]
    if missing:
        raise ValueError(
            "The feature bank is missing canonical development graph manifests: "
            f"{missing}."
        )
    edge_counts = {
        case_id: int(manifests[case_id].graph.num_edges)
        for case_id in case_ids
    }
    reference_edge_count = compute_reference_edge_count(edge_counts.values())
    grid = build_pgexplainer_grid(reference_edge_count)

    fold_by_case: dict[str, int] = {}
    for fold in split.folds:
        for case_id in fold.val_case_ids:
            if case_id in fold_by_case:
                raise ValueError(f"Case {case_id!r} appears in multiple folds.")
            fold_by_case[case_id] = int(fold.fold_index)
    if set(fold_by_case) != set(case_ids):
        raise ValueError("Five-fold partition does not cover the 50 development cases.")

    return {
        "schema_version": PG_HPO_PLAN_SCHEMA_VERSION,
        "method": "target_local_pgexplainer",
        "source_commit": str(source_commit),
        "feature_bank_root": str(Path(feature_bank_root)),
        "hpo_seed": PG_HPO_SEED,
        "case_ids": list(case_ids),
        "case_to_leakage_group": {
            case_id: split.case_to_leakage_group[case_id]
            for case_id in case_ids
        },
        "fold_by_case": fold_by_case,
        "folds": [fold.to_dict() for fold in split.folds],
        "edge_counts": edge_counts,
        "reference_edge_count": reference_edge_count,
        "grid": [
            {
                "config_index": point.config_index,
                "reference_edge_count": point.reference_edge_count,
                "source_size_coefficient": point.source_size_coefficient,
                "config": {
                    **asdict(point.config),
                    "temperature": list(point.config.temperature),
                },
            }
            for point in grid
        ],
        "num_fits": len(case_ids) * len(grid),
    }


def write_hpo_plan(path: Path | str, plan: Mapping[str, object]) -> Path:
    return atomic_write_json(
        path,
        dict(plan),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )


def load_hpo_plan(path: Path | str) -> dict[str, object]:
    """Load and validate the compact HPO plan identity."""
    import json

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load PG HPO plan {source}.") from exc
    if not isinstance(payload, dict):
        raise ValueError("PG HPO plan must contain one JSON object.")
    if (
        payload.get("schema_version") != PG_HPO_PLAN_SCHEMA_VERSION
        or payload.get("method") != "target_local_pgexplainer"
        or payload.get("hpo_seed") != PG_HPO_SEED
    ):
        raise ValueError("PG HPO plan has the wrong identity.")
    case_ids = payload.get("case_ids")
    grid = payload.get("grid")
    if (
        not isinstance(case_ids, list)
        or len(case_ids) != PG_HPO_CASE_COUNT
        or len(set(case_ids)) != PG_HPO_CASE_COUNT
        or not isinstance(grid, list)
        or len(grid) != 18
        or payload.get("num_fits") != 900
    ):
        raise ValueError("PG HPO plan has the wrong 18-by-50 geometry.")
    return payload


def grid_point_from_plan(
    plan: Mapping[str, object],
    config_index: int,
) -> PGExplainerGridPoint:
    """Rebuild one grid point and check it against the persisted plan row."""
    reference_edge_count = float(plan["reference_edge_count"])
    grid = build_pgexplainer_grid(reference_edge_count)
    index = int(config_index)
    if index < 0 or index >= len(grid):
        raise ValueError(f"config_index must be in [0, {len(grid) - 1}].")
    point = grid[index]
    rows = plan.get("grid")
    if not isinstance(rows, list) or rows[index] != {
        "config_index": point.config_index,
        "reference_edge_count": point.reference_edge_count,
        "source_size_coefficient": point.source_size_coefficient,
        "config": {
            **asdict(point.config),
            "temperature": list(point.config.temperature),
        },
    }:
        raise ValueError("Persisted PG grid row differs from canonical construction.")
    return point


def hpo_tasks(
    plan: Mapping[str, object],
    *,
    output_dir: Path | str,
    include_completed: bool = False,
) -> list[tuple[str, int, int]]:
    """Return canonical ``(case_id, config_index, seed)`` HPO cells."""
    case_ids = [str(case_id) for case_id in plan["case_ids"]]
    rows = plan["grid"]
    if not isinstance(rows, list):
        raise ValueError("PG HPO plan has no grid rows.")
    tasks: list[tuple[str, int, int]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("PG HPO grid rows must be mappings.")
        config_index = int(row["config_index"])
        for case_id in case_ids:
            task = (case_id, config_index, PG_HPO_SEED)
            _, result_path = fit_artifact_paths(
                output_dir,
                study="hpo",
                case_id=case_id,
                config_index=config_index,
                seed=PG_HPO_SEED,
            )
            if not include_completed and result_path.exists():
                load_pg_fit_result(result_path)
                continue
            tasks.append(task)
    return tasks


def paper_16_tasks(
    *,
    selected_config_index: int,
    output_dir: Path | str,
    include_completed: bool = False,
) -> list[tuple[str, int, int]]:
    """Return the 16-case, five-seed post-HPO cells."""
    tasks: list[tuple[str, int, int]] = []
    for case_id in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS:
        for seed in PG_FINAL_SEEDS:
            task = (str(case_id), int(selected_config_index), int(seed))
            _, result_path = fit_artifact_paths(
                output_dir,
                study="paper_16",
                case_id=str(case_id),
                config_index=int(selected_config_index),
                seed=int(seed),
            )
            if not include_completed and result_path.exists():
                load_pg_fit_result(result_path)
                continue
            tasks.append(task)
    return tasks


def aggregate_hpo_results(
    *,
    plan: Mapping[str, object],
    output_dir: Path | str,
) -> dict[str, object]:
    """Select one global recipe and estimate the selector in five grouped folds."""
    case_ids = [str(case_id) for case_id in plan["case_ids"]]
    rows = plan["grid"]
    if not isinstance(rows, list):
        raise ValueError("PG HPO plan has no grid rows.")
    scores_by_config: dict[int, dict[str, float]] = {}
    densities_by_config: dict[int, dict[str, float]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("PG HPO grid rows must be mappings.")
        config_index = int(row["config_index"])
        scores_by_config[config_index] = {}
        densities_by_config[config_index] = {}
        for case_id in case_ids:
            _, result_path = fit_artifact_paths(
                output_dir,
                study="hpo",
                case_id=case_id,
                config_index=config_index,
                seed=PG_HPO_SEED,
            )
            result = load_pg_fit_result(result_path)
            if (
                result.get("case_id") != case_id
                or result.get("config_index") != config_index
                or result.get("training_seed") != PG_HPO_SEED
                or result.get("source_commit") != plan.get("source_commit")
            ):
                raise ValueError(f"PG HPO result {result_path} does not match its cell.")
            auroc_value = result.get("development_auroc")
            if auroc_value is None:
                raise ValueError(f"PG HPO result {result_path} lacks development AUROC.")
            scores_by_config[config_index][case_id] = float(auroc_value)
            densities_by_config[config_index][case_id] = float(
                result["mean_density"]
            )

    selection = evaluate_grouped_recipe_selection(
        scores_by_config=scores_by_config,
        densities_by_config=densities_by_config,
        case_to_group={
            str(case_id): str(group_id)
            for case_id, group_id in dict(
                plan["case_to_leakage_group"]
            ).items()
        },
        fold_by_case={
            str(case_id): int(fold_index)
            for case_id, fold_index in dict(plan["fold_by_case"]).items()
        },
    )
    selected_point = grid_point_from_plan(plan, selection.final_config_index)
    return {
        "schema_version": PG_HPO_SELECTION_SCHEMA_VERSION,
        "method": "target_local_pgexplainer",
        "source_commit": plan["source_commit"],
        "reference_edge_count": plan["reference_edge_count"],
        "selected_config_index": selection.final_config_index,
        "selected_grid_point": {
            "config_index": selected_point.config_index,
            "reference_edge_count": selected_point.reference_edge_count,
            "source_size_coefficient": selected_point.source_size_coefficient,
            "config": {
                **asdict(selected_point.config),
                "temperature": list(selected_point.config.temperature),
            },
        },
        "final_group_weighted_auroc": selection.final_group_weighted_auroc,
        "final_group_weighted_density": selection.final_group_weighted_density,
        "folds": [asdict(fold) for fold in selection.folds],
    }


__all__ = [
    "PG_FINAL_SEEDS",
    "PG_HPO_CASE_COUNT",
    "PG_HPO_FOLD_COUNT",
    "PG_HPO_GROUP_COUNT",
    "PG_HPO_PLAN_SCHEMA_VERSION",
    "PG_HPO_SEED",
    "PG_HPO_SELECTION_SCHEMA_VERSION",
    "aggregate_hpo_results",
    "build_hpo_plan",
    "grid_point_from_plan",
    "hpo_tasks",
    "load_hpo_plan",
    "paper_16_tasks",
    "write_hpo_plan",
]
