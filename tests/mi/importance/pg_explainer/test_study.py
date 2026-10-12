from __future__ import annotations

from types import SimpleNamespace

import pytest

from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.evaluation.structural_selection import (
    PIPELINES,
    SAMPLED_STRUCTURAL_METRIC_SPEC,
    pipeline_metric,
)
from mi.importance.pg_explainer import study
from mi.importance.pg_explainer.config import (
    build_pgexplainer_grid,
    serialize_pgexplainer_grid_point,
)

# The tests below use these held-out cases of the split record.
HELDOUT_16 = (
    "3",
    "4",
    "8",
    "11",
    "13",
    "18",
    "19",
    "20",
    "21",
    "26",
    "29",
    "33",
    "34",
    "35",
    "36",
    "37",
)


def _split_fixture():
    case_ids = tuple(str(100 + index) for index in range(50))
    group_by_case = {
        case_id: f"group_{index if index < 31 else index - 31}"
        for index, case_id in enumerate(case_ids)
    }
    fold_by_group = {
        f"group_{group_index}": group_index % 5 for group_index in range(31)
    }
    folds = []
    for fold_index in range(5):
        val_case_ids = tuple(
            case_id
            for case_id in case_ids
            if fold_by_group[group_by_case[case_id]] == fold_index
        )
        train_case_ids = tuple(
            case_id for case_id in case_ids if case_id not in val_case_ids
        )
        folds.append(
            SimpleNamespace(
                fold_index=fold_index,
                val_case_ids=val_case_ids,
                to_dict=(
                    lambda fold_index=fold_index, val_case_ids=val_case_ids, train_case_ids=train_case_ids: {
                        "fold_index": fold_index,
                        "train_case_ids": list(train_case_ids),
                        "val_case_ids": list(val_case_ids),
                    }
                ),
            )
        )
    split = SimpleNamespace(
        trainval_case_ids=case_ids,
        test_case_ids=HELDOUT_16,
        n_folds=5,
        case_to_leakage_group=group_by_case,
        folds=tuple(folds),
        to_dict=lambda: {"marker": "split"},
    )
    return case_ids, split


def _plan(monkeypatch, tmp_path):
    case_ids, split = _split_fixture()
    monkeypatch.setattr(
        study,
        "validate_structural_program_split_record",
        lambda record: split,
    )
    edge_counts = {case_id: 10 + index for index, case_id in enumerate(case_ids)}
    return case_ids, study.build_hpo_plan(
        split_record=split.to_dict(),
        edge_counts=edge_counts,
    )


def test_plan_is_exact_18_by_50_with_five_grouped_folds(monkeypatch, tmp_path):
    case_ids, plan = _plan(monkeypatch, tmp_path)

    assert len(plan["case_ids"]) == 50
    assert len(set(plan["case_to_leakage_group"].values())) == 31
    assert len(plan["grid"]) == 18
    assert len(plan["folds"]) == 5
    assert plan["reference_edge_count"] == 34.5
    assert plan["num_fits"] == 900
    assert plan["test_case_ids"] == list(HELDOUT_16)
    assert study.plan_config_indices(plan) == tuple(range(18))

    plan_path = study.write_hpo_plan(tmp_path / "plan.json", plan)
    loaded_plan = study.load_hpo_plan(plan_path)
    assert study.grid_point_from_plan(loaded_plan, 0).config_index == 0
    assert study.require_development_case(loaded_plan, case_ids[0]) == case_ids[0]
    with pytest.raises(ValueError, match="not a cross-validation case"):
        study.require_development_case(loaded_plan, "does-not-exist")
    assert study.require_heldout_case(loaded_plan, HELDOUT_16[0]) == HELDOUT_16[0]
    with pytest.raises(ValueError, match="not a held-out case"):
        study.require_heldout_case(loaded_plan, case_ids[0])


def test_plan_requires_edge_counts_for_every_development_case(monkeypatch, tmp_path):
    case_ids, split = _split_fixture()
    monkeypatch.setattr(
        study,
        "validate_structural_program_split_record",
        lambda record: split,
    )
    with pytest.raises(ValueError, match="Edge counts are missing"):
        study.build_hpo_plan(
            split_record=split.to_dict(),
            edge_counts={case_id: 10 for case_id in case_ids[:-1]},
        )


def _write_results(
    root, *, plan, study_name, case_ids, config_indices, seeds, best_config
):
    import json

    for case_id in case_ids:
        for config_index in config_indices:
            point = serialize_pgexplainer_grid_point(
                study.grid_point_from_plan(plan, config_index)
            )
            for seed in seeds:
                path = (
                    root
                    / "pg-run"
                    / study_name
                    / f"case_{case_id}"
                    / f"config_{config_index:02d}_seed_{seed}.json"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                value = 0.9 if config_index == best_config else 0.5
                path.write_text(
                    json.dumps(
                        {
                            "schema_version": 4,
                            "status": "complete",
                            "method": study.PG_METHOD,
                            "case_id": case_id,
                            "config_index": config_index,
                            "training_seed": seed,
                            "study": study_name,
                            "mean_density": 0.2,
                            "checkpoint_filename": path.with_suffix(".pt").name,
                            "num_edges": plan["edge_counts"][case_id],
                            "grid_point": point,
                            "split_identity_sha256": "a" * 64,
                            "score_semantics": "keep_logit",
                            "validation_metric_spec": SAMPLED_STRUCTURAL_METRIC_SPEC,
                            "evaluation_metrics": {
                                pipeline_metric(*pipeline): value
                                for pipeline in PIPELINES
                            },
                        }
                    ),
                    encoding="utf-8",
                )


def test_aggregate_selects_from_training_folds_then_all_groups(monkeypatch, tmp_path):
    case_ids, plan = _plan(monkeypatch, tmp_path)
    results_root = tmp_path / "results"
    _write_results(
        results_root,
        plan=plan,
        study_name="hpo",
        case_ids=case_ids,
        config_indices=range(18),
        seeds=(0,),
        best_config=3,
    )
    monkeypatch.setattr(study, "structural_split_record_identity", lambda: "a" * 64)

    selection, observations = study.aggregate_hpo_results(
        plan=plan, results_root=results_root
    )
    assert selection["selected_config_index"] == 3
    assert len(selection["folds"]) == 5
    assert (selection["selected_score_transform"], selection["selected_sampler"]) == (
        "identity",
        "top_k",
    )
    assert selection["validation_metric_spec"] == SAMPLED_STRUCTURAL_METRIC_SPEC
    assert len(observations) == 4 * len(case_ids)
    assert {row["case_id"] for row in observations} == set(case_ids)
    assert all(row["producer"]["config_index"] == 3 for row in observations)
    assert {(row["score_transform"], row["sampler"]) for row in observations} == set(
        PIPELINES
    )
    assert all(
        (
            row["method_id"],
            row["seed"],
            row["evaluation_split"],
            row["criterion"],
            row["score_semantics"],
            row["value"],
        )
        == (study.PG_METHOD, 0, "validation", "auroc", "keep_logit", 0.9)
        for row in observations
    )
    path = tmp_path / "selection.json"
    study.write_hpo_plan(path, selection)
    assert study.load_hpo_selection(path) == selection
    selection["split_identity_sha256"] = "b" * 64
    study.write_hpo_plan(path, selection)
    with pytest.raises(ValueError, match="expected structure"):
        study.load_hpo_selection(path)


@pytest.mark.parametrize(
    "mutation",
    ["old_metric", "missing_pipeline", "wrong_recipe", "wrong_split", "missing_fit"],
)
def test_corrected_hpo_rejects_incomplete_or_incompatible_rescores(
    monkeypatch, tmp_path, mutation
):
    import json

    case_ids, plan = _plan(monkeypatch, tmp_path)
    _write_results(
        tmp_path,
        plan=plan,
        study_name="hpo",
        case_ids=case_ids,
        config_indices=range(18),
        seeds=(0,),
        best_config=3,
    )
    monkeypatch.setattr(study, "structural_split_record_identity", lambda: "a" * 64)
    path = tmp_path / "pg-run/hpo" / f"case_{case_ids[0]}" / "config_00_seed_0.json"
    row = json.loads(path.read_text())
    if mutation == "old_metric":
        row.pop("validation_metric_spec")
        row["evaluation_metrics"] = {OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.8}
    elif mutation == "missing_pipeline":
        row["evaluation_metrics"].pop(pipeline_metric("absolute", "greedy"))
    elif mutation == "wrong_recipe":
        row["grid_point"]["config"]["epochs"] = 1
    elif mutation == "wrong_split":
        row["split_identity_sha256"] = "b" * 64
    else:
        path.unlink()
    if mutation != "missing_fit":
        path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        study.aggregate_hpo_results(plan=plan, results_root=tmp_path)


def test_grid_point_rejects_a_tampered_plan_row(monkeypatch, tmp_path):
    _case_ids, plan = _plan(monkeypatch, tmp_path)
    tampered = dict(plan)
    rows = [dict(row) for row in plan["grid"]]
    rows[0] = {**rows[0], "source_size_coefficient": 999.0}
    tampered["grid"] = rows
    with pytest.raises(
        ValueError, match="differs from the rebuilt hyperparameter setting"
    ):
        study.grid_point_from_plan(tampered, 0)


def test_reference_edge_count_matches_the_canonical_grid(monkeypatch, tmp_path):
    _case_ids, plan = _plan(monkeypatch, tmp_path)
    grid = build_pgexplainer_grid(plan["reference_edge_count"])
    assert [point.config_index for point in grid] == list(range(18))
