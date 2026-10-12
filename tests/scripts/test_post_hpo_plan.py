"""Tests for the final training plan."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from config.study import load_study_manifest
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.utils.structural_splits import DEFAULT_STRUCTURAL_SPLIT_NAME
from scripts import post_hpo_plan

ARM = "feature_attention_raw_component_dirgnn"
OTHER_ARM = "feature_attention_raw_component_dagformer_quadratic"
# Fold 0 holds group "1" (cases 1 and 2) and group "3" (case 3).
# Fold 1 holds group "4" (cases 4 and 5).
CASE_FOLDS_AND_GROUPS = (
    ("1", 0, "1"),
    ("2", 0, "1"),
    ("3", 0, "3"),
    ("4", 1, "4"),
    ("5", 1, "4"),
)


def _validation_case_results(case_aurocs) -> list[dict[str, object]]:
    return [
        {
            "case_id": case_id,
            "fold_index": fold_index,
            "validation_group_id": group_id,
            "step": 250,
            "metrics": {
                OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: auroc,
            },
        }
        for (case_id, fold_index, group_id), auroc in zip(
            CASE_FOLDS_AND_GROUPS, case_aurocs, strict=True
        )
    ]


SPLIT_IDENTITY = "a" * 64


@pytest.fixture(autouse=True)
def split_identity(monkeypatch):
    monkeypatch.setattr(
        post_hpo_plan, "structural_split_record_identity", lambda _name: SPLIT_IDENTITY
    )


def _summary(
    *,
    arm_name: str,
    backend: str,
    config_idx: int,
    mean_best_metric: float,
    hpo_profile: str = "screening",
    seed: int = 0,
    case_aurocs=None,
    split_name: str | None = DEFAULT_STRUCTURAL_SPLIT_NAME,
    split_identity: str = SPLIT_IDENTITY,
) -> dict[str, object]:
    """Return a summary whose case AUROCs default to ``mean_best_metric``."""
    if case_aurocs is None:
        case_aurocs = [mean_best_metric] * len(CASE_FOLDS_AND_GROUPS)
    summary: dict[str, object] = {
        "schema_version": 1,
        "manifest_id": "raw_graph_hpo",
        "hpo_profile": hpo_profile,
        "arm_name": arm_name,
        "backend": backend,
        "operator": "dirgnn" if backend == "dirgnn" else "quadratic",
        "modular_selection": {
            "feature_creation": "raw_features",
            "feature_alignment": "feature_attention",
            "graph_representation": "component_graph",
            "graph_learning": backend,
            "graph_connectivity": "observed_connectivity",
        },
        "config_idx": config_idx,
        "seed": seed,
        "fold_count": 5,
        "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "row": {
            "backend": backend,
            "config_idx": config_idx,
            "selection_metric_contract_ok": True,
            "mean_best_metric": mean_best_metric,
            "mean_best_step": 250.0,
            "selected_common_step": 250,
            "selected_score_transform": "identity",
            "selected_sampler": "top_k",
            "config": {
                "backend": backend,
                "study_arm_name": arm_name,
                "hidden_dim": 64,
                "num_layers": 2,
                "learning_rate": 0.0003,
            },
            "protocol": {"split_identity_sha256": split_identity},
            "runs": [
                {
                    "seed": seed,
                    "best_metric": mean_best_metric,
                    "best_step": 250,
                    "validation_case_results": _validation_case_results(case_aurocs),
                }
            ],
        },
        "fold_terminal_checkpoints": [
            {"fold_index": index, "relative_path": f"fold{index}.pt"}
            for index in range(5)
        ],
    }
    if split_name is not None:
        summary["split_name"] = split_name
        summary["split_identity_sha256"] = split_identity
    return summary


def _write(
    root: Path, summary: dict[str, object], *, run_id: str | None = None
) -> Path:
    arm_name = str(summary["arm_name"])
    config_idx = int(summary["config_idx"])
    parts = [root]
    if run_id is not None:
        parts.append(Path(run_id))
    directory = Path(*parts) / arm_name / f"c{config_idx:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / post_hpo_plan.SUMMARY_FILENAME
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def test_summaries_are_found_below_the_extra_run_id_directory(tmp_path: Path) -> None:
    _write(
        tmp_path,
        _summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7),
        run_id="hpo-component_dirgnn-c02",
    )
    _write(
        tmp_path,
        _summary(arm_name=ARM, backend="dirgnn", config_idx=11, mean_best_metric=0.8),
        run_id="hpo-component_dirgnn-c11",
    )

    summaries = post_hpo_plan.load_candidate_summaries(tmp_path)

    assert sorted(int(summary["config_idx"]) for summary in summaries) == [2, 11]
    assert all(summary["result_dir"] for summary in summaries)


def test_duplicate_candidate_summaries_fail_closed(tmp_path: Path) -> None:
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    _write(tmp_path, summary, run_id="first")
    _write(tmp_path, summary, run_id="second")

    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="Two summaries describe"):
        post_hpo_plan.load_candidate_summaries(tmp_path)


def test_empty_results_root_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="No summaries found"):
        post_hpo_plan.load_candidate_summaries(tmp_path)


def test_winner_is_the_highest_mean_metric() -> None:
    summaries = [
        _summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.71),
        _summary(arm_name=ARM, backend="dirgnn", config_idx=11, mean_best_metric=0.83),
        _summary(arm_name=ARM, backend="dirgnn", config_idx=16, mean_best_metric=0.64),
    ]

    winner, value = post_hpo_plan.select_arm_winner(summaries)

    assert int(winner["config_idx"]) == 11
    assert value == pytest.approx(0.83)


def test_default_rule_reproduces_the_recorded_statistic() -> None:
    """Cases in the same group share the weight of one group."""
    grouped_mean = ((0.9 + 0.7) / 2 + 0.6 + (0.5 + 0.5) / 2) / 3
    summary = _summary(
        arm_name=ARM,
        backend="dirgnn",
        config_idx=2,
        mean_best_metric=grouped_mean,
        case_aurocs=[0.9, 0.7, 0.6, 0.5, 0.5],
    )

    _winner, value = post_hpo_plan.select_arm_winner([summary])

    assert math.isclose(value, grouped_mean)


def test_metric_ties_break_on_the_lowest_config_index() -> None:
    summaries = [
        _summary(arm_name=ARM, backend="dirgnn", config_idx=16, mean_best_metric=0.83),
        _summary(arm_name=ARM, backend="dirgnn", config_idx=11, mean_best_metric=0.83),
    ]

    assert int(post_hpo_plan.select_arm_winner(summaries)[0]["config_idx"]) == 11


def test_two_summaries_for_one_configuration_fail_closed() -> None:
    summaries = [
        _summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7),
        _summary(
            arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7, seed=1
        ),
    ]

    with pytest.raises(
        post_hpo_plan.PostHPOPlanError, match="two summaries for hyperparameter setting"
    ):
        post_hpo_plan.select_arm_winner(summaries)


def test_a_candidate_without_per_case_results_fails_closed() -> None:
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    summary["row"]["runs"][0]["validation_case_results"] = []

    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="no per-case validation"):
        post_hpo_plan.select_arm_winner([summary])

    summary["row"]["runs"] = []
    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="exactly one"):
        post_hpo_plan.select_arm_winner([summary])


def test_a_candidate_not_scored_on_the_official_metric_fails_closed() -> None:
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    summary["selection_metric"] = "auroc"

    with pytest.raises(
        post_hpo_plan.PostHPOPlanError, match="promoted edges as the selection metric"
    ):
        post_hpo_plan.select_arm_winner([summary])


def test_a_candidate_without_the_metric_contract_fails_closed() -> None:
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    summary["row"]["selection_metric_contract_ok"] = False

    with pytest.raises(
        post_hpo_plan.PostHPOPlanError, match="promoted edges as the selection metric"
    ):
        post_hpo_plan.select_arm_winner([summary])


def test_plan_rejects_a_removed_dagformer_candidate_config() -> None:
    manifest = load_study_manifest()
    summary = _summary(
        arm_name=OTHER_ARM,
        backend="dagformer",
        config_idx=6,
        mean_best_metric=0.9,
    )
    summary["row"]["config"]["complete_dag_eval_contexts_per_batch"] = 1

    with pytest.raises(
        post_hpo_plan.PostHPOPlanError,
        match="config.complete_dag_eval_contexts_per_batch",
    ):
        post_hpo_plan.build_plan(
            manifest, [summary], candidate_indices_by_arm={ARM: (2,)}
        )


def test_plan_rejects_a_retired_dagformer_candidate_operator() -> None:
    manifest = load_study_manifest()
    summary = _summary(
        arm_name=OTHER_ARM,
        backend="dagformer",
        config_idx=6,
        mean_best_metric=0.9,
    )
    summary["operator"] = "dagformer_candidate_a"

    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="operator"):
        post_hpo_plan.build_plan(
            manifest, [summary], candidate_indices_by_arm={ARM: (2,)}
        )


def test_plan_carries_one_row_per_arm_with_its_winner() -> None:
    manifest = load_study_manifest()
    summaries = [
        _summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.71),
        _summary(arm_name=ARM, backend="dirgnn", config_idx=11, mean_best_metric=0.83),
        _summary(
            arm_name=OTHER_ARM, backend="dagformer", config_idx=6, mean_best_metric=0.9
        ),
    ]

    plan = post_hpo_plan.build_plan(
        manifest, summaries, candidate_indices_by_arm={ARM: (2, 11), OTHER_ARM: (6,)}
    )

    assert plan["manifest_id"] == manifest.manifest_id
    assert plan["hpo_profile"] == manifest.hpo_profile_name
    assert plan["post_hpo_seeds"] == list(manifest.post_hpo_seeds)
    assert plan["selection_metric"] == {
        "name": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "direction": "max",
    }
    assert plan["selection_rule"] == "fold_weighted_mean"
    assert post_hpo_plan.plan_selection_rule(plan) == "fold_weighted_mean"
    assert [row["arm_name"] for row in plan["rows"]] == sorted([ARM, OTHER_ARM])
    winner = post_hpo_plan.plan_row_for_arm(plan, ARM)
    assert winner["selected_config_idx"] == 11
    assert winner["selected_common_step"] == 250
    assert winner["selection_value"] == pytest.approx(0.83)
    assert winner["mean_best_metric"] == 0.83
    assert winner["candidate_count"] == 2
    assert [candidate["config_idx"] for candidate in winner["candidates"]] == [2, 11]
    assert [candidate["selection_value"] for candidate in winner["candidates"]] == [
        pytest.approx(0.71),
        pytest.approx(0.83),
    ]
    assert winner["promotion_eligible"] is True
    assert winner["selected_hpo_row"]["config"]["hidden_dim"] == 64


def test_plan_fixed_rule_keeps_the_recorded_common_step() -> None:
    manifest = load_study_manifest()
    steady = _summary(
        arm_name=ARM,
        backend="dirgnn",
        config_idx=2,
        mean_best_metric=0.8,
        case_aurocs=[0.8, 0.8, 0.8, 0.8, 0.8],
    )
    spiky = _summary(
        arm_name=ARM,
        backend="dirgnn",
        config_idx=11,
        mean_best_metric=(1.0 + 1.0 + 0.5) / 3,
        case_aurocs=[1.0, 1.0, 1.0, 0.5, 0.5],
    )
    spiky["row"]["selected_common_step"] = 750

    default_plan = post_hpo_plan.build_plan(
        manifest, [steady, spiky], candidate_indices_by_arm={ARM: (2, 11)}
    )
    assert default_plan["selection_rule"] == "fold_weighted_mean"
    assert default_plan["rows"][0]["selected_config_idx"] == 11
    assert default_plan["rows"][0]["selected_common_step"] == 750
    assert default_plan["rows"][0]["mean_best_metric"] == pytest.approx(
        (1.0 + 1.0 + 0.5) / 3
    )


def test_a_plan_without_a_recorded_rule_was_built_with_the_default() -> None:
    assert post_hpo_plan.plan_selection_rule({"rows": []}) == "fold_weighted_mean"
    with pytest.raises(
        post_hpo_plan.PostHPOPlanError, match="unsupported selection rule"
    ):
        post_hpo_plan.plan_selection_rule({"selection_rule": "best"})


def test_plan_refuses_memory_check_summaries() -> None:
    manifest = load_study_manifest()
    checked = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    checked["memory_check"] = True

    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="memory-check run"):
        post_hpo_plan.build_plan(
            manifest, [checked], candidate_indices_by_arm={ARM: (2,)}
        )


def test_plan_accepts_summaries_that_are_not_memory_checks() -> None:
    manifest = load_study_manifest()
    full = _summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7)
    full["memory_check"] = False

    plan = post_hpo_plan.build_plan(
        manifest, [full], candidate_indices_by_arm={ARM: (2,)}
    )

    assert plan["rows"][0]["selected_config_idx"] == 2


def test_plan_rejects_a_summary_from_another_profile() -> None:
    manifest = load_study_manifest()
    summary = _summary(
        arm_name=ARM,
        backend="dirgnn",
        config_idx=2,
        mean_best_metric=0.7,
        hpo_profile="full",
    )

    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="ran under profile"):
        post_hpo_plan.build_plan(
            manifest, [summary], candidate_indices_by_arm={ARM: (2,)}
        )


def test_plan_rejects_an_unknown_arm() -> None:
    manifest = load_study_manifest()
    summary = _summary(
        arm_name="not-an-arm", backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )

    with pytest.raises(
        post_hpo_plan.PostHPOPlanError, match="unknown GCL configuration"
    ):
        post_hpo_plan.build_plan(
            manifest, [summary], candidate_indices_by_arm={ARM: (2,)}
        )


def test_plan_round_trips_through_disk(tmp_path: Path) -> None:
    manifest = load_study_manifest()
    plan = post_hpo_plan.build_plan(
        manifest,
        [_summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7)],
        candidate_indices_by_arm={ARM: (2,)},
    )
    path = tmp_path / "post_hpo_plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")

    loaded = post_hpo_plan.load_plan(path)

    assert loaded == plan
    assert post_hpo_plan.plan_row(loaded, 0)["arm_name"] == ARM


def test_loading_a_plan_of_an_unknown_schema_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"schema_version": 99, "rows": []}), encoding="utf-8")

    with pytest.raises(
        post_hpo_plan.PostHPOPlanError, match="Unsupported final training plan"
    ):
        post_hpo_plan.load_plan(path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda row: row["selected_hpo_row"]["config"].update(
                {"dagformer_attention_backend": "factorized"}
            ),
            "selected_hpo_row.config.dagformer_attention_backend",
        ),
        (
            lambda row: row.update({"operator": "dagformer_candidate_a"}),
            "operator",
        ),
    ],
)
def test_loading_a_plan_rejects_stale_dagformer_identity(
    tmp_path: Path,
    mutation,
    message: str,
) -> None:
    manifest = load_study_manifest()
    plan = post_hpo_plan.build_plan(
        manifest,
        [
            _summary(
                arm_name=OTHER_ARM,
                backend="dagformer",
                config_idx=6,
                mean_best_metric=0.9,
            )
        ],
        candidate_indices_by_arm={OTHER_ARM: (6,)},
    )
    mutation(plan["rows"][0])
    path = tmp_path / "stale_plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")

    with pytest.raises(post_hpo_plan.PostHPOPlanError, match=message):
        post_hpo_plan.load_plan(path)


def test_plan_row_for_an_absent_arm_fails_closed(tmp_path: Path) -> None:
    manifest = load_study_manifest()
    plan = post_hpo_plan.build_plan(
        manifest,
        [_summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7)],
        candidate_indices_by_arm={ARM: (2,)},
    )

    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="exactly one row"):
        post_hpo_plan.plan_row_for_arm(plan, OTHER_ARM)


def test_plan_requires_every_declared_screening_candidate_and_arm():
    manifest = load_study_manifest(hpo_profile="screening")
    summaries = [
        _summary(
            arm_name=arm.name, backend=arm.grid, config_idx=index, mean_best_metric=0.7
        )
        for arm in manifest.promotion_eligible_arms
        for index in manifest.selected_config_indices(arm.grid)
    ]
    assert len(summaries) == 46 * 18
    for summary in summaries:
        arm = manifest.arm(summary["arm_name"])
        summary.update(
            operator=arm.operator, modular_selection=arm.modular_selection.to_dict()
        )
    plan = post_hpo_plan.build_plan(manifest, summaries)
    assert len(plan["rows"]) == 46
    assert all(row["candidate_count"] == 18 for row in plan["rows"])
    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="missing="):
        post_hpo_plan.build_plan(manifest, summaries[:-1])
    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="missing="):
        post_hpo_plan.build_plan(
            manifest, [s for s in summaries if s["arm_name"] != ARM]
        )


@pytest.mark.parametrize("indices", [(2,), (2, 11)])
def test_plan_checks_an_explicit_bounded_candidate_inventory(indices):
    manifest = load_study_manifest()
    summaries = [
        _summary(arm_name=ARM, backend="dirgnn", config_idx=index, mean_best_metric=0.7)
        for index in indices
    ]
    inventory = {ARM: indices}
    plan = post_hpo_plan.build_plan(
        manifest, summaries, candidate_indices_by_arm=inventory
    )
    assert plan["hpo_candidate_inventory"] == {ARM: list(indices)}
    assert plan["rows"][0]["selected_config_idx"] == min(indices)
    with pytest.raises(
        post_hpo_plan.PostHPOPlanError, match="missing=|No summaries cover"
    ):
        post_hpo_plan.build_plan(
            manifest, summaries[1:], candidate_indices_by_arm=inventory
        )


@pytest.mark.parametrize("tamper", ["unexpected", "duplicate", "seed", "row_index"])
def test_plan_rejects_candidate_inventory_mismatch(tamper):
    manifest = load_study_manifest()
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    summaries = [summary]
    if tamper == "unexpected":
        summaries.append(
            _summary(
                arm_name=ARM, backend="dirgnn", config_idx=11, mean_best_metric=0.8
            )
        )
    elif tamper == "duplicate":
        summaries.append(summary)
    elif tamper == "seed":
        summary["seed"] = summary["row"]["runs"][0]["seed"] = 1
    else:
        summary["row"]["config_idx"] = 11
    with pytest.raises(post_hpo_plan.PostHPOPlanError):
        post_hpo_plan.build_plan(
            manifest, summaries, candidate_indices_by_arm={ARM: (2,)}
        )


def test_plan_carries_no_identity_or_hash_fields() -> None:
    manifest = load_study_manifest()
    plan = post_hpo_plan.build_plan(
        manifest,
        [_summary(arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7)],
        candidate_indices_by_arm={ARM: (2,)},
    )

    serialized = json.dumps(plan)
    for token in ("source_checkout", "freeze", "manifest_sha256", "arm_sha256"):
        assert token not in serialized


def test_plan_records_the_explicit_retained_split() -> None:
    manifest = load_study_manifest()
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    plan = post_hpo_plan.build_plan(
        manifest, [summary], candidate_indices_by_arm={ARM: (2,)}
    )
    assert plan["split_name"] == DEFAULT_STRUCTURAL_SPLIT_NAME
    assert plan["split_identity_sha256"] == SPLIT_IDENTITY
    assert post_hpo_plan.candidate_split(summary) == (
        DEFAULT_STRUCTURAL_SPLIT_NAME,
        SPLIT_IDENTITY,
    )
    assert post_hpo_plan.plan_split_name(plan) == DEFAULT_STRUCTURAL_SPLIT_NAME
    assert plan["evaluation_inventory"] == manifest.payload["evaluation_inventory"]


@pytest.mark.parametrize("split_name", [None, "main", "b"])
def test_plan_refuses_missing_or_unsupported_candidate_split(split_name) -> None:
    summary = _summary(
        arm_name=ARM,
        backend="dirgnn",
        config_idx=2,
        mean_best_metric=0.7,
        split_name=split_name,
    )
    with pytest.raises((post_hpo_plan.PostHPOPlanError, ValueError), match="split"):
        post_hpo_plan.build_plan(
            load_study_manifest(), [summary], candidate_indices_by_arm={ARM: (2,)}
        )
    with pytest.raises((post_hpo_plan.PostHPOPlanError, ValueError), match="split"):
        post_hpo_plan.plan_split_name(
            {} if split_name is None else {"split_name": split_name}
        )


@pytest.mark.parametrize(
    "mutation", ["missing_protocol", "wrong_record", "conflicting_carriers"]
)
def test_plan_refuses_invalid_candidate_split_identity(mutation) -> None:
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    if mutation == "missing_protocol":
        del summary["row"]["protocol"]
    elif mutation == "wrong_record":
        summary["split_identity_sha256"] = summary["row"]["protocol"][
            "split_identity_sha256"
        ] = "b" * 64
    else:
        summary["split_identity_sha256"] = "b" * 64
    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="split"):
        post_hpo_plan.build_plan(
            load_study_manifest(), [summary], candidate_indices_by_arm={ARM: (2,)}
        )


@pytest.mark.parametrize(
    "mutation", ["missing_name", "wrong_record", "wrong_row", "alternate_rule"]
)
def test_plan_load_refuses_changed_identity_or_selection_rule(
    tmp_path, mutation
) -> None:
    summary = _summary(
        arm_name=ARM, backend="dirgnn", config_idx=2, mean_best_metric=0.7
    )
    plan = post_hpo_plan.build_plan(
        load_study_manifest(), [summary], candidate_indices_by_arm={ARM: (2,)}
    )
    if mutation == "missing_name":
        del plan["split_name"]
    elif mutation == "wrong_record":
        plan["split_identity_sha256"] = "b" * 64
    elif mutation == "wrong_row":
        plan["rows"][0]["selected_hpo_row"]["protocol"]["split_identity_sha256"] = (
            "b" * 64
        )
    else:
        plan["selection_rule"] = "q1"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(post_hpo_plan.PostHPOPlanError, match="split|selection rule"):
        post_hpo_plan.load_plan(path)
