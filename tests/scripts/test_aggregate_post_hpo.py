"""Tests for the summary of the final training results."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from config.study import load_study_manifest
from mi.evaluation.official_mib_api import MIB_OFFICIAL_PERCENTAGES
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    structural_split_record_identity,
)
from scripts import aggregate_post_hpo

MANIFEST = load_study_manifest(hpo_profile="screening")
ARM = "feature_attention_raw_component_dirgnn"
CASE_IDS = ("2", "4")


def _result(seed=0, *, arm_name=ARM, config_idx=11):
    arm = MANIFEST.arm(arm_name)
    selection = {
        "manifest_id": MANIFEST.manifest_id,
        "hpo_profile": "screening",
        "arm_name": arm_name,
        "backend": arm.grid,
        "operator": arm.operator,
        "modular_selection": arm.modular_selection.to_dict(),
        "seed": seed,
        "selected_config_idx": config_idx,
        "selected_config": {
            "backend": arm.grid,
            "study_arm_name": arm_name,
            "hidden_dim": 64,
        },
        "selected_common_step": 250,
        "selected_score_transform": "identity",
        "selected_sampler": "top_k",
        "selection_rule": "fold_weighted_mean",
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": structural_split_record_identity(),
    }
    producer = {
        "checkpoint_name": "checkpoint.pt",
        "selection": selection,
        "checkpoint_metadata": {"checkpoint_policy": "best", "best_step": 120 + seed},
    }
    result = {
        "schema_version": 3,
        **selection,
        "producer": producer,
        "evaluation_contract": "heldout_split_b",
        "case_ids": list(CASE_IDS),
        "checkpoint_relative_path": "checkpoint.pt",
        "evaluations": {},
    }
    for transform in ("identity", "absolute"):
        result["evaluations"][transform] = {}
        for sampler in ("top_k", "greedy"):
            result["evaluations"][transform][sampler] = [
                {
                    "method_id": arm_name,
                    "case_id": case,
                    "seed": seed,
                    "sampler": sampler,
                    "score_transform": transform,
                    "score_semantics": "keep_logit",
                    "behavioral_protocol": "fidelity",
                    "evaluation_settings": {
                        "metric": "negative_kl",
                        "examples_per_split": 100,
                    },
                    "producer": producer,
                    "behavioral_curve": {
                        "cmd": 0.1 + int(case) / 10 + seed / 5,
                        "cpr": 0.8,
                    },
                    "structural_curve": {
                        "budget_unit": "native_edge",
                        "rounding": "ceil",
                        "ground_truth_size": {
                            "tpr": 1 / 9,
                            "official_evaluation": {
                                "edges": {
                                    "true_positive_count": 1,
                                    "false_positive_count": 0,
                                }
                            },
                        },
                        "points": [
                            {
                                "fraction": fraction,
                                "fpr": index / 9,
                                "tpr": min(9, index + int(sampler == "greedy")) / 9,
                                "official_evaluation": {
                                    "edges": {
                                        "true_positive_count": min(
                                            9, index + int(sampler == "greedy")
                                        ),
                                        "false_positive_count": index,
                                    }
                                },
                            }
                            for index, fraction in enumerate(MIB_OFFICIAL_PERCENTAGES)
                        ],
                    },
                }
                for case in CASE_IDS
            ]
    return result


def _aggregate(results, **kwargs):
    return aggregate_post_hpo.aggregate(
        results, seeds=[0, 1], expected_case_ids=CASE_IDS, **kwargs
    )


def _write(root: Path, result, run_id="run"):
    directory = (
        root
        / run_id
        / result["arm_name"]
        / f"c{result['selected_config_idx']}"
        / f"s{result['seed']}"
    )
    directory.mkdir(parents=True)
    payload = {key: value for key, value in result.items() if key != "evaluations"}
    payload["evaluation_relative_paths"] = {}
    for transform, samplers in result["evaluations"].items():
        payload["evaluation_relative_paths"][transform] = {}
        for sampler, records in samplers.items():
            payload["evaluation_relative_paths"][transform][sampler] = {}
            for record in records:
                relative = f"evaluation/{transform}/{sampler}/{record['case_id']}/evaluation.json"
                path = directory / relative
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(record))
                payload["evaluation_relative_paths"][transform][sampler][
                    record["case_id"]
                ] = relative
    path = directory / "result.json"
    path.write_text(json.dumps(payload))
    return path


def _plan(*, seeds=(0, 1)):
    result = _result()
    selection = {key: result[key] for key in aggregate_post_hpo.CONFIGURATION_FIELDS}
    return {
        "schema_version": 1,
        "manifest_id": MANIFEST.manifest_id,
        "hpo_profile": "screening",
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": structural_split_record_identity(),
        "selection_rule": "fold_weighted_mean",
        "post_hpo_seeds": list(seeds),
        "rows": [
            {
                **selection,
                "row_index": 0,
                "promotion_eligible": True,
                "selected_hpo_row": {
                    "backend": result["backend"],
                    "config_idx": result["selected_config_idx"],
                    "selected_score_transform": result["selected_score_transform"],
                    "selected_sampler": result["selected_sampler"],
                    "config": result["selected_config"],
                    "protocol": {
                        "split_identity_sha256": result["split_identity_sha256"]
                    },
                },
            }
        ],
    }


def test_summary_uses_case_first_statistics_and_preserves_each_checkpoint(tmp_path):
    for seed in (0, 1):
        _write(tmp_path, _result(seed))
    loaded = aggregate_post_hpo.load_promotion_results(tmp_path)
    tables = _aggregate(loaded)
    assert len(tables["summaries"]) == 4
    by_sampler = {
        (summary["score_transform"], summary["sampler"]): summary
        for summary in tables["summaries"]
    }
    top_k, greedy = by_sampler["identity", "top_k"], by_sampler["identity", "greedy"]
    assert set(by_sampler) == {
        (transform, sampler)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    }
    assert top_k["metrics"]["trapezoidal_auroc"]["mean"] == pytest.approx(0.5)
    assert top_k["metrics"]["average_precision"]["mean"] == pytest.approx(0.5)
    assert (
        greedy["metrics"]["trapezoidal_auroc"]["mean"]
        > top_k["metrics"]["trapezoidal_auroc"]["mean"]
    )
    cmd = top_k["metrics"]["cmd"]
    assert cmd["case_values"] == pytest.approx({"2": 0.4, "4": 0.6})
    assert cmd["mean"] == cmd["median"] == pytest.approx(0.5)
    assert cmd["seed_statistic_sample_sd"]["median"] == pytest.approx(0.2 / 2**0.5)
    assert top_k["seeds"] == [0, 1]
    assert top_k["selected_config_idx"] == 11 and top_k["selected_common_step"] == 250
    assert (
        top_k["producer_by_case_seed"]["2"]["0"]["checkpoint_metadata"]["best_step"]
        == 120
    )
    assert (
        top_k["producer_by_case_seed"]["2"]["1"]["checkpoint_metadata"]["best_step"]
        == 121
    )
    assert top_k["evaluation_settings_by_case"]["2"]["examples_per_split"] == 100
    assert "arms" not in tables and "selection_rules" not in tables


def test_expected_replicates_are_required_and_missing_cells_fail():
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError, match="explicit seeds"
    ):
        aggregate_post_hpo.aggregate([_result()], expected_case_ids=CASE_IDS)
    with pytest.raises(ValueError, match="requested cases and seeds"):
        _aggregate([_result()])
    results = [_result(0), _result(1)]
    results[1]["evaluations"]["identity"]["greedy"].pop()
    with pytest.raises(ValueError, match="requested cases and seeds"):
        _aggregate(results)


def test_requested_split_defaults_to_its_full_held_out_inventory():
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError, match="held-out cases exactly"
    ):
        aggregate_post_hpo.aggregate([_result()], seeds=[0])


def test_duplicates_and_multiple_configurations_are_rejected():
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError, match="Two final training results"
    ):
        _aggregate([_result(), _result()])
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError, match="more than one selected"
    ):
        _aggregate([_result(0), _result(1, config_idx=12)])


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("manifest_id", "other", "current study manifest"),
        ("hpo_profile", "unknown", "unknown hyperparameter search profile"),
        ("operator", "other", "does not match GCL configuration"),
        ("selected_config_idx", 9999, "is not in the"),
        ("selected_config", {"backend": "dirgnn", "study_arm_name": "other"}, "not"),
        ("schema_version", 1, "result schema_version"),
    ],
)
def test_current_manifest_and_arm_binding_remain_required(field, value, match):
    result = _result()
    result[field] = value
    with pytest.raises(aggregate_post_hpo.PostHPOAggregationError, match=match):
        _aggregate([result])


@pytest.mark.parametrize(
    "field,value",
    [
        ("split_name", "main"),
        ("split_identity_sha256", "other"),
        ("evaluation_contract", "other"),
        ("case_ids", ["2"]),
    ],
)
def test_incompatible_case_and_split_metadata_fail(field, value):
    results = [_result(0), _result(1)]
    results[1][field] = value
    with pytest.raises(aggregate_post_hpo.PostHPOAggregationError):
        _aggregate(results)


@pytest.mark.parametrize("field", ["split_name", "split_identity_sha256"])
def test_unidentified_results_are_not_relabelled_as_split_b(field):
    results = [_result(0), _result(1)]
    for result in results:
        del result[field]
        del result["producer"]["selection"][field]
    with pytest.raises(aggregate_post_hpo.PostHPOAggregationError, match="split"):
        _aggregate(results)


def test_unanimous_wrong_split_identity_is_rejected():
    results = [_result(0), _result(1)]
    for result in results:
        result["split_identity_sha256"] = "a" * 64
        result["producer"]["selection"]["split_identity_sha256"] = "a" * 64
    with pytest.raises(aggregate_post_hpo.PostHPOAggregationError, match="split"):
        _aggregate(results)


def test_record_producer_and_method_must_match_the_selected_checkpoint():
    results = [_result(0), _result(1)]
    results[1]["evaluations"]["identity"]["top_k"][0] = copy.deepcopy(
        results[1]["evaluations"]["identity"]["top_k"][0]
    )
    results[1]["evaluations"]["identity"]["top_k"][0]["producer"]["checkpoint_name"] = (
        "other.pt"
    )
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError,
        match="Evaluation record does not match",
    ):
        _aggregate(results)
    relabeled = _result()
    relabeled["selected_config_idx"] = 12
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError,
        match="recorded checkpoint selection",
    ):
        _aggregate([relabeled])


def test_plans_verify_selection_and_expected_seeds_without_test_reselection():
    plan = _plan()
    tables = aggregate_post_hpo.aggregate(
        [_result(0), _result(1)], plans=[plan], expected_case_ids=CASE_IDS
    )
    assert tables["selection_plans"] == [
        {
            "selection_rule": "fold_weighted_mean",
            "arms": [{"arm_name": ARM, "selected_config_idx": 11, "seeds": [0, 1]}],
        }
    ]
    plan["rows"][0]["selected_hpo_row"]["config"] = {
        **plan["rows"][0]["selected_hpo_row"]["config"],
        "hidden_dim": 128,
    }
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError,
        match="differ in the selected hyperparameter setting",
    ):
        _aggregate([_result(0), _result(1)], plans=[plan])


def test_plan_validation_step_and_seed_coverage_are_checked():
    plan = _plan()
    plan["rows"][0]["selected_common_step"] = 251
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError, match="selected training duration"
    ):
        _aggregate([_result(0), _result(1)], plans=[plan])
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError, match="seeds do not cover"
    ):
        _aggregate([_result(0), _result(1)], plans=[_plan(seeds=(0, 1, 2))])


def test_loader_rejects_old_exhaustive_results_and_missing_sampler_paths(tmp_path):
    path = _write(tmp_path, _result())
    payload = json.loads(path.read_text())
    payload["schema_version"] = 1
    path.write_text(json.dumps(payload))
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError,
        match="Unsupported final training result",
    ):
        aggregate_post_hpo.load_promotion_results(tmp_path)
    payload["schema_version"] = 3
    del payload["evaluation_relative_paths"]["identity"]["greedy"]
    path.write_text(json.dumps(payload))
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError,
        match="top-k and backward greedy sampling",
    ):
        aggregate_post_hpo.load_promotion_results(tmp_path)


def test_aggregation_rejects_transform_mismatch():
    results = [_result(0), _result(1)]
    results[0]["evaluations"]["absolute"]["top_k"][0]["score_transform"] = "identity"
    with pytest.raises(
        aggregate_post_hpo.PostHPOAggregationError,
        match="Evaluation record does not match",
    ):
        _aggregate(results)
