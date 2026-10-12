"""Tests for summarizing evaluations and selecting the scores and sampling method on validation data."""

import csv
import json

import pytest

from mi.evaluation.official_mib_api import MIB_OFFICIAL_PERCENTAGES
from scripts.export_log_tables import export
from scripts.summarize_evaluations import (
    select_validation_pipeline,
    summarize,
    summarize_records,
)


def evaluation(sampler="top_k", transform="identity"):
    return {
        "case_id": "2",
        "seed": 0,
        "method_id": "eap",
        "sampler": sampler,
        "score_transform": transform,
        "evaluation_split": "test",
        "score_semantics": "signed_attribution",
        "behavioral_protocol": "fidelity",
        "evaluation_settings": {"metric": "negative_kl", "examples_per_split": 100},
        "behavioral_curve": {"cmd": 0.1, "cpr": 0.7},
        "structural_curve": {
            "budget_unit": "native_edge",
            "rounding": "ceil",
            "ground_truth_size": {
                "tpr": 1 / 3,
                "official_evaluation": {
                    "edges": {"true_positive_count": 3, "false_positive_count": 1}
                },
            },
            "points": [
                {
                    "fraction": fraction,
                    "fpr": index / 9,
                    "tpr": index / 9,
                    "official_evaluation": {
                        "edges": {
                            "true_positive_count": index,
                            "false_positive_count": index,
                        }
                    },
                }
                for index, fraction in enumerate(MIB_OFFICIAL_PERCENTAGES)
            ],
        },
    }


def test_summary_rejects_missing_mislabeled_and_mixed_replicates(tmp_path):
    root = tmp_path / "eap"
    cell = root / "2" / "s0" / "evaluation.json"
    cell.parent.mkdir(parents=True)
    result = evaluation()
    cell.write_text(json.dumps(result))
    summary = summarize(root, ["2"], [0])
    assert summary["metrics"]["cmd"]["mean"] == 0.1
    assert summary["metrics"]["trapezoidal_auroc"]["mean"] == pytest.approx(0.5)
    assert summary["metrics"]["average_precision"]["mean"] == pytest.approx(0.5)
    assert summary["metrics"]["precision_at_0.001"]["mean"] == 0.0
    assert summary["metrics"]["recall_at_1"]["mean"] == 1.0
    assert summary["metrics"]["precision_at_ground_truth_size"]["mean"] == 0.75
    assert summary["metrics"]["recall_at_ground_truth_size"]["mean"] == 1 / 3
    assert summary["score_transform"] == "identity"
    result.pop("evaluation_split")
    cell.write_text(json.dumps(result))
    assert summarize(root, ["2"], [0])["metrics"]["cmd"]["mean"] == 0.1
    result["evaluation_split"] = "validation"
    cell.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Only test"):
        summarize(root, ["2"], [0])
    result["evaluation_split"] = "test"
    cell.write_text(json.dumps(result))
    with pytest.raises(FileNotFoundError):
        summarize(root, ["2"], [0, 1])
    result["seed"] = 1
    cell.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="does not match its path"):
        summarize(root, ["2"], [0])
    result["seed"] = 0
    cell.write_text(json.dumps(result))
    other = root / "2" / "s1" / "evaluation.json"
    other.parent.mkdir()
    result.update(seed=1, sampler="greedy")
    other.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="must share the same protocol and settings"):
        summarize(root, ["2"], [0, 1])


def test_export_keeps_samplers_distinct_and_rejects_duplicate_summaries(tmp_path):
    summaries = []
    for sampler in ("top_k", "greedy"):
        root = tmp_path / sampler / "eap"
        cell = root / "2" / "s0" / "evaluation.json"
        cell.parent.mkdir(parents=True)
        cell.write_text(json.dumps(evaluation(sampler)))
        summaries.append(summarize(root, ["2"], [0]))
    export(summaries, tmp_path / "tables")
    with (tmp_path / "tables/figure-data.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["sampler"] for row in rows} == {"top_k", "greedy"}
    levels = [f"{fraction:g}" for fraction in MIB_OFFICIAL_PERCENTAGES]
    assert {row["metric"] for row in rows} == {
        "average_precision",
        "cmd",
        "cpr",
        "trapezoidal_auroc",
        *(
            f"{measure}_at_{level}"
            for measure in ("precision", "recall")
            for level in (*levels, "ground_truth_size")
        ),
    }
    assert {row["score_semantics"] for row in rows} == {"signed_attribution"}
    assert {row["score_transform"] for row in rows} == {"identity"}
    assert r"\pm" not in (tmp_path / "tables/table-rows.tex").read_text()
    with pytest.raises(ValueError, match="Duplicate"):
        export([summaries[0], summaries[0]], tmp_path / "duplicates")


def validation_rows(values, criterion="auroc"):
    return [
        {
            "method_id": "gcl",
            "score_transform": transform,
            "sampler": sampler,
            "case_id": case,
            "seed": seed,
            "evaluation_split": "validation",
            "criterion": criterion,
            "value": value,
        }
        for transform in ("identity", "absolute")
        for sampler, case, seed, value in values
    ]


def test_validation_selection_averages_replicates_then_weights_cases():
    rows = validation_rows(
        [
            ("top_k", "a", 0, 0.8),
            ("top_k", "a", 1, 0.8),
            ("top_k", "b", 0, 0.0),
            ("greedy", "a", 0, 0.6),
            ("greedy", "a", 1, 0.6),
            ("greedy", "b", 0, 1.0),
        ]
    )
    choice = select_validation_pipeline(
        rows,
        expected_case_seeds={"a": (0, 1), "b": (0,)},
        case_weights={"a": 6, "b": 1},
    )
    assert choice["selected_sampler"] == "top_k"
    assert choice["candidate_values"]["identity"] == pytest.approx(
        {"top_k": 4.8 / 7, "greedy": 4.6 / 7}
    )
    assert choice["population"] == [
        {"case_id": "a", "seeds": [0, 1], "weight": 6.0},
        {"case_id": "b", "seeds": [0], "weight": 1.0},
    ]


def test_validation_cmd_minus_cpr_is_minimized_and_ties_use_top_k():
    rows = validation_rows(
        [("top_k", "a", 0, 0.2), ("greedy", "a", 0, 0.1)],
        criterion="cmd_minus_cpr",
    )
    kwargs = {"expected_case_seeds": {"a": (0,)}}
    assert select_validation_pipeline(rows, **kwargs)["selected_sampler"] == "greedy"
    rows[2]["value"] = 0.1
    choice = select_validation_pipeline(rows, **kwargs)
    assert (choice["score_transform"], choice["selected_sampler"]) == (
        "identity",
        "greedy",
    )
    for row in rows:
        row["value"] = 0.2
    choice = select_validation_pipeline(rows, **kwargs)
    assert choice["selected_sampler"] == "top_k"
    assert choice["score_transform"] == "identity"
    assert choice["tie_break"] == "identity before absolute, then top_k before greedy"


def test_validation_selection_rejects_test_values_and_unpaired_coverage():
    rows = validation_rows([("top_k", "a", 0, 0.8), ("greedy", "a", 0, 0.7)])
    kwargs = {"expected_case_seeds": {"a": (0,)}}
    rows[1]["evaluation_split"] = "test"
    with pytest.raises(ValueError, match="validation"):
        select_validation_pipeline(rows, **kwargs)
    rows[1]["evaluation_split"] = "validation"
    rows[1]["case_id"] = "b"
    with pytest.raises(ValueError, match="cover exactly"):
        select_validation_pipeline(rows, **kwargs)


def test_validation_selection_rejects_mixed_duplicate_and_nonfinite_inputs():
    rows = validation_rows([("top_k", "a", 0, 0.8), ("greedy", "a", 0, 0.7)])
    kwargs = {"expected_case_seeds": {"a": (0,)}}
    with pytest.raises(ValueError, match="Duplicate"):
        select_validation_pipeline(rows + [rows[0]], **kwargs)
    rows[1]["criterion"] = "cmd_minus_cpr"
    with pytest.raises(ValueError, match="one method and criterion"):
        select_validation_pipeline(rows, **kwargs)
    rows[1]["criterion"] = "auroc"
    rows[1]["method_id"] = "other"
    with pytest.raises(ValueError, match="one method and criterion"):
        select_validation_pipeline(rows, **kwargs)
    rows[1]["method_id"] = "gcl"
    rows[1]["value"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        select_validation_pipeline(rows, **kwargs)
    rows[1]["value"] = 0.7
    with pytest.raises(ValueError, match="weights"):
        select_validation_pipeline(rows, **kwargs, case_weights={"a": 0})


def test_summary_rejects_missing_and_mixed_score_transforms():
    rows = [evaluation(), evaluation(transform="absolute")]
    rows[1]["seed"] = 1
    with pytest.raises(ValueError, match="must share the same protocol and settings"):
        summarize_records(rows, method="eap", cases=["2"], seeds=[0, 1])
    del rows[0]["score_transform"]
    with pytest.raises(ValueError, match="invalid score_transform"):
        summarize_records(rows[:1], method="eap", cases=["2"], seeds=[0])


def test_summary_preserves_selected_setting_identity():
    record = evaluation()
    record["selected_setting_index"] = 3
    summary = summarize_records([record], method="eap", cases=["2"], seeds=[0])
    assert summary["selected_setting_index_by_case_seed"] == {"2": {"0": 3}}
