"""Tests for selecting test summaries on validation data and exporting tables."""

import csv
import json
import sys
from collections import Counter

import pytest

from mi.importance.pg_explainer.study import PG_METHOD
from mi.utils.structural_splits import structural_split_paths
from scripts.export_log_tables import (
    _sp_selected_objective,
    main,
    select_summaries,
    validation_observations,
)
from scripts.run_baselines import PUBLISHED_SWEEP_VALUES


def split_record():
    _, path = structural_split_paths("split_b")
    return json.loads(path.read_text())


def summary(method, sampler, seeds, mean, transform="identity"):
    cases = split_record()["test_case_ids"]
    is_sp = method.startswith("subnetwork_probing_")
    statistics = {name: mean for name in ("mean", "median", "q1", "q3", "min", "max")}
    statistics.update(whisker_low=mean, whisker_high=mean)
    statistics["seed_statistic_sample_sd"] = {
        name: None for name in ("mean", "median", "q1", "q3", "min", "max")
    }
    payload = {
        "method": method,
        "sampler": sampler,
        "seeds": list(seeds),
        "score_semantics": (
            "native_gate_logit"
            if is_sp
            else "signed_attribution"
            if method in ("eap", "eap_ig")
            else "keep_logit"
        ),
        "behavioral_protocol": "fidelity",
        "structural_budget_unit": "native_edge",
        "structural_rounding": "ceil",
        "evaluation_settings_by_case": {case: {} for case in cases},
        "metrics": {"trapezoidal_auroc": statistics},
    }
    if method != "acdc":
        payload["score_transform"] = transform
        field = (
            "selected_setting_index_by_case_seed" if is_sp else "producer_by_case_seed"
        )
        payload[field] = {
            case: {
                str(seed): 0 if is_sp else {"case_id": case, "seed": seed}
                for seed in seeds
            }
            for case in cases
        }
    if method == PG_METHOD or method.startswith("feature_attention_"):
        payload.update(selected_score_transform="identity", selected_sampler="greedy")
    return payload


def observations(method, cases, seeds, criterion, values, transform="identity"):
    return [
        {
            "method_id": method,
            "score_transform": transform,
            "case_id": case,
            "seed": seed,
            "sampler": sampler,
            "evaluation_split": "validation",
            "criterion": criterion,
            "value": values[sampler, case],
            "score_semantics": (
                "signed_attribution" if method in ("eap", "eap_ig") else "keep_logit"
            ),
            "producer": {"case_id": case, "seed": seed},
        }
        for case in cases
        for seed in seeds
        for sampler in ("top_k", "greedy")
    ]


def test_validation_cli_exports_only_the_selected_test_summary(tmp_path, monkeypatch):
    cases = split_record()["test_case_ids"]
    summaries = [
        summary("eap", "top_k", (1234,), 0.99, "identity"),
        summary("eap", "greedy", (1234,), 0.1, "identity"),
        summary("eap", "top_k", (1234,), 0.2, "absolute"),
        summary("eap", "greedy", (1234,), 0.99, "absolute"),
    ]
    summaries.extend(
        summary(PG_METHOD, sampler, range(5), 0.4, transform)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    )
    pg_observations = tmp_path / "pg-validation.json"
    development = split_record()["trainval_case_ids"]
    values = {
        (sampler, case): 0.8 if sampler == "greedy" else 0.2
        for sampler in ("top_k", "greedy")
        for case in development
    }
    pg_observations.write_text(
        json.dumps(
            [
                row
                for transform in ("identity", "absolute")
                for row in observations(
                    PG_METHOD, development, (0,), "auroc", values, transform
                )
            ]
        )
    )
    summaries_path = tmp_path / "summaries.json"
    validation_root = tmp_path / "validation"
    output = tmp_path / "tables"
    summaries_path.write_text(json.dumps({"summaries": summaries}))
    for transform in ("identity", "absolute"):
        for sampler, cmd in (("top_k", 0.2), ("greedy", 0.1)):
            for case in cases:
                path = (
                    validation_root
                    / transform
                    / sampler
                    / "eap"
                    / case
                    / "s1234"
                    / "evaluation.json"
                )
                path.parent.mkdir(parents=True)
                path.write_text(
                    json.dumps(
                        {
                            "method_id": "eap",
                            "case_id": case,
                            "seed": 1234,
                            "sampler": sampler,
                            "score_transform": transform,
                            "score_semantics": "signed_attribution",
                            "producer": {"case_id": case, "seed": 1234},
                            "evaluation_split": "validation",
                            "behavioral_curve": {
                                "cmd": 0.05
                                if transform == "absolute" and sampler == "top_k"
                                else cmd,
                                "cpr": 0.2,
                            },
                        }
                    )
                )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_log_tables",
            "--summaries",
            str(summaries_path),
            "--validation",
            str(validation_root),
            str(pg_observations),
            "--output",
            str(output),
        ],
    )
    main()
    with (output / "figure-data.csv").open() as stream:
        exported = list(csv.DictReader(stream))
    assert [
        (row["method"], row["score_transform"], row["sampler"], row["mean"])
        for row in exported
    ] == [
        ("eap", "absolute", "top_k", "0.2"),
        (PG_METHOD, "identity", "greedy", "0.4"),
    ]
    labels = (output / "table-rows.tex").read_text().split(" & ")[:2]
    assert labels == ["eap", r"trapezoidal\_auroc"]
    choices = json.loads((output / "sampler-selections.json").read_text())["eap"]
    assert (choices["score_transform"], choices["selected_sampler"]) == (
        "absolute",
        "top_k",
    )
    assert choices["criterion"] == "cmd_minus_cpr"
    assert choices["candidate_values"]["identity"] == pytest.approx(
        {"top_k": 0.0, "greedy": -0.1}
    )
    assert choices["candidate_values"]["absolute"] == pytest.approx(
        {"top_k": -0.15, "greedy": -0.1}
    )
    wrong = validation_root / "identity/top_k/eap" / cases[0] / "s1234/evaluation.json"
    record = json.loads(wrong.read_text())
    record["score_semantics"] = "keep_probability"
    wrong.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Validation score semantics"):
        validation_observations(validation_root, summaries)
    record["score_semantics"] = "signed_attribution"
    record["case_id"] = "wrong-case"
    wrong.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="do not match its path"):
        validation_observations(validation_root, summaries)


def test_sp_selection_records_use_minimum_objective_and_lowest_index():
    validation = []
    for index, coefficient in enumerate(PUBLISHED_SWEEP_VALUES):
        curve = (
            {"cmd": 0.25, "cpr": 0.5}
            if index == 0
            else {"cmd": 0.125, "cpr": 0.375}
            if index == 1
            else {"cmd": 1.0, "cpr": 0.0}
        )
        validation.append(
            {
                "setting_index": index,
                "regularization_coefficient": coefficient,
                "curve": {
                    **curve,
                    "score_export": "native_logit",
                    "score_transform": "identity",
                    "subgraph_selection": "top_k",
                },
                "objective": curve["cmd"] - curve["cpr"],
            }
        )
    record = {
        "criterion": "validation CMD minus CPR over one complete score curve",
        "score_transform": "identity",
        "sampler": "top_k",
        "selected_setting_index": 0,
        "validation": list(validation),
    }
    assert _sp_selected_objective(record) == -0.25
    record["selected_setting_index"] = 1
    with pytest.raises(ValueError, match="not the validation minimum"):
        _sp_selected_objective(record)
    record["selected_setting_index"] = 0
    record["validation"][0]["curve"]["score_export"] = "probability"
    with pytest.raises(ValueError, match="different score settings"):
        _sp_selected_objective(record)
    record["validation"][0]["curve"]["score_export"] = "native_logit"
    record["validation"].pop()
    with pytest.raises(ValueError, match="all 16 sweep values"):
        _sp_selected_objective(record)
    record["validation"] = validation + [validation[0]]
    with pytest.raises(ValueError, match="all 16 sweep values"):
        _sp_selected_objective(record)


@pytest.mark.parametrize(
    "method", ("feature_attention_raw_line_dirgnn_gat_qkv_separate", PG_METHOD)
)
def test_development_auroc_uses_canonical_group_weights(method):
    split = split_record()
    cases = split["trainval_case_ids"]
    groups = {case: str(split["case_to_leakage_group"][case]) for case in cases}
    largest = {group for group, _ in Counter(groups.values()).most_common(2)}
    values = {
        (sampler, case): float((groups[case] in largest) == (sampler == "top_k"))
        for case in cases
        for sampler in ("top_k", "greedy")
    }
    rows = [
        row
        for transform in ("identity", "absolute")
        for row in observations(method, cases, (0,), "auroc", values, transform)
    ]
    summaries = [
        summary(method, sampler, range(5), mean, transform)
        for transform in ("identity", "absolute")
        for sampler, mean in (("top_k", 0.99), ("greedy", 0.1))
    ]
    selected, choices = select_summaries(summaries, rows)
    assert selected[0]["sampler"] == "greedy"
    assert len(selected) == 1
    assert choices[method]["score_transform"] == "identity"
    assert choices[method]["candidate_values"]["identity"] == pytest.approx(
        {"top_k": 2 / 7, "greedy": 5 / 7}
    )
    rows[0]["case_id"] = split["test_case_ids"][0]
    with pytest.raises(ValueError, match="cover exactly"):
        select_summaries(summaries, rows)


@pytest.mark.parametrize(
    "method,criterion,case_field,validation_seeds,test_seeds,winning_value",
    [
        (PG_METHOD, "auroc", "trainval_case_ids", (0,), range(5), 0.9),
        ("eap", "cmd_minus_cpr", "test_case_ids", (1234,), (1234,), -0.3),
    ],
)
@pytest.mark.parametrize(
    "winner",
    [
        ("identity", "top_k"),
        ("identity", "greedy"),
        ("absolute", "top_k"),
        ("absolute", "greedy"),
    ],
)
def test_selection_uses_validation_for_all_four_candidates_and_every_test_metric(
    method, criterion, case_field, validation_seeds, test_seeds, winning_value, winner
):
    cases = split_record()[case_field]
    rows, summaries = [], []
    for transform in ("identity", "absolute"):
        values = {
            (sampler, case): winning_value if (transform, sampler) == winner else 0.2
            for case in cases
            for sampler in ("top_k", "greedy")
        }
        rows.extend(
            observations(method, cases, validation_seeds, criterion, values, transform)
        )
        for sampler in ("top_k", "greedy"):
            result = summary(
                method,
                sampler,
                test_seeds,
                0.1 if (transform, sampler) == winner else 0.99,
                transform,
            )
            if method == PG_METHOD:
                result.update(
                    selected_score_transform=winner[0], selected_sampler=winner[1]
                )
            result["metrics"]["cpr"] = dict(result["metrics"]["trapezoidal_auroc"])
            summaries.append(result)
    selected, choices = select_summaries(list(reversed(summaries)), rows)
    assert len(selected) == 1
    assert (selected[0]["score_transform"], selected[0]["sampler"]) == winner
    assert {metric["mean"] for metric in selected[0]["metrics"].values()} == {0.1}
    choice = choices[method]
    assert (choice["score_transform"], choice["selected_sampler"]) == winner
    assert choice["criterion"] == criterion
    assert set(choice["candidate_values"]) == {"identity", "absolute"}
    assert all(
        set(values) == {"top_k", "greedy"}
        for values in choice["candidate_values"].values()
    )


def test_validation_requires_declared_cases_criterion_and_both_test_samplers():
    split = split_record()
    cases = split["test_case_ids"]
    values = {(sampler, case): 0.0 for case in cases for sampler in ("top_k", "greedy")}
    rows = [
        row
        for transform in ("identity", "absolute")
        for row in observations(
            "eap", cases, (1234,), "cmd_minus_cpr", values, transform
        )
    ]
    summaries = [
        summary("eap", sampler, (1234,), 0.5, transform)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    ]
    selected, choices = select_summaries(list(reversed(summaries)), rows)
    assert len(selected) == 1
    assert (choices["eap"]["score_transform"], choices["eap"]["selected_sampler"]) == (
        "identity",
        "top_k",
    )
    assert choices["eap"]["tie_break"] == (
        "identity before absolute, then top_k before greedy"
    )
    with pytest.raises(ValueError, match="both sampling methods"):
        select_summaries(summaries[1:], rows)
    rows[0]["case_id"] = split["trainval_case_ids"][0]
    with pytest.raises(ValueError, match="cover exactly"):
        select_summaries(summaries, rows)
    rows[0]["case_id"] = cases[0]
    rows[0]["seed"] = 0
    with pytest.raises(ValueError, match="cover exactly"):
        select_summaries(summaries, rows)
    rows[0]["seed"] = 1234
    for row in rows:
        row["criterion"] = "auroc"
    with pytest.raises(ValueError, match="Validation criterion differs"):
        select_summaries(summaries, rows)


def test_acdc_keeps_its_native_summary_without_validation_observations():
    native = summary("acdc", "native_circuit", range(5), 0.8)
    assert select_summaries([native], []) == ([native], {})
    native["evaluation_settings_by_case"].pop(split_record()["test_case_ids"][0])
    native["evaluation_settings_by_case"][split_record()["trainval_case_ids"][0]] = {}
    with pytest.raises(ValueError, match="16 held-out cases"):
        select_summaries([native], [])
    native["evaluation_settings_by_case"] = {
        case: {} for case in split_record()["test_case_ids"]
    }
    native["evaluation_split"] = "validation"
    with pytest.raises(ValueError, match="Only test summaries"):
        select_summaries([native], [])
    native.pop("evaluation_split")
    with pytest.raises(ValueError, match="cover exactly the methods and scores"):
        select_summaries(
            [native],
            [
                {
                    "method_id": "eap",
                    "score_transform": "identity",
                    "score_semantics": "signed_attribution",
                }
            ],
        )


def test_selection_requires_both_transforms_and_rejects_relabeling():
    cases = split_record()["test_case_ids"]
    values = {(sampler, case): 0.0 for case in cases for sampler in ("top_k", "greedy")}
    summaries = [
        summary("eap", sampler, (1234,), 0.5, transform)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    ]
    rows = [
        row
        for transform in ("identity", "absolute")
        for row in observations(
            "eap", cases, (1234,), "cmd_minus_cpr", values, transform
        )
    ]
    with pytest.raises(ValueError, match="Both raw and absolute scores"):
        select_summaries(summaries[:2], rows[: 2 * len(cases)])
    rows[0]["score_transform"] = "absolute"
    with pytest.raises(ValueError, match="Duplicate validation observation"):
        select_summaries(summaries, rows)


def test_selection_rejects_old_score_semantics_and_missing_transform():
    cases = split_record()["test_case_ids"]
    values = {(sampler, case): 0.0 for case in cases for sampler in ("top_k", "greedy")}
    summaries = [
        summary(PG_METHOD, sampler, range(5), 0.5, transform)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    ]
    rows = [
        row
        for transform in ("identity", "absolute")
        for row in observations(PG_METHOD, cases, (0,), "auroc", values, transform)
    ]
    summaries[0]["score_semantics"] = "keep_probability"
    with pytest.raises(ValueError, match="incompatible"):
        select_summaries(summaries, rows)
    summaries[1]["score_semantics"] = "keep_probability"
    with pytest.raises(ValueError, match="Score semantics differ"):
        select_summaries(summaries, rows)
    del summaries[0]["score_transform"]
    with pytest.raises(ValueError, match="Expected score_transform"):
        select_summaries(summaries, rows)


def test_selection_binds_shared_score_producers():
    cases = split_record()["test_case_ids"]
    values = {(sampler, case): 0.0 for case in cases for sampler in ("top_k", "greedy")}
    summaries = [
        summary("eap", sampler, (1234,), 0.5, transform)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    ]
    rows = [
        row
        for transform in ("identity", "absolute")
        for row in observations(
            "eap", cases, (1234,), "cmd_minus_cpr", values, transform
        )
    ]
    summaries[2]["producer_by_case_seed"][cases[0]]["1234"] = {"other": True}
    with pytest.raises(ValueError, match="incompatible"):
        select_summaries(summaries, rows)
    summaries[2]["producer_by_case_seed"][cases[0]]["1234"] = {
        "case_id": cases[0],
        "seed": 1234,
    }
    rows[0]["producer"] = {"other": True}
    with pytest.raises(ValueError, match="come from different runs"):
        select_summaries(summaries, rows)


def test_sp_test_setting_matches_each_validation_selection():
    method = "subnetwork_probing_edgewise"
    cases = split_record()["test_case_ids"]
    seeds = range(5)
    summaries = [
        summary(method, sampler, seeds, 0.5, transform)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    ]
    rows = [
        {
            "method_id": method,
            "score_transform": transform,
            "case_id": case,
            "seed": seed,
            "sampler": sampler,
            "evaluation_split": "validation",
            "criterion": "cmd_minus_cpr",
            "score_semantics": "native_gate_logit",
            "value": 0.1 if sampler == "greedy" else 0.2,
            "selected_setting_index": 0,
        }
        for transform in ("identity", "absolute")
        for case in cases
        for seed in seeds
        for sampler in ("top_k", "greedy")
    ]
    selected, choices = select_summaries(summaries, rows)
    assert selected == [summaries[1]]
    assert (
        choices[method]["score_transform"],
        choices[method]["selected_sampler"],
    ) == ("identity", "greedy")
    summaries[3]["selected_setting_index_by_case_seed"][cases[0]]["0"] = 1
    with pytest.raises(ValueError, match="test setting differs"):
        select_summaries(summaries, rows)


def test_reads_generated_flat_validation_observations(tmp_path):
    path = tmp_path / "validation_observations.json"
    path.write_text('[{"method_id": "example", "value": 0.8}]')
    assert validation_observations(path, []) == [{"method_id": "example", "value": 0.8}]


def test_rejects_nonlist_validation_observations(tmp_path):
    path = tmp_path / "validation_observations.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="flat list"):
        validation_observations(path, [])
