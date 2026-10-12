"""Tests for the evaluation of score records."""

import json
import sys
from types import SimpleNamespace

import pytest

from scripts import evaluate_interpbench_secondary_metrics as evaluation


@pytest.fixture
def score_case(monkeypatch):
    payload = {
        "case_id": "2",
        "scores": [1.0, 2.0],
        "ordered_edge_identities": ["e0", "e1"],
    }
    loaders = {"validation": object(), "test": object()}
    runtime = SimpleNamespace(
        context=SimpleNamespace(
            case_id="2",
            raw_edge_identities=("e0", "e1"),
            ll_model=object(),
            graph_data=object(),
        ),
        behavior_splits=SimpleNamespace(
            **{
                name: SimpleNamespace(dataloader=loader)
                for name, loader in loaders.items()
            }
        ),
        metric=object(),
        settings={"examples_per_split": 100},
    )
    observed = []
    monkeypatch.setattr(evaluation, "mib_scores", lambda raw, *, semantics: raw)
    monkeypatch.setattr(
        evaluation, "evaluate_mib_structural_curve", lambda *args, **kwargs: {}
    )

    def evaluate_behavior(*args, **kwargs):
        observed.append((kwargs["dataloader"], kwargs["score_transform"]))
        return SimpleNamespace(to_dict=lambda: {"cmd": 0.2, "cpr": 0.4})

    monkeypatch.setattr(
        evaluation, "evaluate_official_mib_score_vector", evaluate_behavior
    )
    return payload, runtime, loaders, observed


@pytest.mark.parametrize("split", ("test", "validation"))
def test_score_record_uses_and_records_requested_split(score_case, split):
    payload, runtime, loaders, observed = score_case
    kwargs = {"split": split} if split == "validation" else {}
    result = evaluation.evaluate_score_record(
        payload,
        runtime=runtime,
        method_id="eap",
        seed=1234,
        semantics="signed_attribution",
        sampler="top_k",
        **kwargs,
    )
    assert observed == [(loaders[split], "identity")]
    assert result["evaluation_split"] == split
    assert result["score_transform"] == "identity"
    assert result["behavioral_curve"] == {"cmd": 0.2, "cpr": 0.4}


def test_score_record_rejects_unknown_split(score_case):
    payload, runtime, _, observed = score_case
    with pytest.raises(ValueError, match="Evaluation split"):
        evaluation.evaluate_score_record(
            payload,
            runtime=runtime,
            method_id="eap",
            seed=1234,
            semantics="signed_attribution",
            sampler="top_k",
            split="heldout",
        )
    assert not observed


def test_score_record_forwards_absolute_selection_to_both_curves(
    score_case, monkeypatch
):
    payload, runtime, loaders, observed = score_case
    structural = []
    monkeypatch.setattr(
        evaluation,
        "evaluate_mib_structural_curve",
        lambda *args, **kwargs: structural.append(kwargs["score_transform"]) or {},
    )
    result = evaluation.evaluate_score_record(
        payload,
        runtime=runtime,
        method_id="eap",
        seed=1234,
        semantics="signed_attribution",
        sampler="greedy",
        score_transform="absolute",
    )
    assert structural == ["absolute"]
    assert observed == [(loaders["test"], "absolute")]
    assert result["score_transform"] == "absolute"


@pytest.mark.parametrize(
    "split_args, expected", (([], "test"), (["--split", "validation"], "validation"))
)
def test_cli_passes_split_to_evaluator(tmp_path, monkeypatch, split_args, expected):
    scores, output = tmp_path / "scores.json", tmp_path / "evaluation.json"
    scores.write_text(json.dumps({"case_id": "2"}))
    monkeypatch.setattr(evaluation, "load_case_runtime", lambda **kwargs: object())
    monkeypatch.setattr(
        evaluation,
        "evaluate_score_record",
        lambda payload, **kwargs: {"evaluation_split": kwargs["split"]},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_interpbench_secondary_metrics",
            "--scores",
            str(scores),
            "--method-id",
            "eap",
            "--seed",
            "1234",
            "--semantics",
            "signed_attribution",
            "--sampler",
            "top_k",
            "--output",
            str(output),
            *split_args,
        ],
    )
    evaluation.main()
    assert json.loads(output.read_text()) == {"evaluation_split": expected}
