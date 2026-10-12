"""Tests for the held-out evaluation of GCL checkpoints."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from mi.data.interpbench_program_analysis import heldout_case_ids
from scripts import evaluate_interpbench_checkpoint as evaluation

HELDOUT_16 = (
    "2",
    "4",
    "11",
    "15",
    "18",
    "21",
    "45",
    "82",
    "97",
    "110",
    "111",
    "113",
    "124",
    "129",
    "130",
    "169",
)


def test_default_cases_follow_the_selected_held_out_inventory(monkeypatch) -> None:
    assert evaluation.resolve_case_ids("") == heldout_case_ids() == HELDOUT_16
    monkeypatch.setattr(evaluation, "heldout_case_ids", lambda: ("1", "2"))
    assert evaluation.resolve_case_ids("") == ("1", "2")
    assert evaluation.resolve_case_ids("2") == ("2",)


@pytest.mark.parametrize("cases", ("999", "2,2", ","))
def test_invalid_held_out_subsets_fail(cases) -> None:
    with pytest.raises(ValueError, match="subset of the held-out set"):
        evaluation.resolve_case_ids(cases)


@pytest.fixture
def checkpoint_pipeline(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    metadata = {
        "backend": "dirgnn",
        "modular_selection": {"graph_learning": "dirgnn"},
        "checkpoint_policy": "best",
        "best_step": 250,
        "trainer_config": {
            "seed": 3,
            "resolved_max_steps": 250,
            "hpo_selection": {
                "config_idx": 11,
                "config": {"hidden_dim": 32},
                "selected_common_step": 250,
                "selected_score_transform": "identity",
                "selected_sampler": "greedy",
            },
        },
        "state_dict": {"weights": torch.ones(2)},
        "optimizer_state": torch.ones(100),
        "best_case_metrics": {"3": {"auroc": 0.9}},
    }
    setup = SimpleNamespace(modular_selection=metadata["modular_selection"])
    companion = {
        "arm_name": "gcl",
        "seed": 3,
        "backend": metadata["backend"],
        "modular_selection": metadata["modular_selection"],
        "selected_config_idx": 11,
        "selected_config": {"hidden_dim": 32},
        "selected_common_step": 250,
        "selected_score_transform": "identity",
        "selected_sampler": "greedy",
        "split_name": "split_b",
        "split_identity_sha256": evaluation.structural_split_record_identity(),
        "checkpoint_relative_path": "checkpoint.pt",
    }
    checkpoint.with_name("result.json").write_text(json.dumps(companion))
    predictions, runtimes, evaluations = [], [], []

    def predict(**kwargs):
        predictions.append(kwargs)
        return object(), SimpleNamespace(
            scores=torch.tensor([-3.0, 2.0]),
            ordered_edge_identities=("input->m0", "m0->logits"),
        )

    def load_runtime(**kwargs):
        runtimes.append(kwargs)
        return kwargs["case_id"]

    def evaluate(payload, **kwargs):
        evaluations.append((payload, kwargs))
        return {
            **payload,
            "sampler": kwargs["sampler"],
            "score_transform": kwargs["score_transform"],
            "runtime_case": kwargs["runtime"],
        }

    monkeypatch.setattr(
        evaluation,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda *args, **kwargs: (metadata, setup),
    )
    monkeypatch.setattr(
        evaluation,
        "select_runtime_interpbench_case_stores",
        lambda **kwargs: {case: case for case in kwargs["case_ids"]},
    )
    monkeypatch.setattr(
        evaluation, "predict_official_interpbench_score_vector", predict
    )
    monkeypatch.setattr(evaluation, "load_case_runtime", load_runtime)
    monkeypatch.setattr(evaluation, "evaluate_score_record", evaluate)
    return checkpoint, metadata, predictions, runtimes, evaluations


def test_each_case_is_predicted_once_and_both_orderings_preserve_its_identity(
    checkpoint_pipeline,
    tmp_path,
) -> None:
    checkpoint, _, predictions, runtimes, evaluated = checkpoint_pipeline
    selection = json.loads(checkpoint.with_name("result.json").read_text())
    del selection["checkpoint_relative_path"]
    summary = evaluation.evaluate_checkpoint(
        checkpoint=checkpoint,
        output_dir=tmp_path / "out",
        case_ids=("3", "4"),
        method_id="gcl",
        seed=3,
        selection=selection,
        eval_example_count=70,
        support_materialize_batch_size=5,
    )

    assert len(predictions) == len(runtimes) == 2
    assert all(call["eval_example_count"] == 70 for call in predictions)
    assert runtimes == [{"case_id": case, "device": "cuda:0"} for case in ("3", "4")]
    assert {
        (payload["case_id"], args["score_transform"], args["sampler"])
        for payload, args in evaluated
    } == {
        (case, transform, sampler)
        for case in ("3", "4")
        for transform in evaluation.SCORE_TRANSFORMS
        for sampler in evaluation.SAMPLERS
    }
    assert all(args["semantics"] == "keep_logit" for _, args in evaluated)
    producer = summary["producer"]
    assert producer["checkpoint_name"] == "checkpoint.pt"
    assert producer["checkpoint_metadata"] == {
        "backend": "dirgnn",
        "modular_selection": {"graph_learning": "dirgnn"},
        "checkpoint_policy": "best",
        "best_step": 250,
        "trainer_config": {
            "seed": 3,
            "resolved_max_steps": 250,
            "hpo_selection": {
                "config_idx": 11,
                "config": {"hidden_dim": 32},
                "selected_common_step": 250,
                "selected_score_transform": "identity",
                "selected_sampler": "greedy",
            },
        },
    }
    assert producer["selection"] == selection
    assert producer["support_features"] == {
        "example_count": 70,
        "materialize_batch_size": 5,
    }
    assert "case_metrics" not in summary and "mean_metrics" not in summary
    for case, relative in summary["score_relative_paths"].items():
        scores = json.loads((tmp_path / "out" / relative).read_text())
        assert scores["scores"] == [-3.0, 2.0]
        assert scores["score_semantics"] == "keep_logit"
        assert scores["ordered_edge_identities"] == ["input->m0", "m0->logits"]
        assert (scores["case_id"], scores["method_id"], scores["seed"]) == (
            case,
            "gcl",
            3,
        )
        for transform in evaluation.SCORE_TRANSFORMS:
            for sampler in evaluation.SAMPLERS:
                relative = summary["evaluation_relative_paths"][transform][sampler][
                    case
                ]
                assert relative.startswith(f"{transform}/{sampler}/")
                record = json.loads((tmp_path / "out" / relative).read_text())
                assert (record["score_transform"], record["sampler"]) == (
                    transform,
                    sampler,
                )
                assert record["producer"] == producer


def test_requested_seed_must_match_the_saved_training_seed(
    checkpoint_pipeline, tmp_path
) -> None:
    checkpoint, _, predictions, _, _ = checkpoint_pipeline
    with pytest.raises(ValueError, match="training seed"):
        evaluation.evaluate_checkpoint(
            checkpoint=checkpoint,
            output_dir=tmp_path / "out",
            case_ids=("3",),
            method_id="gcl",
            seed=4,
        )
    assert predictions == []


def test_parser_requires_method_and_seed_and_preserves_device_and_split_defaults() -> (
    None
):
    argv = [
        "--checkpoint",
        "checkpoint.pt",
        "--output-dir",
        "out",
        "--method-id",
        "gcl",
        "--seed",
        "3",
    ]
    args = evaluation.build_parser().parse_args(argv)
    assert (args.method_id, args.seed, args.split) == ("gcl", 3, "split_b")
    assert args.device == args.runtime_feature_device == "cuda:0"
    assert args.case_ids == "" and args.eval_example_count == 100
    assert (
        evaluation.build_parser().parse_args([*argv, "--split", "split_b"]).split
        == "split_b"
    )
    with pytest.raises(SystemExit):
        evaluation.build_parser().parse_args(argv[:-2])
    with pytest.raises(SystemExit):
        evaluation.build_parser().parse_args([*argv, "--split", "B-1"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("split_name", "main"),
        ("split_identity_sha256", "0" * 64),
        ("selected_config_idx", 12),
        ("selected_config", {"hidden_dim": 64}),
        ("checkpoint_relative_path", "other.pt"),
        ("arm_name", "other"),
    ],
)
def test_standalone_checkpoint_rejects_a_mismatched_companion(
    checkpoint_pipeline,
    tmp_path,
    key,
    value,
) -> None:
    checkpoint, _, predictions, _, _ = checkpoint_pipeline
    path = checkpoint.with_name("result.json")
    companion = json.loads(path.read_text())
    companion[key] = value
    path.write_text(json.dumps(companion))
    with pytest.raises(ValueError):
        evaluation.evaluate_checkpoint(
            checkpoint=checkpoint,
            output_dir=tmp_path / "out",
            case_ids=("2",),
            method_id="gcl",
            seed=3,
        )
    assert predictions == []


def test_standalone_checkpoint_preserves_its_companion_selection(
    checkpoint_pipeline, tmp_path
):
    checkpoint, _, _, _, _ = checkpoint_pipeline
    result = evaluation.evaluate_checkpoint(
        checkpoint=checkpoint,
        output_dir=tmp_path / "out",
        case_ids=("2",),
        method_id="gcl",
        seed=3,
    )
    assert result["producer"]["selection"]["split_name"] == "split_b"
    assert result["producer"]["selection"]["selected_config_idx"] == 11


@pytest.mark.parametrize("field", ["best_step", "resolved_max_steps"])
def test_final_checkpoint_rejects_truncated_training(checkpoint_pipeline, field):
    checkpoint, metadata, *_ = checkpoint_pipeline
    if field == "best_step":
        metadata[field] = 120
    else:
        metadata["trainer_config"][field] = 120
    with pytest.raises(ValueError, match="selected training duration"):
        evaluation._checkpoint_selection(checkpoint, metadata, None, "gcl", 3)
