"""Tests for ``post_hpo_worker``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.study import load_study_manifest
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    structural_split_record_identity,
)
from scripts import post_hpo_worker
from scripts.post_hpo_plan import PostHPOPlanError

MANIFEST = load_study_manifest(hpo_profile="screening")
ARM = "feature_attention_raw_component_dirgnn_no_edges"


def _row(
    *, backend: str = "dirgnn", convolution: str | None = None
) -> dict[str, object]:
    arm = MANIFEST.arm(ARM)
    config: dict[str, object] = {
        "backend": backend,
        "study_arm_name": ARM,
        "hidden_dim": 64,
        "num_layers": 2,
        "learning_rate": 0.0003,
    }
    if convolution is not None:
        config["dirgnn_convolution"] = convolution
    return {
        "row_index": 0,
        "arm_name": ARM,
        "backend": backend,
        "operator": arm.operator,
        "promotion_eligible": True,
        "modular_selection": {
            "feature_creation": "raw_features",
            "feature_alignment": "feature_attention",
            "graph_representation": "component_graph",
            "graph_learning": backend,
            "graph_connectivity": "no_edges",
        },
        "selected_config_idx": 11,
        "selected_common_step": 250,
        "selected_score_transform": "identity",
        "selected_sampler": "top_k",
        "selected_hpo_row": {
            "backend": backend,
            "config_idx": 11,
            "selected_score_transform": "identity",
            "selected_sampler": "top_k",
            "config": config,
            "protocol": {"split_identity_sha256": structural_split_record_identity()},
        },
    }


def test_training_argv_promotes_the_planned_row(tmp_path: Path) -> None:
    argv = post_hpo_worker.training_argv(
        _row(),
        plan_path=tmp_path / "post_hpo_plan.json",
        output_dir=tmp_path / "train",
        seed=3,
        runtime_feature_batch_size=8,
    )

    assert argv[2:4] == ["-m", "scripts.train_graph_learner"]
    pairs = dict(zip(argv[4::2], argv[5::2], strict=False))
    assert pairs["--feature-source"] == "runtime"
    assert pairs["--device"] == "cuda:0"
    assert pairs["--post-hpo-plan"] == str(tmp_path / "post_hpo_plan.json")
    assert pairs["--post-hpo-row-index"] == "0"
    assert pairs["--seed"] == "3"
    assert set(pairs) == {
        "--feature-source",
        "--runtime-feature-device",
        "--runtime-feature-batch-size",
        "--output-dir",
        "--device",
        "--post-hpo-plan",
        "--post-hpo-row-index",
        "--seed",
        "--split",
    }


def test_training_argv_tells_the_trainer_its_split(tmp_path: Path) -> None:
    """``train_graph_learner`` runs in a separate process and does not inherit the selected split."""
    default = post_hpo_worker.training_argv(
        _row(),
        plan_path=tmp_path / "plan.json",
        output_dir=tmp_path / "train",
        seed=0,
        runtime_feature_batch_size=8,
    )
    named = post_hpo_worker.training_argv(
        _row(),
        plan_path=tmp_path / "plan.json",
        output_dir=tmp_path / "train",
        seed=0,
        runtime_feature_batch_size=8,
        split_name=DEFAULT_STRUCTURAL_SPLIT_NAME,
    )

    assert default[default.index("--split") + 1] == DEFAULT_STRUCTURAL_SPLIT_NAME
    assert named[named.index("--split") + 1] == DEFAULT_STRUCTURAL_SPLIT_NAME


def test_worker_refuses_a_plan_of_another_split(tmp_path: Path, monkeypatch) -> None:
    plan = {
        "schema_version": 1,
        "manifest_id": MANIFEST.manifest_id,
        "hpo_profile": "screening",
        "post_hpo_seeds": [0],
        "split_name": "main",
        "rows": [_row()],
        "split_identity_sha256": structural_split_record_identity(),
    }
    path = tmp_path / "post_hpo_plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(post_hpo_worker, "get_data_dir", lambda: tmp_path)

    with pytest.raises((PostHPOPlanError, ValueError), match="split"):
        post_hpo_worker.run_post_hpo_task(
            plan=path, arm_name=ARM, seed=0, raw_case_ids="2"
        )


@pytest.mark.parametrize("field", ["split_name", "split_identity_sha256"])
def test_worker_refuses_an_unidentified_plan(field, tmp_path):
    plan = {
        "schema_version": 1,
        "manifest_id": MANIFEST.manifest_id,
        "hpo_profile": "screening",
        "post_hpo_seeds": [0],
        "rows": [_row()],
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": structural_split_record_identity(),
    }
    del plan[field]
    path = tmp_path / "post_hpo_plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(PostHPOPlanError, match="split"):
        post_hpo_worker.run_post_hpo_task(plan=path, arm_name=ARM, seed=0)


def test_seed_result_dir_is_the_layout_the_aggregator_reads(tmp_path: Path) -> None:
    """The result path depends only on the GCL configuration, hyperparameter setting, and seed."""
    assert (
        post_hpo_worker.seed_result_dir(tmp_path, arm_name=ARM, config_idx=7, seed=2)
        == tmp_path / ARM / "c07" / "s2"
    )


def test_a_bare_plan_name_resolves_below_the_staged_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    staged = tmp_path / "input"
    staged.mkdir()
    (staged / "post_hpo_plan.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(post_hpo_worker, "get_data_dir", lambda: staged)

    assert (
        post_hpo_worker._resolve_plan_path("post_hpo_plan.json")
        == (staged / "post_hpo_plan.json").resolve()
    )


def test_a_plan_inside_a_staged_result_archive_is_found(
    tmp_path: Path, monkeypatch
) -> None:
    """The archive of aggregated results unpacks into a directory named after its run."""
    staged = tmp_path / "input"
    unpacked = staged / "hpo-aggregate"
    unpacked.mkdir(parents=True)
    (unpacked / "post_hpo_plan.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(post_hpo_worker, "get_data_dir", lambda: staged)

    assert (
        post_hpo_worker._resolve_plan_path("post_hpo_plan.json")
        == (unpacked / "post_hpo_plan.json").resolve()
    )


def test_two_staged_plans_of_the_same_name_fail_closed(
    tmp_path: Path, monkeypatch
) -> None:
    staged = tmp_path / "input"
    for run_id in ("hpo-aggregate", "hpo-aggregate-rerun"):
        directory = staged / run_id
        directory.mkdir(parents=True)
        (directory / "post_hpo_plan.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(post_hpo_worker, "get_data_dir", lambda: staged)

    with pytest.raises(post_hpo_worker.PostHPOWorkerError, match="More than one"):
        post_hpo_worker._resolve_plan_path("post_hpo_plan.json")


def test_a_missing_plan_fails_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(post_hpo_worker, "get_data_dir", lambda: tmp_path)

    with pytest.raises(
        post_hpo_worker.PostHPOWorkerError, match="No final training plan"
    ):
        post_hpo_worker._resolve_plan_path("absent.json")


def test_training_must_leave_exactly_one_checkpoint(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    train_dir.mkdir()

    with pytest.raises(post_hpo_worker.PostHPOWorkerError, match="Expected one"):
        post_hpo_worker._trained_checkpoint(train_dir)

    (train_dir / "a.pt").write_bytes(b"a")
    assert post_hpo_worker._trained_checkpoint(train_dir).name == "a.pt"

    (train_dir / "b.pt").write_bytes(b"b")
    with pytest.raises(post_hpo_worker.PostHPOWorkerError, match="Expected one"):
        post_hpo_worker._trained_checkpoint(train_dir)


def test_a_row_without_its_selected_configuration_fails_closed() -> None:
    row = _row()
    del row["selected_hpo_row"]

    with pytest.raises(
        post_hpo_worker.PostHPOWorkerError, match="missing selected_hpo_row"
    ):
        post_hpo_worker._selected_config(row)


def test_parser_requires_the_arm_and_seed() -> None:
    args = post_hpo_worker.build_parser().parse_args(["--arm", ARM, "--seed", "4"])

    assert args.arm == ARM
    assert args.seed == 4
    assert args.plan == "post_hpo_plan.json"

    with pytest.raises(SystemExit):
        post_hpo_worker.build_parser().parse_args(["--arm", ARM])


def test_worker_refuses_a_seed_the_plan_does_not_declare(
    tmp_path: Path, monkeypatch
) -> None:
    plan = {
        "schema_version": 1,
        "manifest_id": MANIFEST.manifest_id,
        "hpo_profile": "screening",
        "post_hpo_seeds": [0, 1],
        "rows": [_row()],
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": structural_split_record_identity(),
    }
    path = tmp_path / "post_hpo_plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(post_hpo_worker, "get_data_dir", lambda: tmp_path)

    with pytest.raises(post_hpo_worker.PostHPOWorkerError, match="post_hpo_seeds"):
        post_hpo_worker.run_post_hpo_task(
            plan=path, arm_name=ARM, seed=7, raw_case_ids="2"
        )


def test_worker_refuses_an_arm_that_is_not_promotion_eligible(
    tmp_path: Path, monkeypatch
) -> None:
    row = _row()
    row["promotion_eligible"] = False
    plan = {
        "schema_version": 1,
        "manifest_id": MANIFEST.manifest_id,
        "hpo_profile": "screening",
        "post_hpo_seeds": [0],
        "rows": [row],
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": structural_split_record_identity(),
    }
    path = tmp_path / "post_hpo_plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(post_hpo_worker, "get_data_dir", lambda: tmp_path)

    with pytest.raises(
        post_hpo_worker.PostHPOWorkerError, match="not selected for final training"
    ):
        post_hpo_worker.run_post_hpo_task(
            plan=path, arm_name=ARM, seed=0, raw_case_ids="2"
        )


def test_worker_carries_the_selected_plan_and_seed_into_both_sampler_records(
    tmp_path, monkeypatch
):
    row = _row()
    plan = {
        "schema_version": 1,
        "manifest_id": MANIFEST.manifest_id,
        "hpo_profile": "screening",
        "post_hpo_seeds": [3],
        "rows": [row],
        "selection_rule": "fold_weighted_mean",
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": structural_split_record_identity(),
    }
    path = tmp_path / "post_hpo_plan.json"
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(post_hpo_worker, "get_result_dir", lambda: tmp_path / "results")
    monkeypatch.setattr(post_hpo_worker, "get_output_dir", lambda: tmp_path / "outputs")
    calls = []

    def train(argv, *, check):
        assert check is True
        train_dir = Path(argv[argv.index("--output-dir") + 1])
        train_dir.mkdir(parents=True)
        (train_dir / "best.pt").write_bytes(b"selected-checkpoint")
        (train_dir / "training.json").write_text('{"best_step": 120}')

    def evaluate(**kwargs):
        calls.append(kwargs)
        return {
            "evaluation_contract": "heldout_split_b",
            "case_ids": list(kwargs["case_ids"]),
            "producer": {
                "checkpoint_name": "checkpoint.pt",
                "selection": kwargs["selection"],
            },
            "evaluation_relative_paths": {
                transform: {
                    sampler: {"2": f"{transform}/{sampler}/{ARM}/2/s3/evaluation.json"}
                    for sampler in ("top_k", "greedy")
                }
                for transform in ("identity", "absolute")
            },
        }

    monkeypatch.setattr(post_hpo_worker.subprocess, "run", train)
    monkeypatch.setattr(post_hpo_worker, "evaluate_checkpoint", evaluate)
    result = post_hpo_worker.run_post_hpo_task(
        plan=path, arm_name=ARM, seed=3, raw_case_ids="2"
    )
    assert len(calls) == 1
    call = calls[0]
    assert call["method_id"] == ARM and call["seed"] == 3
    assert call["selection"]["selected_config"] == row["selected_hpo_row"]["config"]
    assert call["selection"]["selected_common_step"] == 250
    assert call["selection"]["selection_rule"] == "fold_weighted_mean"
    assert (
        call["selection"]["split_identity_sha256"] == structural_split_record_identity()
    )
    assert result["schema_version"] == 3
    assert set(result["evaluation_relative_paths"]) == {"identity", "absolute"}
    assert all(
        paths["2"].startswith("evaluation/")
        for samplers in result["evaluation_relative_paths"].values()
        for paths in samplers.values()
    )
    assert "case_metrics" not in result and "mean_metrics" not in result
    destination = post_hpo_worker.seed_result_dir(
        tmp_path / "results", arm_name=ARM, config_idx=11, seed=3
    )
    assert (destination / "checkpoint.pt").read_bytes() == b"selected-checkpoint"
    assert json.loads((destination / "result.json").read_text()) == result
