from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from config.graph_learning_hpo import STUDY_MANIFEST, enumerate_hpo_configs
from mi.data.feature_bank import FeatureBankMetadata
from mi.data.feature_bank_dataset import FeatureBankSplit
from mi.data.interpbench_program_analysis import load_structural_program_split_record
from mi.importance.feature_alignment import FeatureAttentionAlignmentSpec
from mi.importance.hpo.protocol import GROUPED_STRUCTURAL_HPO_PROTOCOL
from mi.importance.training.graph_learner import (
    LineGraphBackendSetup,
    current_component_edge_pipeline_contract,
    current_dagformer_operator_contract,
    current_dirgnn_operator_contract,
)
from mi.importance.training.graph_trainer import LineGraphTrainResult, TrainSnapshot
from mi.utils.structural_splits import DEFAULT_STRUCTURAL_SPLIT_NAME
from scripts import train_graph_learner as script
from scripts.post_hpo_plan import PLAN_SCHEMA_VERSION


def _selected_plan(arm_name: str, config_idx: int) -> dict[str, object]:
    arm = STUDY_MANIFEST.arm(arm_name)
    config = enumerate_hpo_configs(arm.name)[config_idx]
    record = load_structural_program_split_record()
    selection = arm.modular_selection
    protocol = {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "max_steps": 1000,
        "eval_every_steps": 100,
        "patience_evals": 5,
        "early_stopping_min_delta": 0.0,
        "feature_source": "runtime",
        "feature_bank_root": "",
        "case_ids": list(record.trainval_case_ids),
        "full_case_bank_ids": list(record.trainval_case_ids),
        "test_case_ids": list(record.test_case_ids),
        "held_out_skeleton_ids": list(record.held_out_skeleton_ids),
        "split_identity_sha256": record.split_identity_sha256,
        "modular_selection": selection.to_dict(),
        "graph_connectivity": selection.graph_connectivity,
        "is_graph_agnostic_control": selection.is_graph_agnostic_control,
        "svd_processing": "no_svd",
        "support_example_limit": 4,
        "alignment_input_dim": config["alignment_input_dim"],
        "feature_attention_contract": "tabpfn_1d_feature_module",
        "feature_attention_max_batch_size": 32768,
        **{
            key: config[key]
            for key in (
                "feature_attention_role_dim",
                "feature_attention_num_layers",
                "feature_attention_num_heads",
            )
        },
        "study": {
            "manifest_id": STUDY_MANIFEST.manifest_id,
            "arm_name": arm.name,
            "operator_contract": STUDY_MANIFEST.operator_contract(arm),
        },
    }
    selected = {
        "backend": arm.grid,
        "config_idx": config_idx,
        "config": config,
        "selected_common_step": 300,
        "selected_score_transform": "identity",
        "selected_sampler": "top_k",
        "mean_best_step": 340.0,
        "mean_best_metric": 0.8,
        "is_complete": True,
        "selection_metric_contract_ok": True,
        "modular_selection": selection.to_dict(),
        "graph_connectivity": selection.graph_connectivity,
        "is_graph_agnostic_control": selection.is_graph_agnostic_control,
        "component_edge_pipeline_contract": current_component_edge_pipeline_contract(
            selection
        ),
        "svd_processing": "no_svd",
        "svd_rank_semantics": "none",
        "svd_rank_value": None,
        "protocol": protocol,
        "history_refs": ["fold-0/metrics.json", "history.json"],
    }
    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "manifest_id": STUDY_MANIFEST.manifest_id,
        "hpo_profile": "full",
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": record.split_identity_sha256,
        "selection_rule": "fold_weighted_mean",
        "post_hpo_seeds": [0, 1, 2, 3, 4],
        "rows": [
            {
                "row_index": 0,
                "arm_name": arm.name,
                "backend": arm.grid,
                "operator": arm.operator,
                "promotion_eligible": arm.promotion_eligible,
                "modular_selection": selection.to_dict(),
                "selected_config_idx": config_idx,
                "selected_common_step": 300,
                "selected_score_transform": "identity",
                "selected_sampler": "top_k",
                "selected_hpo_row": selected,
            }
        ],
    }


@pytest.fixture(
    params=[
        ("feature_attention_raw_line_dirgnn_gat_qkv_separate", 68),
        ("feature_attention_raw_component_dagformer_quadratic", 89),
    ],
    ids=["dirgnn-gat-separate", "dagformer-quadratic"],
)
def selected_training(request, monkeypatch, tmp_path):
    plan = _selected_plan(*request.param)
    row = plan["rows"][0]
    arm = STUDY_MANIFEST.arm(row["arm_name"])
    plan_path = tmp_path / "plan.json"
    output = tmp_path / "train"
    record = load_structural_program_split_record()
    stores = {case_id: SimpleNamespace() for case_id in record.trainval_case_ids}
    model = torch.nn.Linear(2, 1)
    alignment_spec = FeatureAttentionAlignmentSpec(
        input_dim=96,
        feature_creation="raw_features",
        role_dim=16,
        role_slot_count=6,
        component_node_roles=arm.modular_selection.graph_representation
        == "component_graph",
        num_layers=1,
        num_heads=8,
    )
    setup = LineGraphBackendSetup(
        backend=arm.grid,
        modular_selection=arm.modular_selection,
        model=model,
        predict_fn=MagicMock(),
        feature_alignment_spec=alignment_spec,
        top_k=None,
        support_reduce="mean",
        feature_metadata=FeatureBankMetadata(),
        run_label=arm.name,
        checkpoint_name="checkpoint.pt",
        metrics_name="metrics.json",
        graph_connectivity=arm.modular_selection.graph_connectivity,
        dagformer_operator_contract=(
            current_dagformer_operator_contract() if arm.grid == "dagformer" else None
        ),
        dirgnn_operator_contract=(
            current_dirgnn_operator_contract("gat") if arm.grid == "dirgnn" else None
        ),
    )
    build = MagicMock(return_value=setup)
    result = LineGraphTrainResult(
        losses=[0.8, 0.4],
        train_history=[
            TrainSnapshot(step=1, metrics={"bce": 0.8}),
            TrainSnapshot(step=300, metrics={"bce": 0.4}),
        ],
        validation_history=[],
        best_step=300,
        best_metric=0.0,
        final_loss=0.4,
        best_metrics={},
        final_metrics={"bce": 0.4},
    )
    train = MagicMock(return_value=result)
    create = MagicMock(return_value=SimpleNamespace(train=train))
    runtime_stores = MagicMock(return_value=stores)
    preflight = MagicMock()
    monkeypatch.setenv("MI_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(script, "build_line_graph_backend", build)
    monkeypatch.setattr(script, "create_line_graph_trainer", create)
    monkeypatch.setattr(
        script, "select_runtime_interpbench_case_stores", runtime_stores
    )
    monkeypatch.setattr(script, "preflight_support_pool_contracts", preflight)
    monkeypatch.setattr(script, "validate_store_metadata_compatibility", MagicMock())
    monkeypatch.setattr(
        script,
        "resolve_staged_maintained_interpbench_case_ids",
        lambda **kwargs: (
            list(record.trainval_case_ids)
            if kwargs["purpose"] == "train"
            else list(record.test_case_ids)
        ),
    )

    def run(*extra_args):
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        monkeypatch.setattr(
            script.sys,
            "argv",
            [
                "train_graph_learner.py",
                "--post-hpo-plan",
                str(plan_path),
                "--post-hpo-row-index",
                "0",
                "--output-dir",
                str(output),
                "--feature-source",
                "runtime",
                "--runtime-feature-device",
                "cpu",
                "--runtime-feature-batch-size",
                "2",
                "--device",
                "cpu",
                "--seed",
                "3",
                *extra_args,
            ],
        )
        script.main()

    return SimpleNamespace(
        run=run,
        plan=plan,
        row=row,
        arm=arm,
        record=record,
        output=output,
        setup=setup,
        build=build,
        create=create,
        train=train,
        result=result,
        runtime_stores=runtime_stores,
        stores=stores,
        preflight=preflight,
    )


def test_selected_row_trains_and_saves_its_exact_contract(selected_training):
    execution = selected_training
    execution.run()
    config = execution.row["selected_hpo_row"]["config"]
    expected_hparams = {
        "learning_rate": 0.001,
        "weight_decay": 0.0001 if execution.arm.grid == "dagformer" else 0.0,
        "cases_per_step": 1,
        "top_k": None,
        "hidden_dim": 128 if execution.arm.grid == "dagformer" else 64,
        "num_layers": 2 if execution.arm.grid == "dagformer" else 4,
        "num_heads": 4,
        "dropout": 0.1,
        "use_bn": True,
        "max_context_edges_per_batch": 0,
        "fully_connected_eval_contexts_per_batch": 0,
        "feature_attention_num_layers": 1,
        "feature_attention_num_heads": 8,
        "feature_attention_role_dim": 16,
        "training_qkv_targets": "pooled"
        if execution.arm.grid == "dagformer"
        else "separate",
    }
    if execution.arm.grid == "dirgnn":
        expected_hparams["dirgnn_convolution"] = "gat"
    checkpoint = torch.load(
        execution.output / "checkpoint.pt", map_location="cpu", weights_only=True
    )
    metrics = json.loads((execution.output / "metrics.json").read_text())
    for payload in (checkpoint, metrics):
        assert payload["backend"] == execution.arm.grid
        assert payload["modular_selection"] == execution.arm.modular_selection.to_dict()
        assert payload["case_ids"] == list(execution.record.trainval_case_ids)
        assert not set(payload["case_ids"]) & set(execution.record.test_case_ids)
        assert payload["checkpoint_policy"] == "best"
        assert payload["best_step"] == 300
        saved = payload["trainer_config"]
        assert saved["hpo_selection"] == execution.row["selected_hpo_row"]
        assert saved["resolved_hparams"] == expected_hparams
        assert saved["resolved_max_steps"] == 300
        assert saved["max_steps"] == 1000
        assert saved["seed"] == 3
        assert saved["case_ids"] == ""
        assert saved["require_curated_atb"] is True
        assert saved["eval_every_steps"] == saved["patience_evals"] == 0
        assert saved["feature_attention_max_batch_size"] == 32768
        assert saved["alignment_input_dim"] == 96
        assert saved["dirgnn_convolution"] == (
            "gat" if execution.arm.grid == "dirgnn" else "graphconv"
        )
    assert torch.equal(checkpoint["state_dict"]["weight"], execution.setup.model.weight)
    assert metrics["losses"] == execution.result.losses
    assert metrics["train_history"] == [
        {"step": item.step, "metrics": item.metrics}
        for item in execution.result.train_history
    ]
    assert metrics["validation_history"] == []
    assert execution.build.call_args.args == (execution.arm.grid,)
    assert (
        execution.build.call_args.kwargs["modular_selection"]
        == execution.arm.modular_selection
    )
    assert execution.build.call_args.kwargs["hidden_dim"] == config["hidden_dim"]
    assert execution.build.call_args.kwargs["num_layers"] == config["num_layers"]
    assert execution.build.call_args.kwargs["feature_attention_role_dim"] == 16
    assert execution.create.call_args.kwargs["max_steps"] == 300
    assert execution.create.call_args.kwargs["support_example_limit"] == 4
    assert (
        execution.create.call_args.kwargs["eval_every_steps"]
        == execution.create.call_args.kwargs["patience_evals"]
        == 0
    )
    assert (
        execution.create.call_args.kwargs["training_qkv_targets"]
        == expected_hparams["training_qkv_targets"]
    )
    execution.train.assert_called_once_with(execution.stores)
    execution.preflight.assert_called_once_with(
        execution.stores, splits=(FeatureBankSplit.TRAIN,)
    )
    assert execution.runtime_stores.call_args.kwargs == {
        "batch_size": 2,
        "materialize_device": "cpu",
        "train_support_size": 4,
        "val_support_size": 4,
    }


def test_selected_training_refuses_to_overwrite_another_seed(selected_training):
    execution = selected_training
    execution.run()
    checkpoint_path = execution.output / "checkpoint.pt"
    before = checkpoint_path.read_bytes()
    with pytest.raises(ValueError, match="mismatched existing run files"):
        execution.run("--seed", "4")
    assert checkpoint_path.read_bytes() == before
    assert execution.train.call_count == 1


def test_selected_training_rejects_a_seed_outside_the_plan(selected_training):
    with pytest.raises(ValueError, match="seed is absent"):
        selected_training.run("--seed", "5")
    selected_training.build.assert_not_called()
    selected_training.runtime_stores.assert_not_called()


def test_selected_training_refuses_missing_replay_metadata(selected_training):
    del selected_training.row["selected_hpo_row"]["component_edge_pipeline_contract"]
    with pytest.raises(ValueError, match="missing component_edge_pipeline_contract"):
        selected_training.run()
    selected_training.build.assert_not_called()


@pytest.mark.parametrize("inventory", ["train", "held_out_eval"])
def test_selected_training_refuses_changed_case_inventory(
    selected_training, monkeypatch, inventory
):
    record = selected_training.record

    def resolve(**kwargs):
        cases = (
            list(record.trainval_case_ids)
            if kwargs["purpose"] == "train"
            else list(record.test_case_ids)
        )
        return cases[:-1] if kwargs["purpose"] == inventory else cases

    monkeypatch.setattr(
        script, "resolve_staged_maintained_interpbench_case_ids", resolve
    )
    with pytest.raises(
        ValueError,
        match="case_ids do not match|requested held-out cases differ",
    ):
        selected_training.run()
    selected_training.runtime_stores.assert_not_called()
    selected_training.build.assert_not_called()


def test_selected_training_rejects_a_different_realized_operator(selected_training):
    setup = selected_training.setup
    field = (
        "dagformer_operator_contract"
        if setup.backend == "dagformer"
        else "dirgnn_operator_contract"
    )
    selected_training.build.return_value = replace(setup, **{field: {}})
    with pytest.raises(
        ValueError, match="pinned GraphTransformer|selected DirGNN operator"
    ):
        selected_training.run()
    selected_training.create.assert_not_called()


def test_training_failure_does_not_publish_artifacts(selected_training):
    selected_training.train.side_effect = RuntimeError("training failed")
    with pytest.raises(RuntimeError, match="training failed"):
        selected_training.run()
    assert not (selected_training.output / "checkpoint.pt").exists()
    assert not (selected_training.output / "metrics.json").exists()


def test_training_cli_requires_a_selected_plan(monkeypatch):
    monkeypatch.setattr(
        script.sys, "argv", ["train_graph_learner.py", "--output-dir", "run"]
    )
    with pytest.raises(SystemExit) as error:
        script.parse_args()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "option", ["--learning-rate", "--max-steps", "--case-ids", "--graph-connectivity"]
)
def test_training_cli_rejects_configuration_overrides(selected_training, option):
    with pytest.raises(SystemExit) as error:
        selected_training.run(option, "1")
    assert error.value.code == 2
    selected_training.build.assert_not_called()
