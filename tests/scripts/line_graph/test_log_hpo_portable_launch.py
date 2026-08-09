from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from config.line_graph_hpo import enumerate_line_graph_log_hpo_configs
from config.line_graph_log_study import load_log_study_manifest
from mi.cluster import load_cluster_profile
from scripts.line_graph import launch_log_hpo
from scripts.line_graph.line_graph_grid_search import (
    _build_line_graph_backend_from_hpo_config,
)
from scripts.line_graph.log_hpo_array_worker import (
    _grid_search_command,
    _resolve_campaign_task,
    _resolve_row,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_PROFILE = REPO_ROOT / "config" / "cluster_profile.example.json"


def _profile(path: Path, *, chunk_size: int = 4096) -> object:
    payload = json.loads(EXAMPLE_PROFILE.read_text(encoding="utf-8"))
    payload["roles"]["hpo_gpu"]["array_chunk_size"] = chunk_size
    payload["roles"]["hpo_gpu"]["max_parallel_tasks"] = min(128, chunk_size)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_cluster_profile(
        path,
        repository_root=REPO_ROOT,
        verify_bootstrap=False,
    )


def test_task_mapping_is_row_major_and_profile_specific() -> None:
    full = load_log_study_manifest(hpo_profile="full")
    screening = load_log_study_manifest(hpo_profile="screening")

    assert launch_log_hpo.campaign_task_identity(
        full,
        global_row_offset=10,
        local_task_id=3,
    ) == (13, None)
    assert [
        launch_log_hpo.campaign_task_identity(
            screening,
            global_row_offset=10,
            local_task_id=task_id,
        )
        for task_id in range(7)
    ] == [
        (10, 0),
        (10, 1),
        (10, 2),
        (10, 3),
        (10, 4),
        (11, 0),
        (11, 1),
    ]


def test_gcn_launch_slice_maps_exact_approved_tasks() -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    approved_config_indices = (12, 44, 63, 65, 85, 90)
    arms = manifest.arms[14:18]
    tasks = [
        (arm.name, config_idx, fold_index)
        for arm in arms
        for config_idx in approved_config_indices
        for fold_index in range(5)
    ]

    assert len(tasks) == len(set(tasks)) == 120
    assert [arm.name for arm in arms] == [
        "feature_attention_raw_line_dirgnn_gcn",
        "feature_attention_raw_line_dirgnn_no_edges_gcn",
        "feature_attention_raw_heterograph_dirgnn_gcn",
        "feature_attention_raw_heterograph_dirgnn_no_edges_gcn",
    ]
    for arm in arms:
        assert arm.operator == "dirgnn_gcn"
        assert manifest.hpo_config(arm) == {"dirgnn_convolution": "gcn"}
        configs = enumerate_line_graph_log_hpo_configs(arm.name)
        assert all(
            configs[config_idx]["dirgnn_convolution"] == "gcn"
            for config_idx in approved_config_indices
        )


def test_named_gcn_campaign_resolves_exact_reviewed_rows_and_folds() -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    arms, indices_by_arm = launch_log_hpo.resolve_log_hpo_campaign(
        manifest,
        launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
    )
    global_rows = launch_log_hpo.campaign_global_rows(
        manifest,
        launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
    )
    task_ids = [
        row * manifest.fold_count + fold_index
        for row in global_rows
        for fold_index in range(manifest.fold_count)
    ]
    resolved = [
        _resolve_campaign_task(
            manifest,
            global_row_offset=0,
            local_task_id=task_id,
        )
        for task_id in task_ids
    ]

    assert tuple(arm.name for arm in arms) == (
        launch_log_hpo.COMPONENT_DIRGNN_GCN_ARM_NAMES
    )
    assert set(indices_by_arm) == set(
        launch_log_hpo.COMPONENT_DIRGNN_GCN_ARM_NAMES
    )
    assert set(indices_by_arm.values()) == {
        launch_log_hpo.COMPONENT_DIRGNN_GCN_CONFIG_INDICES
    }
    assert len(global_rows) == len(set(global_rows)) == 24
    assert len(task_ids) == len(set(task_ids)) == 120
    assert [
        (row[1].name, row[2], row[4])
        for row in resolved
    ] == [
        (arm.name, config_idx, fold_index)
        for arm in arms
        for config_idx in launch_log_hpo.COMPONENT_DIRGNN_GCN_CONFIG_INDICES
        for fold_index in range(manifest.fold_count)
    ]


def test_named_gcn_campaign_requires_screening_profile() -> None:
    with pytest.raises(
        launch_log_hpo.LogHPOLaunchError,
        match="requires the screening profile",
    ):
        launch_log_hpo.resolve_log_hpo_campaign(
            load_log_study_manifest(hpo_profile="full"),
            launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
        )


def test_quadratic_ablation_is_one_contiguous_four_arm_screening_slice() -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    resolved = [
        _resolve_campaign_task(
            manifest,
            global_row_offset=180,
            local_task_id=task_id,
        )
        for task_id in range(4 * 18 * 5)
    ]

    assert len({(row[0], row[4]) for row in resolved}) == 360
    assert {row[1].name for row in resolved} == {
        "feature_attention_raw_line_dagformer_quadratic",
        "feature_attention_raw_line_dagformer_no_edges_quadratic",
        "feature_attention_raw_heterograph_dagformer_quadratic",
        "feature_attention_raw_heterograph_dagformer_no_edges_quadratic",
    }
    assert resolved[0][0] == 180
    assert resolved[-1][0] == 251


@pytest.mark.parametrize(
    "arm_name",
    (
        "feature_attention_raw_line_dagformer_quadratic",
        "feature_attention_raw_heterograph_dagformer_quadratic",
    ),
)
def test_quadratic_arm_builds_exact_operator_without_selection_ambiguity(
    arm_name: str,
) -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    config_idx = manifest.selected_config_indices("dagformer")[0]
    config = enumerate_line_graph_log_hpo_configs(arm.name)[config_idx]
    setup = _build_line_graph_backend_from_hpo_config(
        backend="dagformer",
        backend_config=config,
        modular_selection=arm.modular_selection,
        resolved_alignment_input_dim=int(config["alignment_input_dim"]),
        feature_attention_max_batch_size=None,
        feature_attention_role_dim=int(config["feature_attention_role_dim"]),
        feature_attention_num_layers=int(config["feature_attention_num_layers"]),
        feature_attention_num_heads=int(config["feature_attention_num_heads"]),
    )

    graph_learner = setup.model.graph_learner
    realized = getattr(graph_learner, "config", None)
    if realized is None:
        realized = graph_learner.backbone.config
    assert setup.dagformer_operator_contract["version"] == 2
    assert setup.dagformer_operator_contract["attention_backend"] == "quadratic"
    assert realized.rb_order == 1
    assert realized.use_bn is True
    assert realized.use_gumbel is False
    assert realized.sat == 0
    assert realized.use_edge_loss is False


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("dagformer_tau", 1.0),
        ("log_study_projection_manifest_sha256", "a" * 64),
        ("log_study_arm_name", "feature_attention_raw_line_dagformer"),
    ),
)
def test_quadratic_arm_rejects_factorized_or_wrong_operator_identity(
    field: str,
    value: object,
) -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm = manifest.arm("feature_attention_raw_line_dagformer_quadratic")
    config = dict(enumerate_line_graph_log_hpo_configs(arm.name)[0])
    config[field] = value

    with pytest.raises(ValueError, match="factorized fields|manifest binding"):
        _build_line_graph_backend_from_hpo_config(
            backend="dagformer",
            backend_config=config,
            modular_selection=arm.modular_selection,
            resolved_alignment_input_dim=int(config["alignment_input_dim"]),
            feature_attention_max_batch_size=None,
            feature_attention_role_dim=int(config["feature_attention_role_dim"]),
            feature_attention_num_layers=int(config["feature_attention_num_layers"]),
            feature_attention_num_heads=int(config["feature_attention_num_heads"]),
        )


def test_rows_use_selected_full_grid_indices_without_redefining_configs() -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    for global_row in range(manifest.total_rows):
        arm, config_idx, config = _resolve_row(manifest, global_row)
        arm_position = global_row % manifest.rows_per_arm
        assert config_idx == manifest.selected_config_indices(arm.grid)[arm_position]
        assert config == enumerate_line_graph_log_hpo_configs(arm.name)[config_idx]


def test_screening_builds_one_complete_task_array(tmp_path: Path) -> None:
    profile = _profile(tmp_path / "profile.json")
    manifest = load_log_study_manifest(hpo_profile="screening")
    commands = launch_log_hpo.build_array_commands(
        repo_root=REPO_ROOT,
        profile=profile,
        manifest=manifest,
        run_root=Path("/shared/project/runs/screening"),
        source_checkout_path=Path(
            "/shared/project/runs/screening/source_checkout.json"
        ),
        concurrency=128,
    )

    assert len(commands) == 1
    command = commands[0]
    assert (
        f"--array=0-{manifest.total_fold_executions - 1}%128"
        in command
    )
    assert "--no-requeue" in command
    assert command[-5:] == [
        launch_log_hpo.LOG_ARRAY_SCRIPT,
        "screening",
        "/shared/project/runs/screening",
        "/shared/project/runs/screening/source_checkout.json",
        "0",
    ]


def test_named_gcn_campaign_builds_one_exact_sparse_task_array(
    tmp_path: Path,
) -> None:
    profile = _profile(tmp_path / "profile.json")
    manifest = load_log_study_manifest(hpo_profile="screening")
    commands = launch_log_hpo.build_array_commands(
        repo_root=REPO_ROOT,
        profile=profile,
        manifest=manifest,
        run_root=Path("/shared/project/runs/gcn"),
        source_checkout_path=Path(
            "/shared/project/runs/gcn/source_checkout.json"
        ),
        concurrency=4,
        campaign=launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
    )
    global_rows = launch_log_hpo.campaign_global_rows(
        manifest,
        launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
    )
    expected_tasks = ",".join(
        f"{row * manifest.fold_count}-{(row + 1) * manifest.fold_count - 1}"
        for row in global_rows
    )

    assert len(commands) == 1
    assert f"--array={expected_tasks}%4" in commands[0]
    assert commands[0][-5:] == [
        launch_log_hpo.LOG_ARRAY_SCRIPT,
        "screening",
        "/shared/project/runs/gcn",
        "/shared/project/runs/gcn/source_checkout.json",
        "0",
    ]


def test_component_evaluation_budget_threads_without_changing_row_config(
    tmp_path: Path,
) -> None:
    profile = _profile(tmp_path / "profile.json")
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm = manifest.arm(launch_log_hpo.COMPONENT_DIRGNN_GCN_ARM_NAMES[0])
    config_idx = launch_log_hpo.COMPONENT_DIRGNN_GCN_CONFIG_INDICES[0]
    config_before = dict(enumerate_line_graph_log_hpo_configs(arm.name)[config_idx])
    commands = launch_log_hpo.build_array_commands(
        repo_root=REPO_ROOT,
        profile=profile,
        manifest=manifest,
        run_root=Path("/shared/project/runs/gcn"),
        source_checkout_path=Path(
            "/shared/project/runs/gcn/source_checkout.json"
        ),
        concurrency=4,
        campaign=launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
        evaluation_max_context_edges_per_batch=1_000_000,
    )
    worker_command = _grid_search_command(
        manifest=manifest,
        run_root=Path("/shared/project/runs/gcn"),
        source_checkout_path=Path(
            "/shared/project/runs/gcn/source_checkout.json"
        ),
        arm=arm,
        config_idx=config_idx,
        fold_index=0,
        evaluation_max_context_edges_per_batch=1_000_000,
    )

    assert commands[0][-6:] == [
        launch_log_hpo.LOG_ARRAY_SCRIPT,
        "screening",
        "/shared/project/runs/gcn",
        "/shared/project/runs/gcn/source_checkout.json",
        "0",
        "1000000",
    ]
    assert worker_command[
        worker_command.index("--evaluation-max-context-edges-per-batch") + 1
    ] == "1000000"
    assert enumerate_line_graph_log_hpo_configs(arm.name)[config_idx] == config_before
    assert config_before["max_contexts_per_batch"] == 1
    assert "evaluation_max_context_edges_per_batch" not in config_before


@pytest.mark.parametrize("invalid", [True, 0, -1])
def test_component_evaluation_budget_rejects_invalid_launch_values(
    tmp_path: Path,
    invalid: object,
) -> None:
    profile = _profile(tmp_path / "profile.json")
    with pytest.raises(
        launch_log_hpo.LogHPOLaunchError,
        match="literal integer|must be positive",
    ):
        launch_log_hpo.build_array_commands(
            repo_root=REPO_ROOT,
            profile=profile,
            manifest=load_log_study_manifest(hpo_profile="screening"),
            run_root=Path("/shared/project/runs/gcn"),
            source_checkout_path=Path(
                "/shared/project/runs/gcn/source_checkout.json"
            ),
            concurrency=4,
            campaign=launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
            evaluation_max_context_edges_per_batch=invalid,
        )


def test_component_evaluation_budget_rejects_mixed_default_campaign(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        launch_log_hpo.LogHPOLaunchError,
        match="all-component DirGNN campaign",
    ):
        launch_log_hpo.build_array_commands(
            repo_root=REPO_ROOT,
            profile=_profile(tmp_path / "profile.json"),
            manifest=load_log_study_manifest(hpo_profile="screening"),
            run_root=Path("/shared/project/runs/screening"),
            source_checkout_path=Path(
                "/shared/project/runs/screening/source_checkout.json"
            ),
            concurrency=4,
            evaluation_max_context_edges_per_batch=1_000_000,
        )


def test_chunks_keep_all_screening_folds_for_each_row_together(
    tmp_path: Path,
) -> None:
    profile = _profile(tmp_path / "profile.json", chunk_size=12)
    manifest = load_log_study_manifest(hpo_profile="screening")
    commands = launch_log_hpo.build_array_commands(
        repo_root=REPO_ROOT,
        profile=profile,
        manifest=manifest,
        run_root=Path("/shared/project/runs/screening"),
        source_checkout_path=Path(
            "/shared/project/runs/screening/source_checkout.json"
        ),
        concurrency=8,
    )

    rows_per_chunk = 12 // manifest.fold_count
    assert len(commands) == manifest.total_rows // rows_per_chunk
    assert all("--array=0-9%8" in command for command in commands)
    assert [int(command[-1]) for command in commands[:3]] == [0, 2, 4]


def test_merge_depends_on_every_array_without_receipt_layer(tmp_path: Path) -> None:
    profile = _profile(tmp_path / "profile.json")
    command = launch_log_hpo.build_merge_command(
        repo_root=REPO_ROOT,
        profile=profile,
        manifest=load_log_study_manifest(hpo_profile="screening"),
        run_root=Path("/shared/project/runs/screening"),
        source_checkout_path=Path(
            "/shared/project/runs/screening/source_checkout.json"
        ),
        array_job_ids=["12", "34"],
    )

    assert "--dependency=afterany:12:34" in command
    assert command[-4:] == [
        launch_log_hpo.LOG_MERGE_SCRIPT,
        "screening",
        "/shared/project/runs/screening",
        "/shared/project/runs/screening/source_checkout.json",
    ]


def test_named_gcn_merge_forwards_campaign_to_canonical_merger(
    tmp_path: Path,
) -> None:
    profile = _profile(tmp_path / "profile.json")
    command = launch_log_hpo.build_merge_command(
        repo_root=REPO_ROOT,
        profile=profile,
        manifest=load_log_study_manifest(hpo_profile="screening"),
        run_root=Path("/shared/project/runs/gcn"),
        source_checkout_path=Path(
            "/shared/project/runs/gcn/source_checkout.json"
        ),
        array_job_ids=["12"],
        campaign=launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
    )

    assert command[-5:] == [
        launch_log_hpo.LOG_MERGE_SCRIPT,
        "screening",
        "/shared/project/runs/gcn",
        "/shared/project/runs/gcn/source_checkout.json",
        launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
    ]
    merge_script = (
        REPO_ROOT / launch_log_hpo.LOG_MERGE_SCRIPT
    ).read_text(encoding="utf-8")
    assert 'merge_args+=(--campaign "$4")' in merge_script


def test_merge_rejects_checkout_that_differs_from_launch_source(
    tmp_path: Path,
) -> None:
    source_checkout_path = tmp_path / "source_checkout.json"
    source_checkout_path.write_text(
        json.dumps({"source_tree_digest": {"sha256": "a" * 64}}),
        encoding="utf-8",
    )

    with (
        patch.dict(
            os.environ,
            {
                "MI_CLUSTER_ROLE": "merge_cpu",
                "MI_CLUSTER_PROFILE": "/site/profile.json",
            },
        ),
        patch("scripts.line_graph.launch_log_hpo.load_cluster_profile"),
        patch(
            "scripts.line_graph.launch_log_hpo._require_clean_source_checkout",
            return_value={"source_tree_digest": {"sha256": "b" * 64}},
        ),
        pytest.raises(
            launch_log_hpo.LogHPOLaunchError,
            match="merge checkout differs",
        ),
    ):
        launch_log_hpo.merge_campaign(
            repo_root=REPO_ROOT,
            hpo_profile="full",
            run_root=tmp_path,
            source_checkout_path=source_checkout_path,
        )


def test_winner_aggregation_excludes_terminal_failed_configs(
    tmp_path: Path,
) -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    source_checkout = {"source_tree_digest": {"sha256": "a" * 64}}
    summary_path = tmp_path / "summary.json"
    best_path = tmp_path / "best.json"
    summary_path.write_text("{}\n", encoding="utf-8")
    best_path.write_text("{}\n", encoding="utf-8")

    def _summary(**kwargs: object) -> dict[str, object]:
        arm = manifest.arm(str(kwargs["log_study_arm_name"]))
        selected = list(manifest.selected_config_indices(arm.grid))
        best_idx = selected[0]
        failed = selected[1:]
        return {
            "best_config": {
                "config_idx": best_idx,
                "selected_common_step": 50,
                "mean_best_metric": 0.5,
                "config": {"learning_rate": 1e-3},
            },
            "results": [
                {
                    "config_idx": best_idx,
                    "source_checkout": source_checkout,
                }
            ],
            "successful_config_count": 1,
            "failed_config_count": len(failed),
            "incomplete_config_count": 0,
            "failed_config_indices": failed,
            "failed_configs": [
                {
                    "config_idx": config_idx,
                    "folds": [
                        {
                            "fold_index": 0,
                            "error_type": "OutOfMemoryError",
                            "error": "CUDA out of memory",
                            "is_cuda_oom": True,
                        }
                    ],
                }
                for config_idx in failed
            ],
            "campaign_is_complete": True,
            "selection_is_complete": True,
        }

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.aggregate_line_graph_grid",
            side_effect=_summary,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.get_line_graph_hpo_paths",
            return_value={"summary": summary_path, "best_config": best_path},
        ),
    ):
        winners = launch_log_hpo._aggregate_winners(
            tmp_path,
            manifest,
            source_checkout,
        )

    assert len(winners) == len(manifest.promotion_eligible_arms)
    assert [winner["arm_name"] for winner in winners] == list(
        manifest.promotion_eligible_arm_names
    )
    assert all(winner["successful_config_count"] == 1 for winner in winners)
    assert all(winner["failed_config_count"] == 17 for winner in winners)


def test_named_gcn_winner_aggregation_uses_only_six_selected_configs(
    tmp_path: Path,
) -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    source_checkout = {"source_tree_digest": {"sha256": "a" * 64}}
    summary_path = tmp_path / "summary.json"
    best_path = tmp_path / "best.json"
    summary_path.write_text("{}\n", encoding="utf-8")
    best_path.write_text("{}\n", encoding="utf-8")

    def _summary(**kwargs: object) -> dict[str, object]:
        selected = list(kwargs["expected_config_indices"])
        assert selected == list(
            launch_log_hpo.COMPONENT_DIRGNN_GCN_CONFIG_INDICES
        )
        best_idx = selected[0]
        failed = selected[1:]
        return {
            "best_config": {
                "config_idx": best_idx,
                "selected_common_step": 50,
                "mean_best_metric": 0.5,
                "config": {"learning_rate": 1e-3},
            },
            "results": [
                {
                    "config_idx": best_idx,
                    "source_checkout": source_checkout,
                }
            ],
            "successful_config_count": 1,
            "failed_config_count": len(failed),
            "incomplete_config_count": 0,
            "failed_config_indices": failed,
            "failed_configs": [
                {"config_idx": config_idx, "folds": []}
                for config_idx in failed
            ],
            "campaign_is_complete": True,
            "selection_is_complete": True,
        }

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.aggregate_line_graph_grid",
            side_effect=_summary,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.get_line_graph_hpo_paths",
            return_value={"summary": summary_path, "best_config": best_path},
        ),
    ):
        winners = launch_log_hpo._aggregate_winners(
            tmp_path,
            manifest,
            source_checkout,
            campaign=launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
        )

    assert [winner["arm_name"] for winner in winners] == list(
        launch_log_hpo.COMPONENT_DIRGNN_GCN_ARM_NAMES
    )
    assert all(winner["successful_config_count"] == 1 for winner in winners)
    assert all(winner["failed_config_count"] == 5 for winner in winners)


def test_winner_aggregation_rejects_result_source_mismatch(
    tmp_path: Path,
) -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    source_checkout = {"source_tree_digest": {"sha256": "a" * 64}}
    summary_path = tmp_path / "summary.json"
    best_path = tmp_path / "best.json"
    summary_path.write_text("{}\n", encoding="utf-8")
    best_path.write_text("{}\n", encoding="utf-8")

    def _summary(**kwargs: object) -> dict[str, object]:
        arm = manifest.arm(str(kwargs["log_study_arm_name"]))
        selected = list(manifest.selected_config_indices(arm.grid))
        return {
            "best_config": {
                "config_idx": selected[0],
                "selected_common_step": 50,
                "mean_best_metric": 0.5,
                "config": {"learning_rate": 1e-3},
            },
            "results": [
                {
                    "config_idx": selected[0],
                    "source_checkout": {
                        "source_tree_digest": {"sha256": "b" * 64}
                    },
                }
            ],
            "successful_config_count": 1,
            "failed_config_count": len(selected) - 1,
            "incomplete_config_count": 0,
            "failed_config_indices": selected[1:],
            "failed_configs": [
                {"config_idx": config_idx, "folds": []}
                for config_idx in selected[1:]
            ],
            "campaign_is_complete": True,
            "selection_is_complete": True,
        }

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.aggregate_line_graph_grid",
            side_effect=_summary,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.get_line_graph_hpo_paths",
            return_value={"summary": summary_path, "best_config": best_path},
        ),
        pytest.raises(
            launch_log_hpo.LogHPOLaunchError,
            match="result source differs",
        ),
    ):
        launch_log_hpo._aggregate_winners(
            tmp_path,
            manifest,
            source_checkout,
        )


def test_worker_delegates_science_to_the_canonical_grid_search() -> None:
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm, config_idx, _ = _resolve_row(manifest, 0)
    command = _grid_search_command(
        manifest=manifest,
        run_root=Path("/data/runs/screening"),
        source_checkout_path=Path("/data/runs/screening/source_checkout.json"),
        arm=arm,
        config_idx=config_idx,
        fold_index=3,
    )

    assert command[:4] == [
        command[0],
        "-u",
        "-m",
        "scripts.line_graph.line_graph_grid_search",
    ]
    assert command[command.index("--log-hpo-profile") + 1] == "screening"
    assert command[command.index("--log-study-arm-name") + 1] == arm.name
    assert command[command.index("--config-idx") + 1] == str(config_idx)
    assert command[command.index("--fold-index") + 1] == "3"
    assert "--checkpoint-policy" in command
    assert command[command.index("--checkpoint-policy") + 1] == "none"


def test_named_gcn_plan_reports_exact_scientific_geometry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = _profile(tmp_path / "profile.json")
    with patch(
        "scripts.line_graph.launch_log_hpo.load_cluster_profile",
        return_value=profile,
    ):
        assert (
            launch_log_hpo.main(
                [
                    "--hpo-profile",
                    "screening",
                    "--campaign",
                    launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
                    "--cluster-profile",
                    str(tmp_path / "profile.json"),
                    "--run-id",
                    "gcn-run",
                    "--concurrency",
                    "4",
                ]
            )
            == 0
        )
    plan = json.loads(capsys.readouterr().out)

    assert plan["campaign"] == launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN
    assert plan["arm_names"] == list(
        launch_log_hpo.COMPONENT_DIRGNN_GCN_ARM_NAMES
    )
    assert plan["config_indices"] == list(
        launch_log_hpo.COMPONENT_DIRGNN_GCN_CONFIG_INDICES
    )
    assert plan["rows_per_arm"] == 6
    assert plan["arm_count"] == 4
    assert plan["fold_count"] == 5
    assert plan["array_task_count"] == 120
    assert plan["fold_execution_count"] == 120


def test_named_gcn_plan_records_evaluation_budget_provenance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = _profile(tmp_path / "profile.json")
    with patch(
        "scripts.line_graph.launch_log_hpo.load_cluster_profile",
        return_value=profile,
    ):
        assert launch_log_hpo.main(
            [
                "--hpo-profile",
                "screening",
                "--campaign",
                launch_log_hpo.COMPONENT_DIRGNN_GCN_CAMPAIGN,
                "--cluster-profile",
                str(tmp_path / "profile.json"),
                "--run-id",
                "gcn-run",
                "--concurrency",
                "4",
                "--evaluation-max-context-edges-per-batch",
                "1000000",
            ]
        ) == 0
    plan = json.loads(capsys.readouterr().out)

    assert plan["evaluation_max_context_edges_per_batch_requested"] == 1_000_000
    assert plan["evaluation_max_context_edges_per_batch_effective"] == 1_000_000
    assert all(command[-1] == "1000000" for command in plan["array_commands"])


def test_public_cli_is_one_plan_or_submit_command() -> None:
    parser = launch_log_hpo.build_parser()
    args = parser.parse_args(
        [
            "--hpo-profile",
            "screening",
            "--cluster-profile",
            "/site/profile.json",
            "--run-id",
            "screening-run",
            "--concurrency",
            "128",
        ]
    )

    assert args.hpo_profile == "screening"
    assert args.submit is False
    with pytest.raises(SystemExit):
        parser.parse_args(["--hpo-profile", "custom"])
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--hpo-profile",
                "screening",
                "--campaign",
                "custom",
            ]
        )


def test_removed_policy_layers_do_not_reappear() -> None:
    paths = (
        REPO_ROOT / "scripts" / "line_graph" / "launch_log_hpo.py",
        REPO_ROOT / "scripts" / "line_graph" / "line_graph_grid_search.py",
        REPO_ROOT / "scripts" / "line_graph" / "log_hpo_array_worker.py",
        REPO_ROOT / "scripts" / "line_graph" / "run_log_hpo_array.sbatch",
        REPO_ROOT / "scripts" / "line_graph" / "run_log_hpo_merge.sbatch",
    )
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)

    for removed in (
        "canary",
        "submission_intent",
        "campaign_submission",
        "chunk_receipt",
        "recover-merge",
        "recovery-artifact",
        "recovery_artifact",
        "node_health_envelope",
        "packet_sha256",
    ):
        assert removed not in combined
