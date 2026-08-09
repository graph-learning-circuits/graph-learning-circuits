from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from config.line_graph_hpo import (
    LINE_GRAPH_BACKEND_GRIDS,
    LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE,
    LINE_GRAPH_COMPLETE_DAG_EVAL_CONTEXTS_PER_BATCH,
    LINE_GRAPH_COMPLETE_DAG_MAX_CONTEXT_EDGES_PER_BATCH,
    LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_HPO_PROFILES,
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_BACKENDS,
    LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    LINE_GRAPH_SHARED_GRID,
    LINE_GRAPH_SHARED_GRIDS_BY_PROFILE,
    count_line_graph_hpo_configs,
    enumerate_line_graph_log_hpo_configs,
    enumerate_line_graph_hpo_configs,
    get_line_graph_hpo_config,
    line_graph_hpo_alignment_input_dim,
    line_graph_hpo_requires_complete_dag_memory_contract,
    line_graph_hpo_modular_selection_for_backend,
    require_line_graph_maintained_grouped_cv_schedule,
    split_line_graph_hpo_config,
)
from config.line_graph_log_study import (
    load_log_study_manifest,
    stable_json_sha256,
)
from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
    FeatureAttentionAlignmentSpec,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_ALIGNMENT_TOP_K,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    default_modular_pipeline_selection,
    modular_pipeline_selection_from_mapping,
)
from mi.importance.learned.component_edge_pipeline import (
    ENDPOINT_COMBINE_LEGACY_INTERACTIONS,
    ENDPOINT_POOL_FIXED_MEAN,
)
from mi.importance.training.line_graph_experiment import (
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    current_component_edge_pipeline_contract,
    line_graph_run_label,
)
from scripts.line_graph.line_graph_grid_search import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
    LineGraphHPOCaseResolution,
    SourceCheckoutMismatchError,
    _apply_line_graph_hpo_profile_env,
    _build_hpo_protocol_payload,
    _build_line_graph_backend_from_hpo_config,
    _checked_hpo_nested_config_fields,
    _hpo_protocol_science_identity,
    _validate_config_bound_log_study_protocol,
    _finalize_profile_artifact,
    _fold_group_count,
    _is_better_hpo_row,
    _parse_cuda_oom_diagnostics,
    _profile_artifacts_present,
    _refresh_line_graph_hpo_summaries,
    _require_grouped_structural_hpo_protocol,
    _require_source_checkout_matches,
    _restore_line_graph_hpo_profile_env,
    _select_grouped_cv_common_step,
    _validate_results_dir_hpo_protocol,
    _write_grouped_cv_metrics_artifact,
    aggregate_all_line_graph_grids,
    aggregate_line_graph_hpo_fold_results,
    aggregate_line_graph_grid,
    build_line_graph_hpo_protocol,
    canonical_config_content_hash,
    get_line_graph_hpo_paths,
    line_graph_hpo_fold_progress_path,
    line_graph_hpo_fold_result_path,
    line_graph_hpo_fold_result_matches_contract,
    line_graph_hpo_in_progress_path,
    line_graph_hpo_profile_jsonl_path,
    line_graph_hpo_result_matches_contract,
    line_graph_hpo_result_path,
    line_graph_hpo_wandb_run_name,
    main,
    resolve_line_graph_hpo_case_ids,
    resolve_line_graph_hpo_case_resolution,
    run_line_graph_grid_point,
    select_line_graph_hpo_config_indices,
    write_line_graph_hpo_fold_in_progress_marker,
    write_line_graph_hpo_in_progress_marker,
)
from scripts.line_graph.line_graph_hpo_utils import (
    SVD_RANK_SEMANTICS_NONE,
    SVD_RANK_SEMANTICS_TOP_K,
    line_graph_hpo_summary_payload_backends,
    resolve_svd_rank_identity,
)
from scripts.line_graph.feature_source import (
    FEATURE_SOURCE_FEATURE_BANK,
    FEATURE_SOURCE_RUNTIME,
)
from tests.scripts.line_graph.source_checkout_fixtures import (
    fake_source_checkout,
    patch_source_checkout_provenance,
)


@pytest.fixture(autouse=True)
def _use_fast_source_checkout(monkeypatch):
    patch_source_checkout_provenance(
        monkeypatch,
        "scripts.line_graph.line_graph_grid_search.build_source_checkout_provenance",
        "scripts.line_graph.line_graph_hpo_utils.build_source_checkout_provenance",
    )


def _source_checkout(label: str) -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": f"commit-{label}",
            "branch": "main",
            "dirty": False,
        },
        "source_tree_digest": {
            "algorithm": "sha256",
            "paths": ["scripts", "src", "config"],
            "suffixes": [".py", ".json"],
            "file_count": 3,
            "sha256": f"tree-{label}",
        },
    }


def _write_validation_history(
    path: Path,
    history: list[dict[str, object]],
) -> str:
    path.write_text(
        json.dumps({"validation_history": history}) + "\n",
        encoding="utf-8",
    )
    return str(path)


def _write_auroc_validation_history(
    path: Path,
    values: list[tuple[object, float]],
    *,
    val_group_count: object = 1.0,
) -> str:
    return _write_validation_history(
        path,
        [
            {
                "step": step,
                "metrics": {
                    "auroc": value,
                    "val_auroc": value,
                    "val_group_count": val_group_count,
                },
            }
            for step, value in values
        ],
    )


def test_live_source_checkout_allows_transient_dirty_state_with_same_source_identity():
    frozen_checkout = _source_checkout("launch")
    observed_checkout = json.loads(json.dumps(frozen_checkout))
    observed_checkout["git"]["dirty"] = True
    observed_checkout["git"]["status_porcelain_sha256"] = "runtime-dirt"

    _require_source_checkout_matches(
        expected_source_checkout=frozen_checkout,
        observed_source_checkout=observed_checkout,
    )


def test_live_source_checkout_rejects_dirty_state_with_source_tree_drift():
    frozen_checkout = _source_checkout("launch")
    observed_checkout = json.loads(json.dumps(frozen_checkout))
    observed_checkout["git"]["dirty"] = True
    observed_checkout["source_tree_digest"]["sha256"] = "tree-drifted"

    with pytest.raises(SourceCheckoutMismatchError, match="source identity"):
        _require_source_checkout_matches(
            expected_source_checkout=frozen_checkout,
            observed_source_checkout=observed_checkout,
        )


def _grouped_protocol(
    *,
    backend: str,
    config: dict[str, object],
    case_ids: list[str] | tuple[str, ...] = ("3", "4"),
    search_profile: str = "full",
    selection_metric: str = "auroc",
    n_folds: int = 1,
    max_steps: int = 1000,
    eval_every_steps: int = 50,
    patience_evals: int = 10,
    early_stopping_min_delta: float = 0.0,
    prewarm_support_cache: bool = True,
    support_example_limit: int | None = 4,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
    modular_selection: dict[str, object] | None = None,
) -> dict[str, object]:
    del config
    selection_payload = (
        default_modular_pipeline_selection().to_dict()
        if modular_selection is None and backend == "dagformer"
        else modular_selection
    )
    selection = modular_pipeline_selection_from_mapping(
        selection_payload if isinstance(selection_payload, dict) else None
    )
    if selection is not None and selection.feature_alignment == FEATURE_ALIGNMENT_FEATURE_ATTENTION:
        feature_attention_contract = FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        feature_attention_max_batch_size = (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
            if feature_attention_max_batch_size is None
            else int(feature_attention_max_batch_size)
        )
        feature_attention_role_dim = (
            LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
            if feature_attention_role_dim is None
            else int(feature_attention_role_dim)
        )
        feature_attention_num_layers = (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            if feature_attention_num_layers is None
            else int(feature_attention_num_layers)
        )
        feature_attention_num_heads = (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            if feature_attention_num_heads is None
            else int(feature_attention_num_heads)
        )
        alignment_input_dim = line_graph_hpo_alignment_input_dim(selection)
    else:
        feature_attention_contract = None
        alignment_input_dim = None
    return {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "backend": backend,
        "search_profile": search_profile,
        "feature_bank_root": "/tmp/fb",
        "case_ids": list(case_ids),
        "full_case_bank_ids": list(case_ids),
        "test_case_ids": ["67", "71"],
        "feature_bank_identity": {
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": "combined",
        },
        "selection_metric": selection_metric,
        "n_folds": n_folds,
        "graph_connectivity": (
            None if selection is None else selection.graph_connectivity
        ),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "is_graph_agnostic_control": (
            None if selection is None else selection.is_graph_agnostic_control
        ),
        "alignment_input_dim": alignment_input_dim,
        "modular_selection": selection_payload,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "patience_evals": patience_evals,
        "early_stopping_min_delta": early_stopping_min_delta,
        "prewarm_support_cache": prewarm_support_cache,
        "support_example_limit": support_example_limit,
        "train_support_scope": "support_example_limit",
        "validation_support_scope": "sampled_eval",
        "validation_example_count": 100,
        "source_checkout": fake_source_checkout(),
        "feature_attention_contract": feature_attention_contract,
        "feature_attention_max_batch_size": feature_attention_max_batch_size,
        "feature_attention_role_dim": feature_attention_role_dim,
        "feature_attention_num_layers": feature_attention_num_layers,
        "feature_attention_num_heads": feature_attention_num_heads,
    }


def _runtime_feature_bank_identity(
    *,
    data_root: str,
    case_ids: list[str] | tuple[str, ...] = ("3", "4"),
    runtime_code_sha256: str = "a" * 64,
) -> dict[str, object]:
    ordered_case_ids = list(case_ids)
    runtime_pool_sizes = {
        "train_support_size": 4,
        "train_query_size": 4,
    }
    runtime_support_contract = {
        "train_support_scope": "support_example_limit",
        "validation_support_scope": "sampled_eval",
        "validation_example_count": 100,
        "validation_sampling": "interpbench_get_clean_data_max_samples",
        "clean_sample_seed": 0,
        "corrupt_sample_seed": 1,
    }
    runtime_code_hashes = {"loader.py": runtime_code_sha256}
    case_content_hashes = {
        case_id: hashlib.sha256(f"case-{case_id}".encode()).hexdigest()
        for case_id in ordered_case_ids
    }
    combined = hashlib.sha256()
    combined.update(data_root.encode("utf-8"))
    combined.update(b"\0interpbench\0runtime\0")
    combined.update(json.dumps(runtime_pool_sizes, sort_keys=True).encode("utf-8"))
    combined.update(b"\0")
    combined.update(
        json.dumps(runtime_support_contract, sort_keys=True).encode("utf-8")
    )
    combined.update(b"\0")
    combined.update(json.dumps(runtime_code_hashes, sort_keys=True).encode("utf-8"))
    for case_id in ordered_case_ids:
        combined.update(b"\0")
        combined.update(case_id.encode("utf-8"))
        combined.update(b"\0")
        combined.update(case_content_hashes[case_id].encode("utf-8"))
    return {
        "identity_schema_version": 2,
        "feature_source": "runtime_interpbench",
        "data_root": data_root,
        "benchmark": "interpbench",
        "runtime_pool_sizes": runtime_pool_sizes,
        "runtime_support_contract": runtime_support_contract,
        "runtime_code_hashes": runtime_code_hashes,
        "case_ids": ordered_case_ids,
        "case_content_hashes": case_content_hashes,
        "case_file_hashes": {
            case_id: {"model": hashlib.sha256(case_id.encode()).hexdigest()}
            for case_id in ordered_case_ids
        },
        "combined_sha256": combined.hexdigest(),
    }


def _log_study_protocol(
    config: dict[str, object],
    *,
    hpo_profile: str = "full",
) -> dict[str, object]:
    manifest = load_log_study_manifest(hpo_profile=hpo_profile)
    arm = manifest.arm(str(config["log_study_arm_name"]))
    protocol = _grouped_protocol(
        backend=arm.grid,
        config=config,
        modular_selection=arm.modular_selection.to_dict(),
        n_folds=manifest.fold_count,
        max_steps=50,
        eval_every_steps=50,
    )
    log_study: dict[str, object] = {
        "manifest": manifest.binding(),
        "arm": manifest.arm_binding(arm),
        "operator_contract": manifest.operator_contract(arm),
        "freeze": manifest.freeze_binding(),
        "evaluation_inventory": manifest.payload["evaluation_inventory"],
        "hpo_seed": 0,
        "grouped_fold_indices": list(manifest.grouped_fold_indices),
        "structural_split_manifest_sha256": "a" * 64,
        "selected_step_field": "selected_common_step",
    }
    projection_sha = config.get("log_study_projection_manifest_sha256")
    if projection_sha is not None:
        log_study.update(
            {
                "dagformer_tau": config["dagformer_tau"],
                "projection_manifest_sha256": projection_sha,
            }
        )
    protocol["log_study"] = log_study
    protocol["log_study_sha256"] = stable_json_sha256(log_study)
    alignment_input_dim = config.get("alignment_input_dim")
    if alignment_input_dim is not None:
        protocol["alignment_input_dim"] = alignment_input_dim
    return protocol


def _hpo_result_metadata(protocol: dict[str, object]) -> dict[str, object]:
    selection = modular_pipeline_selection_from_mapping(
        dict(protocol["modular_selection"])
    )
    assert selection is not None
    metadata = {
        "modular_selection": dict(protocol["modular_selection"]),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                selection,
                endpoint_pooling=protocol.get("endpoint_pooling"),
                endpoint_combiner=protocol.get("endpoint_combiner"),
            )
        ),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": protocol["graph_connectivity"],
        "is_graph_agnostic_control": protocol["is_graph_agnostic_control"],
    }
    alignment_input_dim = protocol.get("alignment_input_dim")
    if alignment_input_dim is not None:
        metadata["alignment_input_dim"] = alignment_input_dim
    return metadata


def _bind_fold_metrics_artifact(
    metrics_path: str | Path,
    *,
    protocol: dict[str, object],
    config_idx: int = 0,
    seed: int = 0,
    fold_index: int = 0,
    train_case_ids: list[str] | tuple[str, ...] = ("3",),
    val_case_ids: list[str] | tuple[str, ...] = ("3",),
    val_group_count: float = 1.0,
    best_step: int | None = None,
    best_metric: float = 0.0,
    best_metrics: dict[str, float] | None = None,
) -> dict[str, object]:
    path = Path(metrics_path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    resolved_train_case_ids = list(train_case_ids)
    resolved_val_case_ids = list(val_case_ids)
    resolved_best_step = (
        int(protocol["eval_every_steps"])
        if best_step is None
        else best_step
    )
    resolved_best_metric = float(best_metric)
    resolved_best_metrics = (
        {
            str(protocol["selection_metric"]): resolved_best_metric,
            "val_group_count": float(val_group_count),
        }
        if best_metrics is None
        else dict(best_metrics)
    )
    selection = modular_pipeline_selection_from_mapping(
        dict(protocol["modular_selection"])
    )
    assert selection is not None
    component_edge_pipeline_contract = current_component_edge_pipeline_contract(
        selection,
        endpoint_pooling=protocol.get("endpoint_pooling"),
        endpoint_combiner=protocol.get("endpoint_combiner"),
    )
    trainer_config = {
        "backend": str(protocol["backend"]),
        "config_idx": config_idx,
        "seed": seed,
        "fold_index": fold_index,
        "case_ids": list(protocol["case_ids"]),
        "train_case_ids": resolved_train_case_ids,
        "val_case_ids": resolved_val_case_ids,
        "modular_selection": dict(protocol["modular_selection"]),
        "selection_metric": str(protocol["selection_metric"]),
        "max_steps": protocol["max_steps"],
        "eval_every_steps": protocol["eval_every_steps"],
        "patience_evals": protocol["patience_evals"],
        "early_stopping_min_delta": protocol["early_stopping_min_delta"],
        "protocol": dict(protocol),
    }
    payload.update(
        {
            "backend": str(protocol["backend"]),
            "metrics_path": str(path),
            COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: component_edge_pipeline_contract,
            "modular_selection": dict(protocol["modular_selection"]),
            "case_ids": resolved_train_case_ids,
            "trainer_config": trainer_config,
            "best_step": resolved_best_step,
            "best_metric": resolved_best_metric,
            "best_metrics": resolved_best_metrics,
        }
    )
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return {
        "fold_index": fold_index,
        "train_case_ids": resolved_train_case_ids,
        "val_case_ids": resolved_val_case_ids,
        "protocol": dict(protocol),
        "diagnostics": {"n_val_leakage_groups": val_group_count},
        "best_step": resolved_best_step,
        "best_metric": resolved_best_metric,
        "best_metrics": resolved_best_metrics,
        "final_loss": float(payload.get("final_loss", 0.0)),
        "final_metrics": dict(payload.get("final_metrics", {})),
        "metrics_path": str(path),
    }


def _mock_save_line_graph_run_artifacts(
    artifacts: object | list[object],
):
    artifact_iterator = iter(artifacts if isinstance(artifacts, list) else [artifacts])

    def _save(_output_dir, *, case_ids, trainer_args, **_kwargs):
        artifact = next(artifact_iterator)
        _bind_fold_metrics_artifact(
            artifact.metrics_path,
            protocol=dict(trainer_args["protocol"]),
            config_idx=int(trainer_args["config_idx"]),
            seed=int(trainer_args["seed"]),
            fold_index=int(trainer_args["fold_index"]),
            train_case_ids=list(case_ids),
            val_case_ids=list(trainer_args["val_case_ids"]),
            val_group_count=float(artifact.best_metrics["val_group_count"]),
            best_step=int(artifact.best_step),
            best_metric=float(artifact.best_metric),
            best_metrics=dict(artifact.best_metrics),
        )
        return artifact

    return _save


def _selection_test_protocol(
    *,
    n_folds: int,
    max_steps: int,
    eval_every_steps: int,
    patience_evals: int,
    selection_metric: str = "auroc",
) -> dict[str, object]:
    return _grouped_protocol(
        backend="dagformer",
        config=get_line_graph_hpo_config("dagformer", 0),
        n_folds=n_folds,
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        selection_metric=selection_metric,
    )


def _select_bound_test_histories(
    metrics_paths: list[str],
    *,
    protocol: dict[str, object],
    weights: list[float] | None = None,
) -> tuple[int, float, dict[str, float]]:
    resolved_weights = [1.0] * len(metrics_paths) if weights is None else weights
    fold_runs = [
        _bind_fold_metrics_artifact(
            metrics_path,
            protocol=protocol,
            fold_index=fold_index,
            val_group_count=resolved_weights[fold_index],
        )
        for fold_index, metrics_path in enumerate(metrics_paths)
    ]
    return _select_grouped_cv_common_step(
        fold_runs,
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=protocol,
        selection_metric=str(protocol["selection_metric"]),
    )


def _write_valid_seed_result_payload(
    tmp_path: Path,
    *,
    config: dict[str, object],
    protocol: dict[str, object],
    config_idx: int = 0,
    seed: int = 1,
    best_metric: float = 0.5,
    best_step: int | None = None,
) -> dict[str, object]:
    max_steps = int(protocol["max_steps"])
    eval_every_steps = int(protocol["eval_every_steps"])
    scheduled_steps = list(range(eval_every_steps, max_steps + 1, eval_every_steps))
    if not scheduled_steps or scheduled_steps[-1] != max_steps:
        scheduled_steps.append(max_steps)
    selected_step = scheduled_steps[0] if best_step is None else best_step
    selected_position = scheduled_steps.index(selected_step)
    terminal_position = min(
        selected_position + int(protocol["patience_evals"]),
        len(scheduled_steps) - 1,
    )
    observed_steps = scheduled_steps[: terminal_position + 1]
    history = [
        (
            step,
            best_metric
            if step == selected_step
            else (
                best_metric - 0.001 * (selected_position - position)
                if position < selected_position
                else best_metric - 0.1
            ),
        )
        for position, step in enumerate(observed_steps)
    ]
    n_folds = int(protocol["n_folds"])
    selected_metrics = {
        "auroc": best_metric,
        "val_auroc": best_metric,
        "val_group_count": float(n_folds),
    }
    fold_runs = []
    for fold_index in range(n_folds):
        fold_metrics_path = _write_auroc_validation_history(
            tmp_path
            / f"fold_config{config_idx}_seed{seed}_fold{fold_index}_metrics.json",
            history,
        )
        fold_run = _bind_fold_metrics_artifact(
            fold_metrics_path,
            protocol=protocol,
            config_idx=config_idx,
            seed=seed,
            fold_index=fold_index,
            best_step=selected_step,
            best_metric=best_metric,
            best_metrics={
                "auroc": best_metric,
                "val_auroc": best_metric,
                "val_group_count": 1.0,
            },
        )
        fold_runs.append(fold_run)
    grouped_metrics_path = _write_grouped_cv_metrics_artifact(
        tmp_path / f"grouped_config{config_idx}_seed{seed}_metrics.json",
        fold_runs=fold_runs,
        backend=str(protocol["backend"]),
        case_ids=list(protocol["case_ids"]),
        best_step=selected_step,
        best_metric=best_metric,
        best_metrics=selected_metrics,
        final_loss=0.0,
        final_metrics={},
        trainer_config={
            "backend": str(protocol["backend"]),
            "config_idx": config_idx,
            "seed": seed,
            "case_ids": list(protocol["case_ids"]),
            "modular_selection": dict(protocol["modular_selection"]),
            "selection_metric": str(protocol["selection_metric"]),
            "max_steps": protocol["max_steps"],
            "eval_every_steps": protocol["eval_every_steps"],
            "patience_evals": protocol["patience_evals"],
            "early_stopping_min_delta": protocol["early_stopping_min_delta"],
        },
        protocol=protocol,
        tracking={},
    )
    modular_selection = modular_pipeline_selection_from_mapping(
        dict(protocol["modular_selection"])
    )
    assert modular_selection is not None
    return {
        "backend": str(protocol["backend"]),
        "config_idx": config_idx,
        "seed": seed,
        "n_folds": n_folds,
        "best_metric": best_metric,
        "best_step": selected_step,
        "best_metrics": selected_metrics,
        "selection_metric": str(protocol["selection_metric"]),
        "selection_metric_contract_ok": True,
        "protocol": protocol,
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                modular_selection,
                endpoint_pooling=protocol.get("endpoint_pooling"),
                endpoint_combiner=protocol.get("endpoint_combiner"),
            )
        ),
        **_hpo_result_metadata(protocol),
        "config": config,
        "metrics_path": str(grouped_metrics_path),
        "fold_runs": fold_runs,
    }


def _write_valid_seed_result_file(
    result_path: Path,
    *,
    tmp_path: Path,
    config: dict[str, object],
    protocol: dict[str, object],
    config_idx: int,
    seed: int,
    best_metric: float,
    best_step: int,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        config_idx=config_idx,
        seed=seed,
        best_metric=best_metric,
        best_step=best_step,
    )
    if extra is not None:
        payload.update(extra)
    payload["result_path"] = str(result_path)
    result_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return payload


def _write_single_aggregate_seed_result(
    tmp_path: Path,
    *,
    protocol_updates: dict[str, object] | None = None,
    removed_protocol_fields: tuple[str, ...] = (),
    result_extra: dict[str, object] | None = None,
) -> tuple[dict[str, object], dict[str, Path]]:
    config = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=10,
        eval_every_steps=10,
    )
    for key in removed_protocol_fields:
        protocol.pop(key)
    if protocol_updates is not None:
        protocol.update(protocol_updates)
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
        extra=result_extra,
    )
    return protocol, paths


def _write_valid_fold_result_file(
    result_path: Path,
    *,
    config: dict[str, object],
    protocol: dict[str, object],
    config_idx: int,
    seed: int,
    fold_index: int,
    best_metric: float = 0.2,
    best_step: int | None = None,
    train_case_ids: list[str] | tuple[str, ...] = ("3",),
    val_case_ids: list[str] | tuple[str, ...] = ("3",),
) -> dict[str, object]:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    max_steps = int(protocol["max_steps"])
    eval_every_steps = int(protocol["eval_every_steps"])
    scheduled_steps = list(range(eval_every_steps, max_steps + 1, eval_every_steps))
    if not scheduled_steps or scheduled_steps[-1] != max_steps:
        scheduled_steps.append(max_steps)
    selected_step = (
        scheduled_steps[0] if best_step is None else best_step
    )
    selected_position = scheduled_steps.index(selected_step)
    terminal_position = min(
        selected_position + int(protocol["patience_evals"]),
        len(scheduled_steps) - 1,
    )
    observed_steps = scheduled_steps[: terminal_position + 1]
    (result_path.parent / "metrics").mkdir(parents=True, exist_ok=True)
    metrics_path = _write_auroc_validation_history(
        result_path.parent
        / "metrics"
        / f"{result_path.stem}_metrics.json",
        [
            (
                step,
                best_metric
                if step == selected_step
                else (
                    best_metric - 0.001 * (selected_position - position)
                    if position < selected_position
                    else best_metric - 0.1
                ),
            )
            for position, step in enumerate(observed_steps)
        ],
    )
    fold_run = _bind_fold_metrics_artifact(
        metrics_path,
        protocol=protocol,
        config_idx=config_idx,
        seed=seed,
        fold_index=fold_index,
        train_case_ids=train_case_ids,
        val_case_ids=val_case_ids,
        best_step=selected_step,
        best_metric=best_metric,
        best_metrics={"auroc": best_metric, "val_group_count": 1.0},
    )
    payload = {
        "backend": str(protocol["backend"]),
        "search_profile": str(protocol["search_profile"]),
        "config_idx": config_idx,
        "seed": seed,
        "fold_index": fold_index,
        "config": config,
        "protocol": protocol,
        "source_checkout": dict(protocol["source_checkout"]),
        **_hpo_result_metadata(protocol),
        "selection_metric": str(protocol["selection_metric"]),
        "selection_metric_contract_ok": True,
        "n_folds": int(protocol["n_folds"]),
        "fold_run": fold_run,
        "metrics_path": fold_run["metrics_path"],
        "best_step": fold_run["best_step"],
        "best_metric": fold_run["best_metric"],
        "best_metrics": fold_run["best_metrics"],
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return payload


def _hpo_selection_summary_row(
    *,
    backend: str = "dagformer",
    config_idx: int,
    mean_best_metric: float,
    mean_best_step: float,
    is_complete: bool = True,
    config: dict[str, object] | None = None,
    selection_metric_contract_ok: bool = True,
    protocol: dict[str, object] | None = None,
) -> dict[str, object]:
    resolved_config = (
        get_line_graph_hpo_config(backend, config_idx)
        if config is None
        else config
    )
    resolved_protocol = (
        _grouped_protocol(
            backend=backend,
            config=resolved_config,
            support_example_limit=4,
        )
        if protocol is None
        else protocol
    )
    selection = modular_pipeline_selection_from_mapping(
        resolved_protocol.get("modular_selection")
    )
    svd_rank_semantics, svd_rank_value = (
        resolve_svd_rank_identity(selection, resolved_config)
        if selection is not None
        else (SVD_RANK_SEMANTICS_NONE, None)
    )
    return {
        "backend": backend,
        "config_idx": config_idx,
        "selection_metric_contract_ok": selection_metric_contract_ok,
        "mean_best_metric": mean_best_metric,
        "mean_best_step": mean_best_step,
        "is_complete": is_complete,
        "config": resolved_config,
        "support_example_limit": resolved_protocol.get("support_example_limit"),
        "source_checkout": resolved_protocol.get("source_checkout"),
        "protocol": resolved_protocol,
        "svd_rank_semantics": svd_rank_semantics,
        "svd_rank_value": svd_rank_value,
        **_hpo_result_metadata(resolved_protocol),
    }


def _feature_attention_selection(
    *,
    feature_creation: str,
    graph_transformation: str = GRAPH_TRANSFORMATION_LINE_DIGRAPH,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=graph_transformation,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )


def test_enumerate_line_graph_hpo_configs_is_deterministic():
    configs_a = enumerate_line_graph_hpo_configs("dagformer")
    configs_b = enumerate_line_graph_hpo_configs("dagformer")
    dag_expected = 1
    dag_grid = {
        **LINE_GRAPH_SHARED_GRID,
        **LINE_GRAPH_BACKEND_GRIDS["dagformer"],
    }
    # The default selection is the raw feature-attention path, which drops the
    # top_k dimension and adds only single-valued feature-attention keys.
    dag_grid.pop("top_k")
    for values in dag_grid.values():
        dag_expected *= len(values)

    assert dag_expected == 96
    assert configs_a == configs_b
    assert len(configs_a) == dag_expected
    assert len({tuple(sorted(config.items())) for config in configs_a}) == len(configs_a)
    assert count_line_graph_hpo_configs("dagformer") == dag_expected
    assert get_line_graph_hpo_config("dagformer", 0) == configs_a[0]


def test_line_graph_hpo_profiles_expose_smoke_and_coarse_counts():
    assert set(LINE_GRAPH_HPO_PROFILES) == {"smoke", "coarse", "full"}
    smoke_dag = count_line_graph_hpo_configs("dagformer", search_profile="smoke")
    coarse_dag = count_line_graph_hpo_configs("dagformer", search_profile="coarse")
    full_dag = count_line_graph_hpo_configs("dagformer", search_profile="full")

    # The default selection is the raw feature-attention path, so the swept top_k
    # dimension is dropped from every profile.
    assert smoke_dag == 1
    assert coarse_dag == 3
    assert full_dag == 96
    assert coarse_dag < full_dag
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["smoke"]["dagformer"]["top_k"] == (8,)
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["smoke"]["dagformer"]["hidden_dim"] == (32,)
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["smoke"]["dagformer"]["num_layers"] == (1,)
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["smoke"]["dagformer"]["num_heads"] == (2,)
    assert LINE_GRAPH_SHARED_GRIDS_BY_PROFILE["coarse"]["cases_per_step"] == (1,)
    assert LINE_GRAPH_SHARED_GRIDS_BY_PROFILE["full"]["cases_per_step"] == (1,)
    assert LINE_GRAPH_SHARED_GRIDS_BY_PROFILE["coarse"]["weight_decay"] == (0.0,)
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["coarse"]["dagformer"]["num_heads"] == (4,)


def test_full_profile_dirgnn_num_layers_widened_for_smpnn_depth():
    # The SMPNN Pre-LN residual-scaling core supports deeper message passing without
    # oversmoothing, so the full profile widens DIRGNN num_layers. The smoke and coarse
    # profiles and the DAGformer depths keep their previous values.
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"]["dirgnn"]["num_layers"] == (2, 3, 4, 6)
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["smoke"]["dirgnn"]["num_layers"] == (1,)
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["coarse"]["dirgnn"]["num_layers"] == (2,)
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"]["dagformer"]["num_layers"] == (2, 3)

    # DIRGNN full-profile config count on the raw feature-attention path
    # (top_k dropped by the feature-attention override):
    #   shared full: learning_rate(3) * weight_decay(2) * cases_per_step(1) = 6
    #   dirgnn full: hidden_dim(2) * num_layers(4) * dropout(2)
    #                * max_contexts_per_batch(1) = 16
    #   total = 6 * 16 = 96  (was 6 * 8 = 48 at num_layers (2, 3))
    assert count_line_graph_hpo_configs("dirgnn", search_profile="full") == 96


def test_feature_attention_hpo_configs_drop_top_k_dimension():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    coarse_configs = enumerate_line_graph_hpo_configs(
        "dagformer",
        search_profile="coarse",
        modular_selection=modular_selection,
    )
    full_configs = enumerate_line_graph_hpo_configs(
        "dagformer",
        search_profile="full",
        modular_selection=modular_selection,
    )

    assert coarse_configs
    assert full_configs
    assert all("top_k" not in config for config in coarse_configs)
    assert all("top_k" not in config for config in full_configs)
    assert {
        config["alignment_input_dim"] for config in coarse_configs
    } == {line_graph_hpo_alignment_input_dim(modular_selection)}
    assert {
        config["alignment_input_dim"] for config in full_configs
    } == {line_graph_hpo_alignment_input_dim(modular_selection)}
    assert count_line_graph_hpo_configs(
        "dagformer",
        search_profile="coarse",
        modular_selection=modular_selection,
    ) == 3
    assert count_line_graph_hpo_configs(
        "dagformer",
        search_profile="full",
        modular_selection=modular_selection,
    ) == 96
    assert {config["learning_rate"] for config in coarse_configs} == {1e-4, 3e-4, 1e-3}
    assert {config["cases_per_step"] for config in coarse_configs} == {1}
    assert {config["hidden_dim"] for config in coarse_configs} == {64}
    assert {config["num_layers"] for config in coarse_configs} == {2}
    assert {config["num_heads"] for config in coarse_configs} == {4}
    assert {
        config["feature_attention_num_layers"] for config in coarse_configs
    } == {LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS}
    assert {
        config["feature_attention_role_dim"] for config in coarse_configs
    } == {LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM}
    assert {
        config["feature_attention_num_heads"] for config in coarse_configs
    } == {LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS}
    assert {config["dropout"] for config in coarse_configs} == {0.1}
    assert {config["use_bn"] for config in coarse_configs} == {True}
    assert {config["use_gumbel"] for config in coarse_configs} == {True}
    assert {config["max_context_edges_per_batch"] for config in coarse_configs} == {0}


def test_complete_dag_hpo_configs_use_exact_context_microbatching_contract():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    )

    assert line_graph_hpo_requires_complete_dag_memory_contract(modular_selection)
    for profile in LINE_GRAPH_HPO_PROFILES:
        configs = enumerate_line_graph_hpo_configs(
            "dagformer",
            search_profile=profile,
            modular_selection=modular_selection,
        )

        assert configs
        assert {config["dropout"] for config in configs} == {0.0}
        assert {
            config["max_context_edges_per_batch"] for config in configs
        } == {LINE_GRAPH_COMPLETE_DAG_MAX_CONTEXT_EDGES_PER_BATCH}


@pytest.mark.parametrize(
    "graph_connectivity",
    (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES),
)
def test_complete_dag_memory_contract_does_not_change_other_connectivity_controls(
    graph_connectivity: str,
):
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=graph_connectivity,
    )

    assert not line_graph_hpo_requires_complete_dag_memory_contract(modular_selection)
    configs = enumerate_line_graph_hpo_configs(
        "dagformer",
        search_profile="coarse",
        modular_selection=modular_selection,
    )

    assert configs
    assert {config["dropout"] for config in configs} == {0.1}
    assert {config["max_context_edges_per_batch"] for config in configs} == {0}


def test_maintained_hpo_catalog_entries_are_unique():
    names = [entry.name for entry in LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES]
    selections = [
        tuple(entry.modular_selection.to_dict().items())
        for entry in LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES
    ]

    assert len(names) == len(set(names))
    assert len(selections) == len(set(selections))


def test_default_hpo_selection_can_be_resolved_for_dirgnn_backend():
    selection = default_modular_pipeline_selection()
    backend_selection = line_graph_hpo_modular_selection_for_backend(
        selection,
        backend=GRAPH_LEARNING_DIRGNN,
    )

    assert backend_selection.graph_learning == GRAPH_LEARNING_DIRGNN
    assert backend_selection.feature_creation == selection.feature_creation
    assert backend_selection.feature_alignment == selection.feature_alignment
    assert backend_selection.graph_transformation == selection.graph_transformation
    assert backend_selection.graph_connectivity == selection.graph_connectivity
    assert get_line_graph_hpo_config(
        GRAPH_LEARNING_DIRGNN,
        0,
        search_profile="smoke",
        modular_selection=backend_selection,
    )["backend"] == GRAPH_LEARNING_DIRGNN
    assert get_line_graph_hpo_config(
        GRAPH_LEARNING_DIRGNN,
        0,
        search_profile="smoke",
    )["backend"] == GRAPH_LEARNING_DIRGNN


@pytest.mark.parametrize(
    ("arm_name", "operator_identity", "branch_type"),
    (
        (
            "feature_attention_raw_line_dirgnn_gcn",
            "pyg_dirgnn_gcnconv",
            GCNConv,
        ),
        (
            "feature_attention_raw_heterograph_dirgnn_gcn",
            "pyg_dirgnn_gcnconv",
            GCNConv,
        ),
        (
            "feature_attention_raw_line_dirgnn_sage",
            "pyg_dirgnn_sageconv",
            SAGEConv,
        ),
        (
            "feature_attention_raw_heterograph_dirgnn_sage",
            "pyg_dirgnn_sageconv",
            SAGEConv,
        ),
        (
            "feature_attention_raw_line_dirgnn_gat",
            "pyg_dirgnn_gatconv",
            GATConv,
        ),
        (
            "feature_attention_raw_heterograph_dirgnn_gat",
            "pyg_dirgnn_gatconv",
            GATConv,
        ),
    ),
)
def test_log_dirgnn_backend_builder_realizes_exact_operator(
    arm_name,
    operator_identity,
    branch_type,
):
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    backend_config = enumerate_line_graph_log_hpo_configs(arm_name)[12]

    setup = _build_line_graph_backend_from_hpo_config(
        backend=GRAPH_LEARNING_DIRGNN,
        backend_config=backend_config,
        modular_selection=arm.modular_selection,
        resolved_alignment_input_dim=int(backend_config["alignment_input_dim"]),
        feature_attention_max_batch_size=(
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
        ),
        feature_attention_role_dim=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
        feature_attention_num_layers=(
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
        ),
        feature_attention_num_heads=(
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
        ),
    )

    graph_learner = setup.model.graph_learner
    assert setup.dirgnn_operator_contract is not None
    assert setup.dirgnn_operator_contract["operator_identity"] == operator_identity
    if arm.modular_selection.graph_transformation == GRAPH_TRANSFORMATION_LINE_DIGRAPH:
        operators = (graph_learner.layers[0].message_passing,)
    else:
        operators = tuple(
            graph_learner.layers[0].message_passing.relation_convs
        )
    assert operators
    assert all(
        isinstance(operator.conv_in, branch_type)
        and isinstance(operator.conv_out, branch_type)
        for operator in operators
    )
    if branch_type in {GCNConv, GATConv}:
        assert all(
            operator.conv_in.add_self_loops is False
            and operator.conv_out.add_self_loops is False
            for operator in operators
        )


@pytest.mark.parametrize(
    "arm_name",
    (
        "feature_attention_raw_line_dirgnn_gcn",
        "feature_attention_raw_line_dirgnn_sage",
        "feature_attention_raw_line_dirgnn_gat",
    ),
)
def test_log_dirgnn_backend_builder_rejects_graphconv_contamination(arm_name):
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    backend_config = enumerate_line_graph_log_hpo_configs(arm.name)[12]
    backend_config["dirgnn_convolution"] = "graphconv"

    with pytest.raises(
        ValueError,
        match="contradicts its manifest binding",
    ):
        _build_line_graph_backend_from_hpo_config(
            backend=GRAPH_LEARNING_DIRGNN,
            backend_config=backend_config,
            modular_selection=arm.modular_selection,
            resolved_alignment_input_dim=int(
                backend_config["alignment_input_dim"]
            ),
            feature_attention_max_batch_size=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
            ),
            feature_attention_role_dim=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
        )

def test_complete_dag_backend_builder_forwards_eval_context_cap():
    complete_dag_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    )
    sentinel = object()

    with patch(
        "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
        return_value=sentinel,
    ) as mock_build:
        result = _build_line_graph_backend_from_hpo_config(
            backend=GRAPH_LEARNING_DAGFORMER,
            backend_config={
                "hidden_dim": 64,
                "num_layers": 2,
                "num_heads": 4,
                "dropout": 0.0,
                "use_bn": True,
                "use_gumbel": False,
                "max_context_edges_per_batch": (
                    LINE_GRAPH_COMPLETE_DAG_MAX_CONTEXT_EDGES_PER_BATCH
                ),
                "complete_dag_eval_contexts_per_batch": (
                    LINE_GRAPH_COMPLETE_DAG_EVAL_CONTEXTS_PER_BATCH
                ),
            },
            modular_selection=complete_dag_selection,
            resolved_alignment_input_dim=line_graph_hpo_alignment_input_dim(
                complete_dag_selection
            ),
            feature_attention_max_batch_size=None,
            feature_attention_role_dim=None,
            feature_attention_num_layers=None,
            feature_attention_num_heads=None,
        )

    assert result is sentinel
    assert (
        mock_build.call_args.kwargs["complete_dag_eval_contexts_per_batch"]
        == LINE_GRAPH_COMPLETE_DAG_EVAL_CONTEXTS_PER_BATCH
    )


def test_coarse_maintained_catalog_has_expected_config_and_fold_shard_count():
    # The two surviving DAGformer graph transformations on the raw
    # feature-attention path; both drop the swept top_k dimension.
    selections = (
        default_modular_pipeline_selection(),
        ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )

    counts = [
        count_line_graph_hpo_configs(
            "dagformer",
            search_profile="coarse",
            modular_selection=selection,
        )
        for selection in selections
    ]

    assert counts == [3, 3]
    assert sum(counts) == 6
    assert sum(counts) * 10 == 60
    all_executable_counts = [
        count_line_graph_hpo_configs(
            entry.modular_selection.graph_learning,
            search_profile="coarse",
            modular_selection=entry.modular_selection,
        )
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]
    # Ten executable selections at three coarse configs each.
    assert all_executable_counts == [3] * 10
    assert sum(all_executable_counts) == 30
    assert sum(all_executable_counts) * 10 == 300


def test_raw_heterograph_hpo_configs_carry_fixed_alignment_width():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    configs = enumerate_line_graph_hpo_configs(
        "dagformer",
        search_profile="coarse",
        modular_selection=modular_selection,
    )

    assert configs
    assert all("top_k" not in config for config in configs)
    assert {
        config["alignment_input_dim"] for config in configs
    } == {line_graph_hpo_alignment_input_dim(modular_selection)}
    assert count_line_graph_hpo_configs(
        "dagformer",
        search_profile="coarse",
        modular_selection=modular_selection,
    ) == 3
    assert {config["learning_rate"] for config in configs} == {1e-4, 3e-4, 1e-3}
    assert {config["cases_per_step"] for config in configs} == {1}
    assert {config["hidden_dim"] for config in configs} == {64}
    assert {config["num_layers"] for config in configs} == {2}
    assert {config["num_heads"] for config in configs} == {4}
    assert {
        config["feature_attention_num_layers"] for config in configs
    } == {LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS}
    assert {
        config["feature_attention_role_dim"] for config in configs
    } == {LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM}
    assert {
        config["feature_attention_num_heads"] for config in configs
    } == {LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS}
    assert {config["dropout"] for config in configs} == {0.1}
    assert {config["use_bn"] for config in configs} == {True}
    assert {config["use_gumbel"] for config in configs} == {True}
    assert {config["max_context_edges_per_batch"] for config in configs} == {0}


def test_raw_heterograph_smoke_configs_use_lighter_variant_specific_grid():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="smoke",
        modular_selection=modular_selection,
    )

    assert config["hidden_dim"] == 32
    assert config["num_layers"] == 1
    assert config["num_heads"] == 2
    assert config["dropout"] == 0.0
    assert config["use_bn"] is True
    assert config["use_gumbel"] is True
    assert config["max_context_edges_per_batch"] == 0
    assert config["alignment_input_dim"] == line_graph_hpo_alignment_input_dim(modular_selection)


def test_line_graph_hpo_config_rejects_invalid_modular_tuple():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_TOP_K,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    with pytest.raises(ValueError, match="not executable"):
        enumerate_line_graph_hpo_configs(
            "dagformer",
            modular_selection=modular_selection,
        )


def test_split_line_graph_hpo_config_separates_backend_and_trainer_keys():
    config = get_line_graph_hpo_config("dagformer", 0)

    backend_config, trainer_config = split_line_graph_hpo_config(config)

    assert set(trainer_config) == {"learning_rate", "weight_decay", "cases_per_step"}
    assert "learning_rate" not in backend_config
    assert "weight_decay" not in backend_config
    assert "cases_per_step" not in backend_config
    assert "backend" not in backend_config
    assert "backend" not in trainer_config
    # The feature-attention path drops top_k and carries the fixed
    # alignment width instead.
    assert "top_k" not in backend_config
    assert "alignment_input_dim" in backend_config


def test_resolve_line_graph_hpo_case_ids_defaults_val_to_train(monkeypatch, tmp_path):
    captured = {}

    def _fake_resolve_case_ids(_layout, **kwargs):
        captured["kwargs"] = kwargs
        return ["2", "3", "4"]

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.resolve_maintained_interpbench_case_ids",
        _fake_resolve_case_ids,
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
        lambda _path: {"held_out_skeleton_ids": ["67"]},
    )

    train_case_ids, val_case_ids = resolve_line_graph_hpo_case_ids(
        tmp_path,
        train_case_ids=[],
        val_case_ids=[],
        require_curated_additional_tracrbench=True,
    )

    assert train_case_ids == ["2", "3", "4"]
    assert val_case_ids == ["2", "3", "4"]
    assert captured["kwargs"] == {
        "raw_case_ids": "",
        "purpose": "train",
        "require_curated_atb": True,
        "split_spec": {"held_out_skeleton_ids": ["67"]},
    }


def test_resolve_line_graph_hpo_case_resolution_feature_bank_reuses_requested_split(
    monkeypatch,
    tmp_path,
):
    captured: dict[str, object] = {}
    split_spec = {"held_out_skeleton_ids": ["67"]}
    split_manifest = SimpleNamespace(n_folds=5, trainval_case_ids=("3",), test_case_ids=("67",))

    def _fake_resolve_case_ids(_layout, **kwargs):
        captured["resolve_kwargs"] = kwargs
        return ["3"]

    def _fake_build_grouped_manifest(**kwargs):
        captured["manifest_kwargs"] = kwargs
        return split_manifest

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
        lambda _path: split_spec,
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.resolve_maintained_interpbench_case_ids",
        _fake_resolve_case_ids,
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search._build_grouped_hpo_split_manifest",
        _fake_build_grouped_manifest,
    )

    resolution = resolve_line_graph_hpo_case_resolution(
        tmp_path / "feature_bank",
        feature_source=FEATURE_SOURCE_FEATURE_BANK,
        require_curated_additional_tracrbench=True,
        structural_split_spec=tmp_path / "split.json",
        n_folds=5,
    )

    assert resolution.train_case_ids == ["3"]
    assert resolution.val_case_ids == ["3"]
    assert resolution.full_case_bank_ids == ["3"]
    assert resolution.split_manifest is split_manifest
    assert captured["resolve_kwargs"]["split_spec"] == split_spec
    assert captured["manifest_kwargs"]["case_ids"] == ["3"]
    assert captured["manifest_kwargs"]["split_spec"] == split_spec
    assert captured["manifest_kwargs"]["n_folds"] == 5


def test_resolve_line_graph_hpo_case_ids_rejects_distinct_explicit_val_bank(tmp_path):
    with pytest.raises(ValueError, match=r"takes its cases from the repo-owned split card"):
        resolve_line_graph_hpo_case_ids(
            tmp_path,
            train_case_ids=["3"],
            val_case_ids=["7"],
        )


def test_resolve_line_graph_hpo_case_ids_rejects_explicit_grouped_cv_override(tmp_path):
    with pytest.raises(ValueError, match=r"takes its cases from the repo-owned split card"):
        resolve_line_graph_hpo_case_ids(
            tmp_path,
            train_case_ids=["67", "71"],
            val_case_ids=["67", "71"],
            require_curated_additional_tracrbench=True,
        )


def test_maintained_grouped_cv_stopping_defaults_are_exact():
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS == 1000
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS == 50
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS == 10
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA == 0.0


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"max_steps": 0}, "max_steps", id="max-steps"),
        pytest.param({"max_steps": True}, "max_steps", id="boolean-max-steps"),
        pytest.param({"max_steps": 1.5}, "max_steps", id="fractional-max-steps"),
        pytest.param({"eval_every_steps": 0}, "eval_every_steps", id="cadence"),
        pytest.param(
            {"eval_every_steps": False},
            "eval_every_steps",
            id="boolean-cadence",
        ),
        pytest.param(
            {"eval_every_steps": 1.5},
            "eval_every_steps",
            id="fractional-cadence",
        ),
        pytest.param({"patience_evals": 0}, "patience_evals", id="patience"),
        pytest.param(
            {"patience_evals": True},
            "patience_evals",
            id="boolean-patience",
        ),
        pytest.param(
            {"patience_evals": 1.5},
            "patience_evals",
            id="fractional-patience",
        ),
        pytest.param(
            {"early_stopping_min_delta": -0.1},
            "early_stopping_min_delta",
            id="negative-min-delta",
        ),
        pytest.param(
            {"early_stopping_min_delta": float("nan")},
            "early_stopping_min_delta",
            id="nonfinite-min-delta",
        ),
        pytest.param(
            {"early_stopping_min_delta": True},
            "early_stopping_min_delta",
            id="boolean-min-delta",
        ),
    ],
)
def test_maintained_grouped_cv_schedule_rejects_invalid_values(overrides, match):
    schedule = {
        "max_steps": 1000,
        "eval_every_steps": 50,
        "patience_evals": 10,
        "early_stopping_min_delta": 0.0,
        **overrides,
    }

    with pytest.raises(ValueError, match=match):
        require_line_graph_maintained_grouped_cv_schedule(
            **schedule,
            surface="test schedule",
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("version", 11, id="stale-version"),
        pytest.param("version", 12.0, id="floating-version"),
        pytest.param(
            "duration_selection_tie_break",
            "latest_common_step",
            id="wrong-tie-break",
        ),
        pytest.param("max_steps", True, id="boolean-max-steps"),
        pytest.param("max_steps", "1000", id="string-max-steps"),
        pytest.param("max_steps", 1000.5, id="fractional-max-steps"),
        pytest.param("max_steps", float("inf"), id="nonfinite-max-steps"),
        pytest.param("eval_every_steps", False, id="boolean-cadence"),
        pytest.param("eval_every_steps", "50", id="string-cadence"),
        pytest.param("eval_every_steps", 50.5, id="fractional-cadence"),
        pytest.param("eval_every_steps", float("nan"), id="nonfinite-cadence"),
        pytest.param("patience_evals", True, id="boolean-patience"),
        pytest.param("patience_evals", "10", id="string-patience"),
        pytest.param("patience_evals", 10.5, id="fractional-patience"),
        pytest.param("patience_evals", float("inf"), id="nonfinite-patience"),
        pytest.param("early_stopping_min_delta", True, id="boolean-min-delta"),
        pytest.param(
            "early_stopping_min_delta",
            "0.0",
            id="string-min-delta",
        ),
        pytest.param(
            "early_stopping_min_delta",
            float("inf"),
            id="nonfinite-min-delta",
        ),
    ],
)
def test_grouped_structural_hpo_protocol_rejects_literal_contract_corruption(
    field_name,
    invalid_value,
):
    protocol = _grouped_protocol(
        backend="dagformer",
        config=get_line_graph_hpo_config("dagformer", 0),
    )
    protocol[field_name] = invalid_value

    with pytest.raises(ValueError):
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="test grouped-CV protocol",
        )


def test_grouped_structural_hpo_protocol_rejects_missing_min_delta():
    protocol = _grouped_protocol(
        backend="dagformer",
        config=get_line_graph_hpo_config("dagformer", 0),
    )
    protocol.pop("early_stopping_min_delta")

    with pytest.raises(ValueError, match="early_stopping_min_delta"):
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="test grouped-CV protocol",
        )


def test_build_line_graph_hpo_protocol_restores_staged_benchmark_inventory(
    monkeypatch,
    tmp_path,
):
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
        lambda _path: {"held_out_skeleton_ids": ["67"]},
    )
    def _fake_structural_holdout(_layout, *, split_spec):
        captured["holdout_split_spec"] = split_spec
        return ["67", "71"]

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
        _fake_structural_holdout,
    )

    def _fake_build_staged_split_manifest(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            n_folds=10,
            held_out_skeleton_ids=("67",),
            trainval_case_ids=("3",),
            test_case_ids=("67", "71"),
        )

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
        _fake_build_staged_split_manifest,
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "case_content_hashes": {case_id: f"content-{case_id}" for case_id in case_ids},
            "combined_sha256": "combined",
        },
    )

    protocol = build_line_graph_hpo_protocol(
        backend="dagformer",
        search_profile="full",
        feature_bank_root=tmp_path / "feature_bank",
        train_case_ids=["3"],
        val_case_ids=["3"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        max_steps=100,
        eval_every_steps=10,
        patience_evals=3,
        prewarm_support_cache=True,
        support_example_limit=4,
        structural_split_spec=tmp_path / "split.json",
    )

    assert captured["case_ids"] == ["3", "67", "71"]
    assert captured["split_spec"] == {"held_out_skeleton_ids": ["67"]}
    assert captured["holdout_split_spec"] == {"held_out_skeleton_ids": ["67"]}
    assert captured["require_test_cases"] is True
    assert protocol["case_ids"] == ["3"]
    assert protocol["full_case_bank_ids"] == ["3"]
    assert protocol["test_case_ids"] == ["67", "71"]
    assert protocol["support_example_limit"] == 4
    assert protocol["train_support_scope"] == "support_example_limit"
    assert protocol["validation_support_scope"] == "sampled_eval"
    assert protocol["validation_example_count"] == 100
    assert protocol["early_stopping_min_delta"] == 0.0
    assert protocol["duration_selection_tie_break"] == "earliest_common_step"
    assert protocol["source_checkout"]["source_tree_digest"]["sha256"]


def test_build_line_graph_hpo_protocol_runtime_forwards_curated_atb_flag(
    monkeypatch,
    tmp_path,
):
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
        lambda _path: {"held_out_skeleton_ids": ["67"]},
    )

    def _fake_build_staged_split_manifest(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            n_folds=1,
            held_out_skeleton_ids=("67",),
            trainval_case_ids=("3",),
            test_case_ids=("67",),
        )

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search._build_staged_hpo_split_manifest",
        _fake_build_staged_split_manifest,
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.build_runtime_interpbench_content_identity",
        lambda *, case_ids, **kwargs: {
            "feature_source": "runtime",
            "case_ids": list(case_ids),
            "kwargs": kwargs,
            "combined_sha256": "runtime-combined",
        },
    )

    protocol = build_line_graph_hpo_protocol(
        backend="dagformer",
        search_profile="full",
        feature_bank_root="",
        feature_source=FEATURE_SOURCE_RUNTIME,
        train_case_ids=["3"],
        val_case_ids=["3"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        max_steps=100,
        eval_every_steps=10,
        patience_evals=3,
        prewarm_support_cache=False,
        support_example_limit=4,
        structural_split_spec=tmp_path / "split.json",
        require_curated_atb=False,
    )

    assert captured["case_ids"] == ["3"]
    assert captured["require_curated_atb"] is False
    assert protocol["feature_source"] == FEATURE_SOURCE_RUNTIME
    assert protocol["feature_bank_identity"]["case_ids"] == ["3"]
    assert protocol["feature_bank_identity"]["kwargs"] == {
        "train_support_size": 4,
        "validation_example_count": 100,
    }
    assert protocol["support_example_limit"] == 4
    assert protocol["train_support_scope"] == "support_example_limit"
    assert protocol["validation_support_scope"] == "sampled_eval"
    assert protocol["validation_example_count"] == 100


def test_build_line_graph_hpo_protocol_reuses_precomputed_manifest_and_identity(
    monkeypatch,
    tmp_path,
):
    split_manifest = SimpleNamespace(
        n_folds=10,
        held_out_skeleton_ids=("67",),
        trainval_case_ids=("3",),
        test_case_ids=("67", "71"),
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
        lambda _path: {"held_out_skeleton_ids": ["67"]},
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
        lambda **_kwargs: pytest.fail("split manifest should have been reused"),
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
        lambda *_args, **_kwargs: pytest.fail("feature-bank identity should have been reused"),
    )

    protocol = build_line_graph_hpo_protocol(
        backend="dagformer",
        search_profile="full",
        feature_bank_root=tmp_path / "feature_bank",
        train_case_ids=["3"],
        val_case_ids=["3"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        max_steps=100,
        eval_every_steps=10,
        patience_evals=3,
        prewarm_support_cache=False,
        structural_split_spec=tmp_path / "split.json",
        split_manifest=split_manifest,
        feature_bank_identity={
            "feature_bank_root": str(tmp_path / "feature_bank"),
            "benchmark": "interpbench",
            "case_ids": ["3"],
            "case_manifest_hashes": {"3": "hash-3"},
            "case_content_hashes": {"3": "content-3"},
            "combined_sha256": "combined",
        },
        full_case_bank_ids=["3"],
    )

    assert protocol["case_ids"] == ["3"]
    assert protocol["full_case_bank_ids"] == ["3"]
    assert protocol["test_case_ids"] == ["67", "71"]
    assert protocol["feature_bank_identity"]["combined_sha256"] == "combined"


def test_build_line_graph_hpo_protocol_rejects_precomputed_fold_count_drift(
    monkeypatch,
    tmp_path,
):
    split_manifest = SimpleNamespace(
        n_folds=10,
        held_out_skeleton_ids=("67",),
        trainval_case_ids=("3",),
        test_case_ids=("67", "71"),
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
        lambda _path: {"held_out_skeleton_ids": ["67"]},
    )

    with pytest.raises(ValueError, match="fold count"):
        build_line_graph_hpo_protocol(
            backend="dagformer",
            search_profile="full",
            feature_bank_root=tmp_path / "feature_bank",
            train_case_ids=["3"],
            val_case_ids=["3"],
            modular_selection=default_modular_pipeline_selection(),
            alignment_input_dim=None,
            max_steps=100,
            eval_every_steps=10,
            patience_evals=3,
            prewarm_support_cache=False,
            structural_split_spec=tmp_path / "split.json",
            split_manifest=split_manifest,
            feature_bank_identity={},
            full_case_bank_ids=["3"],
            n_folds=5,
        )


@pytest.mark.parametrize("missing_axis", ("graph_connectivity",))
def test_build_line_graph_hpo_protocol_rejects_incomplete_mapping_selection(
    missing_axis: str,
):
    selection = default_modular_pipeline_selection().to_dict()
    del selection[missing_axis]

    with pytest.raises(ValueError, match=missing_axis):
        _build_hpo_protocol_payload(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            case_ids=["3"],
            full_case_bank_ids=["3"],
            test_case_ids=["67"],
            feature_bank_identity={"combined_sha256": "combined"},
            selection_metric="auroc",
            n_folds=1,
            modular_selection=selection,
            alignment_input_dim=None,
            feature_attention_max_batch_size=None,
            feature_attention_role_dim=None,
            feature_attention_num_layers=None,
            feature_attention_num_heads=None,
            max_steps=100,
            eval_every_steps=10,
            patience_evals=3,
            prewarm_support_cache=False,
            support_example_limit=4,
            validation_example_count=100,
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
            held_out_skeleton_ids=["67"],
        )


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_build_line_graph_hpo_protocol_rejects_noncanonical_graph_connectivity(
    graph_connectivity,
):
    selection = default_modular_pipeline_selection().to_dict()
    selection["graph_connectivity"] = graph_connectivity

    with pytest.raises(ValueError, match="graph_connectivity"):
        _build_hpo_protocol_payload(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            case_ids=["3"],
            full_case_bank_ids=["3"],
            test_case_ids=["67"],
            feature_bank_identity={"combined_sha256": "combined"},
            selection_metric="auroc",
            n_folds=1,
            modular_selection=selection,
            alignment_input_dim=None,
            feature_attention_max_batch_size=None,
            feature_attention_role_dim=None,
            feature_attention_num_layers=None,
            feature_attention_num_heads=None,
            max_steps=100,
            eval_every_steps=10,
            patience_evals=3,
            prewarm_support_cache=False,
            support_example_limit=4,
            validation_example_count=100,
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
            held_out_skeleton_ids=["67"],
        )


@pytest.mark.parametrize(
    ("support_example_limit", "validation_example_count", "match"),
    (
        (0, 100, "support_example_limit"),
        (4, 101, "validation_example_count=100"),
    ),
)
def test_build_line_graph_hpo_protocol_payload_rejects_nonmaintained_counts(
    support_example_limit,
    validation_example_count,
    match,
):
    with pytest.raises(ValueError, match=match):
        _build_hpo_protocol_payload(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            case_ids=["3"],
            full_case_bank_ids=["3"],
            test_case_ids=["67"],
            feature_bank_identity={"combined_sha256": "combined"},
            selection_metric="auroc",
            n_folds=1,
            modular_selection=default_modular_pipeline_selection().to_dict(),
            alignment_input_dim=None,
            feature_attention_max_batch_size=None,
            feature_attention_role_dim=None,
            feature_attention_num_layers=None,
            feature_attention_num_heads=None,
            max_steps=100,
            eval_every_steps=10,
            patience_evals=3,
            prewarm_support_cache=False,
            support_example_limit=support_example_limit,
            validation_example_count=validation_example_count,
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
            held_out_skeleton_ids=["67"],
        )


def test_build_line_graph_hpo_protocol_payload_rejects_mismatched_alignment_input_dim():
    with pytest.raises(ValueError, match="fixes alignment_input_dim per modular"):
        _build_hpo_protocol_payload(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            case_ids=["3"],
            full_case_bank_ids=["3"],
            test_case_ids=["67"],
            feature_bank_identity={"combined_sha256": "combined"},
            selection_metric="auroc",
            n_folds=1,
            modular_selection=default_modular_pipeline_selection().to_dict(),
            alignment_input_dim=32,
            feature_attention_max_batch_size=None,
            feature_attention_role_dim=None,
            feature_attention_num_layers=None,
            feature_attention_num_heads=None,
            max_steps=100,
            eval_every_steps=10,
            patience_evals=3,
            prewarm_support_cache=False,
            support_example_limit=4,
            validation_example_count=100,
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
            held_out_skeleton_ids=["67"],
        )


@pytest.mark.parametrize("feature_attention_max_batch_size", (0, "0", -1))
def test_build_line_graph_hpo_protocol_payload_rejects_nonpositive_feature_attention_batch_size(
    feature_attention_max_batch_size,
):
    with pytest.raises(
        ValueError,
        match="feature_attention_max_batch_size must be positive",
    ):
        _build_hpo_protocol_payload(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            case_ids=["3"],
            full_case_bank_ids=["3"],
            test_case_ids=["67"],
            feature_bank_identity={"combined_sha256": "combined"},
            selection_metric="auroc",
            n_folds=1,
            modular_selection=default_modular_pipeline_selection().to_dict(),
            alignment_input_dim=None,
            feature_attention_max_batch_size=feature_attention_max_batch_size,
            feature_attention_role_dim=None,
            feature_attention_num_layers=None,
            feature_attention_num_heads=None,
            max_steps=100,
            eval_every_steps=10,
            patience_evals=3,
            prewarm_support_cache=False,
            support_example_limit=4,
            validation_example_count=100,
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
            held_out_skeleton_ids=["67"],
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        (
            {"feature_attention_role_dim": 0},
            "Expected positive feature_attention_role_dim",
        ),
        (
            {"feature_attention_num_layers": 0},
            "Expected positive feature_attention_num_layers",
        ),
        (
            {"feature_attention_num_heads": 0},
            "Expected positive feature_attention_num_heads",
        ),
    ),
)
def test_build_line_graph_hpo_protocol_payload_rejects_nonpositive_feature_attention_knobs(
    kwargs,
    match,
):
    params = {
        "backend": "dagformer",
        "search_profile": "full",
        "feature_bank_root": "/tmp/fb",
        "feature_source": FEATURE_SOURCE_FEATURE_BANK,
        "case_ids": ["3"],
        "full_case_bank_ids": ["3"],
        "test_case_ids": ["67"],
        "feature_bank_identity": {"combined_sha256": "combined"},
        "selection_metric": "auroc",
        "n_folds": 1,
        "modular_selection": default_modular_pipeline_selection().to_dict(),
        "alignment_input_dim": None,
        "feature_attention_max_batch_size": None,
        "feature_attention_role_dim": None,
        "feature_attention_num_layers": None,
        "feature_attention_num_heads": None,
        "max_steps": 100,
        "eval_every_steps": 10,
        "patience_evals": 3,
        "prewarm_support_cache": False,
        "support_example_limit": 4,
        "validation_example_count": 100,
        "structural_split_spec_path": "/tmp/split.json",
        "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
        "held_out_skeleton_ids": ["67"],
    }
    params.update(kwargs)

    with pytest.raises(ValueError, match=match):
        _build_hpo_protocol_payload(**params)


def test_build_line_graph_hpo_protocol_payload_defaults_feature_attention_batch_size():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    protocol = _build_hpo_protocol_payload(
        backend="dagformer",
        search_profile="full",
        feature_bank_root="/tmp/fb",
        feature_source=FEATURE_SOURCE_FEATURE_BANK,
        case_ids=["3"],
        full_case_bank_ids=["3"],
        test_case_ids=["67"],
        feature_bank_identity={"combined_sha256": "combined"},
        selection_metric="auroc",
        n_folds=1,
        modular_selection=modular_selection.to_dict(),
        alignment_input_dim=None,
        feature_attention_max_batch_size=None,
        feature_attention_role_dim=None,
        feature_attention_num_layers=None,
        feature_attention_num_heads=None,
        max_steps=100,
        eval_every_steps=10,
        patience_evals=3,
        prewarm_support_cache=False,
        support_example_limit=4,
        validation_example_count=100,
        structural_split_spec_path="/tmp/split.json",
        structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        held_out_skeleton_ids=["67"],
    )

    assert protocol["alignment_input_dim"] == line_graph_hpo_alignment_input_dim(
        modular_selection
    )
    assert (
        protocol["feature_attention_max_batch_size"]
        == LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    )
    assert (
        protocol["feature_attention_contract"]
        == FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
    )
    assert protocol["feature_attention_role_dim"] == LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
    assert (
        protocol["feature_attention_num_layers"]
        == LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
    )
    assert (
        protocol["feature_attention_num_heads"]
        == LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
    )
def test_aggregate_line_graph_grid_selects_highest_mean_metric_for_auroc(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_0 = get_line_graph_hpo_config("dagformer", 0)
    config_1 = get_line_graph_hpo_config("dagformer", 1)
    protocol_0 = _grouped_protocol(
        backend="dagformer",
        config=config_0,
        max_steps=20,
        eval_every_steps=5,
    )
    protocol_1 = _grouped_protocol(
        backend="dagformer",
        config=config_1,
        max_steps=20,
        eval_every_steps=5,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=config_0,
        protocol=protocol_0,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000_seed1.json",
        tmp_path=tmp_path,
        config=config_0,
        protocol=protocol_0,
        config_idx=0,
        seed=1,
        best_metric=0.6,
        best_step=20,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001.json",
        tmp_path=tmp_path,
        config=config_1,
        protocol=protocol_1,
        config_idx=1,
        seed=0,
        best_metric=0.45,
        best_step=15,
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
    )

    assert summary["best_config"]["config_idx"] == 0
    assert summary["selection_metric"] == "auroc"
    assert summary["best_config"]["mean_best_metric"] == pytest.approx(0.5)
    assert summary["best_config"]["std_best_metric"] == pytest.approx(0.1)
    assert summary["best_config"]["mean_best_step"] == pytest.approx(15.0)
    assert summary["best_config"]["std_best_step"] == pytest.approx(5.0)
    assert summary["n_expected_configs"] == count_line_graph_hpo_configs("dagformer")
    assert summary["n_missing_configs"] == count_line_graph_hpo_configs("dagformer") - 2
    assert summary["selection_is_complete"] is True
    assert summary["best_config"]["selection_metric_contract_ok"] is True
    assert summary["best_config"]["graph_connectivity"] == (
        default_modular_pipeline_selection().graph_connectivity
    )
    assert summary["best_config"]["is_graph_agnostic_control"] is False
    assert json.loads(paths["best_config"].read_text())["config_idx"] == 0


def test_aggregate_line_graph_grid_selects_only_authenticated_config_subset(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    for config_idx, best_metric in ((0, 0.4), (2, 0.7)):
        config = get_line_graph_hpo_config("dagformer", config_idx)
        protocol = _grouped_protocol(
            backend="dagformer",
            config=config,
            max_steps=20,
            eval_every_steps=5,
        )
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=protocol,
            config_idx=config_idx,
            seed=0,
            best_metric=best_metric,
            best_step=10,
        )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
        expected_config_indices=(0, 2),
    )

    assert summary["observed_config_indices"] == [0, 2]
    assert summary["n_configs"] == summary["n_expected_configs"] == 2
    assert summary["n_missing_configs"] == 0
    assert summary["all_configs_complete"] is True
    assert summary["best_config"]["config_idx"] == 2


def test_aggregate_line_graph_grid_rejects_result_outside_authenticated_subset(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    for config_idx in (0, 1):
        config = get_line_graph_hpo_config("dagformer", config_idx)
        protocol = _grouped_protocol(
            backend="dagformer",
            config=config,
            max_steps=20,
            eval_every_steps=5,
        )
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=protocol,
            config_idx=config_idx,
            seed=0,
            best_metric=0.5,
            best_step=10,
        )

    with pytest.raises(ValueError, match="selected canonical config set"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
            expected_config_indices=(0,),
        )


def test_aggregate_line_graph_grid_uses_protocol_only_case_identities(tmp_path):
    protocol, _paths = _write_single_aggregate_seed_result(tmp_path)

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
    )

    best_config = summary["best_config"]
    assert best_config["case_ids"] == protocol["case_ids"]
    assert best_config["full_case_bank_ids"] == protocol["full_case_bank_ids"]
    assert best_config["train_case_ids"] == protocol["case_ids"]
    assert best_config["val_case_ids"] == protocol["case_ids"]
    assert best_config["trainval_case_ids"] == protocol["case_ids"]


def test_aggregate_line_graph_grid_accepts_top_level_full_bank_compatibility(
    tmp_path,
):
    protocol, _paths = _write_single_aggregate_seed_result(
        tmp_path,
        removed_protocol_fields=("full_case_bank_ids",),
        result_extra={
            "case_ids": ["3", "4"],
            "trainval_case_ids": ["3", "4"],
            "train_case_ids": ["3", "4"],
            "val_case_ids": ["3", "4"],
            "full_case_bank_ids": ["3", "4"],
        },
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
    )

    assert protocol["case_ids"] == ["3", "4"]
    assert summary["best_config"]["full_case_bank_ids"] == ["3", "4"]


def test_aggregate_line_graph_grid_rejects_top_level_case_identity_disagreement(
    tmp_path,
):
    _write_single_aggregate_seed_result(
        tmp_path,
        result_extra={"trainval_case_ids": ["different-case"]},
    )

    with pytest.raises(ValueError, match="trainval_case_ids disagrees"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


@pytest.mark.parametrize(
    ("protocol_updates", "removed_protocol_fields", "match"),
    [
        pytest.param({}, ("full_case_bank_ids",), "missing protocol full_case_bank_ids", id="missing"),
        pytest.param(
            {"full_case_bank_ids": "3"},
            (),
            "literal list",
            id="non-list",
        ),
        pytest.param(
            {"full_case_bank_ids": []},
            (),
            "at least one case ID",
            id="empty",
        ),
        pytest.param(
            {"full_case_bank_ids": [""]},
            (),
            "literal list",
            id="blank-case-id",
        ),
    ],
)
def test_aggregate_line_graph_grid_rejects_missing_or_malformed_case_identity(
    tmp_path,
    protocol_updates,
    removed_protocol_fields,
    match,
):
    _write_single_aggregate_seed_result(
        tmp_path,
        protocol_updates=protocol_updates,
        removed_protocol_fields=removed_protocol_fields,
    )

    with pytest.raises(ValueError, match=match):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_records_grouped_cv_artifact_paths_for_dynamics(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config("dagformer", 0)
    result_path = paths["results_dir"] / "config_000.json"
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        max_steps=10,
        eval_every_steps=10,
    )
    result_payload = _write_valid_seed_result_file(
        result_path,
        tmp_path=tmp_path,
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
    )

    run = summary["best_config"]["runs"][0]
    assert run["result_path"] == str(result_path)
    assert run["fold_metrics_paths"] == [
        fold_run["metrics_path"] for fold_run in result_payload["fold_runs"]
    ]


def test_aggregate_line_graph_grid_preserves_failed_result_digests(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_0 = get_line_graph_hpo_config("dagformer", 0)
    config_1 = get_line_graph_hpo_config("dagformer", 1)
    protocol_1 = _grouped_protocol(
        backend="dagformer",
        config=config_1,
    )
    failed_path = paths["results_dir"] / "config_000.json"
    failed_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "search_profile": "full",
                "config_idx": 0,
                "seed": 0,
                "config": config_0,
                "protocol": protocol_1,
                "feature_source": "runtime",
                "validation_example_count": 100,
                "profile_event_count": 17,
                "profile_summary": {
                    "event_count": 17,
                    "max_cuda_alloc_event": {"tag": "tabpfn context alignment model call"},
                },
                "slurm": {"slurm_job_id": "123"},
                "resource_request": {
                    "resource_class": "regular",
                    "partition": "standard",
                    "gres": "gpu:1",
                },
                "gpu_observation": {
                    "name": "NVIDIA L40",
                    "total_memory_gib": 44.0,
                },
                "failed_fold_count": 1,
                "failed_folds": [
                    {
                        "fold_index": 3,
                        "error_type": "RuntimeError",
                        "slurm": {"slurm_job_id": "122"},
                    }
                ],
                "error_type": "RuntimeError",
                "error": "CUDA out of memory",
                "cuda_oom": {"requested_gib": 18.31},
                "last_validation_case_event": {
                    "case_id": "case-3",
                    "phase": "predict_end",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001.json",
        tmp_path=tmp_path,
        config=config_1,
        protocol=protocol_1,
        config_idx=1,
        seed=0,
        best_metric=0.4,
        best_step=int(protocol_1["eval_every_steps"]),
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
    )

    assert summary["failed_result_count"] == 1
    assert summary["cuda_oom_failed_config_indices"] == [0]
    assert summary["failed_results"][0]["path"] == str(failed_path)
    assert summary["failed_results"][0]["cuda_oom"]["requested_gib"] == 18.31
    assert summary["failed_results"][0]["last_validation_case_event"]["case_id"] == "case-3"
    assert summary["failed_results"][0]["feature_source"] == "runtime"
    assert summary["failed_results"][0]["validation_example_count"] == 100
    assert summary["failed_results"][0]["profile_event_count"] == 17
    assert summary["failed_results"][0]["profile_summary"]["max_cuda_alloc_event"]["tag"] == (
        "tabpfn context alignment model call"
    )
    assert summary["failed_results"][0]["slurm"]["slurm_job_id"] == "123"
    assert summary["failed_results"][0]["resource_request"]["resource_class"] == "regular"
    assert summary["failed_results"][0]["gpu_observation"]["name"] == "NVIDIA L40"
    assert summary["failed_results"][0]["failed_fold_count"] == 1
    assert summary["failed_results"][0]["failed_folds"][0]["fold_index"] == 3
    assert summary["successful_config_count"] == 1
    assert summary["failed_config_count"] == 1
    assert summary["incomplete_config_count"] > 0
    assert summary["failed_configs"] == [
        {
            "config_idx": 0,
            "folds": [
                {
                    "fold_index": 3,
                    "error_type": "RuntimeError",
                    "error": "CUDA out of memory",
                    "is_cuda_oom": True,
                }
            ],
        }
    ]


def test_validate_results_dir_hpo_protocol_accepts_shared_frozen_source_checkout(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    frozen_checkout = _source_checkout("launch")
    protocol = _grouped_protocol(
        backend="dagformer",
        config=get_line_graph_hpo_config("dagformer", 4),
        max_steps=10,
        eval_every_steps=10,
    )
    protocol["source_checkout"] = frozen_checkout
    for config_idx, best_metric in ((4, 0.4), (5, 0.5)):
        config = get_line_graph_hpo_config("dagformer", config_idx)
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=protocol,
            config_idx=config_idx,
            seed=0,
            best_metric=best_metric,
            best_step=10,
        )

    _validate_results_dir_hpo_protocol(
        results_dir=paths["results_dir"],
        protocol=protocol,
    )


def test_validate_results_dir_accepts_config_bound_log_study_projection_hashes(
    tmp_path,
):
    arm_name = "feature_attention_raw_line_dagformer"
    configs = enumerate_line_graph_log_hpo_configs(arm_name)
    config_2, config_3, config_12 = (configs[index] for index in (2, 3, 12))
    assert (
        config_2["log_study_projection_manifest_sha256"]
        == config_3["log_study_projection_manifest_sha256"]
    )
    assert (
        config_2["log_study_projection_manifest_sha256"]
        != config_12["log_study_projection_manifest_sha256"]
    )
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    for config_idx, config in ((2, config_2), (3, config_3)):
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=_log_study_protocol(config),
            config_idx=config_idx,
            seed=0,
            best_metric=0.4 + config_idx / 100,
            best_step=50,
        )

    _validate_results_dir_hpo_protocol(
        results_dir=paths["results_dir"],
        protocol=_log_study_protocol(config_12),
        config=config_12,
    )


def test_validate_results_dir_rejects_projection_hash_not_bound_to_config(
    tmp_path,
):
    arm_name = "feature_attention_raw_line_dagformer"
    configs = enumerate_line_graph_log_hpo_configs(arm_name)
    config_2, config_12 = (configs[index] for index in (2, 12))
    protocol_2 = _log_study_protocol(config_2)
    protocol_2["log_study"]["projection_manifest_sha256"] = config_12[
        "log_study_projection_manifest_sha256"
    ]
    protocol_2["log_study_sha256"] = stable_json_sha256(protocol_2["log_study"])
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_002.json",
        tmp_path=tmp_path,
        config=config_2,
        protocol=protocol_2,
        config_idx=2,
        seed=0,
        best_metric=0.4,
        best_step=50,
    )

    with pytest.raises(ValueError, match="incompatible successful HPO results"):
        _validate_results_dir_hpo_protocol(
            results_dir=paths["results_dir"],
            protocol=_log_study_protocol(config_12),
            config=config_12,
        )


def test_validate_results_dir_rejects_noncanonical_config_and_projection_pair(
    tmp_path,
):
    arm_name = "feature_attention_raw_line_dagformer"
    configs = enumerate_line_graph_log_hpo_configs(arm_name)
    config_2 = dict(configs[2])
    config_12 = configs[12]
    config_2["log_study_projection_manifest_sha256"] = "f" * 64
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_002.json",
        tmp_path=tmp_path,
        config=config_2,
        protocol=_log_study_protocol(config_2),
        config_idx=2,
        seed=0,
        best_metric=0.4,
        best_step=50,
    )

    with pytest.raises(ValueError, match="incompatible successful HPO results"):
        _validate_results_dir_hpo_protocol(
            results_dir=paths["results_dir"],
            protocol=_log_study_protocol(config_12),
            config=config_12,
        )


def test_validate_results_dir_rejects_campaign_wide_log_study_drift(tmp_path):
    arm_name = "feature_attention_raw_line_dagformer"
    configs = enumerate_line_graph_log_hpo_configs(arm_name)
    config_2, config_12 = (configs[index] for index in (2, 12))
    protocol_2 = _log_study_protocol(config_2)
    protocol_2["log_study"]["selected_step_field"] = "terminal_step"
    protocol_2["log_study_sha256"] = stable_json_sha256(protocol_2["log_study"])
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_002.json",
        tmp_path=tmp_path,
        config=config_2,
        protocol=protocol_2,
        config_idx=2,
        seed=0,
        best_metric=0.4,
        best_step=50,
    )

    with pytest.raises(ValueError, match="incompatible successful HPO results"):
        _validate_results_dir_hpo_protocol(
            results_dir=paths["results_dir"],
            protocol=_log_study_protocol(config_12),
            config=config_12,
        )


@pytest.mark.parametrize(
    "tamper",
    (
        "missing_projection",
        "projection_digest",
        "tau_type",
        "manifest_digest",
        "arm_digest",
        "operator_digest",
        "operator_payload",
    ),
)
def test_config_bound_log_study_protocol_rejects_identity_tamper(tamper):
    config = enumerate_line_graph_log_hpo_configs(
        "feature_attention_raw_line_dagformer"
    )[12]
    protocol = _log_study_protocol(config)
    log_study = protocol["log_study"]
    if tamper == "missing_projection":
        log_study.pop("projection_manifest_sha256")
    elif tamper == "projection_digest":
        log_study["projection_manifest_sha256"] = "f" * 64
    elif tamper == "tau_type":
        log_study["dagformer_tau"] = 1
    elif tamper == "manifest_digest":
        log_study["manifest"]["manifest_sha256"] = "f" * 64
    elif tamper == "arm_digest":
        log_study["arm"]["arm_sha256"] = "f" * 64
    elif tamper == "operator_digest":
        log_study["arm"]["operator_contract_sha256"] = "f" * 64
    else:
        log_study["operator_contract"]["candidate"] = "tampered"
    protocol["log_study_sha256"] = stable_json_sha256(log_study)

    with pytest.raises(ValueError):
        _validate_config_bound_log_study_protocol(
            protocol=protocol,
            config=config,
            surface="tampered test protocol",
        )


def test_aggregate_log_grid_accepts_config_specific_projection_identity(tmp_path):
    arm_name = "feature_attention_raw_line_dagformer"
    manifest = load_log_study_manifest(hpo_profile="full")
    arm = manifest.arm(arm_name)
    configs = enumerate_line_graph_log_hpo_configs(arm_name)
    paths = get_line_graph_hpo_paths(
        tmp_path,
        "dagformer",
        modular_selection=arm.modular_selection,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    for config_idx, best_metric in ((2, 0.4), (3, 0.5), (12, 0.7)):
        config = configs[config_idx]
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=_log_study_protocol(config),
            config_idx=config_idx,
            seed=0,
            best_metric=best_metric,
            best_step=50,
        )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
        modular_selection=arm.modular_selection,
        expected_seeds=1,
        require_complete_seeds=True,
        log_study_arm_name=arm_name,
        expected_config_indices=(2, 3, 12),
    )

    assert summary["observed_config_indices"] == [2, 3, 12]
    assert summary["best_config"]["config_idx"] == 12


def test_aggregate_log_grid_accepts_config_specific_failed_protocol(tmp_path):
    arm_name = "feature_attention_raw_line_dagformer"
    manifest = load_log_study_manifest(hpo_profile="full")
    arm = manifest.arm(arm_name)
    configs = enumerate_line_graph_log_hpo_configs(arm_name)
    paths = get_line_graph_hpo_paths(
        tmp_path,
        "dagformer",
        modular_selection=arm.modular_selection,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    for config_idx, best_metric in ((2, 0.4), (3, 0.5)):
        config = configs[config_idx]
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=_log_study_protocol(config),
            config_idx=config_idx,
            seed=0,
            best_metric=best_metric,
            best_step=50,
        )
    failed_config = configs[12]
    (paths["results_dir"] / "config_012.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "search_profile": "full",
                "config_idx": 12,
                "seed": 0,
                "config": failed_config,
                "protocol": _log_study_protocol(failed_config),
                "error_type": "RuntimeError",
                "error": "task failed",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
        modular_selection=arm.modular_selection,
        expected_seeds=1,
        log_study_arm_name=arm_name,
        expected_config_indices=(2, 3, 12),
    )

    assert summary["failed_config_indices"] == [12]
    assert summary["best_config"]["config_idx"] == 3


def test_aggregate_line_graph_grid_keeps_successes_with_source_drift_failure(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    frozen_checkout = _source_checkout("launch")
    observed_checkout = _source_checkout("drifted")
    protocol = _grouped_protocol(
        backend="dagformer",
        config=get_line_graph_hpo_config("dagformer", 4),
        max_steps=10,
        eval_every_steps=10,
    )
    protocol["source_checkout"] = frozen_checkout
    for config_idx, best_metric in ((4, 0.4), (5, 0.6)):
        config = get_line_graph_hpo_config("dagformer", config_idx)
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=protocol,
            config_idx=config_idx,
            seed=0,
            best_metric=best_metric,
            best_step=10,
        )
    failed_config = get_line_graph_hpo_config("dagformer", 6)
    (paths["results_dir"] / "config_006.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "search_profile": "full",
                "config_idx": 6,
                "seed": 0,
                "config": failed_config,
                "protocol": protocol,
                "source_checkout": frozen_checkout,
                "observed_source_checkout": observed_checkout,
                "error_type": "SourceCheckoutMismatchError",
                "error": "source-checkout mismatch: live worker checkout drifted",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
    )

    assert summary["observed_config_indices"] == [4, 5]
    assert summary["failed_config_indices"] == [6]
    assert 6 not in summary["missing_config_indices"]
    assert summary["failed_result_count"] == 1
    assert summary["failed_results"][0]["config_idx"] == 6
    assert summary["failed_results"][0]["protocol"] == protocol
    assert summary["failed_results"][0]["observed_source_checkout"] == observed_checkout
    assert summary["best_config"]["config_idx"] == 5


def test_aggregate_line_graph_grid_rejects_mismatched_failure_protocol(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_0 = get_line_graph_hpo_config("dagformer", 0)
    config_1 = get_line_graph_hpo_config("dagformer", 1)
    expected_protocol = _grouped_protocol(
        backend="dagformer",
        config=config_1,
        support_example_limit=4,
        max_steps=10,
        eval_every_steps=10,
    )
    stale_protocol = _grouped_protocol(
        backend="dagformer",
        config=config_0,
        support_example_limit=None,
        max_steps=10,
        eval_every_steps=10,
    )
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "search_profile": "full",
                "config_idx": 0,
                "seed": 0,
                "config": config_0,
                "protocol": stale_protocol,
                "error_type": "RuntimeError",
                "error": "CUDA out of memory",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001.json",
        tmp_path=tmp_path,
        config=config_1,
        protocol=expected_protocol,
        config_idx=1,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )

    with pytest.raises(ValueError, match="Failed HPO artifacts"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_treats_missing_fold_outcome_as_incomplete(tmp_path):
    modular_selection = default_modular_pipeline_selection()
    paths = get_line_graph_hpo_paths(
        tmp_path,
        "dagformer",
        modular_selection=modular_selection,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    failed_path = paths["results_dir"] / "config_000.json"
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        modular_selection=modular_selection,
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=5,
        modular_selection=modular_selection.to_dict(),
    )
    failed_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "search_profile": "full",
                "config_idx": 0,
                "seed": 0,
                "config": config,
                "protocol": protocol,
                "config_state": "incomplete",
                "missing_folds": [1],
                "error_type": "MissingFoldResults",
                "error": "Fold 1 has no terminal result.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No successful HPO results"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
            modular_selection=modular_selection,
        )

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["failed_result_count"] == 1
    assert summary["failed_results"][0]["path"] == str(failed_path)
    assert summary["failed_config_indices"] == []
    assert summary["incomplete_config_indices"][0] == 0
    assert summary["attempted_config_indices"] == [0]
    assert 0 in summary["missing_config_indices"]


def test_aggregate_line_graph_grid_rejects_missing_modular_selection_metadata(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    protocol = _grouped_protocol(
        backend="dagformer",
        config={"learning_rate": 1e-3},
    )
    protocol.pop("modular_selection", None)
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "protocol": protocol,
                "selection_metric": "auroc",
                "selection_metric_contract_ok": True,
                "config_idx": 0,
                "seed": 0,
                "config": {"learning_rate": 1e-3},
                "train_case_ids": ["3", "4"],
                "val_case_ids": ["7"],
                "best_metric": 0.4,
                "best_step": 10,
                "checkpoint_path": "/tmp/a.pt",
                "metrics_path": "/tmp/a.json",
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="missing modular_selection metadata"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_blank_top_level_graph_connectivity(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(backend="dagformer", config=config)
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "protocol": protocol,
                **_hpo_result_metadata(protocol),
                "graph_connectivity": "",
                "selection_metric": "auroc",
                "selection_metric_contract_ok": True,
                "config_idx": 0,
                "seed": 0,
                "config": config,
                "train_case_ids": ["3", "4"],
                "val_case_ids": ["7"],
                "best_metric": 0.4,
                "best_step": 10,
                "checkpoint_path": "/tmp/a.pt",
                "metrics_path": "/tmp/a.json",
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="graph_connectivity"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_missing_top_level_graph_connectivity(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(backend="dagformer", config=config)
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "protocol": protocol,
                **{
                    key: value
                    for key, value in _hpo_result_metadata(protocol).items()
                    if key != "graph_connectivity"
                },
                "selection_metric": "auroc",
                "selection_metric_contract_ok": True,
                "config_idx": 0,
                "seed": 0,
                "config": config,
                "train_case_ids": ["3", "4"],
                "val_case_ids": ["7"],
                "best_metric": 0.4,
                "best_step": 10,
                "checkpoint_path": "/tmp/a.pt",
                "metrics_path": "/tmp/a.json",
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="graph_connectivity"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_missing_top_level_graph_agnostic_flag(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(backend="dagformer", config=config)
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "protocol": protocol,
                **{
                    key: value
                    for key, value in _hpo_result_metadata(protocol).items()
                    if key != "is_graph_agnostic_control"
                },
                "selection_metric": "auroc",
                "selection_metric_contract_ok": True,
                "config_idx": 0,
                "seed": 0,
                "config": config,
                "train_case_ids": ["3", "4"],
                "val_case_ids": ["7"],
                "best_metric": 0.4,
                "best_step": 10,
                "checkpoint_path": "/tmp/a.pt",
                "metrics_path": "/tmp/a.json",
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="is_graph_agnostic_control"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_inconsistent_top_level_graph_agnostic_flag(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(backend="dagformer", config=config)
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "protocol": protocol,
                **_hpo_result_metadata(protocol),
                "is_graph_agnostic_control": True,
                "selection_metric": "auroc",
                "selection_metric_contract_ok": True,
                "config_idx": 0,
                "seed": 0,
                "config": config,
                "train_case_ids": ["3", "4"],
                "val_case_ids": ["7"],
                "best_metric": 0.4,
                "best_step": 10,
                "checkpoint_path": "/tmp/a.pt",
                "metrics_path": "/tmp/a.json",
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="is_graph_agnostic_control"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_missing_selection_metric_contract_metadata(
    tmp_path,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(backend="dagformer", config=config)
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "protocol": protocol,
                **_hpo_result_metadata(protocol),
                "selection_metric": "auroc",
                "config_idx": 0,
                "seed": 0,
                "config": config,
                "train_case_ids": ["3", "4"],
                "val_case_ids": ["7"],
                "best_metric": 0.4,
                "best_step": 10,
                "checkpoint_path": "/tmp/a.pt",
                "metrics_path": "/tmp/a.json",
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="missing strict selection-metric contract metadata"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_stray_config_idx_outside_current_grid(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    stray_idx = count_line_graph_hpo_configs("dagformer")
    stray_config = {"learning_rate": 1e-3}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=stray_config,
        max_steps=10,
        eval_every_steps=10,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / f"config_{stray_idx:03d}.json",
        tmp_path=tmp_path,
        config=stray_config,
        protocol=protocol,
        config_idx=stray_idx,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )

    # A stray index has no canonical config to authenticate against, so
    # aggregation refuses it at the grid lookup instead of scoring it. Both
    # grid-lookup branches report that refusal as a ValueError.
    with pytest.raises(ValueError, match=f"Config index {stray_idx} out of range"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_select_line_graph_hpo_config_indices_ignores_non_finite_rows(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "selection_metric": "auroc",
                "results": [
                    _hpo_selection_summary_row(
                        config_idx=0,
                        mean_best_metric=float("nan"),
                        mean_best_step=20.0,
                    ),
                    _hpo_selection_summary_row(
                        config_idx=1,
                        mean_best_metric=0.7,
                        mean_best_step=25.0,
                    ),
                ],
            }
        )
        + "\n"
    )

    selected = select_line_graph_hpo_config_indices(
        summary_path,
        backend="dagformer",
        top_k=1,
        require_complete=True,
    )

    assert selected == [1]


def test_aggregate_line_graph_grid_marks_partial_and_can_require_complete(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_0 = get_line_graph_hpo_config("dagformer", 0)
    config_1 = get_line_graph_hpo_config("dagformer", 1)
    protocol_0 = _grouped_protocol(
        backend="dagformer",
        config=config_0,
        max_steps=20,
        eval_every_steps=5,
    )
    protocol_1 = _grouped_protocol(
        backend="dagformer",
        config=config_1,
        max_steps=20,
        eval_every_steps=5,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=config_0,
        protocol=protocol_0,
        config_idx=0,
        seed=0,
        best_metric=0.9,
        best_step=10,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001.json",
        tmp_path=tmp_path,
        config=config_1,
        protocol=protocol_1,
        config_idx=1,
        seed=0,
        best_metric=0.3,
        best_step=15,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001_seed1.json",
        tmp_path=tmp_path,
        config=config_1,
        protocol=protocol_1,
        config_idx=1,
        seed=1,
        best_metric=0.5,
        best_step=20,
    )

    partial = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
        expected_seeds=2,
    )

    assert partial["all_configs_complete"] is False
    assert partial["selection_is_complete"] is False
    assert partial["best_config"]["config_idx"] == 0
    assert partial["best_config"]["is_complete"] is False
    assert partial["best_config"]["std_best_metric"] == pytest.approx(0.0)

    complete_only = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
        expected_seeds=2,
        require_complete_seeds=True,
    )

    assert complete_only["selection_is_complete"] is True
    assert complete_only["best_config"]["config_idx"] == 1


def test_aggregate_line_graph_grid_rejects_duplicate_seed_payloads(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_0 = get_line_graph_hpo_config("dagformer", 0)
    protocol_0 = _grouped_protocol(
        backend="dagformer",
        config=config_0,
        max_steps=10,
        eval_every_steps=10,
    )
    for filename in ("config_000.json", "config_000_seed1.json"):
        _write_valid_seed_result_file(
            paths["results_dir"] / filename,
            tmp_path=tmp_path,
            config=config_0,
            protocol=protocol_0,
            config_idx=0,
            seed=0,
            best_metric=0.9,
            best_step=10,
        )

    with pytest.raises(ValueError, match="duplicate HPO seed"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
            expected_seeds=2,
        )


def test_aggregate_line_graph_grid_rejects_cross_seed_pipeline_contract_drift(
    tmp_path,
    monkeypatch,
):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=10,
        eval_every_steps=10,
    )
    for seed, filename in ((0, "config_000.json"), (1, "config_000_seed1.json")):
        payload = _write_valid_seed_result_file(
            paths["results_dir"] / filename,
            tmp_path=tmp_path,
            config=config,
            protocol=protocol,
            config_idx=0,
            seed=seed,
            best_metric=0.9,
            best_step=10,
        )
        if seed == 1:
            payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 0
            (paths["results_dir"] / filename).write_text(
                json.dumps(payload) + "\n",
                encoding="utf-8",
            )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search._validate_grouped_cv_seed_result",
        lambda *_args, **_kwargs: (10, 0.9, {"auroc": 0.9}),
    )

    with pytest.raises(
        ValueError,
        match="component-edge pipeline contracts differ across seeds",
    ):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
            expected_seeds=2,
        )


def test_aggregate_line_graph_grid_uses_feature_attention_expected_config_count(tmp_path):
    feature_attention_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    paths = get_line_graph_hpo_paths(
        tmp_path,
        "dagformer",
        search_profile="coarse",
        modular_selection=feature_attention_selection,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    alignment_input_dim = line_graph_hpo_alignment_input_dim(feature_attention_selection)
    config_0 = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="coarse",
        modular_selection=feature_attention_selection,
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config_0,
        search_profile="coarse",
        modular_selection=feature_attention_selection.to_dict(),
        max_steps=10,
        eval_every_steps=10,
    ) | {"alignment_input_dim": alignment_input_dim}
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=config_0,
        protocol=protocol,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
        extra={"alignment_input_dim": alignment_input_dim},
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
        search_profile="coarse",
        modular_selection=feature_attention_selection,
    )

    assert summary["n_expected_configs"] == 3
    assert summary["n_missing_configs"] == 2
    assert summary["best_config"]["alignment_input_dim"] == alignment_input_dim
    assert summary["best_config"]["config"]["alignment_input_dim"] == alignment_input_dim
    # Raw feature attention has no fixed-rank encoder, so the row carries the
    # rank-free identity with no attributed value, and it validates without one.
    assert summary["best_config"]["svd_rank_semantics"] == SVD_RANK_SEMANTICS_NONE
    assert summary["best_config"]["svd_rank_value"] is None


def _persisted_top_k_selection() -> ModularPipelineSelection:
    """Build the persisted-artifact top-k alignment selection.

    ``top_k_truncation`` is not a selectable catalog option, but persisted
    artifacts still name it, so the retained-rank resolver must keep classifying
    it as the fixed ``top_k`` semantics.
    """
    return ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_TOP_K,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )


def test_resolve_svd_rank_identity_top_k_reads_backend_config_top_k():
    selection = _persisted_top_k_selection()
    assert resolve_svd_rank_identity(selection, {"top_k": 8}) == (
        SVD_RANK_SEMANTICS_TOP_K,
        8,
    )


def test_resolve_svd_rank_identity_raw_no_svd_feature_attention_is_none():
    selection = _feature_attention_selection(
        feature_creation=FEATURE_CREATION_RAW,
    )
    assert resolve_svd_rank_identity(selection, {}) == (SVD_RANK_SEMANTICS_NONE, None)


def test_resolve_svd_rank_identity_default_selection_is_rank_free():
    # The default (and only) alignment module is feature attention,
    # which fixes no retained rank on any supported path.
    selection = default_modular_pipeline_selection()
    assert selection.feature_alignment == FEATURE_ALIGNMENT_FEATURE_ATTENTION
    assert resolve_svd_rank_identity(selection, {}) == (SVD_RANK_SEMANTICS_NONE, None)


def test_resolve_svd_rank_identity_fails_closed_without_top_k():
    selection = _persisted_top_k_selection()
    with pytest.raises(ValueError, match="top_k"):
        resolve_svd_rank_identity(selection, {})


def test_aggregate_line_graph_grid_accepts_runtime_scratch_relocation(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_a = get_line_graph_hpo_config("dagformer", 0)
    config_b = get_line_graph_hpo_config("dagformer", 1)
    protocol_a = _grouped_protocol(
        backend="dagformer",
        config=config_a,
        max_steps=10,
        eval_every_steps=10,
    )
    protocol_b = _grouped_protocol(
        backend="dagformer",
        config=config_b,
        max_steps=10,
        eval_every_steps=10,
    )
    for worker_index, protocol in enumerate((protocol_a, protocol_b)):
        protocol["feature_source"] = FEATURE_SOURCE_RUNTIME
        protocol["feature_bank_identity"] = _runtime_feature_bank_identity(
            data_root=f"/tmp/config-worker-{worker_index}/data",
        )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=config_a,
        protocol=protocol_a,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001.json",
        tmp_path=tmp_path,
        config=config_b,
        protocol=protocol_b,
        config_idx=1,
        seed=0,
        best_metric=0.5,
        best_step=10,
    )

    summary = aggregate_line_graph_grid(
        backend="dagformer",
        output_dir=str(tmp_path),
    )

    assert summary["best_config"]["config_idx"] == 1

    science_drift_protocol = json.loads(json.dumps(protocol_b))
    science_drift_protocol["feature_bank_identity"] = (
        _runtime_feature_bank_identity(
            data_root="/tmp/config-worker-1/data",
            runtime_code_sha256="b" * 64,
        )
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001.json",
        tmp_path=tmp_path,
        config=config_b,
        protocol=science_drift_protocol,
        config_idx=1,
        seed=0,
        best_metric=0.5,
        best_step=10,
    )
    with pytest.raises(ValueError, match="Mixed grouped-CV protocols detected"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_mixed_grouped_protocols(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_a = get_line_graph_hpo_config("dagformer", 0)
    config_b = get_line_graph_hpo_config("dagformer", 1)
    protocol_a = _grouped_protocol(
        backend="dagformer",
        config=config_a,
        case_ids=["3", "4"],
        max_steps=10,
        eval_every_steps=10,
    )
    protocol_b = _grouped_protocol(
        backend="dagformer",
        config=config_b,
        case_ids=["3", "9"],
        max_steps=10,
        eval_every_steps=10,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=config_a,
        protocol=protocol_a,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_001.json",
        tmp_path=tmp_path,
        config=config_b,
        protocol=protocol_b,
        config_idx=1,
        seed=0,
        best_metric=0.5,
        best_step=10,
    )

    with pytest.raises(ValueError, match="Mixed grouped-CV protocols detected"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_line_graph_grid_rejects_same_index_config_drift(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    expected_config = enumerate_line_graph_hpo_configs("dagformer")[0]
    drifted_config = {**expected_config, "learning_rate": 9.9e-4}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=drifted_config,
        max_steps=10,
        eval_every_steps=10,
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=drifted_config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )

    with pytest.raises(ValueError, match="no longer matches config_idx=0"):
        aggregate_line_graph_grid(
            backend="dagformer",
            output_dir=str(tmp_path),
        )


def test_aggregate_all_line_graph_grids_writes_root_summary(tmp_path):
    dag_paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    dag_paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config_0 = get_line_graph_hpo_config("dagformer", 0)
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config_0,
        max_steps=10,
        eval_every_steps=10,
    )
    _write_valid_seed_result_file(
        dag_paths["results_dir"] / "config_000.json",
        tmp_path=tmp_path,
        config=config_0,
        protocol=protocol,
        config_idx=0,
        seed=0,
        best_metric=0.4,
        best_step=10,
    )
    summary = aggregate_all_line_graph_grids(
        backends=["dagformer"],
        output_dir=str(tmp_path),
    )

    assert summary["backends"]["dagformer"]["config_idx"] == 0
    assert summary["available_backends"] == ["dagformer"]
    assert summary["study_complete_backends"] == []
    assert summary["complete_backends"] == []
    assert summary["selection_complete_backends"] == ["dagformer"]
    assert summary["partial_backends"] == ["dagformer"]
    root_summary = json.loads((tmp_path / "line_graph_hpo" / "summary.json").read_text())
    assert root_summary["backends"]["dagformer"]["mean_best_metric"] == pytest.approx(0.4)
    assert root_summary["study_complete_backends"] == []
    assert root_summary["expected_n_seeds"] is None
    dynamics_summary = json.loads((tmp_path / "line_graph_hpo" / "dynamics_summary.json").read_text())
    assert dynamics_summary["backends"]["dagformer"]["n_configs"] == 1
    assert "## dagformer" in (tmp_path / "line_graph_hpo" / "dynamics_summary.md").read_text()


def _executable_selection_for(
    *,
    graph_learning: str,
    graph_connectivity: str,
    feature_alignment: str | None = None,
) -> ModularPipelineSelection:
    for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES:
        selection = entry.modular_selection
        if (
            selection.graph_learning == graph_learning
            and selection.graph_connectivity == graph_connectivity
            and (
                feature_alignment is None
                or selection.feature_alignment == feature_alignment
            )
        ):
            return selection
    raise AssertionError(
        "No executable HPO catalog selection for "
        f"graph_learning={graph_learning!r} "
        f"graph_connectivity={graph_connectivity!r} "
        f"feature_alignment={feature_alignment!r}."
    )


def _seed_line_graph_hpo_success(
    tmp_path,
    *,
    backend: str,
    modular_selection: ModularPipelineSelection | None,
    search_profile: str = "coarse",
    config_idx: int = 0,
    best_metric: float = 0.4,
) -> dict[str, object]:
    paths = get_line_graph_hpo_paths(
        tmp_path,
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config(
        backend,
        config_idx,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    protocol = _grouped_protocol(
        backend=backend,
        config=config,
        search_profile=search_profile,
        modular_selection=(
            None if modular_selection is None else modular_selection.to_dict()
        ),
    )
    _write_valid_seed_result_file(
        paths["results_dir"] / f"config_{config_idx:03d}.json",
        tmp_path=tmp_path,
        config=config,
        protocol=protocol,
        config_idx=config_idx,
        seed=0,
        best_metric=best_metric,
        best_step=int(protocol["eval_every_steps"]),
        extra={"checkpoint_path": "/tmp/a.pt"},
    )
    return paths


def test_refresh_line_graph_hpo_summaries_completes_for_complete_dag_success(tmp_path):
    # Reproduces the exact production crash: a complete-DAG host task writes its
    # successful payload, then refreshes the root summary. Before the fix the
    # dirgnn substitution (dirgnn + complete_dag is non-executable) crashed the
    # worker; the refresh must now complete and summarize only dagformer.
    selection = _executable_selection_for(
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )
    _seed_line_graph_hpo_success(
        tmp_path,
        backend="dagformer",
        modular_selection=selection,
    )

    _refresh_line_graph_hpo_summaries(
        output_dir=tmp_path,
        search_profile="coarse",
        backend="dagformer",
        modular_selection=selection,
        allow_errors=False,
    )

    root_dir = get_line_graph_hpo_paths(
        tmp_path,
        "dagformer",
        search_profile="coarse",
        modular_selection=selection,
    )["root_dir"]
    root_summary = json.loads((root_dir / "summary.json").read_text())
    assert set(root_summary["summaries"]) == {"dagformer"}
    assert "dirgnn" not in root_summary["summaries"]
    assert root_summary["available_backends"] == ["dagformer"]
    assert root_summary["summaries"]["dagformer"]["best_config"] is not None
    assert line_graph_hpo_summary_payload_backends(
        root_summary, path=root_dir / "summary.json"
    ) == ["dagformer"]


def test_refresh_line_graph_hpo_summaries_completes_for_complete_dag_error(tmp_path):
    # The failed-task branch of the same crash: a complete-DAG task writes an
    # error payload, then refreshes with allow_errors=True. The refresh must not
    # crash and must summarize only the executable dagformer backend.
    selection = _executable_selection_for(
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )
    paths = get_line_graph_hpo_paths(
        tmp_path,
        "dagformer",
        search_profile="coarse",
        modular_selection=selection,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="coarse",
        modular_selection=selection,
    )
    (paths["results_dir"] / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "search_profile": "coarse",
                "config_idx": 0,
                "seed": 0,
                "config": config,
                "protocol": _grouped_protocol(
                    backend="dagformer",
                    config=config,
                    search_profile="coarse",
                    modular_selection=selection.to_dict(),
                ),
                "error_type": "RuntimeError",
                "error": "CUDA out of memory",
                "cuda_oom": {"requested_gib": 18.31},
            }
        )
        + "\n"
    )

    _refresh_line_graph_hpo_summaries(
        output_dir=tmp_path,
        search_profile="coarse",
        backend="dagformer",
        modular_selection=selection,
        allow_errors=True,
    )

    root_dir = paths["root_dir"]
    root_summary = json.loads((root_dir / "summary.json").read_text())
    assert set(root_summary["summaries"]) == {"dagformer"}
    assert "dirgnn" not in root_summary["summaries"]
    dagformer_summary = root_summary["summaries"]["dagformer"]
    assert dagformer_summary["best_config"] is None
    assert dagformer_summary["failed_result_count"] >= 1


def test_aggregate_all_line_graph_grids_complete_dag_covers_only_executable_backend(
    tmp_path,
):
    # Root summary of a complete-DAG study covers exactly its executable backend.
    selection = _executable_selection_for(
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )
    _seed_line_graph_hpo_success(
        tmp_path,
        backend="dagformer",
        modular_selection=selection,
    )

    summary = aggregate_all_line_graph_grids(
        backends=LINE_GRAPH_MAINTAINED_BACKENDS,
        output_dir=str(tmp_path),
        search_profile="coarse",
        modular_selection=selection,
    )

    assert set(summary["summaries"]) == {"dagformer"}
    assert summary["available_backends"] == ["dagformer"]
    assert "dirgnn" not in summary["backends"]
    # Downstream completion/promotion consumers derive the backend list from the
    # summary itself, so a complete-DAG root summary reads as dagformer-only.
    assert line_graph_hpo_summary_payload_backends(
        summary, path="<complete-dag-root>"
    ) == ["dagformer"]
    assert "dirgnn" not in summary["study_complete_backends"]


def test_aggregate_all_line_graph_grids_rejects_backends_without_executable_target(
    tmp_path,
):
    # When every requested backend substitution is non-executable (for example
    # a dirgnn-only aggregation of a complete-DAG host study), aggregation
    # fails closed with a clear error instead of surfacing the catalog refusal.
    selection = _executable_selection_for(
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )

    with pytest.raises(ValueError, match="found no executable backend"):
        aggregate_all_line_graph_grids(
            backends=["dirgnn"],
            output_dir=str(tmp_path),
            search_profile="coarse",
            modular_selection=selection,
        )


def test_aggregate_all_line_graph_grids_observed_host_covers_both_backends(tmp_path):
    # Unchanged behavior: an observed dagformer host still summarizes both
    # declared backends because the dirgnn substitution stays executable.
    selection = _executable_selection_for(
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )
    _seed_line_graph_hpo_success(
        tmp_path,
        backend="dagformer",
        modular_selection=selection,
    )

    summary = aggregate_all_line_graph_grids(
        backends=LINE_GRAPH_MAINTAINED_BACKENDS,
        output_dir=str(tmp_path),
        search_profile="coarse",
        modular_selection=selection,
    )

    assert set(summary["summaries"]) == {"dagformer", "dirgnn"}
    assert summary["available_backends"] == ["dagformer"]
    assert summary["summaries"]["dirgnn"]["best_config"] is None


def test_aggregate_all_line_graph_grids_modular_selection_none_covers_all_backends(
    tmp_path,
):
    # Unchanged behavior: the legacy modular_selection=None path never filters.
    _seed_line_graph_hpo_success(
        tmp_path,
        backend="dagformer",
        modular_selection=None,
        search_profile="full",
    )

    summary = aggregate_all_line_graph_grids(
        backends=LINE_GRAPH_MAINTAINED_BACKENDS,
        output_dir=str(tmp_path),
    )

    assert set(summary["summaries"]) == {"dagformer", "dirgnn"}
    assert summary["available_backends"] == ["dagformer"]


def test_aggregate_all_line_graph_grids_recovery_handler_survives_nonexecutable_selection(
    tmp_path,
    monkeypatch,
):
    # Defense in depth: even if a non-executable substitution reaches the
    # ValueError recovery handler (here forced by disabling the primary skip),
    # the handler must synthesize a failure-aware summary instead of re-raising
    # the catalog refusal and crashing the worker.
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search."
        "_line_graph_hpo_selection_is_executable",
        lambda selection: True,
    )
    selection = _executable_selection_for(
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )
    _seed_line_graph_hpo_success(
        tmp_path,
        backend="dagformer",
        modular_selection=selection,
    )

    summary = aggregate_all_line_graph_grids(
        backends=LINE_GRAPH_MAINTAINED_BACKENDS,
        output_dir=str(tmp_path),
        search_profile="coarse",
        modular_selection=selection,
    )

    assert set(summary["summaries"]) == {"dagformer", "dirgnn"}
    dirgnn_summary = summary["summaries"]["dirgnn"]
    assert dirgnn_summary["best_config"] is None
    assert dirgnn_summary["n_expected_configs"] == 0
    assert "error" in dirgnn_summary


def test_write_grouped_cv_metrics_artifact_records_per_step_fold_coverage(tmp_path):
    fold_a_metrics = tmp_path / "fold_a_metrics.json"
    fold_b_metrics = tmp_path / "fold_b_metrics.json"
    fold_a_metrics.write_text(
        json.dumps(
            {
                "train_history": [
                    {"step": 1, "metrics": {"train/bce": 0.9}},
                    {"step": 2, "metrics": {"train/bce": 0.8}},
                ],
                "validation_history": [
                    {"step": 1, "metrics": {"val_auroc": 0.6, "val_bce": 0.7}},
                    {"step": 2, "metrics": {"val_auroc": 0.65, "val_bce": 0.68}},
                ],
                "losses": [0.9, 0.8],
            }
        )
        + "\n"
    )
    fold_b_metrics.write_text(
        json.dumps(
            {
                "train_history": [{"step": 1, "metrics": {"train/bce": 1.1}}],
                "validation_history": [
                    {"step": 1, "metrics": {"val_auroc": 0.55, "val_bce": 0.75}},
                ],
                "losses": [1.1],
            }
        )
        + "\n"
    )

    protocol = _selection_test_protocol(
        n_folds=2,
        max_steps=2,
        eval_every_steps=1,
        patience_evals=10,
    )
    fold_runs = [
        _bind_fold_metrics_artifact(
            fold_a_metrics,
            protocol=protocol,
            fold_index=0,
            best_step=1,
            best_metric=0.6,
            best_metrics={"auroc": 0.6, "val_group_count": 1.0},
        ),
        _bind_fold_metrics_artifact(
            fold_b_metrics,
            protocol=protocol,
            fold_index=1,
            best_step=1,
            best_metric=0.55,
            best_metrics={"auroc": 0.55, "val_group_count": 1.0},
        ),
    ]
    output_path = tmp_path / "grouped_metrics.json"
    _write_grouped_cv_metrics_artifact(
        output_path,
        fold_runs=fold_runs,
        backend="dagformer",
        case_ids=["3", "4"],
        best_step=1,
        best_metric=0.6,
        best_metrics={"val_auroc": 0.6},
        final_loss=0.8,
        final_metrics={"val_auroc": 0.6},
        trainer_config={
            "config_idx": 0,
            "seed": 0,
            "selection_metric": "auroc",
        },
        protocol=protocol,
        tracking={},
    )

    payload = json.loads(output_path.read_text())

    assert payload["metrics_path"] == str(output_path.resolve())
    assert payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD] == (
        current_component_edge_pipeline_contract(
            modular_pipeline_selection_from_mapping(protocol["modular_selection"])
        )
    )
    assert payload["history_expected_n_folds"] == 2
    assert payload["fold_terminal_diagnostics_only"] is True
    assert payload["train_history_last_full_coverage_step"] == 1
    assert payload["validation_history_last_full_coverage_step"] == 1
    assert payload["train_history"][0]["n_folds_present"] == 2
    assert payload["train_history"][0]["is_full_fold_coverage"] is True
    assert payload["train_history"][1]["n_folds_present"] == 1
    assert payload["train_history"][1]["is_full_fold_coverage"] is False


def test_select_grouped_cv_common_step_aggregates_before_selecting(tmp_path):
    fold_a_metrics = _write_auroc_validation_history(
        tmp_path / "fold_a_metrics.json",
        [(10, 0.9), (20, 0.4)],
    )
    fold_b_metrics = _write_auroc_validation_history(
        tmp_path / "fold_b_metrics.json",
        [(10, 0.4), (20, 0.8)],
        val_group_count=3.0,
    )

    protocol = _selection_test_protocol(
        n_folds=2,
        max_steps=20,
        eval_every_steps=10,
        patience_evals=10,
    )
    best_step, best_metric, best_metrics = _select_bound_test_histories(
        [fold_a_metrics, fold_b_metrics],
        protocol=protocol,
        weights=[1.0, 3.0],
    )

    assert best_step == 20
    assert isinstance(best_step, int)
    assert best_metric == pytest.approx(0.7)
    assert best_metrics["auroc"] == pytest.approx(0.7)
    assert best_metrics["val_auroc"] == pytest.approx(0.7)
    assert best_metrics["val_group_count"] == pytest.approx(4.0)


def test_select_grouped_cv_common_step_uses_only_full_fold_coverage(tmp_path):
    fold_a_metrics = _write_auroc_validation_history(
        tmp_path / "fold_a_metrics.json",
        [(10, 0.9), (20, 0.8)],
    )
    fold_b_metrics = _write_auroc_validation_history(
        tmp_path / "fold_b_metrics.json",
        [(10, 0.4), (20, 0.8), (30, 0.99)],
    )

    protocol = _selection_test_protocol(
        n_folds=2,
        max_steps=30,
        eval_every_steps=10,
        patience_evals=1,
    )
    best_step, best_metric, _best_metrics = _select_bound_test_histories(
        [fold_a_metrics, fold_b_metrics],
        protocol=protocol,
    )

    assert best_step == 20
    assert best_metric == pytest.approx(0.8)


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([10, 10], id="duplicate"),
        pytest.param([20, 10], id="nonmonotone"),
        pytest.param([0], id="nonpositive"),
    ],
)
def test_select_grouped_cv_common_step_rejects_invalid_step_order(tmp_path, steps):
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_metrics.json",
        [(step, 0.8) for step in steps],
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=20,
        eval_every_steps=10,
        patience_evals=10,
    )

    with pytest.raises(ValueError, match="positive, unique, and strictly increasing"):
        _select_bound_test_histories(
            [metrics_path],
            protocol=protocol,
        )


@pytest.mark.parametrize(
    "step",
    [
        pytest.param(True, id="boolean"),
        pytest.param(10.5, id="fractional"),
        pytest.param("10", id="numeric-string"),
    ],
)
def test_select_grouped_cv_common_step_rejects_noninteger_steps(tmp_path, step):
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_metrics.json",
        [(step, 0.8)],
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=10,
        eval_every_steps=10,
        patience_evals=10,
    )

    with pytest.raises(ValueError, match="contains an invalid step"):
        _select_bound_test_histories(
            [metrics_path],
            protocol=protocol,
        )


@pytest.mark.parametrize(
    "metrics",
    [
        pytest.param({}, id="missing"),
        pytest.param({"auroc": "nan", "val_auroc": "nan"}, id="nonfinite"),
    ],
)
def test_select_grouped_cv_common_step_rejects_invalid_selection_metric(
    tmp_path,
    metrics,
):
    metrics_path = _write_validation_history(
        tmp_path / "fold_metrics.json",
        [{"step": 10, "metrics": metrics}],
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=10,
        eval_every_steps=10,
        patience_evals=10,
    )

    with pytest.raises(ValueError, match="missing a finite selection metric"):
        _select_bound_test_histories(
            [metrics_path],
            protocol=protocol,
        )


def test_select_grouped_cv_common_step_rejects_missing_scheduled_evaluation(tmp_path):
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_metrics.json",
        [(10, 0.6), (30, 0.8)],
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=30,
        eval_every_steps=10,
        patience_evals=10,
    )

    with pytest.raises(ValueError, match="cover every scheduled evaluation"):
        _select_bound_test_histories(
            [metrics_path],
            protocol=protocol,
        )


def test_select_grouped_cv_common_step_rejects_unexplained_early_termination(tmp_path):
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_metrics.json",
        [(10, 0.6), (20, 0.8)],
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=30,
        eval_every_steps=10,
        patience_evals=2,
    )

    with pytest.raises(ValueError, match="ended before max_steps"):
        _select_bound_test_histories(
            [metrics_path],
            protocol=protocol,
        )


def test_select_grouped_cv_common_step_rejects_history_after_patience(tmp_path):
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_metrics.json",
        [(10, 0.8), (20, 0.7), (30, 0.6)],
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=30,
        eval_every_steps=10,
        patience_evals=1,
    )

    with pytest.raises(ValueError, match="continues after patience"):
        _select_bound_test_histories(
            [metrics_path],
            protocol=protocol,
        )


def test_select_grouped_cv_common_step_minimizes_and_breaks_ties_by_earliest_step(
    tmp_path,
):
    fold_a_metrics = _write_validation_history(
        tmp_path / "fold_a_metrics.json",
        [
            {
                "step": step,
                "metrics": {
                    "bce": value,
                    "val_bce": value,
                    "val_group_count": 1.0,
                },
            }
            for step, value in ((10, 0.2), (20, 0.8), (30, 0.8))
        ],
    )
    fold_b_metrics = _write_validation_history(
        tmp_path / "fold_b_metrics.json",
        [
            {
                "step": step,
                "metrics": {
                    "bce": value,
                    "val_bce": value,
                    "val_group_count": 3.0,
                },
            }
            for step, value in ((10, 0.6), (20, 0.4), (30, 0.8))
        ],
    )

    protocol = _selection_test_protocol(
        n_folds=2,
        max_steps=30,
        eval_every_steps=10,
        patience_evals=10,
        selection_metric="bce",
    )
    best_step, best_metric, best_metrics = _select_bound_test_histories(
        [fold_a_metrics, fold_b_metrics],
        protocol=protocol,
        weights=[1.0, 3.0],
    )

    assert best_step == 10
    assert isinstance(best_step, int)
    assert best_metric == pytest.approx(0.5)
    assert best_metrics["bce"] == pytest.approx(0.5)
    assert best_metrics["val_bce"] == pytest.approx(0.5)


def test_fold_group_count_rejects_stale_exact_class_diagnostics():
    with pytest.raises(ValueError, match="n_val_exact_classes"):
        _fold_group_count({"n_val_exact_classes": 2})

    assert _fold_group_count({"n_val_leakage_groups": 2}) == 2.0


@pytest.mark.parametrize(
    "diagnostics",
    [
        pytest.param(None, id="missing-diagnostics"),
        pytest.param({}, id="missing-count"),
        pytest.param({"n_val_groups": 2}, id="legacy-count"),
        pytest.param({"n_val_leakage_groups": True}, id="boolean"),
        pytest.param({"n_val_leakage_groups": 0}, id="zero"),
        pytest.param({"n_val_leakage_groups": -1}, id="negative"),
        pytest.param({"n_val_leakage_groups": float("nan")}, id="nonfinite"),
        pytest.param({"n_val_leakage_groups": "2"}, id="numeric-string"),
        pytest.param({"n_val_leakage_groups": "not-a-count"}, id="nonnumeric"),
    ],
)
def test_fold_group_count_requires_explicit_positive_leakage_group_count(diagnostics):
    with pytest.raises(ValueError, match="n_val_leakage_groups"):
        _fold_group_count(diagnostics)


def test_select_grouped_cv_common_step_rejects_history_group_count_drift(tmp_path):
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_metrics.json",
        [(10, 0.8)],
        val_group_count=1.0,
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=10,
        eval_every_steps=10,
        patience_evals=10,
    )

    with pytest.raises(ValueError, match="val_group_count must equal"):
        fold_run = _bind_fold_metrics_artifact(
            metrics_path,
            protocol=protocol,
            val_group_count=2.0,
        )
        _select_grouped_cv_common_step(
            [fold_run],
            backend="dagformer",
            config_idx=0,
            seed=0,
            protocol=protocol,
            selection_metric="auroc",
        )


@pytest.mark.parametrize(
    "val_group_count",
    [
        pytest.param(True, id="boolean"),
        pytest.param("1", id="numeric-string"),
        pytest.param(0.0, id="zero"),
        pytest.param(float("nan"), id="nonfinite"),
    ],
)
def test_select_grouped_cv_common_step_rejects_coercible_history_group_count(
    tmp_path,
    val_group_count,
):
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_metrics.json",
        [(10, 0.8)],
        val_group_count=val_group_count,
    )
    protocol = _selection_test_protocol(
        n_folds=1,
        max_steps=10,
        eval_every_steps=10,
        patience_evals=10,
    )

    with pytest.raises(ValueError, match="finite, positive real number"):
        _select_bound_test_histories(
            [metrics_path],
            protocol=protocol,
        )


def test_hpo_nested_config_fields_reject_reserved_metadata_keys():
    with pytest.raises(ValueError, match="reserved HPO metadata keys"):
        _checked_hpo_nested_config_fields(
            {
                "learning_rate": 1e-4,
                "modular_selection": default_modular_pipeline_selection().to_dict(),
            },
            surface="test trainer_config",
        )


def test_select_line_graph_hpo_config_indices_reads_root_summary_and_filters_complete(tmp_path):
    root = tmp_path / "summary.json"
    root.write_text(
        json.dumps(
            {
                "summaries": {
                    "dagformer": {
                        "selection_metric": "auroc",
                        "results": [
                            _hpo_selection_summary_row(
                                config_idx=2,
                                mean_best_metric=0.4,
                                mean_best_step=20.0,
                            ),
                            _hpo_selection_summary_row(
                                config_idx=1,
                                mean_best_metric=0.5,
                                mean_best_step=25.0,
                                is_complete=False,
                            ),
                            _hpo_selection_summary_row(
                                config_idx=0,
                                mean_best_metric=0.3,
                                mean_best_step=15.0,
                            ),
                        ]
                    }
                }
            }
        )
        + "\n"
    )

    assert select_line_graph_hpo_config_indices(root, backend="dagformer", top_k=2) == [2, 0]
    assert select_line_graph_hpo_config_indices(
        root,
        backend="dagformer",
        top_k=2,
        require_complete=False,
    ) == [1, 2]
    assert select_line_graph_hpo_config_indices(
        root,
        backend="dagformer",
        top_k=2,
        require_complete=True,
    ) == [2, 0]


def test_select_line_graph_hpo_config_indices_fails_closed_when_top_k_is_unavailable(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "selection_metric": "auroc",
                "results": [
                    _hpo_selection_summary_row(
                        config_idx=0,
                        mean_best_metric=0.6,
                        mean_best_step=20.0,
                    )
                ],
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="fewer than the requested top_k=2"):
        select_line_graph_hpo_config_indices(
            summary_path,
            backend="dagformer",
            top_k=2,
            require_complete=True,
        )


def test_select_line_graph_hpo_config_indices_requires_selection_metric_contract_ok(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "selection_metric": "auroc",
                "results": [
                    _hpo_selection_summary_row(
                        config_idx=0,
                        mean_best_metric=0.6,
                        mean_best_step=20.0,
                        selection_metric_contract_ok=False,
                    )
                ],
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="does not contain any selectable rows"):
        select_line_graph_hpo_config_indices(
            summary_path,
            backend="dagformer",
            top_k=1,
            require_complete=True,
        )


def test_select_line_graph_hpo_config_indices_revalidates_current_grid_config(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "summaries": {
                    "dagformer": {
                        "selection_metric": "auroc",
                        "results": [
                            _hpo_selection_summary_row(
                                config_idx=0,
                                mean_best_metric=0.6,
                                mean_best_step=20.0,
                                config={"top_k": 999},
                            )
                        ],
                    }
                }
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="no longer matches config_idx=0"):
        select_line_graph_hpo_config_indices(
            summary_path,
            backend="dagformer",
            top_k=1,
            require_complete=True,
        )


def test_select_line_graph_hpo_config_indices_rejects_mismatched_modular_selection(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "summaries": {
                    "dagformer": {
                        "selection_metric": "auroc",
                        "results": [
                            _hpo_selection_summary_row(
                                config_idx=0,
                                mean_best_metric=0.6,
                                mean_best_step=20.0,
                            )
                        ],
                    }
                }
            }
        )
        + "\n"
    )
    requested_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    with pytest.raises(ValueError, match="does not match the requested modular selection"):
        select_line_graph_hpo_config_indices(
            summary_path,
            backend="dagformer",
            top_k=1,
            require_complete=True,
            modular_selection=requested_selection,
        )


def test_select_line_graph_hpo_config_indices_rejects_mismatched_protocol(tmp_path):
    config = get_line_graph_hpo_config("dagformer", 0)
    expected_protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        support_example_limit=4,
    )
    stale_protocol = dict(expected_protocol)
    stale_protocol["support_example_limit"] = None
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "summaries": {
                    "dagformer": {
                        "selection_metric": "auroc",
                        "results": [
                            _hpo_selection_summary_row(
                                config_idx=0,
                                mean_best_metric=0.6,
                                mean_best_step=20.0,
                                config=config,
                                protocol=stale_protocol,
                            )
                        ],
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="support_example_limit"):
        select_line_graph_hpo_config_indices(
            summary_path,
            backend="dagformer",
            top_k=1,
            require_complete=True,
            modular_selection=default_modular_pipeline_selection(),
            expected_protocol=expected_protocol,
        )


def test_select_line_graph_hpo_config_indices_breaks_metric_ties_deterministically(
    tmp_path,
):
    rows = [
        _hpo_selection_summary_row(
            config_idx=2, mean_best_metric=0.5, mean_best_step=20.0
        ),
        _hpo_selection_summary_row(
            config_idx=0, mean_best_metric=0.5, mean_best_step=15.0
        ),
        _hpo_selection_summary_row(
            config_idx=1, mean_best_metric=0.5, mean_best_step=25.0
        ),
    ]

    def _write(order, name):
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    "backend": "dagformer",
                    "selection_metric": "auroc",
                    "results": order,
                }
            )
            + "\n"
        )
        return path

    forward = _write([rows[0], rows[1], rows[2]], "forward.json")
    shuffled = _write([rows[1], rows[2], rows[0]], "shuffled.json")

    selected_forward = select_line_graph_hpo_config_indices(
        forward, backend="dagformer", top_k=3
    )
    selected_shuffled = select_line_graph_hpo_config_indices(
        shuffled, backend="dagformer", top_k=3
    )

    # Equal-metric rows resolve to the lowest-config_idx-first order regardless of
    # the input ordering, so the frozen winner is order-independent.
    assert selected_forward == [0, 1, 2]
    assert selected_shuffled == [0, 1, 2]
    assert selected_forward == selected_shuffled


def test_is_better_hpo_row_returns_true_when_incumbent_is_none():
    row = _hpo_selection_summary_row(
        config_idx=3, mean_best_metric=0.5, mean_best_step=10.0
    )
    assert _is_better_hpo_row(row, None, selection_metric="auroc") is True


def test_is_better_hpo_row_breaks_metric_tie_by_lowest_config_idx():
    low = _hpo_selection_summary_row(
        config_idx=0, mean_best_metric=0.5, mean_best_step=10.0
    )
    high = _hpo_selection_summary_row(
        config_idx=1, mean_best_metric=0.5, mean_best_step=10.0
    )
    # "auroc" is a max metric and "bce" a min metric; the metric tie-break is the
    # same lowest-config_idx rule in both directions.
    for selection_metric in ("auroc", "bce"):
        assert _is_better_hpo_row(low, high, selection_metric=selection_metric) is True
        assert _is_better_hpo_row(high, low, selection_metric=selection_metric) is False


def test_is_better_hpo_row_respects_metric_direction_before_tie_break():
    higher = _hpo_selection_summary_row(
        config_idx=5, mean_best_metric=0.7, mean_best_step=10.0
    )
    lower = _hpo_selection_summary_row(
        config_idx=0, mean_best_metric=0.4, mean_best_step=10.0
    )
    # The metric dominates the tie-break: for a max metric the higher value wins
    # despite its larger config_idx, and for a min metric the lower value wins.
    assert _is_better_hpo_row(higher, lower, selection_metric="auroc") is True
    assert _is_better_hpo_row(lower, higher, selection_metric="bce") is True


def test_canonical_config_content_hash_is_key_order_independent():
    assert canonical_config_content_hash({"a": 1, "b": 2}) == (
        canonical_config_content_hash({"b": 2, "a": 1})
    )
    assert canonical_config_content_hash({"a": 1}) != (
        canonical_config_content_hash({"a": 2})
    )


def test_main_aggregate_all_does_not_require_backend(monkeypatch, capsys):
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.aggregate_all_line_graph_grids",
        lambda **kwargs: {"ok": True, "kwargs": {"backends": kwargs["backends"]}},
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--aggregate-all",
            "--backends",
            "dagformer",
            "--output-dir",
            "/tmp/out",
            "--search-profile",
            "coarse",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["kwargs"]["backends"] == ["dagformer"]


def test_main_hpo_worker_rejects_unsupported_backend(monkeypatch):
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3"], ["3"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--backend",
            "unsupported",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            "/tmp/out",
        ],
    )

    with pytest.raises(ValueError, match="Unsupported line-graph backend"):
        main()


def test_main_hpo_worker_rejects_unsupported_backends_list(monkeypatch):
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3"], ["3"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--backend",
            "",
            "--backends",
            "unsupported",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            "/tmp/out",
        ],
    )

    with pytest.raises(ValueError, match="Unsupported line-graph backend"):
        main()


def test_main_profile_events_include_case_resolution_stage(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_resolve(*_args, **_kwargs):
        assert os.environ.get("MI_PROFILE_EVENTS") == "1"
        assert os.environ.get("MI_PROFILE_JSONL")
        assert os.environ.get("MI_PROFILE_MAX_DEPTH") == "1"
        return LineGraphHPOCaseResolution(
            train_case_ids=["3"],
            val_case_ids=["4"],
            full_case_bank_ids=["3", "4"],
            split_manifest=SimpleNamespace(n_folds=1),
        )

    def fake_run_line_graph_grid_point(**kwargs):
        captured.update(kwargs)
        return {"best_metric": 0.0}

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.resolve_line_graph_hpo_case_resolution",
        fake_resolve,
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.run_line_graph_grid_point",
        fake_run_line_graph_grid_point,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--backend",
            "dagformer",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--search-profile",
            "coarse",
            "--profile-events",
        ],
    )

    main()

    profile_path = line_graph_hpo_profile_jsonl_path(
        tmp_path,
        "dagformer",
        0,
        0,
        search_profile="coarse",
        modular_selection=default_modular_pipeline_selection(),
    )
    events = [
        json.loads(line)
        for line in profile_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        event.get("tag") == "line_graph_hpo resolve case ids"
        and event.get("phase") == "end"
        for event in events
    )
    assert captured["preserve_existing_profile_events"] is True
    assert captured["precomputed_full_case_bank_ids"] == ["3", "4"]
    assert captured["precomputed_split_manifest"].n_folds == 1


def test_main_profile_events_finalize_case_resolution_failure(monkeypatch, tmp_path):
    def fake_resolve(*_args, **_kwargs):
        raise RuntimeError("case resolution failed")

    monkeypatch.setattr(
        "scripts.line_graph.line_graph_grid_search.resolve_line_graph_hpo_case_resolution",
        fake_resolve,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--backend",
            "dagformer",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--search-profile",
            "coarse",
            "--profile-events",
        ],
    )

    with pytest.raises(RuntimeError, match="case resolution failed"):
        main()

    profile_path = line_graph_hpo_profile_jsonl_path(
        tmp_path,
        "dagformer",
        0,
        0,
        search_profile="coarse",
        modular_selection=default_modular_pipeline_selection(),
    )
    summary_path = profile_path.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["event_count"] >= 2
    tag_summaries = {item["tag"]: item for item in summary["tag_summaries"]}
    assert tag_summaries["line_graph_hpo resolve case ids"]["exceptions"] == 1


def test_get_line_graph_hpo_paths_scopes_non_full_profiles(tmp_path):
    smoke_paths = get_line_graph_hpo_paths(tmp_path, "dagformer", search_profile="smoke")
    full_paths = get_line_graph_hpo_paths(tmp_path, "dagformer", search_profile="full")

    assert smoke_paths["grid_dir"] == tmp_path / "line_graph_hpo" / "smoke" / "dagformer"
    assert full_paths["grid_dir"] == tmp_path / "line_graph_hpo" / "dagformer"


def test_get_line_graph_hpo_paths_are_selection_native(tmp_path):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    default_result = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        search_profile="smoke",
    )
    variant_result = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        search_profile="smoke",
        modular_selection=selection,
    )
    variant_marker = line_graph_hpo_in_progress_path(
        tmp_path,
        "dagformer",
        0,
        0,
        search_profile="smoke",
        modular_selection=selection,
    )

    assert default_result == variant_result
    assert variant_result == (
        tmp_path
        / "line_graph_hpo"
        / "smoke"
        / "dagformer"
        / "results"
        / "config_000.json"
    )
    assert variant_marker.parent.name == "_in_progress"
    assert variant_marker.parent.parent == variant_result.parent.parent


def test_line_graph_hpo_fold_progress_paths_and_marker_extras(tmp_path):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    progress_path = line_graph_hpo_fold_progress_path(
        tmp_path,
        "dagformer",
        2,
        1,
        3,
        search_profile="coarse",
        modular_selection=selection,
    )
    profile_path = line_graph_hpo_profile_jsonl_path(
        tmp_path,
        "dagformer",
        2,
        1,
        fold_index=3,
        search_profile="coarse",
        modular_selection=selection,
    )
    marker_path = write_line_graph_hpo_fold_in_progress_marker(
        tmp_path,
        backend="dagformer",
        search_profile="coarse",
        config_idx=2,
        seed=1,
        fold_index=3,
        modular_selection=selection,
        status="running",
        extra={
            "stage": "training",
            "progress_path": str(progress_path),
            "last_validation": {
                "step": 5,
                "timings": {"val_runtime_s": 12.0},
            },
        },
    )

    expected_parent = (
        tmp_path
        / "line_graph_hpo"
        / "coarse"
        / "dagformer"
    )
    assert progress_path.parent == expected_parent / "_fold_progress"
    assert profile_path == expected_parent / "_profiles" / "config_002_seed1_fold03.jsonl"
    assert marker_path == expected_parent / "_fold_in_progress" / "config_002_seed1_fold03.json"
    payload = json.loads(marker_path.read_text())
    assert payload["stage"] == "training"
    assert payload["progress_path"] == str(progress_path)
    assert payload["last_validation"]["timings"]["val_runtime_s"] == 12.0
    assert payload["updated_at_epoch_s"] > 0


def test_line_graph_hpo_marker_update_preserves_contract_fields(tmp_path):
    marker_path = write_line_graph_hpo_in_progress_marker(
        tmp_path,
        backend="dagformer",
        search_profile="coarse",
        config_idx=0,
        seed=0,
        modular_selection=default_modular_pipeline_selection(),
        status="submitted",
        extra={
            "protocol": {"feature_source": FEATURE_SOURCE_RUNTIME},
            "protocol_sha256": "protocol-digest",
            "config": {"hidden_dim": 32},
            "config_sha256": "config-digest",
        },
    )

    write_line_graph_hpo_in_progress_marker(
        tmp_path,
        backend="dagformer",
        search_profile="coarse",
        config_idx=0,
        seed=0,
        modular_selection=default_modular_pipeline_selection(),
        status="running",
        extra={"stage": "training"},
    )

    payload = json.loads(marker_path.read_text())
    assert payload["status"] == "running"
    assert payload["stage"] == "training"
    assert payload["protocol"] == {"feature_source": FEATURE_SOURCE_RUNTIME}
    assert payload["protocol_sha256"] == "protocol-digest"
    assert payload["config"] == {"hidden_dim": 32}
    assert payload["config_sha256"] == "config-digest"


def test_line_graph_hpo_profile_env_isolated_and_truncates_retries(
    monkeypatch,
    tmp_path,
):
    profile_path = tmp_path / "_profiles" / "config_000.jsonl"
    summary_path = tmp_path / "_profiles" / "config_000.summary.json"
    profile_path.parent.mkdir(parents=True)
    profile_path.write_text("stale\n", encoding="utf-8")
    summary_path.write_text('{"event_count": 99}\n', encoding="utf-8")
    monkeypatch.setenv("MI_PROFILE", "1")
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_JSONL", "previous.jsonl")
    monkeypatch.setenv("MI_PROFILE_PATH", "previous-path.jsonl")
    monkeypatch.setenv("MI_PROFILE_STAGE_INTERVAL_S", "9")
    monkeypatch.setenv("MI_PROFILE_MAX_DEPTH", "4")

    previous = _apply_line_graph_hpo_profile_env(
        profile_jsonl_path=profile_path,
        enabled=False,
        stage_interval_s=None,
    )
    try:
        assert os.environ["MI_PROFILE_EVENTS"] == "0"
        assert os.environ["MI_PROFILE_STDOUT"] == "0"
        assert "MI_PROFILE_JSONL" not in os.environ
        assert "MI_PROFILE_PATH" not in os.environ
        assert "MI_PROFILE_STAGE_INTERVAL_S" not in os.environ
        assert "MI_PROFILE_MAX_DEPTH" not in os.environ
    finally:
        _restore_line_graph_hpo_profile_env(previous)
    assert os.environ["MI_PROFILE_EVENTS"] == "1"
    assert os.environ["MI_PROFILE_JSONL"] == "previous.jsonl"
    assert os.environ["MI_PROFILE_PATH"] == "previous-path.jsonl"
    assert os.environ["MI_PROFILE_MAX_DEPTH"] == "4"

    previous = _apply_line_graph_hpo_profile_env(
        profile_jsonl_path=profile_path,
        profile_summary_path=summary_path,
        enabled=True,
        stage_interval_s=None,
    )
    try:
        assert not profile_path.exists()
        assert not summary_path.exists()
        assert os.environ["MI_PROFILE_EVENTS"] == "1"
        assert os.environ["MI_PROFILE_JSONL"] == str(profile_path)
        assert "MI_PROFILE_PATH" not in os.environ
        assert os.environ["MI_PROFILE_STDOUT"] == "0"
        assert "MI_PROFILE_STAGE_INTERVAL_S" not in os.environ
        assert os.environ["MI_PROFILE_MAX_DEPTH"] == "4"
    finally:
        _restore_line_graph_hpo_profile_env(previous)


def test_profile_artifact_reuse_requires_existing_jsonl_and_summary(tmp_path):
    profile_path = tmp_path / "_profiles" / "config_000.jsonl"
    summary_path = tmp_path / "_profiles" / "config_000.summary.json"
    payload = {
        "profile_event_count": 1,
        "profile_jsonl_path": str(profile_path),
        "profile_summary_path": str(summary_path),
    }

    assert _profile_artifacts_present(payload) is False
    profile_path.parent.mkdir(parents=True)
    profile_path.write_text('{"event": "profile"}\n', encoding="utf-8")
    assert _profile_artifacts_present(payload) is False
    summary_path.write_text('{"event_count": 1}\n', encoding="utf-8")
    assert _profile_artifacts_present(payload) is False
    summary_path.write_text(
        json.dumps(
            {
                "event_count": 1,
                "profile_jsonl_path": str(profile_path),
                "profile_jsonl_sha256": "stale",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert _profile_artifacts_present(payload) is False
    summary_path.write_text(
        json.dumps(
            {
                "event_count": 1,
                "profile_jsonl_path": str(profile_path),
                "profile_jsonl_sha256": hashlib.sha256(
                    profile_path.read_bytes()
                ).hexdigest(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert _profile_artifacts_present(payload) is True
    assert _profile_artifacts_present({**payload, "profile_event_count": 0}) is False


def test_finalize_profile_artifact_keeps_execution_phase_summary(tmp_path):
    profile_path = tmp_path / "_profiles" / "config_000.jsonl"
    summary_path = tmp_path / "_profiles" / "config_000.summary.json"
    profile_path.parent.mkdir(parents=True)
    profile_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "tag": "line_graph train loss step=1 case=3",
                        "phase": "start",
                        "profile_id": "train",
                    }
                ),
                json.dumps(
                    {
                        "tag": "tabpfn feature-axis alignment item chunk",
                        "phase": "end",
                        "profile_id": "inner",
                        "parent_profile_id": "train",
                        "elapsed_s": 2.0,
                        "cuda": {"cuda:0/alloc_gib": 1.5},
                    }
                ),
                json.dumps(
                    {
                        "tag": "line_graph train loss step=1 case=3",
                        "phase": "end",
                        "profile_id": "train",
                        "elapsed_s": 3.0,
                    }
                ),
                json.dumps(
                    {
                        "tag": "line_graph_hpo preview_backend",
                        "phase": "start",
                        "profile_id": "open-preview",
                        "rss_gib": 1.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    payload = _finalize_profile_artifact(
        profile_jsonl_path=profile_path,
        profile_summary_path=summary_path,
        enabled=True,
    )

    profile_summary = payload["profile_summary"]
    phases = {
        item["execution_phase"]: item
        for item in profile_summary["execution_phase_summaries"]
    }
    assert phases["training"]["total_end_elapsed_s"] == 5.0
    phase_tags = {
        (item["execution_phase"], item["tag"]): item
        for item in profile_summary["execution_phase_tag_summaries"]
    }
    assert phase_tags[
        ("training", "tabpfn feature-axis alignment item chunk")
    ]["total_end_elapsed_s"] == 2.0
    phase_groups = {
        (item["execution_phase"], item["stage_group"]): item
        for item in profile_summary["execution_phase_stage_group_summaries"]
    }
    assert phase_groups[
        ("training", "feature_alignment")
    ]["total_end_elapsed_s"] == 2.0
    stage_groups = {
        item["stage_group"]: item
        for item in profile_summary["stage_group_summaries"]
    }
    assert stage_groups["feature_alignment"]["total_end_elapsed_s"] == 2.0
    devices = {
        item["device"]: item
        for item in profile_summary["cuda_device_summaries"]
    }
    assert devices["cuda:0"]["max_alloc_gib"] == 1.5
    assert profile_summary["open_stages"][0]["tag"] == "line_graph_hpo preview_backend"
    assert profile_summary["max_cuda_alloc_event"]["execution_phase"] == "training"
    assert payload["last_profile_event"]["execution_phase"] == "data_setup"


def test_line_graph_hpo_wandb_run_name_includes_modular_variant():
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )

    assert line_graph_hpo_wandb_run_name(
        "dagformer",
        3,
        0,
        search_profile="coarse",
        modular_selection=selection,
    ) == (
        "line-graph-hpo-coarse-dagformer_raw_feature_attention_"
        "structural_heterograph-cfg003-seed0"
    )


def test_parse_cuda_oom_diagnostics_extracts_allocation_fields():
    diagnostics = _parse_cuda_oom_diagnostics(
        "torch.cuda.OutOfMemoryError: CUDA out of memory. "
        "Tried to allocate 18.31 GiB. GPU 0 has a total capacity of 79.15 GiB "
        "of which 1.23 GiB is free. 70.00 GiB is already allocated by PyTorch, "
        "and 7.00 GiB is reserved by PyTorch."
    )

    assert diagnostics == {
        "is_cuda_oom": True,
        "requested_gib": 18.31,
        "gpu_index": 0,
        "total_capacity_gib": 79.15,
        "already_allocated_gib": 70.0,
        "free_gib": 1.23,
        "reserved_gib": 7.0,
    }


def test_line_graph_hpo_result_contract_validates_seed(tmp_path):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )
    payload.update(
        {
        "resource_request": {
            "resource_class": "regular",
            "partition": "gpu_primary,gpu_secondary",
            "gres": "gpu:1",
        },
        "gpu_observation": {
            "name": "NVIDIA L40",
            "total_memory_gib": 44.0,
        },
        }
    )

    assert line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )
    stale_payload = dict(payload)
    stale_payload.pop("graph_connectivity")
    assert not line_graph_hpo_result_matches_contract(
        stale_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )
    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=protocol,
        config=config,
    )

    missing_metric_payload = dict(payload)
    missing_metric_payload.pop("selection_metric")
    assert not line_graph_hpo_result_matches_contract(
        missing_metric_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )

    contradictory_metric_payload = dict(payload)
    contradictory_metric_payload["selection_metric"] = "bce"
    assert not line_graph_hpo_result_matches_contract(
        contradictory_metric_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )

    stale_v11_payload = json.loads(json.dumps(payload))
    stale_v11_payload["protocol"]["version"] = 11
    assert not line_graph_hpo_result_matches_contract(
        stale_v11_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )
    assert not line_graph_hpo_result_matches_contract(
        stale_v11_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=stale_v11_payload["protocol"],
        config=config,
    )

    missing_min_delta_payload = json.loads(json.dumps(payload))
    missing_min_delta_payload["protocol"].pop("early_stopping_min_delta")
    assert not line_graph_hpo_result_matches_contract(
        missing_min_delta_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )

    drifted_min_delta_payload = json.loads(json.dumps(payload))
    drifted_min_delta_payload["protocol"]["early_stopping_min_delta"] = 0.1
    assert not line_graph_hpo_result_matches_contract(
        drifted_min_delta_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("best_step", 20, id="scheduled-but-not-selected-step"),
        pytest.param("best_step", 10.0, id="floating-step"),
        pytest.param("best_metric", 0.75, id="arbitrary-metric"),
    ],
)
def test_line_graph_hpo_seed_result_rejects_arbitrary_selected_caches(
    tmp_path,
    field_name,
    invalid_value,
):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=20,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )
    payload[field_name] = invalid_value

    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


def test_line_graph_hpo_seed_result_rejects_arbitrary_selected_metric_mapping(
    tmp_path,
):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )
    payload["best_metrics"] = {
        **dict(payload["best_metrics"]),
        "auroc": 0.75,
    }

    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


def test_line_graph_hpo_seed_result_rejects_grouped_artifact_fold_repoint(
    tmp_path,
):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )
    alternate_metrics_path = _write_auroc_validation_history(
        tmp_path / "alternate_fold_metrics.json",
        [(10, 0.5)],
    )
    alternate_fold_run = _bind_fold_metrics_artifact(
        alternate_metrics_path,
        protocol=protocol,
        seed=1,
        best_step=int(protocol["eval_every_steps"]),
        best_metric=0.5,
        best_metrics={
            "auroc": 0.5,
            "val_auroc": 0.5,
            "val_group_count": 1.0,
        },
    )
    grouped_metrics_path = Path(str(payload["metrics_path"]))
    grouped_metrics = json.loads(grouped_metrics_path.read_text(encoding="utf-8"))
    grouped_metrics["fold_runs"][0]["metrics_path"] = alternate_fold_run[
        "metrics_path"
    ]
    grouped_metrics_path.write_text(
        json.dumps(grouped_metrics) + "\n",
        encoding="utf-8",
    )

    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


@pytest.mark.parametrize("drift", ["missing", "stale", "foreign_readout"])
def test_line_graph_hpo_seed_result_rejects_fold_pipeline_contract_drift(
    tmp_path,
    drift,
):
    selection = line_graph_hpo_modular_selection_for_backend(None, backend="dirgnn")
    config = get_line_graph_hpo_config(
        "dirgnn",
        0,
        modular_selection=selection,
    )
    protocol = _grouped_protocol(
        backend="dirgnn",
        config=config,
        modular_selection=selection.to_dict(),
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )
    fold_metrics_path = Path(payload["fold_runs"][0]["metrics_path"])
    fold_metrics = json.loads(fold_metrics_path.read_text(encoding="utf-8"))
    if drift == "missing":
        fold_metrics.pop(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    elif drift == "stale":
        fold_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][
            "contract_version"
        ] = 0
    else:
        # A current, well-formed contract that belongs to a different graph
        # representation. Rejecting it needs the readout identity to be
        # compared, not just the field set and the version.
        fold_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD] = (
            current_component_edge_pipeline_contract(
                ModularPipelineSelection(
                    feature_creation=selection.feature_creation,
                    feature_alignment=selection.feature_alignment,
                    graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
                    graph_learning=selection.graph_learning,
                    graph_connectivity=selection.graph_connectivity,
                )
            )
        )
    fold_metrics_path.write_text(
        json.dumps(fold_metrics) + "\n",
        encoding="utf-8",
    )

    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dirgnn",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


def test_line_graph_hpo_seed_result_rejects_cross_fold_pipeline_contract_drift(
    tmp_path,
):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )
    second_metrics_path = Path(payload["fold_runs"][1]["metrics_path"])
    second_metrics = json.loads(second_metrics_path.read_text(encoding="utf-8"))
    second_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 0
    second_metrics_path.write_text(
        json.dumps(second_metrics) + "\n",
        encoding="utf-8",
    )

    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


@pytest.mark.parametrize("drift", ["missing", "stale"])
def test_line_graph_hpo_seed_result_rejects_grouped_pipeline_contract_drift(
    tmp_path,
    drift,
):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )
    grouped_metrics_path = Path(payload["metrics_path"])
    grouped_metrics = json.loads(grouped_metrics_path.read_text(encoding="utf-8"))
    if drift == "missing":
        grouped_metrics.pop(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    else:
        grouped_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][
            "contract_version"
        ] = 0
    grouped_metrics_path.write_text(
        json.dumps(grouped_metrics) + "\n",
        encoding="utf-8",
    )

    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


def test_line_graph_hpo_seed_result_rejects_declared_endpoint_readout_ablation(
    tmp_path,
):
    """A protocol declaring an endpoint readout must be refused.

    Endpoint pooling and combining are neuron-graph readout settings that the
    component-edge pipeline does not carry. A grouped-CV result naming them in
    its protocol would, if reused, silently substitute the default
    component-edge readout for the one the run used, so the reuse gate has to
    fail on the declaration itself rather than ignore it.
    """
    selection = line_graph_hpo_modular_selection_for_backend(None, backend="dirgnn")
    config = get_line_graph_hpo_config(
        "dirgnn",
        0,
        modular_selection=selection,
    )
    protocol = _grouped_protocol(
        backend="dirgnn",
        config=config,
        modular_selection=selection.to_dict(),
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path,
        config=config,
        protocol=protocol,
        seed=1,
    )

    # The same result matches while the protocol declares no readout ablation,
    # so the rejection below is caused by the declaration and nothing else.
    assert line_graph_hpo_result_matches_contract(
        payload,
        backend="dirgnn",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )

    with pytest.raises(ValueError, match=r"component-edge pipeline contract takes no endpoint readout"):
        current_component_edge_pipeline_contract(
            selection,
            endpoint_pooling=ENDPOINT_POOL_FIXED_MEAN,
            endpoint_combiner=ENDPOINT_COMBINE_LEGACY_INTERACTIONS,
        )

    ablated_protocol = dict(protocol)
    ablated_protocol["endpoint_pooling"] = ENDPOINT_POOL_FIXED_MEAN
    ablated_protocol["endpoint_combiner"] = ENDPOINT_COMBINE_LEGACY_INTERACTIONS
    ablated_payload = dict(payload)
    ablated_payload["protocol"] = ablated_protocol

    assert not line_graph_hpo_result_matches_contract(
        ablated_payload,
        backend="dirgnn",
        config_idx=0,
        seed=1,
        protocol=ablated_protocol,
        config=config,
    )


def test_line_graph_hpo_fold_result_rejects_swapped_metrics_artifact(tmp_path):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        max_steps=10,
        eval_every_steps=10,
    )
    fold_runs = []
    for fold_index, train_case_ids, val_case_ids in (
        (0, ["3"], ["4"]),
        (1, ["4"], ["3"]),
    ):
        metrics_path = _write_auroc_validation_history(
            tmp_path / f"fold_{fold_index}_metrics.json",
            [(10, 0.5)],
        )
        fold_runs.append(
            _bind_fold_metrics_artifact(
                metrics_path,
                protocol=protocol,
                fold_index=fold_index,
                train_case_ids=train_case_ids,
                val_case_ids=val_case_ids,
                best_step=10,
                best_metric=0.5,
                best_metrics={"auroc": 0.5, "val_group_count": 1.0},
            )
        )
    swapped_fold_run = dict(fold_runs[0])
    swapped_fold_run["metrics_path"] = fold_runs[1]["metrics_path"]
    payload = {
        "backend": "dagformer",
        "config_idx": 0,
        "seed": 0,
        "fold_index": 0,
        "selection_metric": "auroc",
        "selection_metric_contract_ok": True,
        "protocol": protocol,
        **_hpo_result_metadata(protocol),
        "config": config,
        "fold_run": swapped_fold_run,
        "best_step": swapped_fold_run["best_step"],
        "best_metric": swapped_fold_run["best_metric"],
        "best_metrics": swapped_fold_run["best_metrics"],
        "metrics_path": swapped_fold_run["metrics_path"],
    }

    assert not line_graph_hpo_fold_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=0,
        fold_index=0,
        protocol=protocol,
        config=config,
    )


def test_line_graph_hpo_fold_result_rejects_same_fold_metrics_repoint(tmp_path):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=20,
        eval_every_steps=10,
    )
    primary_metrics_path = _write_auroc_validation_history(
        tmp_path / "primary_fold_metrics.json",
        [(10, 0.5), (20, 0.4)],
    )
    alternate_metrics_path = _write_auroc_validation_history(
        tmp_path / "alternate_fold_metrics.json",
        [(10, 0.5), (20, 0.3)],
    )
    primary_fold_run = _bind_fold_metrics_artifact(
        primary_metrics_path,
        protocol=protocol,
        seed=1,
        best_step=10,
        best_metric=0.5,
        best_metrics={"auroc": 0.5, "val_group_count": 1.0},
    )
    alternate_fold_run = _bind_fold_metrics_artifact(
        alternate_metrics_path,
        protocol=protocol,
        seed=1,
        best_step=10,
        best_metric=0.5,
        best_metrics={"auroc": 0.5, "val_group_count": 1.0},
    )
    payload = {
        "backend": "dagformer",
        "config_idx": 0,
        "seed": 1,
        "fold_index": 0,
        "selection_metric": "auroc",
        "selection_metric_contract_ok": True,
        "protocol": protocol,
        **_hpo_result_metadata(protocol),
        "config": config,
        "fold_run": primary_fold_run,
        "best_step": primary_fold_run["best_step"],
        "best_metric": primary_fold_run["best_metric"],
        "best_metrics": primary_fold_run["best_metrics"],
        "metrics_path": primary_fold_run["metrics_path"],
    }

    assert line_graph_hpo_fold_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )
    assert alternate_fold_run["fold_index"] == primary_fold_run["fold_index"]
    assert alternate_fold_run["metrics_path"] != primary_fold_run["metrics_path"]
    repointed_payload = {**payload, "fold_run": alternate_fold_run}
    assert not line_graph_hpo_fold_result_matches_contract(
        repointed_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )

    for key, drifted_value in (
        ("best_step", 20),
        ("best_metric", 0.4),
        ("best_metrics", {"auroc": 0.4, "val_group_count": 1.0}),
    ):
        drifted_payload = {**payload, key: drifted_value}
        assert not line_graph_hpo_fold_result_matches_contract(
            drifted_payload,
            backend="dagformer",
            config_idx=0,
            seed=1,
            fold_index=0,
            protocol=protocol,
            config=config,
        )


def test_line_graph_hpo_fold_result_contract_requires_top_level_graph_metadata(
    tmp_path,
):
    metrics_path = tmp_path / "fold_metrics.json"
    _write_auroc_validation_history(metrics_path, [(10, 0.5)])
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        max_steps=10,
        eval_every_steps=10,
    )
    fold_run = _bind_fold_metrics_artifact(
        metrics_path,
        protocol=protocol,
        seed=1,
        best_step=10,
        best_metric=0.5,
        best_metrics={"auroc": 0.5, "val_group_count": 1.0},
    )
    payload = {
        "backend": "dagformer",
        "config_idx": 0,
        "seed": 1,
        "fold_index": 0,
        "selection_metric": "auroc",
        "selection_metric_contract_ok": True,
        "protocol": protocol,
        **_hpo_result_metadata(protocol),
        "config": config,
        "fold_run": fold_run,
        "best_step": fold_run["best_step"],
        "best_metric": fold_run["best_metric"],
        "best_metrics": fold_run["best_metrics"],
        "metrics_path": fold_run["metrics_path"],
    }

    assert line_graph_hpo_fold_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )
    missing_pipeline_contract = dict(payload)
    missing_pipeline_contract.pop(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    assert not line_graph_hpo_fold_result_matches_contract(
        missing_pipeline_contract,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )
    stale_pipeline_contract = json.loads(json.dumps(payload))
    stale_pipeline_contract[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][
        "contract_version"
    ] = 0
    assert not line_graph_hpo_fold_result_matches_contract(
        stale_pipeline_contract,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )
    stale_payload = dict(payload)
    stale_payload.pop("is_graph_agnostic_control")
    assert not line_graph_hpo_fold_result_matches_contract(
        stale_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )

    missing_metric_payload = dict(payload)
    missing_metric_payload.pop("selection_metric")
    assert not line_graph_hpo_fold_result_matches_contract(
        missing_metric_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )

    contradictory_metric_payload = dict(payload)
    contradictory_metric_payload["selection_metric"] = "bce"
    assert not line_graph_hpo_fold_result_matches_contract(
        contradictory_metric_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )

    stale_v11_payload = json.loads(json.dumps(payload))
    stale_v11_payload["protocol"]["version"] = 11
    assert not line_graph_hpo_fold_result_matches_contract(
        stale_v11_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )
    assert not line_graph_hpo_fold_result_matches_contract(
        stale_v11_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=stale_v11_payload["protocol"],
        config=config,
    )

    missing_min_delta_payload = json.loads(json.dumps(payload))
    missing_min_delta_payload["protocol"].pop("early_stopping_min_delta")
    assert not line_graph_hpo_fold_result_matches_contract(
        missing_min_delta_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )

    drifted_min_delta_payload = json.loads(json.dumps(payload))
    drifted_min_delta_payload["protocol"]["early_stopping_min_delta"] = 0.1
    assert not line_graph_hpo_fold_result_matches_contract(
        drifted_min_delta_payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        fold_index=0,
        protocol=protocol,
        config=config,
    )


def test_line_graph_hpo_main_rejects_negative_support_example_limit(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--backend",
            "dagformer",
            "--output-dir",
            str(tmp_path),
            "--support-example-limit",
            "-1",
        ],
    )

    with pytest.raises(ValueError, match="--support-example-limit must be positive"):
        main()


def test_line_graph_hpo_main_rejects_zero_support_example_limit(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--backend",
            "dagformer",
            "--output-dir",
            str(tmp_path),
            "--support-example-limit",
            "0",
        ],
    )

    with pytest.raises(ValueError, match="--support-example-limit must be positive"):
        main()


def test_line_graph_hpo_main_rejects_nondefault_validation_example_count(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "line_graph_grid_search.py",
            "--backend",
            "dagformer",
            "--output-dir",
            str(tmp_path),
            "--validation-example-count",
            "101",
        ],
    )

    with pytest.raises(ValueError, match="--validation-example-count must equal 100"):
        main()


def test_run_line_graph_grid_point_writes_success_payload(tmp_path):
    artifact_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: artifact_calls.append((args, kwargs)),
        run_info=lambda: {"wandb_run_path": "example-entity/line-graph-circuit-learning/demo"},
        finish=lambda: None,
    )
    setup = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        case_to_leakage_group={"3": "3"},
        trainval_case_ids=("3",),
        test_case_ids=("67",),
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    train_result = object()
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_0_metrics.json",
        [(1, 0.1), (2, 0.125), (3, 0.15), (4, 0.175), (5, 0.2)],
    )
    artifacts = SimpleNamespace(
        best_step=5,
        best_metric=0.2,
        final_loss=0.4,
        best_metrics={"auroc": 0.2, "val_group_count": 1.0},
        final_metrics={"auroc": 0.3},
        checkpoint_path="/tmp/model.pt",
        metrics_path=metrics_path,
    )
    build_backend_calls = []
    live_marker_payloads: list[dict[str, object]] = []
    layout = SimpleNamespace(root=tmp_path / "feature-bank")
    stale_progress_path = line_graph_hpo_fold_progress_path(
        tmp_path,
        "dagformer",
        0,
        0,
        0,
    )
    stale_progress_path.parent.mkdir(parents=True)
    stale_progress_path.write_text('{"event": "stale"}\n', encoding="utf-8")
    stale_profile_path = line_graph_hpo_profile_jsonl_path(
        tmp_path,
        "dagformer",
        0,
        0,
    )
    stale_profile_path.parent.mkdir(parents=True)
    stale_profile_path.write_text(
        '{"event": "profile", "tag": "stale", "phase": "mark"}\n',
        encoding="utf-8",
    )

    def _build_backend(backend, **kwargs):
        build_backend_calls.append((backend, kwargs))
        return setup

    def _train_with_validation_progress(*_args, **kwargs):
        assert kwargs["validation_fns"] is None
        case_callback = kwargs["validation_case_progress_callback"]
        case_callback(
            SimpleNamespace(
                step=5,
                case_id="3",
                case_index=1,
                case_count=1,
                phase="start",
                metrics={},
                diagnostics={
                    "support_scope": "sampled_eval",
                    "valid_contexts": 100,
                },
            )
        )
        callback = kwargs["validation_progress_callback"]
        callback(
            SimpleNamespace(
                step=5,
                metrics={
                    "val_runtime_s": 12.0,
                    "val_support_load_s": 3.0,
                    "val_predict_s": 4.0,
                    "val_case_count": 1.0,
                    "val_selection_metric_value": 0.2,
                    "auroc": 0.2,
                },
            )
        )
        live_marker_payloads.append(
            json.loads(
                line_graph_hpo_in_progress_path(tmp_path, "dagformer", 0, 0)
                .read_text(encoding="utf-8")
            )
        )
        return train_result

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.FeatureBankLayout",
            return_value=layout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
            return_value=[],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            side_effect=lambda _layout, *, benchmark, case_ids: {
                "feature_bank_root": "/tmp/fb",
                "benchmark": benchmark,
                "case_ids": list(case_ids),
                "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
                "combined_sha256": f"{benchmark}-combined",
            },
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            return_value={"3": SimpleNamespace()},
        ) as mock_select_case_stores,
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ) as mock_preflight,
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ) as mock_prewarm,
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            side_effect=_build_backend,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.create_line_graph_trainer",
            return_value=SimpleNamespace(train=_train_with_validation_progress),
        ) as mock_create_trainer,
        patch(
            "scripts.line_graph.line_graph_grid_search.save_line_graph_run",
            side_effect=_mock_save_line_graph_run_artifacts(artifacts),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._write_grouped_cv_metrics_artifact",
            return_value=tmp_path / "grouped_cv_metrics.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ) as mock_refresh,
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            config_idx=0,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=3,
            prewarm_support_cache=True,
            support_example_limit=4,
            profile_events=True,
            wandb_mode="disabled",
            wandb_project="proj",
            wandb_entity="",
            wandb_group="group",
            wandb_tags="",
            resource_class="regular",
            resource_partition="gpu_primary,gpu_secondary",
            resource_gres="gpu:1",
            resource_mem="128G",
            resource_cpus="16",
        )

    assert payload["backend"] == "dagformer"
    assert payload["config_idx"] == 0
    assert payload["best_metric"] == 0.2
    assert payload["selection_metric"] == "auroc"
    assert payload["selection_metric_contract_ok"] is True
    assert payload["n_folds"] == 1
    assert payload["expected_n_seeds"] == 3
    assert payload["tracking"]["wandb_run_path"] == "example-entity/line-graph-circuit-learning/demo"
    assert payload["resource_request"] == {
        "resource_class": "regular",
        "partition": "gpu_primary,gpu_secondary",
        "gres": "gpu:1",
        "mem": "128G",
        "cpus": "16",
    }
    assert payload["gpu_observation"]["requested_device"] == "cpu"
    assert payload["gpu_observation"]["cuda_available"] == torch.cuda.is_available()
    assert mock_select_case_stores.call_args.kwargs["case_ids"] == ["3"]
    assert mock_preflight.call_args.args[0].keys() == {"3"}
    assert mock_preflight.call_args.kwargs == {
        "splits": (LineGraphSplit.TRAIN,),
    }
    assert mock_prewarm.call_count == 1
    assert mock_create_trainer.call_args.kwargs["support_example_limit"] == 4
    assert mock_create_trainer.call_args.kwargs["validation_interpbench_example_count"] == 100
    mock_refresh.assert_called_once_with(
        output_dir=tmp_path,
        search_profile="full",
        backend="dagformer",
        modular_selection=default_modular_pipeline_selection(),
        expected_seeds=3,
        allow_errors=False,
        log_study_arm_name="",
        expected_config_indices=None,
    )
    assert build_backend_calls == [
        (
            "dagformer",
            {
                "alignment_input_dim": line_graph_hpo_alignment_input_dim(),
                "feature_attention_max_batch_size": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
                ),
                "feature_attention_role_dim": LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
                "feature_attention_num_heads": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
                ),
                "feature_attention_num_layers": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
                ),
                "dropout": 0.0,
                "dirgnn_convolution": "graphconv",
                "dagformer_attention_backend": "quadratic",
                "dagformer_random_feature_rank": 30,
                "dagformer_projection_seed": 0,
                "dagformer_numerical_stabilizer": 1e-6,
                "dagformer_tau": None,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "hidden_dim": 64,
                "max_context_edges_per_batch": 0,
                "complete_dag_eval_contexts_per_batch": 0,
                "modular_selection": default_modular_pipeline_selection(),
                "num_heads": 4,
                "num_layers": 2,
                # The feature-attention path drops the swept top_k dimension, so the
                # backend is built without a dense truncation width.
                "top_k": None,
                "use_bn": True,
                "use_gumbel": True,
            },
        ),
        (
            "dagformer",
            {
                "alignment_input_dim": line_graph_hpo_alignment_input_dim(),
                "feature_attention_max_batch_size": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
                ),
                "feature_attention_role_dim": LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
                "feature_attention_num_heads": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
                ),
                "feature_attention_num_layers": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
                ),
                "dropout": 0.0,
                "dirgnn_convolution": "graphconv",
                "dagformer_attention_backend": "quadratic",
                "dagformer_random_feature_rank": 30,
                "dagformer_projection_seed": 0,
                "dagformer_numerical_stabilizer": 1e-6,
                "dagformer_tau": None,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "hidden_dim": 64,
                "max_context_edges_per_batch": 0,
                "complete_dag_eval_contexts_per_batch": 0,
                "modular_selection": default_modular_pipeline_selection(),
                "num_heads": 4,
                "num_layers": 2,
                # The feature-attention path drops the swept top_k dimension, so the
                # backend is built without a dense truncation width.
                "top_k": None,
                "use_bn": True,
                "use_gumbel": True,
            },
        ),
    ]
    assert not line_graph_hpo_in_progress_path(tmp_path, "dagformer", 0, 0).exists()
    assert live_marker_payloads
    assert live_marker_payloads[-1]["active_fold_index"] == 0
    assert live_marker_payloads[-1]["progress_path"].endswith(
        "_fold_progress/config_000_seed0_fold00.jsonl"
    )
    assert live_marker_payloads[-1]["profile_jsonl_path"].endswith(
        "_profiles/config_000.jsonl"
    )
    assert live_marker_payloads[-1]["last_validation"]["timings"]["val_runtime_s"] == 12.0
    result_path = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
    )
    result_payload = json.loads(result_path.read_text())
    assert result_payload["best_step"] == 5
    assert isinstance(result_payload["best_step"], int)
    assert result_payload["resource_request"]["resource_class"] == "regular"
    assert result_payload["gpu_observation"]["requested_device"] == "cpu"
    assert result_payload["fold_runs"][0]["best_step"] == 5
    assert result_payload["metrics_path"].endswith("grouped_cv_metrics.json")
    progress_path = result_payload["fold_runs"][0]["validation_progress_path"]
    progress_events = [
        json.loads(line)
        for line in (tmp_path / progress_path).read_text(encoding="utf-8").splitlines()
    ]
    assert progress_events == [
        {
            "backend": "dagformer",
            "case_count": 1,
            "case_id": "3",
            "case_index": 1,
            "case_progress_index": 1,
            "config_idx": 0,
            "diagnostics": {
                "support_scope": "sampled_eval",
                "valid_contexts": 100,
            },
            "event": "validation_case",
            "fold_index": 0,
            "metrics": {},
            "phase": "start",
            "search_profile": "full",
            "seed": 0,
            "step": 5,
            "timestamp_epoch_s": progress_events[0]["timestamp_epoch_s"],
        },
        {
            "backend": "dagformer",
            "config_idx": 0,
            "event": "validation",
            "fold_index": 0,
            "metrics": {
                "auroc": 0.2,
                "val_case_count": 1.0,
                "val_predict_s": 4.0,
                "val_runtime_s": 12.0,
                "val_selection_metric_value": 0.2,
                "val_support_load_s": 3.0,
            },
            "search_profile": "full",
            "seed": 0,
            "step": 5,
            "timings": {
                "val_case_count": 1.0,
                "val_predict_s": 4.0,
                "val_runtime_s": 12.0,
                "val_selection_metric_value": 0.2,
                "val_support_load_s": 3.0,
            },
            "timestamp_epoch_s": progress_events[1]["timestamp_epoch_s"],
            "validation_index": 1,
        }
    ]
    assert result_payload["modular_selection"]["feature_alignment"] == (
        FEATURE_ALIGNMENT_FEATURE_ATTENTION
    )
    assert result_payload["protocol"]["modular_selection"]["graph_transformation"] == "line_digraph"
    assert result_payload["feature_attention_max_batch_size"] == (
        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    )
    assert result_payload["protocol"]["feature_attention_max_batch_size"] == (
        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    )
    assert result_payload["support_example_limit"] == 4
    assert result_payload["protocol"]["support_example_limit"] == 4
    assert result_payload["test_case_ids"] == ["67"]
    assert result_payload["validation_example_count"] == 100
    assert result_payload["profile_jsonl_path"].endswith("_profiles/config_000.jsonl")
    assert result_payload["profile_summary_path"].endswith(
        "_profiles/config_000.summary.json"
    )
    assert result_payload["profile_event_count"] > 0
    assert (tmp_path / result_payload["profile_jsonl_path"]).exists()
    profile_events = [
        json.loads(line)
        for line in (tmp_path / result_payload["profile_jsonl_path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(event.get("tag") != "stale" for event in profile_events)
    assert (tmp_path / result_payload["profile_summary_path"]).exists()
    assert result_payload["protocol"]["validation_support_scope"] == "sampled_eval"
    assert result_payload["protocol"]["name"] == GROUPED_STRUCTURAL_HPO_PROTOCOL["name"]
    run_label = line_graph_run_label(
        "dagformer",
        modular_selection=default_modular_pipeline_selection(),
    )
    artifact_names = [str(kwargs["name"]) for _args, kwargs in artifact_calls]
    assert f"{run_label}-cfg000-seed0-fold00-metrics" in artifact_names
    assert f"{run_label}-cfg000-seed0-grouped-cv-metrics" in artifact_names


def test_run_line_graph_grid_point_runtime_keeps_support4_train_and_full_validation(
    tmp_path,
):
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    setup = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        case_to_leakage_group={"3": "3"},
        trainval_case_ids=("3",),
        test_case_ids=("67",),
        held_out_skeleton_ids=("67",),
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_0_metrics.json",
        [(1, 0.1), (2, 0.125), (3, 0.15), (4, 0.175), (5, 0.2)],
    )
    artifacts = SimpleNamespace(
        best_step=5,
        best_metric=0.2,
        final_loss=0.4,
        best_metrics={"auroc": 0.2, "val_group_count": 1.0},
        final_metrics={"auroc": 0.3},
        checkpoint_path="/tmp/model.pt",
        metrics_path=metrics_path,
    )
    runtime_store_calls: list[dict[str, object]] = []
    runtime_identity_calls: list[dict[str, object]] = []

    def _select_runtime_stores(case_ids, **kwargs):
        runtime_store_calls.append({"case_ids": list(case_ids), **kwargs})
        return {"3": SimpleNamespace()}

    def _build_runtime_identity(*, case_ids, **kwargs):
        runtime_identity_calls.append(dict(kwargs))
        return _runtime_feature_bank_identity(
            data_root="/tmp/interpbench",
            case_ids=case_ids,
        )

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._build_staged_hpo_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_runtime_interpbench_content_identity",
            side_effect=_build_runtime_identity,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_runtime_interpbench_case_stores",
            side_effect=_select_runtime_stores,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ) as mock_preflight,
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ) as mock_prewarm,
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            return_value=setup,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.create_line_graph_trainer",
            return_value=SimpleNamespace(train=lambda *args, **kwargs: object()),
        ) as mock_create_trainer,
        patch(
            "scripts.line_graph.line_graph_grid_search.save_line_graph_run",
            side_effect=_mock_save_line_graph_run_artifacts(artifacts),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._write_grouped_cv_metrics_artifact",
            return_value=tmp_path / "grouped_cv_metrics.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ),
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="",
            feature_source=FEATURE_SOURCE_RUNTIME,
            runtime_feature_device="cpu",
            runtime_feature_batch_size=2,
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            config_idx=0,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=1,
            prewarm_support_cache=True,
            support_example_limit=4,
        )

    assert runtime_store_calls == [
        {
            "case_ids": ["3"],
            "batch_size": 2,
            "materialize_device": "cpu",
            "train_support_size": 4,
            "val_support_size": 4,
        }
    ]
    assert mock_preflight.call_args.args[0].keys() == {"3"}
    assert mock_preflight.call_args.kwargs == {
        "splits": (LineGraphSplit.TRAIN,),
    }
    assert mock_prewarm.call_count == 1
    assert mock_prewarm.call_args.args[0].keys() == {"3"}
    assert mock_prewarm.call_args.kwargs == {
        "splits": (LineGraphSplit.TRAIN, LineGraphSplit.VAL),
        "top_k": 4,
        "feature_alignment_spec": None,
        "validation_interpbench_example_count": 100,
        "graph_connectivity": default_modular_pipeline_selection().graph_connectivity,
    }
    assert mock_create_trainer.call_args.kwargs["support_example_limit"] == 4
    assert mock_create_trainer.call_args.kwargs["validation_interpbench_example_count"] == 100
    assert payload["feature_source"] == FEATURE_SOURCE_RUNTIME
    assert payload["feature_bank_identity"]["case_ids"] == ["3"]
    assert runtime_identity_calls
    assert all(
        call == {"train_support_size": 4, "validation_example_count": 100}
        for call in runtime_identity_calls
    )
    assert payload["test_case_ids"] == ["67"]
    assert payload["protocol"]["validation_support_scope"] == "sampled_eval"
    assert payload["protocol"]["validation_example_count"] == 100


def test_run_line_graph_grid_point_fold_shard_scopes_runtime_preflight_by_split(
    tmp_path,
):
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    setup = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    cv_manifest = SimpleNamespace(
        n_folds=2,
        case_to_leakage_group={"3": "3", "4": "4", "5": "5"},
        trainval_case_ids=("3", "4", "5"),
        test_case_ids=("67",),
        held_out_skeleton_ids=("67",),
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3", "4"),
                val_case_ids=("5",),
                val_group_ids=("5",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            ),
            SimpleNamespace(
                fold_index=1,
                train_case_ids=("3", "5"),
                val_case_ids=("4",),
                val_group_ids=("4",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            ),
        ],
        to_dict=lambda: {"n_folds": 2},
    )
    artifacts = SimpleNamespace(
        best_step=1,
        best_metric=0.2,
        final_loss=0.4,
        best_metrics={"auroc": 0.2, "val_group_count": 1.0},
        final_metrics={"auroc": 0.3},
        checkpoint_path="/tmp/model.pt",
        metrics_path=str(
            _write_auroc_validation_history(
                tmp_path / "fold_metrics.json",
                [(1, 0.2)],
            )
        ),
    )

    def _select_runtime_stores(case_ids, **_kwargs):
        return {case_id: SimpleNamespace() for case_id in case_ids}

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._build_staged_hpo_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_runtime_interpbench_content_identity",
            side_effect=lambda *, case_ids, **_kwargs: (
                _runtime_feature_bank_identity(
                    data_root="/tmp/interpbench",
                    case_ids=case_ids,
                )
            ),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_runtime_interpbench_case_stores",
            side_effect=_select_runtime_stores,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ) as mock_preflight,
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ) as mock_prewarm,
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            return_value=setup,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.create_line_graph_trainer",
            return_value=SimpleNamespace(train=lambda *args, **kwargs: object()),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.save_line_graph_run",
            side_effect=_mock_save_line_graph_run_artifacts(artifacts),
        ),
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="",
            feature_source=FEATURE_SOURCE_RUNTIME,
            runtime_feature_device="cpu",
            runtime_feature_batch_size=2,
            output_dir=str(tmp_path),
            train_case_ids=["3", "4", "5"],
            val_case_ids=["3", "4", "5"],
            config_idx=0,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=1,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=1,
            prewarm_support_cache=True,
            support_example_limit=4,
            fold_index=0,
        )

    preflight_calls = [
        (set(call.args[0]), call.kwargs["splits"])
        for call in mock_preflight.call_args_list
    ]
    assert preflight_calls == [
        ({"3", "4"}, (LineGraphSplit.TRAIN,)),
    ]
    prewarm_calls = [
        (set(call.args[0]), call.kwargs["splits"])
        for call in mock_prewarm.call_args_list
    ]
    assert prewarm_calls == [
        ({"3", "4"}, (LineGraphSplit.TRAIN,)),
        ({"5"}, (LineGraphSplit.VAL,)),
    ]
    assert payload["fold_index"] == 0
    assert payload["fold_run"]["val_case_ids"] == ["5"]


def test_run_line_graph_grid_point_handles_backend_top_k_none(tmp_path):
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    setup = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=None,
        feature_alignment_spec=FeatureAttentionAlignmentSpec(input_dim=12),
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        case_to_leakage_group={"3": "3"},
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    stores = {"3": SimpleNamespace()}
    layout = SimpleNamespace(root=tmp_path / "feature-bank")
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_0_metrics.json",
        [(1, 0.1), (2, 0.125), (3, 0.15), (4, 0.175), (5, 0.2)],
    )
    artifacts = SimpleNamespace(
        best_step=5,
        best_metric=0.2,
        final_loss=0.4,
        best_metrics={"auroc": 0.2, "val_group_count": 1.0},
        final_metrics={"auroc": 0.3},
        checkpoint_path="/tmp/model.pt",
        metrics_path=metrics_path,
    )
    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.FeatureBankLayout",
            return_value=layout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
            return_value=[],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            side_effect=lambda _layout, *, benchmark, case_ids: {
                "feature_bank_root": "/tmp/fb",
                "benchmark": benchmark,
                "case_ids": list(case_ids),
                "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
                "combined_sha256": f"{benchmark}-combined",
            },
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            return_value=stores,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ) as mock_prewarm,
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            return_value=setup,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.create_line_graph_trainer",
            return_value=SimpleNamespace(train=lambda *args, **kwargs: object()),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.save_line_graph_run",
            side_effect=_mock_save_line_graph_run_artifacts(artifacts),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._write_grouped_cv_metrics_artifact",
            return_value=tmp_path / "grouped_cv_metrics.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ),
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            config_idx=20,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=1,
            prewarm_support_cache=True,
        )

    assert payload["best_metric"] == pytest.approx(0.2)
    mock_prewarm.assert_called_once_with(
        stores,
        splits=(LineGraphSplit.TRAIN, LineGraphSplit.VAL),
        top_k=None,
        feature_alignment_spec=setup.feature_alignment_spec,
        validation_interpbench_example_count=100,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
    )


@pytest.mark.parametrize(
    ("modular_selection",),
    [
        pytest.param(
            ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                graph_learning=GRAPH_LEARNING_DAGFORMER,
                graph_connectivity="observed_connectivity",
            ),
            id="raw_feature_attention_line_digraph",
        ),
        pytest.param(
            ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
                graph_learning=GRAPH_LEARNING_DAGFORMER,
                graph_connectivity="observed_connectivity",
            ),
            id="raw_feature_attention_heterograph",
        ),
    ],
)
def test_run_line_graph_grid_point_writes_non_default_modular_payload(
    tmp_path,
    modular_selection: ModularPipelineSelection,
):
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    assert alignment_input_dim is not None
    setup = SimpleNamespace(
        modular_selection=modular_selection,
        top_k=None,
        feature_alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=alignment_input_dim,
            feature_creation=modular_selection.feature_creation,
            role_dim=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
            role_slot_count=alignment_input_dim // LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
            alignment_kind=modular_selection.feature_alignment,
        ),
        graph_connectivity=modular_selection.graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        case_to_leakage_group={"3": "3"},
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    stores = {"3": SimpleNamespace()}
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_0_metrics.json",
        [(1, 0.1), (2, 0.125), (3, 0.15), (4, 0.175), (5, 0.2)],
    )
    artifacts = SimpleNamespace(
        best_step=5,
        best_metric=0.2,
        final_loss=0.4,
        best_metrics={"auroc": 0.2, "val_group_count": 1.0},
        final_metrics={"auroc": 0.3},
        checkpoint_path="/tmp/model.pt",
        metrics_path=metrics_path,
    )
    build_backend_calls = []
    layout = SimpleNamespace(root=tmp_path / "feature-bank")
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="coarse",
        modular_selection=modular_selection,
    )
    backend_config, _trainer_config = split_line_graph_hpo_config(config)

    def _build_backend(backend, **kwargs):
        build_backend_calls.append((backend, kwargs))
        return setup

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.FeatureBankLayout",
            return_value=layout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
            return_value=[],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            side_effect=lambda _layout, *, benchmark, case_ids: {
                "feature_bank_root": "/tmp/fb",
                "benchmark": benchmark,
                "case_ids": list(case_ids),
                "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
                "combined_sha256": f"{benchmark}-combined",
            },
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            return_value=stores,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ) as mock_prewarm,
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            side_effect=_build_backend,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.create_line_graph_trainer",
            return_value=SimpleNamespace(train=lambda *args, **kwargs: object()),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.save_line_graph_run",
            side_effect=_mock_save_line_graph_run_artifacts(artifacts),
        ) as mock_save,
        patch(
            "scripts.line_graph.line_graph_grid_search._write_grouped_cv_metrics_artifact",
            return_value=tmp_path / "grouped_cv_metrics.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ) as mock_refresh,
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            search_profile="coarse",
            config_idx=0,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=modular_selection,
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=2,
            prewarm_support_cache=True,
        )

    expected_feature_attention_max_batch_size = (
        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    )
    expected_backend_kwargs = {
        "alignment_input_dim": alignment_input_dim,
        "complete_dag_eval_contexts_per_batch": int(
            backend_config.get("complete_dag_eval_contexts_per_batch", 0)
        ),
        "dagformer_attention_backend": str(
            backend_config.get("dagformer_attention_backend", "quadratic")
        ),
        "dagformer_numerical_stabilizer": float(
            backend_config.get("dagformer_numerical_stabilizer", 1e-6)
        ),
        "dagformer_projection_seed": int(
            backend_config.get("dagformer_projection_seed", 0)
        ),
        "dagformer_random_feature_rank": int(
            backend_config.get("dagformer_random_feature_rank", 30)
        ),
        "dagformer_tau": backend_config.get("dagformer_tau"),
        "dirgnn_convolution": str(
            backend_config.get("dirgnn_convolution", "graphconv")
        ),
        "feature_attention_max_batch_size": expected_feature_attention_max_batch_size,
        "feature_attention_role_dim": int(
            backend_config["feature_attention_role_dim"]
        ),
        "feature_attention_num_layers": int(
            backend_config["feature_attention_num_layers"]
        ),
        "feature_attention_num_heads": int(
            backend_config["feature_attention_num_heads"]
        ),
        "dropout": float(backend_config["dropout"]),
        "feature_alignment": modular_selection.feature_alignment,
        "hidden_dim": int(backend_config["hidden_dim"]),
        "max_context_edges_per_batch": int(
            backend_config["max_context_edges_per_batch"]
        ),
        "modular_selection": modular_selection,
        "num_heads": int(backend_config["num_heads"]),
        "num_layers": int(backend_config["num_layers"]),
        "top_k": None,
        "use_bn": bool(backend_config["use_bn"]),
        "use_gumbel": bool(backend_config["use_gumbel"]),
    }

    assert payload["best_metric"] == pytest.approx(0.2)
    assert payload["alignment_input_dim"] == alignment_input_dim
    assert (
        payload["feature_attention_max_batch_size"]
        == expected_feature_attention_max_batch_size
    )
    assert payload["feature_attention_role_dim"] == int(
        backend_config["feature_attention_role_dim"]
    )
    assert payload["feature_attention_num_layers"] == int(
        backend_config["feature_attention_num_layers"]
    )
    assert payload["feature_attention_num_heads"] == int(
        backend_config["feature_attention_num_heads"]
    )
    assert payload["modular_selection"] == modular_selection.to_dict()
    assert payload["protocol"]["modular_selection"] == modular_selection.to_dict()
    assert payload["protocol"]["alignment_input_dim"] == alignment_input_dim
    assert (
        payload["protocol"]["feature_attention_max_batch_size"]
        == expected_feature_attention_max_batch_size
    )
    assert payload["protocol"]["feature_attention_role_dim"] == int(
        backend_config["feature_attention_role_dim"]
    )
    assert payload["protocol"]["feature_attention_num_layers"] == int(
        backend_config["feature_attention_num_layers"]
    )
    assert payload["protocol"]["feature_attention_num_heads"] == int(
        backend_config["feature_attention_num_heads"]
    )
    assert payload["selection_metric_contract_ok"] is True
    assert build_backend_calls == [
        ("dagformer", expected_backend_kwargs),
        ("dagformer", expected_backend_kwargs),
    ]
    mock_prewarm.assert_called_once_with(
        stores,
        splits=(LineGraphSplit.TRAIN, LineGraphSplit.VAL),
        top_k=None,
        feature_alignment_spec=setup.feature_alignment_spec,
        validation_interpbench_example_count=100,
        graph_connectivity=modular_selection.graph_connectivity,
    )
    mock_refresh.assert_called_once_with(
        output_dir=tmp_path,
        search_profile="coarse",
        backend="dagformer",
        modular_selection=modular_selection,
        expected_seeds=2,
        allow_errors=False,
        log_study_arm_name="",
        expected_config_indices=None,
    )
    result_path = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        search_profile="coarse",
        modular_selection=modular_selection,
    )
    result_payload = json.loads(
        result_path.read_text()
    )
    assert result_payload["alignment_input_dim"] == alignment_input_dim
    assert (
        result_payload["feature_attention_max_batch_size"]
        == expected_feature_attention_max_batch_size
    )
    assert result_payload["feature_attention_role_dim"] == int(
        backend_config["feature_attention_role_dim"]
    )
    assert result_payload["feature_attention_num_layers"] == int(
        backend_config["feature_attention_num_layers"]
    )
    assert result_payload["feature_attention_num_heads"] == int(
        backend_config["feature_attention_num_heads"]
    )
    assert result_payload["modular_selection"] == modular_selection.to_dict()
    assert result_payload["protocol"]["modular_selection"] == modular_selection.to_dict()
    assert (
        mock_save.call_args.kwargs["trainer_args"]["feature_attention_max_batch_size"]
        == expected_feature_attention_max_batch_size
    )
    assert mock_save.call_args.kwargs["trainer_args"]["feature_attention_role_dim"] == int(
        backend_config["feature_attention_role_dim"]
    )
    assert mock_save.call_args.kwargs["trainer_args"]["feature_attention_num_layers"] == int(
        backend_config["feature_attention_num_layers"]
    )
    assert mock_save.call_args.kwargs["trainer_args"]["feature_attention_num_heads"] == int(
        backend_config["feature_attention_num_heads"]
    )


def test_run_line_graph_grid_point_ignores_corrupt_existing_result(tmp_path):
    result_path = (
        tmp_path
        / "line_graph_hpo"
        / "dagformer"
        / "results"
        / "config_000.json"
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text("{not-json\n")
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    setup = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        case_to_leakage_group={"3": "3"},
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    train_result = object()
    metrics_path = _write_auroc_validation_history(
        tmp_path / "fold_0_metrics.json",
        [(1, 0.1), (2, 0.125), (3, 0.15), (4, 0.175), (5, 0.2)],
    )
    artifacts = SimpleNamespace(
        best_step=5,
        best_metric=0.2,
        final_loss=0.4,
        best_metrics={"auroc": 0.2, "val_group_count": 1.0},
        final_metrics={"auroc": 0.3},
        checkpoint_path="/tmp/model.pt",
        metrics_path=metrics_path,
    )
    layout = SimpleNamespace(root=tmp_path / "feature-bank")
    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.FeatureBankLayout",
            return_value=layout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
            return_value=[],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            side_effect=lambda _layout, *, benchmark, case_ids: {
                "feature_bank_root": "/tmp/fb",
                "benchmark": benchmark,
                "case_ids": list(case_ids),
                "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
                "combined_sha256": f"{benchmark}-combined",
            },
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            return_value={"3": SimpleNamespace()},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            return_value=setup,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.create_line_graph_trainer",
            return_value=SimpleNamespace(train=lambda *args, **kwargs: train_result),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.save_line_graph_run",
            side_effect=_mock_save_line_graph_run_artifacts(artifacts),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._write_grouped_cv_metrics_artifact",
            return_value=tmp_path / "grouped_cv_metrics.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ) as mock_refresh,
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            config_idx=0,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=None,
            prewarm_support_cache=True,
            profile_events=True,
            wandb_mode="disabled",
            wandb_project="proj",
            wandb_entity="",
            wandb_group="group",
            wandb_tags="",
        )

    assert payload["best_metric"] == 0.2
    mock_refresh.assert_called_once_with(
        output_dir=tmp_path,
        search_profile="full",
        backend="dagformer",
        modular_selection=default_modular_pipeline_selection(),
        expected_seeds=None,
        allow_errors=False,
        log_study_arm_name="",
        expected_config_indices=None,
    )
    assert payload["trainer_config"] == {
        "learning_rate": 1e-4,
        "weight_decay": 0.0,
        "cases_per_step": 1,
    }
    best_step = json.loads(result_path.read_text())["best_step"]
    assert best_step == 5
    assert isinstance(best_step, int)


def test_run_line_graph_grid_point_refuses_mismatched_successful_existing_result(tmp_path):
    result_path = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "config_idx": 0,
                "seed": 0,
                "best_metric": 0.1,
                "best_step": 1,
                "selection_metric_contract_ok": True,
                "protocol": {
                    "name": GROUPED_STRUCTURAL_HPO_PROTOCOL["name"],
                    "version": GROUPED_STRUCTURAL_HPO_PROTOCOL["version"],
                    "feature_bank_identity": {"combined_sha256": "stale"},
                },
                "config": {"top_k": 999},
                "fold_runs": [{"metrics_path": str(tmp_path / "missing_metrics.json")}],
                "metrics_path": str(tmp_path / "missing_grouped_metrics.json"),
            }
        )
        + "\n"
    )
    setup = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        case_to_leakage_group={"3": "3"},
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    layout = SimpleNamespace(root=tmp_path / "feature-bank")
    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.FeatureBankLayout",
            return_value=layout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            return_value={
                "feature_bank_root": "/tmp/fb",
                "benchmark": "interpbench",
                "case_ids": ["3"],
                "case_manifest_hashes": {"3": "hash-3"},
                "combined_sha256": "fresh",
            },
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            return_value={"3": SimpleNamespace()},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            return_value=setup,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
    ):
        with pytest.raises(ValueError, match="Refusing to overwrite mismatched successful HPO result"):
            run_line_graph_grid_point(
                backend="dagformer",
                feature_bank_root="/tmp/fb",
                output_dir=str(tmp_path),
                train_case_ids=["3"],
                val_case_ids=["3"],
                config_idx=0,
                seed=0,
                device="cpu",
                alignment_input_dim=None,
                modular_selection=default_modular_pipeline_selection(),
                max_steps=5,
                eval_every_steps=1,
                patience_evals=1,
                telemetry_every_steps=0,
                expected_seeds=1,
                prewarm_support_cache=True,
            )


def test_run_line_graph_grid_point_reuses_matching_result_before_expensive_setup(tmp_path):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        modular_selection=modular_selection,
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        trainval_case_ids=("3",),
        test_case_ids=("67",),
        held_out_skeleton_ids=("67",),
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    split_path = tmp_path / "split.json"
    split_payload = {"held_out_skeleton_ids": ["67"]}
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=split_path,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value=split_payload,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
            return_value=[],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            return_value=feature_bank_identity,
        ),
    ):
        protocol = build_line_graph_hpo_protocol(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            train_case_ids=["3"],
            val_case_ids=["3"],
            modular_selection=modular_selection,
            alignment_input_dim=None,
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            prewarm_support_cache=True,
            support_example_limit=4,
            validation_example_count=100,
            structural_split_spec=split_path,
        )
        result_path = line_graph_hpo_result_path(
            tmp_path,
            "dagformer",
            0,
            0,
            modular_selection=modular_selection,
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)
        existing_payload = _write_valid_seed_result_file(
            result_path,
            tmp_path=tmp_path,
            config=config,
            protocol=protocol,
            config_idx=0,
            seed=0,
            best_metric=0.7,
            best_step=5,
        )
        with (
            patch(
                "scripts.line_graph.line_graph_grid_search.select_case_stores",
            ) as mock_select,
            patch(
                "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
            ) as mock_preflight,
            patch(
                "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            ) as mock_backend,
            patch(
                "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
            ) as mock_refresh,
        ):
            payload = run_line_graph_grid_point(
                backend="dagformer",
                feature_bank_root="/tmp/fb",
                output_dir=str(tmp_path),
                train_case_ids=["3"],
                val_case_ids=["3"],
                config_idx=0,
                seed=0,
                device="cpu",
                alignment_input_dim=None,
                modular_selection=modular_selection,
                max_steps=5,
                eval_every_steps=1,
                patience_evals=1,
                telemetry_every_steps=0,
                expected_seeds=1,
                prewarm_support_cache=True,
                support_example_limit=4,
            )

    assert payload == existing_payload
    mock_select.assert_not_called()
    mock_preflight.assert_not_called()
    mock_backend.assert_not_called()
    mock_refresh.assert_called_once()


def test_run_line_graph_grid_point_clears_marker_on_error(tmp_path):
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    cv_manifest = SimpleNamespace(
        n_folds=1,
        case_to_leakage_group={"3": "3"},
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            )
        ],
        to_dict=lambda: {"n_folds": 1},
    )
    layout = SimpleNamespace(root=tmp_path / "feature-bank")
    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.FeatureBankLayout",
            return_value=layout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
            return_value=[],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            side_effect=lambda _layout, *, benchmark, case_ids: {
                "feature_bank_root": "/tmp/fb",
                "benchmark": benchmark,
                "case_ids": list(case_ids),
                "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
                "combined_sha256": f"{benchmark}-combined",
            },
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            return_value={"3": SimpleNamespace()},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            side_effect=RuntimeError("boom"),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ) as mock_refresh,
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            config_idx=0,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=None,
            prewarm_support_cache=True,
            profile_events=True,
            wandb_mode="disabled",
            wandb_project="proj",
            wandb_entity="",
            wandb_group="group",
            wandb_tags="",
        )

    assert payload["error"] == "boom"
    assert payload["error_type"] == "RuntimeError"
    assert payload["cuda_oom"] is None
    assert payload["profile_event_count"] > 0
    assert payload["last_profile_exception_event"]["phase"] == "exception"
    assert payload["last_profile_exception_event"]["tag"] == "line_graph_hpo preview_backend"
    assert payload["profile_jsonl_path"].endswith("_profiles/config_000.jsonl")
    assert json.loads((tmp_path / payload["profile_summary_path"]).read_text())[
        "event_count"
    ] == payload["profile_event_count"]
    mock_refresh.assert_called_once_with(
        output_dir=tmp_path,
        search_profile="full",
        backend="dagformer",
        modular_selection=default_modular_pipeline_selection(),
        expected_seeds=None,
        allow_errors=True,
        log_study_arm_name="",
        expected_config_indices=None,
    )
    assert not line_graph_hpo_in_progress_path(tmp_path, "dagformer", 0, 0).exists()


def test_run_line_graph_grid_point_fails_fast_on_source_checkout_drift(
    tmp_path,
):
    frozen_checkout = _source_checkout("launch")
    observed_checkout = _source_checkout("drifted")
    split_manifest = SimpleNamespace(
        n_folds=1,
        trainval_case_ids=("3",),
        test_case_ids=("67",),
        held_out_skeleton_ids=("67",),
    )
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }
    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_source_checkout_provenance",
            side_effect=[frozen_checkout, observed_checkout],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
        ) as mock_select_case_stores,
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
        ) as mock_build_backend,
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ) as mock_refresh,
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            config_idx=0,
            seed=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=None,
            prewarm_support_cache=True,
            precomputed_split_manifest=split_manifest,
            precomputed_feature_bank_identity=feature_bank_identity,
            precomputed_full_case_bank_ids=["3"],
        )

    assert payload["error_type"] == "SourceCheckoutMismatchError"
    assert "source-checkout mismatch" in payload["error"]
    assert payload["protocol"]["source_checkout"] == frozen_checkout
    assert payload["source_checkout"] == frozen_checkout
    assert payload["observed_source_checkout"] == observed_checkout
    mock_select_case_stores.assert_not_called()
    mock_build_backend.assert_not_called()
    mock_refresh.assert_called_once_with(
        output_dir=tmp_path,
        search_profile="full",
        backend="dagformer",
        modular_selection=default_modular_pipeline_selection(),
        expected_seeds=None,
        allow_errors=True,
        log_study_arm_name="",
        expected_config_indices=None,
    )
    result_payload = json.loads(
        line_graph_hpo_result_path(tmp_path, "dagformer", 0, 0).read_text()
    )
    assert result_payload["protocol"] == payload["protocol"]
    assert result_payload["observed_source_checkout"] == observed_checkout


@pytest.mark.parametrize("hpo_profile", ("screening", "full"))
def test_log_hpo_fold_task_allows_valid_shards_from_another_row(
    tmp_path,
    hpo_profile,
):
    frozen_checkout = _source_checkout("launch")
    arm_name = "feature_attention_raw_line_dagformer"
    manifest = load_log_study_manifest(hpo_profile=hpo_profile)
    arm = manifest.arm(arm_name)
    configs = enumerate_line_graph_log_hpo_configs(arm_name)
    first_config = configs[0]
    split_manifest_payload = {"n_folds": manifest.fold_count}
    split_manifest = SimpleNamespace(
        n_folds=manifest.fold_count,
        trainval_case_ids=("3", "4"),
        test_case_ids=("67", "71"),
        held_out_skeleton_ids=("67", "71"),
        to_dict=lambda: dict(split_manifest_payload),
    )
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3", "4"],
        "case_manifest_hashes": {"3": "hash-3", "4": "hash-4"},
        "combined_sha256": "combined",
    }
    split_spec_payload = {"held_out_skeleton_ids": ["67", "71"]}
    with patch(
        "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
        return_value=split_spec_payload,
    ):
        first_protocol = build_line_graph_hpo_protocol(
            backend=arm.grid,
            search_profile="full",
            feature_bank_root="/tmp/fb",
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            modular_selection=arm.modular_selection,
            alignment_input_dim=None,
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            prewarm_support_cache=True,
            split_manifest=split_manifest,
            feature_bank_identity=feature_bank_identity,
            full_case_bank_ids=["3", "4"],
            source_checkout=frozen_checkout,
            n_folds=manifest.fold_count,
        )
    first_log_study = dict(
        _log_study_protocol(
            first_config,
            hpo_profile=hpo_profile,
        )["log_study"]
    )
    first_log_study["structural_split_manifest_sha256"] = stable_json_sha256(
        split_manifest_payload
    )
    first_protocol["log_study"] = first_log_study
    first_protocol["log_study_sha256"] = stable_json_sha256(first_log_study)
    paths = get_line_graph_hpo_paths(
        tmp_path,
        arm.grid,
        modular_selection=arm.modular_selection,
    )
    for fold_index in (0, 1):
        _write_valid_fold_result_file(
            paths["fold_results_dir"]
            / f"config_000_seed0_fold{fold_index:02d}.json",
            config=first_config,
            protocol=first_protocol,
            config_idx=0,
            seed=0,
            fold_index=fold_index,
        )

    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value=split_spec_payload,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_source_checkout_provenance",
            return_value=frozen_checkout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            side_effect=RuntimeError("reached later-row training setup"),
        ) as mock_select_case_stores,
        patch(
            "config.line_graph_log_study.LoadedLogStudyManifest.validate_runtime_data_identity",
        ),
        patch(
            "config.line_graph_log_study.LoadedLogStudyManifest.validate_cv_manifest",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.aggregate_line_graph_hpo_fold_results",
            return_value={},
        ) as mock_aggregate_folds,
    ):
        payload = run_line_graph_grid_point(
            backend=arm.grid,
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            config_idx=6,
            seed=0,
            fold_index=0,
            device="cpu",
            alignment_input_dim=None,
            modular_selection=arm.modular_selection,
            max_steps=5,
            eval_every_steps=1,
            patience_evals=1,
            telemetry_every_steps=0,
            expected_seeds=1,
            prewarm_support_cache=True,
            precomputed_split_manifest=split_manifest,
            precomputed_feature_bank_identity=feature_bank_identity,
            precomputed_full_case_bank_ids=["3", "4"],
            source_checkout=frozen_checkout,
            log_study_arm_name=arm_name,
            log_hpo_profile=hpo_profile,
        )

    assert payload["error_type"] == "RuntimeError"
    assert "reached later-row training setup" in payload["error"]
    assert payload["protocol"]["source_checkout"] == frozen_checkout
    assert first_protocol["log_study"]["projection_manifest_sha256"] != (
        payload["protocol"]["log_study"]["projection_manifest_sha256"]
    )
    assert _hpo_protocol_science_identity(
        first_protocol,
        config_specific_log_study=True,
    ) == _hpo_protocol_science_identity(
        payload["protocol"],
        config_specific_log_study=True,
    )
    mock_select_case_stores.assert_called_once()
    mock_aggregate_folds.assert_called_once()


@pytest.mark.parametrize("tamper", ("source", "config", "fold"))
def test_screening_fold_result_contract_rejects_identity_tamper(tmp_path, tamper):
    arm_name = "feature_attention_raw_line_dagformer"
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    config = enumerate_line_graph_log_hpo_configs(arm_name)[0]
    protocol = _log_study_protocol(config, hpo_profile="screening")
    result_path = line_graph_hpo_fold_result_path(
        tmp_path,
        arm.grid,
        0,
        0,
        0,
        modular_selection=arm.modular_selection,
    )
    payload = _write_valid_fold_result_file(
        result_path,
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        fold_index=0,
    )
    assert line_graph_hpo_fold_result_matches_contract(
        payload,
        backend=arm.grid,
        config_idx=0,
        seed=0,
        fold_index=0,
        protocol=protocol,
        config=config,
    )

    tampered = json.loads(json.dumps(payload))
    if tamper == "source":
        tampered["protocol"]["source_checkout"]["source_tree_digest"]["sha256"] = (
            "f" * 64
        )
    elif tamper == "config":
        tampered["config"]["learning_rate"] = 0.5
    else:
        tampered["fold_index"] = 1

    assert not line_graph_hpo_fold_result_matches_contract(
        tampered,
        backend=arm.grid,
        config_idx=0,
        seed=0,
        fold_index=0,
        protocol=protocol,
        config=config,
    )


def test_run_line_graph_grid_point_cleans_up_cuda_fold_state(tmp_path):
    tracker = SimpleNamespace(
        log_metrics=lambda payload, step=None: None,
        log_summary=lambda payload: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    cv_manifest = SimpleNamespace(
        n_folds=2,
        case_to_leakage_group={"3": "3"},
        folds=[
            SimpleNamespace(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            ),
            SimpleNamespace(
                fold_index=1,
                train_case_ids=("3",),
                val_case_ids=("3",),
                val_group_ids=("3",),
                diagnostics={"n_val_leakage_groups": 1, "n_val_cases": 1},
            ),
        ],
        to_dict=lambda: {"n_folds": 2},
    )
    layout = SimpleNamespace(root=tmp_path / "feature-bank")
    preview_setup = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
    )
    fold_model_a = MagicMock()
    fold_model_b = MagicMock()
    fold_setup_a = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
        model=fold_model_a,
    )
    fold_setup_b = SimpleNamespace(
        modular_selection=default_modular_pipeline_selection(),
        top_k=4,
        feature_alignment_spec=None,
        graph_connectivity=default_modular_pipeline_selection().graph_connectivity,
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
        model=fold_model_b,
    )
    metrics_path_a = _write_auroc_validation_history(
        tmp_path / "fold_0_metrics.json",
        [(1, 1.0), (2, 0.9), (3, 0.0), (4, 0.0), (5, 0.0)],
    )
    metrics_path_b = _write_auroc_validation_history(
        tmp_path / "fold_1_metrics.json",
        [(1, 0.0), (2, 0.9), (3, 1.0), (4, 0.0), (5, 0.0)],
    )
    artifacts = [
        SimpleNamespace(
            best_step=1,
            best_metric=1.0,
            final_loss=0.4,
            best_metrics={"auroc": 1.0, "val_group_count": 1.0},
            final_metrics={"auroc": 0.0},
            checkpoint_path="/tmp/model-a.pt",
            metrics_path=metrics_path_a,
        ),
        SimpleNamespace(
            best_step=3,
            best_metric=1.0,
            final_loss=0.35,
            best_metrics={"auroc": 1.0, "val_group_count": 1.0},
            final_metrics={"auroc": 0.0},
            checkpoint_path="/tmp/model-b.pt",
            metrics_path=metrics_path_b,
        ),
    ]
    with (
        patch(
            "scripts.line_graph.line_graph_grid_search.build_run_tracker",
            return_value=tracker,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.FeatureBankLayout",
            return_value=layout,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.maintained_interpbench_structural_holdout_case_ids",
            return_value=[],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_content_identity",
            side_effect=lambda _layout, *, benchmark, case_ids: {
                "feature_bank_root": "/tmp/fb",
                "benchmark": benchmark,
                "case_ids": list(case_ids),
                "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
                "combined_sha256": f"{benchmark}-combined",
            },
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.select_case_stores",
            return_value={"3": SimpleNamespace()},
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_feature_bank_structural_program_split_manifest",
            return_value=cv_manifest,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.preflight_support_pool_contracts",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.prewarm_support_pool_caches",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.build_line_graph_backend",
            side_effect=[preview_setup, fold_setup_a, fold_setup_b],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.validate_store_metadata_compatibility",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.create_line_graph_trainer",
            side_effect=[
                SimpleNamespace(train=lambda *args, **kwargs: object()),
                SimpleNamespace(train=lambda *args, **kwargs: object()),
            ],
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.save_line_graph_run",
            side_effect=_mock_save_line_graph_run_artifacts(artifacts),
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._write_grouped_cv_metrics_artifact",
            return_value=tmp_path / "grouped_cv_metrics.json",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries",
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.gc.collect",
        ) as mock_gc_collect,
        patch(
            "scripts.line_graph.line_graph_grid_search.torch.cuda.is_available",
            return_value=True,
        ),
        patch(
            "scripts.line_graph.line_graph_grid_search.torch.cuda.empty_cache",
        ) as mock_empty_cache,
        patch(
            "scripts.line_graph.line_graph_grid_search._cuda_device_observation",
            return_value={"requested_device": "cuda"},
        ),
    ):
        payload = run_line_graph_grid_point(
            backend="dagformer",
            feature_bank_root="/tmp/fb",
            output_dir=str(tmp_path),
            train_case_ids=["3"],
            val_case_ids=["3"],
            config_idx=0,
            seed=0,
            device="cuda",
            alignment_input_dim=None,
            modular_selection=default_modular_pipeline_selection(),
            max_steps=5,
            eval_every_steps=1,
            patience_evals=10,
            telemetry_every_steps=0,
            expected_seeds=None,
            prewarm_support_cache=True,
            wandb_mode="disabled",
            wandb_project="proj",
            wandb_entity="",
            wandb_group="group",
            wandb_tags="",
        )

    assert [fold_run["best_step"] for fold_run in payload["fold_runs"]] == [1, 3]
    assert all(
        fold_run["protocol"] == payload["protocol"]
        for fold_run in payload["fold_runs"]
    )
    assert payload["best_metric"] == pytest.approx(0.9)
    assert payload["best_step"] == 2
    assert isinstance(payload["best_step"], int)
    assert payload["best_metrics"]["auroc"] == pytest.approx(0.9)
    assert payload["best_metrics"]["val_auroc"] == pytest.approx(0.9)
    assert payload["fold_terminal_diagnostics_only"] is True
    # The worker persists the path-aware SVD retained-rank identity in every
    # per-seed result payload; the surviving raw feature-attention path fixes no
    # retained rank, so the identity is explicitly rank-free.
    assert payload["svd_rank_semantics"] == "none"
    assert payload["svd_rank_value"] is None
    assert mock_gc_collect.call_count == 2
    assert mock_empty_cache.call_count == 2
    fold_model_a.to.assert_called_once_with("cpu")
    fold_model_b.to.assert_called_once_with("cpu")


def test_aggregate_line_graph_hpo_fold_results_writes_seed_result_from_fold_shards(
    tmp_path,
):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=modular_selection,
    )
    base_protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        max_steps=100,
        eval_every_steps=50,
        modular_selection=modular_selection.to_dict(),
    )
    fold_protocols: list[dict[str, object]] = []
    for fold_index, best_metric, best_step, validation_history in (
        (
            0,
            0.2,
            50,
            [(50, 0.2), (100, 0.1)],
        ),
        (
            1,
            0.4,
            100,
            [(50, 0.3), (100, 0.4)],
        ),
    ):
        protocol = json.loads(json.dumps(base_protocol))
        protocol["feature_source"] = FEATURE_SOURCE_RUNTIME
        protocol["feature_bank_identity"] = _runtime_feature_bank_identity(
            data_root=f"/tmp/worker-{fold_index}/data",
        )
        fold_protocols.append(protocol)
        fold_result_path = line_graph_hpo_fold_result_path(
            tmp_path,
            "dagformer",
            0,
            0,
            fold_index,
            modular_selection=modular_selection,
        )
        fold_result_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path = fold_result_path.parent / f"fold_{fold_index}_metrics.json"
        _write_auroc_validation_history(metrics_path, validation_history)
        fold_run = _bind_fold_metrics_artifact(
            metrics_path,
            protocol=protocol,
            fold_index=fold_index,
            train_case_ids=["3"],
            val_case_ids=["4"],
            best_step=best_step,
            best_metric=best_metric,
            best_metrics={"auroc": best_metric, "val_group_count": 1.0},
        )
        fold_run.update(
            {
                "val_group_ids": [f"group-{fold_index}"],
                "diagnostics": {
                    "n_val_leakage_groups": 1,
                    "n_val_cases": 1,
                },
                "final_metrics": {"auroc": best_metric + 0.1},
                "final_loss": 0.5 - best_metric,
                "checkpoint_path": "",
                "checkpoint_policy": "none",
                "checkpoint_saved": False,
            }
        )
        fold_result_path.write_text(
            json.dumps(
                {
                    "backend": "dagformer",
                    "search_profile": "full",
                    "config_idx": 0,
                    "seed": 0,
                    "fold_index": fold_index,
                    "config": config,
                    "backend_config": {
                        key: config[key]
                        for key in (
                            "hidden_dim",
                            "num_layers",
                            "num_heads",
                            "dropout",
                            "use_bn",
                            "use_gumbel",
                            "max_context_edges_per_batch",
                        )
                    },
                    "trainer_config": {
                        "learning_rate": config["learning_rate"],
                        "weight_decay": config["weight_decay"],
                        "cases_per_step": config["cases_per_step"],
                    },
                    "case_ids": ["3", "4"],
                    "full_case_bank_ids": ["3", "4"],
                    "train_case_ids": ["3", "4"],
                    "val_case_ids": ["3", "4"],
                    "trainval_case_ids": ["3", "4"],
                    "test_case_ids": ["67"],
                    "feature_bank_identity": dict(
                        protocol["feature_bank_identity"]
                    ),
                    "modular_selection": modular_selection.to_dict(),
                    "alignment_input_dim": None,
                    "feature_attention_max_batch_size": None,
                    "protocol": protocol,
                    "source_checkout": dict(protocol["source_checkout"]),
                    **_hpo_result_metadata(protocol),
                    "selection_metric": "auroc",
                    "selection_metric_contract_ok": True,
                    "expected_n_seeds": 1,
                    "support_example_limit": 4,
                    "n_folds": 2,
                    "cv_manifest": {"n_folds": 2},
                    "fold_run": fold_run,
                    "best_metric": best_metric,
                    "best_step": best_step,
                    "best_metrics": {"auroc": best_metric, "val_group_count": 1.0},
                    "final_metrics": {"auroc": best_metric + 0.1},
                    "final_loss": 0.5 - best_metric,
                    "checkpoint_path": "",
                    "checkpoint_policy": "none",
                    "checkpoint_saved": False,
                    "result_path": str(fold_result_path),
                    "metrics_path": str(Path(metrics_path).resolve()),
                    "resource_request": {
                        "resource_class": "regular",
                        "partition": "gpu_primary,gpu_secondary",
                        "gres": "gpu:1",
                    },
                    "gpu_observation": {
                        "name": "NVIDIA L40S",
                        "total_memory_gib": 44.0,
                    },
                    "tracking": {},
                    "structural_split_spec": "/tmp/split.json",
                    "structural_split_spec_payload": {
                        "held_out_skeleton_ids": ["67"],
                    },
                    "held_out_skeleton_ids": ["67"],
                }
            )
            + "\n",
            encoding="utf-8",
        )

    protocol = fold_protocols[0]
    payload = aggregate_line_graph_hpo_fold_results(
        backend="dagformer",
        output_dir=str(tmp_path),
        search_profile="full",
        config_idx=0,
        seed=0,
        modular_selection=modular_selection,
        expected_seeds=1,
    )

    result_path = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        modular_selection=modular_selection,
    )
    assert result_path.exists()
    assert payload["best_metric"] == pytest.approx(0.25)
    assert payload["best_step"] == 50
    assert isinstance(payload["best_step"], int)
    assert payload["best_metrics"]["auroc"] == pytest.approx(0.25)
    assert payload["best_metrics"]["val_auroc"] == pytest.approx(0.25)
    assert payload["fold_terminal_diagnostics_only"] is True
    assert payload["final_loss"] == pytest.approx(0.2)
    assert len(payload["fold_runs"]) == 2
    assert payload["failed_fold_count"] == 0
    assert payload["metrics_path"]
    # The fold-aggregated seed result carries the cross-fold-validated SVD
    # retained-rank identity; the surviving raw feature-attention path fixes no
    # retained rank, so the identity is explicitly rank-free.
    assert payload["svd_rank_semantics"] == "none"
    assert payload["svd_rank_value"] is None
    assert payload["resource_request"]["resource_class"] == "regular"
    assert payload["resource_request"]["partition"] == "gpu_primary,gpu_secondary"
    assert payload["gpu_observation"]["name"] == "NVIDIA L40S"
    assert payload["source_checkout"] == protocol["source_checkout"]
    assert payload["observed_source_checkout"] == protocol["source_checkout"]
    assert line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=protocol,
        config=config,
    )

    drifted_fold_path = line_graph_hpo_fold_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        1,
        modular_selection=modular_selection,
    )
    drifted_fold_payload = json.loads(drifted_fold_path.read_text())
    swapped_metrics_path = Path(drifted_fold_payload["fold_run"]["metrics_path"])
    swapped_metrics_payload = json.loads(swapped_metrics_path.read_text())
    swapped_metrics_payload["trainer_config"]["protocol"] = fold_protocols[0]
    swapped_metrics_path.write_text(
        json.dumps(swapped_metrics_payload) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match="does not match the requested study contract",
    ):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )
    swapped_metrics_payload["trainer_config"]["protocol"] = fold_protocols[1]
    swapped_metrics_path.write_text(
        json.dumps(swapped_metrics_payload) + "\n",
        encoding="utf-8",
    )

    drifted_fold_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 0
    drifted_fold_path.write_text(json.dumps(drifted_fold_payload) + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match="does not match the requested study contract",
    ):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )
    drifted_fold_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 1
    drifted_fold_payload["selection_metric"] = "bce"
    drifted_fold_path.write_text(
        json.dumps(drifted_fold_payload) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="selection_metric disagrees"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )

    drifted_fold_payload["selection_metric"] = "auroc"
    drifted_fold_payload["protocol"]["feature_bank_identity"][
        "combined_sha256"
    ] = "f" * 64
    metrics_path = Path(drifted_fold_payload["fold_run"]["metrics_path"])
    metrics_payload = json.loads(metrics_path.read_text())
    metrics_payload["trainer_config"]["protocol"]["feature_bank_identity"][
        "combined_sha256"
    ] = "f" * 64
    metrics_path.write_text(json.dumps(metrics_payload) + "\n", encoding="utf-8")
    drifted_fold_path.write_text(
        json.dumps(drifted_fold_payload) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different science identities"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )

    valid_digest = fold_protocols[1]["feature_bank_identity"]["combined_sha256"]
    drifted_fold_payload["protocol"]["feature_bank_identity"][
        "combined_sha256"
    ] = valid_digest
    metrics_payload["trainer_config"]["protocol"]["feature_bank_identity"][
        "combined_sha256"
    ] = valid_digest
    metrics_path.write_text(json.dumps(metrics_payload) + "\n", encoding="utf-8")
    drifted_fold_payload["source_checkout"] = _source_checkout("tampered")
    drifted_fold_path.write_text(
        json.dumps(drifted_fold_payload) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SourceCheckoutMismatchError, match="source-checkout mismatch"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )


def test_aggregate_line_graph_hpo_fold_results_rejects_duplicate_fold_identity(
    tmp_path,
):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=modular_selection,
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        max_steps=100,
        eval_every_steps=50,
        modular_selection=modular_selection.to_dict(),
    )
    for physical_fold_index in (0, 1):
        result_path = line_graph_hpo_fold_result_path(
            tmp_path,
            "dagformer",
            0,
            0,
            physical_fold_index,
            modular_selection=modular_selection,
        )
        _write_valid_fold_result_file(
            result_path,
            config=config,
            protocol=protocol,
            config_idx=0,
            seed=0,
            fold_index=0,
            best_step=50,
        )

    with pytest.raises(ValueError, match="Duplicate fold-shard"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )


def test_aggregate_line_graph_hpo_fold_results_writes_failure_table_for_failed_fold(
    tmp_path,
):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=modular_selection,
    )
    success_protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        modular_selection=modular_selection.to_dict(),
    )
    success_protocol["feature_source"] = FEATURE_SOURCE_RUNTIME
    success_protocol["feature_bank_identity"] = _runtime_feature_bank_identity(
        data_root="/tmp/success-worker/data",
    )
    failed_protocol = json.loads(json.dumps(success_protocol))
    failed_protocol["feature_bank_identity"] = _runtime_feature_bank_identity(
        data_root="/tmp/failed-worker/data",
    )
    success_path = line_graph_hpo_fold_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        0,
        modular_selection=modular_selection,
    )
    success_path.parent.mkdir(parents=True, exist_ok=True)
    _write_valid_fold_result_file(
        success_path,
        config=config,
        protocol=success_protocol,
        config_idx=0,
        seed=0,
        fold_index=0,
        best_step=int(success_protocol["eval_every_steps"]),
    )
    failed_path = line_graph_hpo_fold_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        1,
        modular_selection=modular_selection,
    )
    failed_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "search_profile": "full",
                "config_idx": 0,
                "seed": 0,
                "fold_index": 1,
                "config": config,
                "protocol": failed_protocol,
                "source_checkout": dict(failed_protocol["source_checkout"]),
                "selection_metric": failed_protocol["selection_metric"],
                "slurm": {"slurm_job_id": "456"},
                "profile_event_count": 9,
                "profile_summary": {
                    "event_count": 9,
                    "max_cuda_alloc_event": {"tag": "line_graph validate predict case=case-4"},
                },
                "error_type": "RuntimeError",
                "error": "CUDA out of memory",
                "cuda_oom": {"requested_gib": 18.31},
                "last_validation_case_event": {
                    "case_id": "case-4",
                    "phase": "exception",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    payload = aggregate_line_graph_hpo_fold_results(
        backend="dagformer",
        output_dir=str(tmp_path),
        search_profile="full",
        config_idx=0,
        seed=0,
        modular_selection=modular_selection,
        expected_seeds=1,
    )

    assert payload["error_type"] == "FailedFoldResults"
    assert payload["config_state"] == "failed"
    assert payload["missing_folds"] == []
    assert payload["successful_fold_count"] == 1
    assert payload["failed_fold_count"] == 1
    assert payload["failed_folds"][0]["path"] == str(failed_path)
    assert payload["failed_folds"][0]["last_validation_case_event"]["case_id"] == "case-4"
    assert payload["failed_folds"][0]["slurm"]["slurm_job_id"] == "456"
    assert payload["failed_folds"][0]["profile_event_count"] == 9

    failed_payload = json.loads(failed_path.read_text())
    failed_payload["protocol"]["feature_bank_identity"]["combined_sha256"] = "f" * 64
    failed_path.write_text(json.dumps(failed_payload) + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match="do not match the current grouped-CV study protocol",
    ):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )


def test_aggregate_line_graph_hpo_fold_results_preserves_all_failed_budget(
    tmp_path,
):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=modular_selection,
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        modular_selection=modular_selection.to_dict(),
    )
    for fold_index in range(2):
        failed_path = line_graph_hpo_fold_result_path(
            tmp_path,
            "dagformer",
            0,
            0,
            fold_index,
            modular_selection=modular_selection,
        )
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        failed_path.write_text(
            json.dumps(
                {
                    "backend": "dagformer",
                    "search_profile": "full",
                    "config_idx": 0,
                    "seed": 0,
                    "fold_index": fold_index,
                    "config": config,
                    "protocol": protocol,
                    "source_checkout": dict(protocol["source_checkout"]),
                    "selection_metric": protocol["selection_metric"],
                    "n_folds": 2,
                    "evaluation_max_context_edges_per_batch_requested": 2048,
                    "evaluation_max_context_edges_per_batch_effective": 2048,
                    "error_type": "RuntimeError",
                    "error": "task failed",
                }
            )
            + "\n",
            encoding="utf-8",
        )

    payload = aggregate_line_graph_hpo_fold_results(
        backend="dagformer",
        output_dir=str(tmp_path),
        search_profile="full",
        config_idx=0,
        seed=0,
        modular_selection=modular_selection,
        expected_seeds=1,
    )

    assert payload["error_type"] == "FailedFoldResults"
    assert payload["evaluation_max_context_edges_per_batch_requested"] == 2048
    assert payload["evaluation_max_context_edges_per_batch_effective"] == 2048
    assert all(
        failed["evaluation_max_context_edges_per_batch_requested"] == 2048
        and failed["evaluation_max_context_edges_per_batch_effective"] == 2048
        for failed in payload["failed_folds"]
    )


@pytest.mark.parametrize("failed_budget", [4096, None])
def test_aggregate_line_graph_hpo_fold_results_rejects_mixed_outcome_budget(
    tmp_path,
    failed_budget,
):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=modular_selection,
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        modular_selection=modular_selection.to_dict(),
    )
    success_path = line_graph_hpo_fold_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        0,
        modular_selection=modular_selection,
    )
    success_payload = _write_valid_fold_result_file(
        success_path,
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        fold_index=0,
    )
    success_payload.update(
        {
            "evaluation_max_context_edges_per_batch_requested": 2048,
            "evaluation_max_context_edges_per_batch_effective": 2048,
        }
    )
    success_path.write_text(json.dumps(success_payload) + "\n", encoding="utf-8")
    failed_path = line_graph_hpo_fold_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        1,
        modular_selection=modular_selection,
    )
    failed_payload = {
        "backend": "dagformer",
        "search_profile": "full",
        "config_idx": 0,
        "seed": 0,
        "fold_index": 1,
        "config": config,
        "protocol": protocol,
        "source_checkout": dict(protocol["source_checkout"]),
        "selection_metric": protocol["selection_metric"],
        "n_folds": 2,
        "error_type": "RuntimeError",
        "error": "task failed",
    }
    if failed_budget is not None:
        failed_payload.update(
            {
                "evaluation_max_context_edges_per_batch_requested": failed_budget,
                "evaluation_max_context_edges_per_batch_effective": failed_budget,
            }
        )
    failed_path.write_text(json.dumps(failed_payload) + "\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="different evaluation context-edge budgets",
    ):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )


def test_aggregate_line_graph_hpo_fold_results_rejects_all_failed_protocol_tamper(
    tmp_path,
):
    arm_name = "feature_attention_raw_line_dagformer"
    manifest = load_log_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    config_idx = manifest.selected_config_indices(arm.grid)[0]
    config = enumerate_line_graph_log_hpo_configs(arm_name)[config_idx]
    protocol = _log_study_protocol(config, hpo_profile="screening")
    protocol["log_study"]["projection_manifest_sha256"] = "f" * 64
    protocol["log_study_sha256"] = stable_json_sha256(protocol["log_study"])

    for fold_index in manifest.grouped_fold_indices:
        failed_path = line_graph_hpo_fold_result_path(
            tmp_path,
            arm.grid,
            config_idx,
            0,
            fold_index,
            modular_selection=arm.modular_selection,
        )
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        failed_path.write_text(
            json.dumps(
                {
                    "backend": arm.grid,
                    "search_profile": "full",
                    "config_idx": config_idx,
                    "seed": 0,
                    "fold_index": fold_index,
                    "config": config,
                    "protocol": protocol,
                    "selection_metric": protocol["selection_metric"],
                    "n_folds": manifest.fold_count,
                    "error_type": "RuntimeError",
                    "error": "task failed",
                }
            )
            + "\n",
            encoding="utf-8",
        )

    with pytest.raises(
        ValueError,
        match="projection-manifest digest disagrees",
    ):
        aggregate_line_graph_hpo_fold_results(
            backend=arm.grid,
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=config_idx,
            seed=0,
            modular_selection=arm.modular_selection,
            expected_seeds=1,
            log_study_arm_name=arm_name,
            log_hpo_profile="screening",
        )


def test_aggregate_line_graph_hpo_fold_results_refreshes_existing_seed_summary(
    tmp_path,
):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=modular_selection,
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=1,
        modular_selection=modular_selection.to_dict(),
    )
    fold_result_path = line_graph_hpo_fold_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        0,
        modular_selection=modular_selection,
    )
    _write_valid_fold_result_file(
        fold_result_path,
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        fold_index=0,
        best_step=int(protocol["eval_every_steps"]),
    )
    result_path = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        modular_selection=modular_selection,
    )
    _write_valid_seed_result_file(
        result_path,
        tmp_path=tmp_path,
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        best_metric=0.3,
        best_step=int(protocol["eval_every_steps"]),
    )

    with patch(
        "scripts.line_graph.line_graph_grid_search._refresh_line_graph_hpo_summaries"
    ) as mock_refresh:
        payload = aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )

    assert payload["best_metric"] == 0.3
    mock_refresh.assert_called_once_with(
        output_dir=tmp_path,
        search_profile="full",
        backend="dagformer",
        modular_selection=modular_selection,
        expected_seeds=1,
        log_study_arm_name="",
        expected_config_indices=None,
    )


def test_aggregate_line_graph_hpo_fold_results_rejects_stale_seed_result_protocol(
    tmp_path,
):
    modular_selection = default_modular_pipeline_selection()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=modular_selection,
    )
    expected_protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=1,
        support_example_limit=4,
        modular_selection=modular_selection.to_dict(),
    )
    stale_protocol = dict(expected_protocol)
    stale_protocol["support_example_limit"] = None
    fold_result_path = line_graph_hpo_fold_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        0,
        modular_selection=modular_selection,
    )
    fold_result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_valid_fold_result_file(
        fold_result_path,
        config=config,
        protocol=expected_protocol,
        config_idx=0,
        seed=0,
        fold_index=0,
        best_step=int(expected_protocol["eval_every_steps"]),
    )
    result_path = line_graph_hpo_result_path(
        tmp_path,
        "dagformer",
        0,
        0,
        modular_selection=modular_selection,
    )
    _write_valid_seed_result_file(
        result_path,
        tmp_path=tmp_path,
        config=config,
        protocol=stale_protocol,
        config_idx=0,
        seed=0,
        best_metric=0.3,
        best_step=int(stale_protocol["eval_every_steps"]),
    )

    with pytest.raises(ValueError, match="Refusing to overwrite mismatched successful HPO result"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
        )
