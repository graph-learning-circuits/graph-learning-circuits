from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from config.graph_learning_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_FULLY_CONNECTED_EVAL_CONTEXTS_PER_BATCH,
    LINE_GRAPH_FULLY_CONNECTED_MAX_CONTEXT_EDGES_PER_BATCH,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    STUDY_MANIFEST,
    enumerate_hpo_configs,
    line_graph_hpo_alignment_input_dim,
    require_line_graph_hpo_modular_selection,
    require_line_graph_maintained_grouped_cv_schedule,
    split_line_graph_hpo_config,
)
from config.study import (
    load_study_manifest,
)
from mi.data.feature_bank_dataset import FeatureBankSplit
from mi.data.feature_source import (
    FEATURE_SOURCE_FEATURE_BANK,
    FEATURE_SOURCE_RUNTIME,
)
from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.evaluation.structural_selection import PIPELINES, pipeline_metric
from mi.importance.dagformer_config import DAGFORMER_REMOVED_CONFIG_FIELDS
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.learned.backends.dagformer_adapter import DAGformerConfig
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    GRAPH_REPRESENTATION_LINE_DIGRAPH,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    parse_persisted_modular_pipeline_selection,
)
from mi.importance.training.graph_learner import (
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    OfficialInterpBenchValidationCallbacks,
    current_component_edge_pipeline_contract,
    current_dagformer_operator_contract,
)
from scripts.graph_learning_hpo import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
    LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC,
    _active_split_evaluation_inventory,
    _build_hpo_protocol_payload,
    _build_line_graph_backend_from_hpo_config,
    _cached_split_evaluation_inventory,
    _checked_hpo_nested_config_fields,
    _fold_group_count,
    _fold_terminal_checkpoint_records,
    _hpo_protocol_science_identity,
    _requested_hpo_configs,
    _require_current_hpo_validation_metric_spec,
    _require_grouped_structural_hpo_protocol,
    _select_grouped_cv_common_step,
    _selected_grouped_cv_case_results,
    _validate_config_bound_study_protocol,
    _validate_results_dir_hpo_protocol,
    _write_grouped_cv_metrics_artifact,
    aggregate_line_graph_hpo_fold_results,
    build_line_graph_hpo_protocol,
    get_line_graph_hpo_paths,
    line_graph_hpo_fold_result_matches_contract,
    line_graph_hpo_fold_result_path,
    line_graph_hpo_result_matches_contract,
    line_graph_hpo_result_path,
    resolve_line_graph_hpo_case_resolution,
    run_line_graph_grid_point,
    validated_candidate_row,
)

TEST_SPLIT_IDENTITY_SHA256 = "1" * 64


def _hpo_arm(backend="dagformer", modular_selection=None):
    selection = (
        _hpo_selection(backend) if modular_selection is None else modular_selection
    )
    return next(
        arm
        for arm in STUDY_MANIFEST.arms
        if arm.grid == backend and arm.modular_selection == selection
    )


def _hpo_selection(backend="dagformer"):
    name = (
        "feature_attention_raw_component_dagformer_quadratic"
        if backend == "dagformer"
        else "feature_attention_raw_line_dirgnn"
    )
    return STUDY_MANIFEST.arm(name).modular_selection


def _hpo_config(backend, config_idx, *, search_profile="full", modular_selection=None):
    assert search_profile == "full"
    return enumerate_hpo_configs(_hpo_arm(backend, modular_selection).name)[config_idx]


@pytest.fixture(autouse=True)
def _clear_inventory_cache(monkeypatch):
    monkeypatch.setattr(
        "scripts.graph_learning_hpo._active_split_evaluation_inventory",
        lambda: dict(STUDY_MANIFEST.payload["evaluation_inventory"]),
    )
    _cached_split_evaluation_inventory.cache_clear()
    yield
    _cached_split_evaluation_inventory.cache_clear()


@pytest.mark.parametrize("profile", ("smoke", "coarse"))
def test_hpo_rejects_retired_generic_profiles(profile, tmp_path):
    with pytest.raises(ValueError, match="must be 'full'"):
        get_line_graph_hpo_paths(tmp_path, "dagformer", search_profile=profile)


@pytest.mark.parametrize("arm_name", ("", "unreported_arm"))
def test_hpo_rejects_unnamed_or_undeclared_grids(arm_name):
    with pytest.raises(ValueError):
        _requested_hpo_configs(
            backend="dagformer",
            search_profile="full",
            modular_selection=_hpo_selection(),
            study_arm_name=arm_name,
        )


def test_hpo_result_validation_rejects_exhaustive_evaluation_identity():
    metric_spec = dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC)
    metric_spec["evaluation_spec_sha256"] = (
        "9fdbe694d125481b602a1c305b1fcc1ff7d3080ab4d8a6f2e047c71b5aada3aa"
    )
    with pytest.raises(ValueError, match="validation_metric_spec"):
        _require_current_hpo_validation_metric_spec(
            {"validation_metric_spec": metric_spec}, surface="HPO result"
        )


def test_hpo_result_validation_rejects_unknown_auroc_evaluation_identity() -> None:
    metric_spec = dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC)
    metric_spec["evaluation_spec_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="AUROC on InterpBench's promoted edges"):
        _require_current_hpo_validation_metric_spec(
            {"validation_metric_spec": metric_spec}, surface="test HPO result"
        )


def test_cached_hpo_folds_reject_the_previous_validation_metric(tmp_path):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer", config=config, max_steps=10, eval_every_steps=10
    )
    payload = _write_valid_fold_result_file(
        tmp_path / "fold.json",
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        fold_index=0,
    )
    payload["validation_metric_spec"]["evaluation_spec_sha256"] = (
        "9fdbe694d125481b602a1c305b1fcc1ff7d3080ab4d8a6f2e047c71b5aada3aa"
    )
    assert not line_graph_hpo_fold_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=0,
        fold_index=0,
        protocol=protocol,
        config=config,
    )


def _case_store_stub() -> SimpleNamespace:
    """Return a case store with the metadata that the validation callbacks read."""
    return SimpleNamespace(manifest=SimpleNamespace(benchmark="interpbench"))


def _split_record_fold(
    *,
    fold_index: int,
    train_case_ids: tuple[str, ...],
    val_case_ids: tuple[str, ...],
    val_group_ids: tuple[str, ...] | None = None,
) -> SimpleNamespace:
    """Build one fold of a synthetic split record."""
    resolved_val_group_ids = (
        tuple(val_case_ids) if val_group_ids is None else tuple(val_group_ids)
    )
    return SimpleNamespace(
        fold_index=fold_index,
        train_case_ids=tuple(train_case_ids),
        val_case_ids=tuple(val_case_ids),
        train_group_ids=tuple(train_case_ids),
        val_group_ids=resolved_val_group_ids,
        diagnostics={
            "n_val_leakage_groups": len(resolved_val_group_ids),
            "n_val_cases": len(val_case_ids),
        },
    )


def _split_record(
    *,
    n_folds: int = 1,
    trainval_case_ids: tuple[str, ...] = ("3",),
    test_case_ids: tuple[str, ...] = ("67", "71"),
    held_out_skeleton_ids: tuple[str, ...] = ("67",),
    folds: tuple[SimpleNamespace, ...] = (),
    case_to_leakage_group: dict[str, str] | None = None,
    split_identity_sha256: str = TEST_SPLIT_IDENTITY_SHA256,
) -> SimpleNamespace:
    """Build a synthetic split record."""
    resolved_folds = (
        folds
        if folds
        else tuple(
            _split_record_fold(
                fold_index=fold_index,
                train_case_ids=tuple(trainval_case_ids),
                val_case_ids=tuple(trainval_case_ids),
            )
            for fold_index in range(n_folds)
        )
    )
    record = SimpleNamespace(
        benchmark="interpbench",
        version=2,
        n_folds=n_folds,
        trainval_case_ids=tuple(trainval_case_ids),
        test_case_ids=tuple(test_case_ids),
        excluded_case_ids=(),
        held_out_skeleton_ids=tuple(held_out_skeleton_ids),
        case_to_leakage_group=dict(
            case_to_leakage_group
            if case_to_leakage_group is not None
            else {case_id: case_id for case_id in trainval_case_ids}
        ),
        folds=resolved_folds,
        split_identity_sha256=split_identity_sha256,
    )
    record.to_dict = lambda: {
        "benchmark": record.benchmark,
        "version": record.version,
        "n_folds": record.n_folds,
        "trainval_case_ids": list(record.trainval_case_ids),
        "test_case_ids": list(record.test_case_ids),
        "excluded_case_ids": list(record.excluded_case_ids),
        "held_out_skeleton_ids": list(record.held_out_skeleton_ids),
        "case_to_leakage_group": dict(record.case_to_leakage_group),
        "folds": [
            {
                "fold_index": fold.fold_index,
                "train_case_ids": list(fold.train_case_ids),
                "val_case_ids": list(fold.val_case_ids),
                "train_group_ids": list(fold.train_group_ids),
                "val_group_ids": list(fold.val_group_ids),
                "diagnostics": dict(fold.diagnostics),
            }
            for fold in record.folds
        ],
        "split_identity_sha256": record.split_identity_sha256,
    }
    return record


def _patch_split_record(monkeypatch, record: SimpleNamespace) -> None:
    """Make the split record loader and validator return a synthetic record."""
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.load_structural_program_split_record",
        lambda: record,
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.validate_structural_program_split_record",
        lambda _record: record,
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo._split_evaluation_inventory",
        lambda _manifest, _record: dict(STUDY_MANIFEST.payload["evaluation_inventory"]),
    )


def _write_validation_history(path: Path, history: list[dict[str, object]]) -> str:
    path.write_text(
        json.dumps({"validation_history": history}) + "\n", encoding="utf-8"
    )
    return str(path)


def _write_official_validation_history(
    path: Path, values: list[tuple[object, float]], *, val_group_count: object = 1.0
) -> str:
    """Write validation history entries that report only the selection metric."""
    return _write_validation_history(
        path,
        [
            {
                "step": step,
                "metrics": {
                    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: value,
                    "val_group_count": val_group_count,
                },
            }
            for step, value in values
        ],
    )


def _grouped_protocol(
    *,
    backend: str,
    config: dict[str, object],
    case_ids: list[str] | tuple[str, ...] = ("3", "4"),
    search_profile: str = "full",
    selection_metric: str = OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    n_folds: int = 1,
    max_steps: int = 1000,
    eval_every_steps: int = 50,
    patience_evals: int = 10,
    early_stopping_min_delta: float = 0.0,
    prewarm_support_cache: bool = False,
    support_example_limit: int | None = 4,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
    modular_selection: dict[str, object] | None = None,
) -> dict[str, object]:
    resolved_case_ids = list(case_ids)
    while len(resolved_case_ids) < n_folds:
        resolved_case_ids.append(f"fixture_cv_case_{len(resolved_case_ids)}")
    selection_payload = (
        _hpo_selection().to_dict()
        if modular_selection is None and backend == "dagformer"
        else _hpo_selection(backend).to_dict()
        if modular_selection is None
        else modular_selection
    )
    selection = parse_persisted_modular_pipeline_selection(
        selection_payload if isinstance(selection_payload, dict) else None
    )
    if (
        selection is not None
        and selection.feature_alignment == FEATURE_ALIGNMENT_FEATURE_ATTENTION
    ):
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
    protocol = {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "backend": backend,
        "search_profile": search_profile,
        "feature_bank_root": "/tmp/fb",
        "case_ids": list(resolved_case_ids),
        "full_case_bank_ids": list(resolved_case_ids),
        "test_case_ids": ["67", "71"],
        "split_identity_sha256": TEST_SPLIT_IDENTITY_SHA256,
        "selection_metric": selection_metric,
        "n_folds": n_folds,
        "graph_connectivity": None
        if selection is None
        else selection.graph_connectivity,
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "is_graph_agnostic_control": None
        if selection is None
        else selection.is_graph_agnostic_control,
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
        "feature_attention_contract": feature_attention_contract,
        "feature_attention_max_batch_size": feature_attention_max_batch_size,
        "feature_attention_role_dim": feature_attention_role_dim,
        "feature_attention_num_layers": feature_attention_num_layers,
        "feature_attention_num_heads": feature_attention_num_heads,
    }
    if "study_arm_name" in config:
        arm = STUDY_MANIFEST.arm(str(config["study_arm_name"]))
        protocol["study"] = {
            "manifest_id": STUDY_MANIFEST.manifest_id,
            "arm_name": arm.name,
            "operator_contract": STUDY_MANIFEST.operator_contract(arm),
            "evaluation_inventory": _active_split_evaluation_inventory(),
            "hpo_seed": 0,
            "grouped_fold_indices": list(STUDY_MANIFEST.grouped_fold_indices),
            "selected_step_field": "selected_common_step",
        }
    return protocol


def _study_protocol(
    config: dict[str, object], *, hpo_profile: str | None = None
) -> dict[str, object]:
    manifest = load_study_manifest(hpo_profile=hpo_profile)
    arm = manifest.arm(str(config["study_arm_name"]))
    protocol = _grouped_protocol(
        backend=arm.grid,
        config=config,
        modular_selection=arm.modular_selection.to_dict(),
        n_folds=manifest.fold_count,
        max_steps=50,
        eval_every_steps=50,
    )
    protocol["study"] = {
        "manifest_id": manifest.manifest_id,
        "arm_name": arm.name,
        "operator_contract": manifest.operator_contract(arm),
        "evaluation_inventory": _active_split_evaluation_inventory(),
        "hpo_seed": 0,
        "grouped_fold_indices": list(manifest.grouped_fold_indices),
        "selected_step_field": "selected_common_step",
    }
    alignment_input_dim = config.get("alignment_input_dim")
    if alignment_input_dim is not None:
        protocol["alignment_input_dim"] = alignment_input_dim
    return protocol


def _hpo_result_metadata(protocol: dict[str, object]) -> dict[str, object]:
    selection = parse_persisted_modular_pipeline_selection(
        dict(protocol["modular_selection"])
    )
    assert selection is not None
    metadata = {
        "modular_selection": dict(protocol["modular_selection"]),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: current_component_edge_pipeline_contract(
            selection,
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
    checkpoint_path: str | Path | None = None,
) -> dict[str, object]:
    path = Path(metrics_path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    resolved_train_case_ids = list(train_case_ids)
    resolved_val_case_ids = list(val_case_ids)
    resolved_best_step = int(protocol["max_steps"])
    resolved_best_metric = float(best_metric)
    resolved_best_metrics = (
        {
            str(protocol["selection_metric"]): resolved_best_metric,
            "val_group_count": float(val_group_count),
        }
        if best_metrics is None
        else dict(best_metrics)
    )
    resolved_checkpoint_path = (
        path.with_name(f"{path.stem}_best.pt")
        if checkpoint_path is None
        else Path(checkpoint_path).resolve()
    )
    resolved_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_checkpoint_path.write_bytes(
        f"checkpoint-{config_idx}-{seed}-{fold_index}".encode()
    )
    validation_history = payload.get("validation_history")
    if isinstance(validation_history, list):
        for row in validation_history:
            if not isinstance(row, dict):
                continue
            metrics = row.get("metrics")
            selected_value = (
                metrics.get(str(protocol["selection_metric"]))
                if isinstance(metrics, dict)
                else None
            )
            if selected_value is not None:
                metrics.update(
                    {
                        pipeline_metric(*pipeline): float(selected_value)
                        for pipeline in PIPELINES
                    }
                )
            if "case_metrics" not in row and selected_value is not None:
                row["case_metrics"] = {
                    case_id: {str(protocol["selection_metric"]): float(selected_value)}
                    for case_id in resolved_val_case_ids
                }
            if "case_group_ids" not in row:
                row["case_group_ids"] = {
                    case_id: f"group-{case_id}" for case_id in resolved_val_case_ids
                }
    if isinstance(validation_history, list):
        for row in validation_history:
            for metrics in row.get("case_metrics", {}).values():
                value = metrics.get(str(protocol["selection_metric"]))
                if value is not None:
                    metrics.update(
                        {
                            pipeline_metric(*pipeline): float(value)
                            for pipeline in PIPELINES
                        }
                    )
    terminal_row = next(
        (row for row in validation_history if row["step"] == resolved_best_step), None
    )
    terminal_value = (
        terminal_row["metrics"].get(str(protocol["selection_metric"]))
        if terminal_row is not None
        else None
    )
    if isinstance(terminal_value, (int, float)) and math.isfinite(terminal_value):
        resolved_best_metric = float(terminal_value)
    resolved_best_metrics[str(protocol["selection_metric"])] = resolved_best_metric
    resolved_best_metrics.update(
        {pipeline_metric(*pipeline): resolved_best_metric for pipeline in PIPELINES}
    )
    best_case_metrics = {
        case_id: {str(protocol["selection_metric"]): resolved_best_metric}
        for case_id in resolved_val_case_ids
    }
    validation_case_group_ids = {
        case_id: f"group-{case_id}" for case_id in resolved_val_case_ids
    }
    if terminal_row is not None:
        best_case_metrics = terminal_row["case_metrics"]
        validation_case_group_ids = terminal_row["case_group_ids"]
    selection = parse_persisted_modular_pipeline_selection(
        dict(protocol["modular_selection"])
    )
    assert selection is not None
    component_edge_pipeline_contract = current_component_edge_pipeline_contract(
        selection,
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
        "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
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
            "best_case_metrics": best_case_metrics,
            "validation_case_group_ids": validation_case_group_ids,
            "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
            "checkpoint_path": str(resolved_checkpoint_path),
            "checkpoint_policy": "terminal",
            "checkpoint_saved": True,
        }
    )
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    terminal_checkpoint = {
        "fold_index": fold_index,
        "path": str(resolved_checkpoint_path),
        "output_relative_path": resolved_checkpoint_path.name,
        "terminal_step": resolved_best_step,
        "terminal_metric": resolved_best_metric,
    }
    return {
        "fold_index": fold_index,
        "train_case_ids": resolved_train_case_ids,
        "val_case_ids": resolved_val_case_ids,
        "protocol": dict(protocol),
        "diagnostics": {"n_val_leakage_groups": val_group_count},
        "best_step": resolved_best_step,
        "best_metric": resolved_best_metric,
        "best_metrics": resolved_best_metrics,
        "best_case_metrics": best_case_metrics,
        "validation_case_group_ids": validation_case_group_ids,
        "final_loss": float(payload.get("final_loss", 0.0)),
        "final_metrics": dict(payload.get("final_metrics", {})),
        "metrics_path": str(path),
        "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
        "checkpoint_path": str(resolved_checkpoint_path),
        "checkpoint_policy": "terminal",
        "checkpoint_saved": True,
        "terminal_checkpoint": terminal_checkpoint,
    }


def _fold_result_mirror_fields(fold_run: dict[str, object]) -> dict[str, object]:
    """Return the fold fields repeated at the top level of a fold result."""
    return {
        "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
        "metrics_path": fold_run["metrics_path"],
        "best_step": fold_run["best_step"],
        "best_metric": fold_run["best_metric"],
        "best_metrics": dict(fold_run["best_metrics"]),
        "best_case_metrics": dict(fold_run["best_case_metrics"]),
        "validation_case_group_ids": dict(fold_run["validation_case_group_ids"]),
        "checkpoint_path": fold_run["checkpoint_path"],
        "checkpoint_policy": fold_run["checkpoint_policy"],
        "checkpoint_saved": fold_run["checkpoint_saved"],
        "terminal_checkpoint": dict(fold_run["terminal_checkpoint"]),
    }


def _mock_save_line_graph_run_artifacts(artifacts: object | list[object]):
    artifact_iterator = iter(artifacts if isinstance(artifacts, list) else [artifacts])

    def _save(_output_dir, *, case_ids, trainer_args, **_kwargs):
        artifact = next(artifact_iterator)
        output_dir = Path(_output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        val_case_ids = [str(case_id) for case_id in trainer_args["val_case_ids"]]
        val_group_ids = [str(group_id) for group_id in trainer_args["val_group_ids"]]
        assert len(val_case_ids) == len(val_group_ids)
        case_group_ids = dict(zip(val_case_ids, val_group_ids, strict=True))
        metrics_path = Path(artifact.metrics_path).resolve()
        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        for row in metrics_payload["validation_history"]:
            auroc = float(row["metrics"][OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC])
            row["case_metrics"] = {
                case_id: {OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: auroc}
                for case_id in val_case_ids
            }
            row["case_group_ids"] = dict(case_group_ids)
        metrics_path.write_text(json.dumps(metrics_payload) + "\n", encoding="utf-8")
        checkpoint_path = output_dir / "terminal_checkpoint.pt"
        bound = _bind_fold_metrics_artifact(
            metrics_path,
            protocol=dict(trainer_args["protocol"]),
            config_idx=int(trainer_args["config_idx"]),
            seed=int(trainer_args["seed"]),
            fold_index=int(trainer_args["fold_index"]),
            train_case_ids=list(case_ids),
            val_case_ids=val_case_ids,
            val_group_count=float(artifact.best_metrics["val_group_count"]),
            best_step=int(trainer_args["max_steps"]),
            best_metric=float(artifact.best_metric),
            best_metrics=dict(artifact.best_metrics),
            checkpoint_path=checkpoint_path,
        )
        artifact.best_step = bound["best_step"]
        artifact.best_metric = bound["best_metric"]
        artifact.best_metrics = bound["best_metrics"]
        artifact.checkpoint_path = str(checkpoint_path)
        artifact.checkpoint_policy = "terminal"
        artifact.checkpoint_saved = True
        artifact.best_case_metrics = bound["best_case_metrics"]
        final_auroc = float(
            artifact.final_metrics.get(
                OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC, artifact.best_metric
            )
        )
        artifact.final_case_metrics = {
            case_id: {OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: final_auroc}
            for case_id in val_case_ids
        }
        artifact.validation_case_group_ids = dict(case_group_ids)
        artifact.peak_alloc_gib_max = 0.0
        artifact.peak_reserved_gib_max = 0.0
        return artifact

    return _save


def _selection_test_protocol(
    *, n_folds: int, max_steps: int, eval_every_steps: int, patience_evals: int
) -> dict[str, object]:
    return _grouped_protocol(
        backend="dagformer",
        config=_hpo_config("dagformer", 0),
        n_folds=n_folds,
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
    )


def test_grouped_cv_reporting_selects_every_case_and_fold_terminal_checkpoint(
    tmp_path: Path,
) -> None:
    fold_runs: list[dict[str, object]] = []
    expected_case_ids = ["3", "4", "atb_138", "atb_139", "atb_140"]
    protocol = _grouped_protocol(
        backend="dagformer",
        config=_hpo_config("dagformer", 0),
        case_ids=expected_case_ids,
        n_folds=5,
        max_steps=50,
        eval_every_steps=50,
        patience_evals=1,
    )
    for fold_index, case_id in enumerate(expected_case_ids):
        metrics_path = tmp_path / f"fold_{fold_index}_metrics.json"
        metrics_path.write_text(
            json.dumps(
                {
                    "validation_history": [
                        {
                            "step": 50,
                            "metrics": {
                                OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.5
                                + fold_index / 10.0
                            },
                            "case_metrics": {
                                case_id: {
                                    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.5
                                    + fold_index / 10.0,
                                    "val_bce": 0.4,
                                }
                            },
                            "case_group_ids": {case_id: f"group-{fold_index}"},
                        }
                    ]
                }
            )
            + "\n",
            encoding="utf-8",
        )
        checkpoint_path = tmp_path / f"fold_{fold_index}.pt"
        checkpoint_path.write_bytes(f"checkpoint-{fold_index}".encode())
        fold_runs.append(
            _bind_fold_metrics_artifact(
                metrics_path,
                protocol=protocol,
                fold_index=fold_index,
                train_case_ids=[
                    other for other in expected_case_ids if other != case_id
                ],
                val_case_ids=[case_id],
                best_step=50,
                best_metric=0.5 + fold_index / 10.0,
                checkpoint_path=checkpoint_path,
            )
        )
    case_results = _selected_grouped_cv_case_results(
        fold_runs,
        selected_step=50,
        selected_pipeline=PIPELINES[0],
        expected_case_ids=expected_case_ids,
        selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=protocol,
    )
    checkpoints = _fold_terminal_checkpoint_records(fold_runs)
    assert (
        LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC["integration"]
        == "MIB_trapezoid_normalized_by_final_fpr_no_added_endpoints"
    )
    assert [record["case_id"] for record in case_results] == expected_case_ids
    assert [record["fold_index"] for record in case_results] == list(range(5))
    assert [record["fold_index"] for record in checkpoints] == list(range(5))


def test_grouped_cv_reporting_rejects_fold_without_per_case_metrics(
    tmp_path: Path,
) -> None:
    metrics_path = tmp_path / "fold_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "validation_history": [
                    {
                        "step": 50,
                        "metrics": {OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.5},
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=50, eval_every_steps=50, patience_evals=1
    )
    fold_run = _bind_fold_metrics_artifact(
        metrics_path,
        protocol=protocol,
        val_case_ids=["3"],
        train_case_ids=["3"],
        best_step=50,
        best_metric=0.5,
    )
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics_payload["validation_history"][0].pop("case_metrics")
    metrics_payload["validation_history"][0].pop("case_group_ids")
    metrics_path.write_text(json.dumps(metrics_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="every validation case"):
        _selected_grouped_cv_case_results(
            [fold_run],
            selected_step=50,
            selected_pipeline=PIPELINES[0],
            expected_case_ids=["3"],
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            backend="dagformer",
            config_idx=0,
            seed=0,
            protocol=protocol,
        )


@pytest.mark.parametrize("metrics", [{}, {"val_bce": 0.4}])
def test_grouped_cv_reporting_rejects_case_without_selected_metric(
    tmp_path: Path, metrics: dict[str, float]
) -> None:
    metrics_path = tmp_path / "fold_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "validation_history": [
                    {
                        "step": 50,
                        "metrics": {"auroc": 0.5},
                        "case_metrics": {"3": metrics},
                        "case_group_ids": {"3": "group-3"},
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=50, eval_every_steps=50, patience_evals=1
    )
    fold_run = _bind_fold_metrics_artifact(
        metrics_path,
        protocol=protocol,
        val_case_ids=["3"],
        train_case_ids=["3"],
        best_step=50,
        best_metric=0.5,
    )
    with pytest.raises(ValueError, match="requires finite"):
        _selected_grouped_cv_case_results(
            [fold_run],
            selected_step=50,
            selected_pipeline=PIPELINES[0],
            expected_case_ids=["3"],
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            backend="dagformer",
            config_idx=0,
            seed=0,
            protocol=protocol,
        )


def test_grouped_cv_reporting_rejects_fold_without_terminal_checkpoint() -> None:
    with pytest.raises(ValueError, match="for every fold"):
        _fold_terminal_checkpoint_records([{"fold_index": 0}])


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
    observed_steps = scheduled_steps
    history = [
        (
            step,
            best_metric
            if step == selected_step
            else best_metric - 0.001 * (selected_position - position)
            if position < selected_position
            else best_metric - 0.1,
        )
        for position, step in enumerate(observed_steps)
    ]
    n_folds = int(protocol["n_folds"])
    selected_metrics = {
        OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: best_metric,
        "val_group_count": float(n_folds),
        **{pipeline_metric(*pipeline): best_metric for pipeline in PIPELINES},
    }
    fold_runs = []
    case_ids = [str(case_id) for case_id in protocol["case_ids"]]
    val_case_ids_by_fold = [case_ids[index::n_folds] for index in range(n_folds)]
    if any(not fold_case_ids for fold_case_ids in val_case_ids_by_fold):
        raise AssertionError(
            "The grouped cross-validation fixture requires at least one case per fold."
        )
    for fold_index in range(n_folds):
        val_case_ids = val_case_ids_by_fold[fold_index]
        val_case_set = set(val_case_ids)
        train_case_ids = [
            case_id for case_id in case_ids if case_id not in val_case_set
        ]
        if not train_case_ids:
            train_case_ids = list(case_ids)
        fold_metrics_path = _write_official_validation_history(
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
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
            best_step=max_steps,
            best_metric=best_metric,
            best_metrics={
                OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: best_metric,
                "val_group_count": 1.0,
            },
        )
        fold_runs.append(fold_run)
    validation_case_results = _selected_grouped_cv_case_results(
        fold_runs,
        selected_step=selected_step,
        selected_pipeline=PIPELINES[0],
        expected_case_ids=case_ids,
        selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        backend=str(protocol["backend"]),
        config_idx=config_idx,
        seed=seed,
        protocol=protocol,
    )
    fold_terminal_checkpoints = _fold_terminal_checkpoint_records(fold_runs)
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
            "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
        },
        protocol=protocol,
        validation_case_results=validation_case_results,
        fold_terminal_checkpoints=fold_terminal_checkpoints,
    )
    modular_selection = parse_persisted_modular_pipeline_selection(
        dict(protocol["modular_selection"])
    )
    assert modular_selection is not None
    full_case_bank_ids = [
        str(bank_case_id)
        for bank_case_id in protocol.get("full_case_bank_ids", case_ids)
    ]
    return {
        "backend": str(protocol["backend"]),
        "config_idx": config_idx,
        "seed": seed,
        "n_folds": n_folds,
        "case_ids": list(case_ids),
        "trainval_case_ids": list(case_ids),
        "full_case_bank_ids": full_case_bank_ids,
        "best_metric": best_metric,
        "best_step": selected_step,
        "best_metrics": selected_metrics,
        "selected_score_transform": "identity",
        "selected_sampler": "top_k",
        "selection_metric": str(protocol["selection_metric"]),
        "selection_metric_contract_ok": True,
        "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
        "validation_case_results": validation_case_results,
        "fold_terminal_checkpoints": fold_terminal_checkpoints,
        "protocol": protocol,
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: current_component_edge_pipeline_contract(
            modular_selection,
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
    selected_step = scheduled_steps[0] if best_step is None else best_step
    selected_position = scheduled_steps.index(selected_step)
    observed_steps = scheduled_steps
    (result_path.parent / "metrics").mkdir(parents=True, exist_ok=True)
    metrics_path = _write_official_validation_history(
        result_path.parent / "metrics" / f"{result_path.stem}_metrics.json",
        [
            (
                step,
                best_metric
                if step == selected_step
                else best_metric - 0.001 * (selected_position - position)
                if position < selected_position
                else best_metric - 0.1,
            )
            for position, step in enumerate(observed_steps)
        ],
    )
    metrics_payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    for row in metrics_payload["validation_history"]:
        row["case_metrics"] = {
            str(case_id): {
                OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: row["metrics"][
                    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
                ]
            }
            for case_id in val_case_ids
        }
        row["case_group_ids"] = {
            str(case_id): f"group-{case_id}" for case_id in val_case_ids
        }
    Path(metrics_path).write_text(json.dumps(metrics_payload) + "\n", encoding="utf-8")
    checkpoint_path = result_path.parent / "metrics" / f"{result_path.stem}_best.pt"
    checkpoint_path.write_bytes(f"checkpoint-{config_idx}-{seed}-{fold_index}".encode())
    fold_run = _bind_fold_metrics_artifact(
        metrics_path,
        protocol=protocol,
        config_idx=config_idx,
        seed=seed,
        fold_index=fold_index,
        train_case_ids=train_case_ids,
        val_case_ids=val_case_ids,
        best_step=max_steps,
        best_metric=best_metric,
        best_metrics={
            OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: best_metric,
            "val_group_count": 1.0,
        },
        checkpoint_path=checkpoint_path,
    )
    fold_run.update(
        {
            "final_metrics": {OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: best_metric},
            "final_loss": 0.0,
        }
    )
    payload = {
        "backend": str(protocol["backend"]),
        "search_profile": str(protocol["search_profile"]),
        "config_idx": config_idx,
        "seed": seed,
        "fold_index": fold_index,
        "config": config,
        "protocol": protocol,
        **_hpo_result_metadata(protocol),
        "selection_metric": str(protocol["selection_metric"]),
        "selection_metric_contract_ok": True,
        "n_folds": int(protocol["n_folds"]),
        "fold_run": fold_run,
        **_fold_result_mirror_fields(fold_run),
        "final_metrics": fold_run["final_metrics"],
        "final_loss": fold_run["final_loss"],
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
    resolved_config = _hpo_config(backend, config_idx) if config is None else config
    resolved_protocol = (
        _grouped_protocol(
            backend=backend, config=resolved_config, support_example_limit=4
        )
        if protocol is None
        else protocol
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
        "protocol": resolved_protocol,
        "svd_rank_semantics": "none",
        "svd_rank_value": None,
        **_hpo_result_metadata(resolved_protocol),
    }


def _feature_attention_selection(
    *,
    feature_creation: str,
    graph_representation: str = GRAPH_REPRESENTATION_LINE_DIGRAPH,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=graph_representation,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )


@pytest.mark.parametrize(
    ("arm_name", "operator_identity", "branch_type"),
    (
        ("feature_attention_raw_line_dirgnn_gcn", "pyg_dirgnn_gcnconv", GCNConv),
        ("feature_attention_raw_line_dirgnn_sage", "pyg_dirgnn_sageconv", SAGEConv),
        ("feature_attention_raw_line_dirgnn_gat", "pyg_dirgnn_gatconv", GATConv),
    ),
)
def test_study_dirgnn_backend_builder_realizes_exact_operator(
    arm_name, operator_identity, branch_type
):
    manifest = load_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    backend_config = enumerate_hpo_configs(arm_name)[12]
    setup = _build_line_graph_backend_from_hpo_config(
        backend=GRAPH_LEARNING_DIRGNN,
        backend_config=backend_config,
        modular_selection=arm.modular_selection,
        resolved_alignment_input_dim=int(backend_config["alignment_input_dim"]),
        feature_attention_max_batch_size=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
        feature_attention_role_dim=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
        feature_attention_num_layers=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
        feature_attention_num_heads=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    )
    graph_learner = setup.model.graph_learner
    assert setup.dirgnn_operator_contract is not None
    assert setup.dirgnn_operator_contract["operator_identity"] == operator_identity
    if arm.modular_selection.graph_representation == GRAPH_REPRESENTATION_LINE_DIGRAPH:
        operators = (graph_learner.layers[0].message_passing,)
    else:
        operators = tuple(graph_learner.layers[0].message_passing.relation_convs)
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
def test_study_dirgnn_backend_builder_rejects_graphconv_contamination(arm_name):
    manifest = load_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    backend_config = enumerate_hpo_configs(arm.name)[12]
    backend_config["dirgnn_convolution"] = "graphconv"
    with pytest.raises(ValueError, match="does not match the operator settings"):
        _build_line_graph_backend_from_hpo_config(
            backend=GRAPH_LEARNING_DIRGNN,
            backend_config=backend_config,
            modular_selection=arm.modular_selection,
            resolved_alignment_input_dim=int(backend_config["alignment_input_dim"]),
            feature_attention_max_batch_size=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
            feature_attention_role_dim=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
            feature_attention_num_layers=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
            feature_attention_num_heads=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
        )


def test_fully_connected_backend_builder_forwards_eval_context_cap():
    fully_connected_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )
    sentinel = object()
    with patch(
        "scripts.graph_learning_hpo.build_line_graph_backend", return_value=sentinel
    ) as mock_build:
        result = _build_line_graph_backend_from_hpo_config(
            backend=GRAPH_LEARNING_DAGFORMER,
            backend_config={
                "hidden_dim": 64,
                "num_layers": 2,
                "num_heads": 4,
                "dropout": 0.0,
                "use_bn": True,
                "max_context_edges_per_batch": LINE_GRAPH_FULLY_CONNECTED_MAX_CONTEXT_EDGES_PER_BATCH,
                "fully_connected_eval_contexts_per_batch": LINE_GRAPH_FULLY_CONNECTED_EVAL_CONTEXTS_PER_BATCH,
            },
            modular_selection=fully_connected_selection,
            resolved_alignment_input_dim=line_graph_hpo_alignment_input_dim(
                fully_connected_selection
            ),
            feature_attention_max_batch_size=None,
            feature_attention_role_dim=None,
            feature_attention_num_layers=None,
            feature_attention_num_heads=None,
        )
    assert result is sentinel
    assert (
        mock_build.call_args.kwargs["fully_connected_eval_contexts_per_batch"]
        == LINE_GRAPH_FULLY_CONNECTED_EVAL_CONTEXTS_PER_BATCH
    )


def test_line_graph_hpo_config_rejects_invalid_modular_tuple():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment="top_k_truncation",
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    with pytest.raises(ValueError, match="not executable"):
        require_line_graph_hpo_modular_selection(modular_selection)


def test_split_line_graph_hpo_config_separates_backend_and_trainer_keys():
    config = _hpo_config("dagformer", 0)
    backend_config, trainer_config = split_line_graph_hpo_config(config)
    assert set(trainer_config) == {
        "learning_rate",
        "weight_decay",
        "cases_per_step",
        "training_qkv_targets",
    }
    assert "learning_rate" not in backend_config
    assert "weight_decay" not in backend_config
    assert "cases_per_step" not in backend_config
    assert "backend" not in backend_config
    assert "backend" not in trainer_config
    assert "top_k" not in backend_config
    assert "alignment_input_dim" in backend_config


def test_resolve_line_graph_hpo_case_resolution_feature_bank_uses_split_record(
    monkeypatch, tmp_path
):
    captured: dict[str, object] = {}
    split_record = _split_record(n_folds=5, trainval_case_ids=("3",))

    def _fake_resolve_case_ids(_layout, **kwargs):
        captured["resolve_kwargs"] = kwargs
        return ["3"]

    _patch_split_record(monkeypatch, split_record)
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.resolve_maintained_interpbench_case_ids",
        _fake_resolve_case_ids,
    )
    resolution = resolve_line_graph_hpo_case_resolution(
        tmp_path / "feature_bank",
        feature_source=FEATURE_SOURCE_FEATURE_BANK,
        require_curated_additional_tracrbench=True,
        n_folds=5,
    )
    assert resolution.train_case_ids == ["3"]
    assert resolution.val_case_ids == ["3"]
    assert resolution.full_case_bank_ids == ["3"]
    assert resolution.split_manifest is split_record
    assert captured["resolve_kwargs"] == {
        "raw_case_ids": "",
        "purpose": "train",
        "require_curated_atb": True,
    }


def test_resolve_line_graph_hpo_case_resolution_rejects_fold_count_drift(
    monkeypatch, tmp_path
):
    _patch_split_record(monkeypatch, _split_record(n_folds=5, trainval_case_ids=("3",)))
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.resolve_maintained_interpbench_case_ids",
        lambda _layout, **_kwargs: ["3"],
    )
    with pytest.raises(ValueError, match="fold count"):
        resolve_line_graph_hpo_case_resolution(
            tmp_path / "feature_bank",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            n_folds=3,
        )


def test_resolve_line_graph_hpo_case_resolution_rejects_distinct_explicit_val_bank(
    tmp_path,
):
    with pytest.raises(ValueError, match="takes its cases from the split record"):
        resolve_line_graph_hpo_case_resolution(
            tmp_path, train_case_ids=["3"], val_case_ids=["7"]
        )


def test_resolve_line_graph_hpo_case_resolution_rejects_explicit_grouped_cv_override(
    tmp_path,
):
    with pytest.raises(ValueError, match="takes its cases from the split record"):
        resolve_line_graph_hpo_case_resolution(
            tmp_path,
            train_case_ids=["67", "71"],
            val_case_ids=["67", "71"],
            require_curated_additional_tracrbench=True,
        )


def test_maintained_grouped_cv_stopping_defaults_are_exact():
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS == 1000
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS == 100
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS == 5
    assert LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA == 0.0


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"max_steps": 0}, "max_steps", id="max-steps"),
        pytest.param({"max_steps": True}, "max_steps", id="boolean-max-steps"),
        pytest.param({"max_steps": 1.5}, "max_steps", id="fractional-max-steps"),
        pytest.param({"eval_every_steps": 0}, "eval_every_steps", id="cadence"),
        pytest.param(
            {"eval_every_steps": False}, "eval_every_steps", id="boolean-cadence"
        ),
        pytest.param(
            {"eval_every_steps": 1.5}, "eval_every_steps", id="fractional-cadence"
        ),
        pytest.param({"patience_evals": 0}, "patience_evals", id="patience"),
        pytest.param({"patience_evals": True}, "patience_evals", id="boolean-patience"),
        pytest.param(
            {"patience_evals": 1.5}, "patience_evals", id="fractional-patience"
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
            **schedule, surface="test schedule"
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("version", 11, id="stale-version"),
        pytest.param("version", 12.0, id="floating-version"),
        pytest.param(
            "duration_selection_tie_break", "latest_common_step", id="wrong-tie-break"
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
        pytest.param("early_stopping_min_delta", "0.0", id="string-min-delta"),
        pytest.param(
            "early_stopping_min_delta", float("inf"), id="nonfinite-min-delta"
        ),
    ],
)
def test_grouped_structural_hpo_protocol_rejects_literal_contract_corruption(
    field_name, invalid_value
):
    protocol = _grouped_protocol(
        backend="dagformer", config=_hpo_config("dagformer", 0)
    )
    protocol[field_name] = invalid_value
    with pytest.raises(ValueError):
        _require_grouped_structural_hpo_protocol(
            protocol, surface="test grouped-CV protocol"
        )


def test_grouped_structural_hpo_protocol_rejects_missing_min_delta():
    protocol = _grouped_protocol(
        backend="dagformer", config=_hpo_config("dagformer", 0)
    )
    protocol.pop("early_stopping_min_delta")
    with pytest.raises(ValueError, match="early_stopping_min_delta"):
        _require_grouped_structural_hpo_protocol(
            protocol, surface="test grouped-CV protocol"
        )


def test_build_line_graph_hpo_protocol_takes_inventory_from_split_record(
    monkeypatch, tmp_path
):
    _patch_split_record(
        monkeypatch,
        _split_record(
            n_folds=10,
            trainval_case_ids=("3",),
            test_case_ids=("67", "71"),
            held_out_skeleton_ids=("67",),
        ),
    )
    protocol = build_line_graph_hpo_protocol(
        backend="dagformer",
        search_profile="full",
        feature_bank_root=tmp_path / "feature_bank",
        train_case_ids=["3"],
        val_case_ids=["3"],
        modular_selection=_hpo_selection(),
        alignment_input_dim=None,
        max_steps=100,
        eval_every_steps=10,
        patience_evals=3,
        prewarm_support_cache=False,
        support_example_limit=4,
    )
    assert protocol["split_identity_sha256"] == TEST_SPLIT_IDENTITY_SHA256
    assert protocol["held_out_skeleton_ids"] == ["67"]
    assert protocol["selection_metric"] == OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
    assert protocol["n_folds"] == 10
    assert protocol["case_ids"] == ["3"]
    assert protocol["full_case_bank_ids"] == ["3"]
    assert protocol["test_case_ids"] == ["67", "71"]
    assert protocol["support_example_limit"] == 4
    assert protocol["train_support_scope"] == "support_example_limit"
    assert protocol["validation_support_scope"] == "sampled_eval"
    assert protocol["validation_example_count"] == 100
    assert protocol["early_stopping_min_delta"] == 0.0
    assert protocol["duration_selection_tie_break"] == "earliest_common_step"


def test_build_line_graph_hpo_protocol_records_runtime_feature_source(monkeypatch):
    _patch_split_record(
        monkeypatch,
        _split_record(
            n_folds=1,
            trainval_case_ids=("3",),
            test_case_ids=("67",),
            held_out_skeleton_ids=("67",),
        ),
    )
    protocol = build_line_graph_hpo_protocol(
        backend="dagformer",
        search_profile="full",
        feature_bank_root="",
        feature_source=FEATURE_SOURCE_RUNTIME,
        train_case_ids=["3"],
        val_case_ids=["3"],
        modular_selection=_hpo_selection(),
        alignment_input_dim=None,
        max_steps=100,
        eval_every_steps=10,
        patience_evals=3,
        prewarm_support_cache=False,
        support_example_limit=4,
    )
    assert protocol["feature_source"] == FEATURE_SOURCE_RUNTIME
    assert protocol["case_ids"] == ["3"]
    assert protocol["support_example_limit"] == 4
    assert protocol["train_support_scope"] == "support_example_limit"
    assert protocol["validation_support_scope"] == "sampled_eval"
    assert protocol["validation_example_count"] == 100


def test_build_line_graph_hpo_protocol_reuses_precomputed_manifest(
    monkeypatch, tmp_path
):
    split_manifest = _split_record(
        n_folds=10,
        trainval_case_ids=("3",),
        test_case_ids=("67", "71"),
        held_out_skeleton_ids=("67",),
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.validate_structural_program_split_record",
        lambda _record: split_manifest,
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.load_structural_program_split_record",
        lambda: pytest.fail("split record should have been reused"),
    )
    protocol = build_line_graph_hpo_protocol(
        backend="dagformer",
        search_profile="full",
        feature_bank_root=tmp_path / "feature_bank",
        train_case_ids=["3"],
        val_case_ids=["3"],
        modular_selection=_hpo_selection(),
        alignment_input_dim=None,
        max_steps=100,
        eval_every_steps=10,
        patience_evals=3,
        prewarm_support_cache=False,
        split_manifest=split_manifest,
        full_case_bank_ids=["3"],
    )
    assert protocol["case_ids"] == ["3"]
    assert protocol["full_case_bank_ids"] == ["3"]
    assert protocol["test_case_ids"] == ["67", "71"]


def test_build_line_graph_hpo_protocol_rejects_precomputed_fold_count_drift(
    monkeypatch, tmp_path
):
    split_manifest = _split_record(
        n_folds=10,
        trainval_case_ids=("3",),
        test_case_ids=("67", "71"),
        held_out_skeleton_ids=("67",),
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.validate_structural_program_split_record",
        lambda _record: split_manifest,
    )
    with pytest.raises(ValueError, match="fold count"):
        build_line_graph_hpo_protocol(
            backend="dagformer",
            search_profile="full",
            feature_bank_root=tmp_path / "feature_bank",
            train_case_ids=["3"],
            val_case_ids=["3"],
            modular_selection=_hpo_selection(),
            alignment_input_dim=None,
            max_steps=100,
            eval_every_steps=10,
            patience_evals=3,
            prewarm_support_cache=False,
            split_manifest=split_manifest,
            full_case_bank_ids=["3"],
            n_folds=5,
        )


@pytest.mark.parametrize("missing_axis", ("graph_connectivity",))
def test_build_line_graph_hpo_protocol_rejects_incomplete_mapping_selection(
    missing_axis: str,
):
    selection = _hpo_selection().to_dict()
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
            split_identity_sha256=TEST_SPLIT_IDENTITY_SHA256,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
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
            held_out_skeleton_ids=["67"],
        )


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_build_line_graph_hpo_protocol_rejects_noncanonical_graph_connectivity(
    graph_connectivity,
):
    selection = _hpo_selection().to_dict()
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
            split_identity_sha256=TEST_SPLIT_IDENTITY_SHA256,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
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
            held_out_skeleton_ids=["67"],
        )


@pytest.mark.parametrize(
    ("support_example_limit", "validation_example_count", "match"),
    ((0, 100, "support_example_limit"), (4, 101, "validation_example_count=100")),
)
def test_build_line_graph_hpo_protocol_payload_rejects_nonmaintained_counts(
    support_example_limit, validation_example_count, match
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
            split_identity_sha256=TEST_SPLIT_IDENTITY_SHA256,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            n_folds=1,
            modular_selection=_hpo_selection().to_dict(),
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
            held_out_skeleton_ids=["67"],
        )


def test_build_line_graph_hpo_protocol_payload_rejects_mismatched_alignment_input_dim():
    with pytest.raises(ValueError, match="alignment_input_dim must equal 96, got 32"):
        _build_hpo_protocol_payload(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            case_ids=["3"],
            full_case_bank_ids=["3"],
            test_case_ids=["67"],
            split_identity_sha256=TEST_SPLIT_IDENTITY_SHA256,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            n_folds=1,
            modular_selection=_hpo_selection().to_dict(),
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
            held_out_skeleton_ids=["67"],
        )


@pytest.mark.parametrize("feature_attention_max_batch_size", (0, "0", -1))
def test_build_line_graph_hpo_protocol_payload_rejects_nonpositive_feature_attention_batch_size(
    feature_attention_max_batch_size,
):
    with pytest.raises(
        ValueError, match="feature_attention_max_batch_size must be positive"
    ):
        _build_hpo_protocol_payload(
            backend="dagformer",
            search_profile="full",
            feature_bank_root="/tmp/fb",
            feature_source=FEATURE_SOURCE_FEATURE_BANK,
            case_ids=["3"],
            full_case_bank_ids=["3"],
            test_case_ids=["67"],
            split_identity_sha256=TEST_SPLIT_IDENTITY_SHA256,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            n_folds=1,
            modular_selection=_hpo_selection().to_dict(),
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
    kwargs, match
):
    params = {
        "backend": "dagformer",
        "search_profile": "full",
        "feature_bank_root": "/tmp/fb",
        "feature_source": FEATURE_SOURCE_FEATURE_BANK,
        "case_ids": ["3"],
        "full_case_bank_ids": ["3"],
        "test_case_ids": ["67"],
        "split_identity_sha256": TEST_SPLIT_IDENTITY_SHA256,
        "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "n_folds": 1,
        "modular_selection": _hpo_selection().to_dict(),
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
        "held_out_skeleton_ids": ["67"],
    }
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        _build_hpo_protocol_payload(**params)


def test_build_line_graph_hpo_protocol_payload_defaults_feature_attention_batch_size():
    modular_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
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
        split_identity_sha256=TEST_SPLIT_IDENTITY_SHA256,
        selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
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
    assert (
        protocol["feature_attention_role_dim"] == LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
    )
    assert (
        protocol["feature_attention_num_layers"]
        == LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
    )
    assert (
        protocol["feature_attention_num_heads"]
        == LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
    )


def test_validate_results_dir_hpo_protocol_accepts_one_shared_protocol(tmp_path):
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    protocol = _grouped_protocol(
        backend="dagformer",
        config=_hpo_config("dagformer", 4),
        max_steps=10,
        eval_every_steps=10,
    )
    for config_idx, best_metric in ((4, 0.4), (5, 0.5)):
        config = _hpo_config("dagformer", config_idx)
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
        results_dir=paths["results_dir"], protocol=protocol
    )


@pytest.fixture
def candidate_result(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.structural_split_record_identity",
        lambda _name: TEST_SPLIT_IDENTITY_SHA256,
    )
    manifest = load_study_manifest(hpo_profile="screening")
    arm = manifest.arm("feature_attention_raw_component_dirgnn")
    config_idx = manifest.selected_config_indices(arm.grid)[0]
    config = dict(enumerate_hpo_configs(arm.name)[config_idx])
    config["learning_rate"] = 0.000987
    protocol = _study_protocol(config)
    path = line_graph_hpo_result_path(tmp_path, arm.grid, config_idx, 0)
    payload = _write_valid_seed_result_file(
        path,
        tmp_path=tmp_path,
        config=config,
        protocol=protocol,
        config_idx=config_idx,
        seed=0,
        best_metric=0.75,
        best_step=50,
    )
    return (
        path,
        payload,
        dict(manifest=manifest, arm_name=arm.name, config_idx=config_idx, seed=0),
    )


@pytest.mark.parametrize(
    "rank_metadata",
    [
        {},
        {"svd_rank_semantics": None, "svd_rank_value": None},
        {"svd_rank_semantics": "none", "svd_rank_value": None},
    ],
)
def test_validated_candidate_row_retains_the_recorded_selection_contract(
    candidate_result,
    rank_metadata,
):
    path, payload, request = candidate_result
    payload.update(rank_metadata)
    path.write_text(json.dumps(payload), encoding="utf-8")
    row = validated_candidate_row(path, **request)
    assert row["config"] == payload["config"]
    assert row["selected_common_step"] == row["mean_best_step"] == payload["best_step"]
    assert row["mean_best_metric"] == payload["best_metric"]
    assert row["protocol"] == payload["protocol"]
    assert row["case_ids"] == payload["case_ids"]
    assert row["is_complete"] is True
    assert row["observed_seeds"] == [0]
    run = row["runs"][0]
    for key in (
        "metrics_path",
        "fold_runs",
        "fold_terminal_checkpoints",
        "validation_case_results",
    ):
        assert run[key] == payload[key]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.update(config_idx=95),
        lambda p: p.update(seed=1),
        lambda p: p.update(n_folds=4),
        lambda p: p["config"].update(
            study_arm_name="feature_attention_raw_line_dirgnn"
        ),
        lambda p: p["protocol"]["study"].update(selected_step_field="terminal_step"),
        lambda p: p["protocol"].update(split_identity_sha256="different-record"),
        lambda p: p.update(modular_selection=None),
        lambda p: p.update(svd_rank_semantics="svd_rank_k"),
        lambda p: p.update(svd_rank_value=3),
        lambda p: p.update(graph_connectivity=""),
        lambda p: p.pop("is_graph_agnostic_control"),
        lambda p: p.update(selection_metric_contract_ok=False),
        lambda p: p.update(trainval_case_ids=["different-case"]),
        lambda p: p.update(best_metric=float("nan")),
        lambda p: p.update(best_step=100),
    ],
)
def test_validated_candidate_row_rejects_changed_identity_or_selection(
    candidate_result, mutation
):
    path, payload, request = candidate_result
    mutation(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        validated_candidate_row(path, **request)


@pytest.mark.parametrize("artifact", ["grouped", "fold", "checkpoint"])
def test_validated_candidate_row_requires_saved_histories_and_checkpoints(
    candidate_result, artifact
):
    path, payload, request = candidate_result
    sources = {
        "grouped": payload["metrics_path"],
        "fold": payload["fold_runs"][0]["metrics_path"],
        "checkpoint": payload["fold_terminal_checkpoints"][0]["path"],
    }
    Path(sources[artifact]).unlink()
    with pytest.raises(ValueError):
        validated_candidate_row(path, **request)


def test_validated_candidate_row_requires_a_declared_profile_candidate(
    candidate_result,
):
    path, _payload, request = candidate_result
    with pytest.raises(ValueError, match="outside the hyperparameter search profile"):
        validated_candidate_row(path, **request | {"config_idx": 0})


def test_validate_results_dir_accepts_rows_of_one_study_arm(tmp_path):
    arm_name = "feature_attention_raw_component_dagformer_quadratic"
    configs = enumerate_hpo_configs(arm_name)
    config_2, config_3, config_12 = (configs[index] for index in (2, 3, 12))
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    for config_idx, config in ((2, config_2), (3, config_3)):
        _write_valid_seed_result_file(
            paths["results_dir"] / f"config_{config_idx:03d}.json",
            tmp_path=tmp_path,
            config=config,
            protocol=_study_protocol(config),
            config_idx=config_idx,
            seed=0,
            best_metric=0.4 + config_idx / 100,
            best_step=50,
        )
    _validate_results_dir_hpo_protocol(
        results_dir=paths["results_dir"],
        protocol=_study_protocol(config_12),
        config=config_12,
    )


def test_validate_results_dir_rejects_operator_value_drift(tmp_path):
    arm_name = "feature_attention_raw_component_dagformer_quadratic"
    configs = enumerate_hpo_configs(arm_name)
    config_2 = dict(configs[2])
    config_12 = configs[12]
    config_2["dagformer_attention_backend"] = "factorized"
    paths = get_line_graph_hpo_paths(tmp_path, "dagformer")
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    _write_valid_seed_result_file(
        paths["results_dir"] / "config_002.json",
        tmp_path=tmp_path,
        config=config_2,
        protocol=_study_protocol(configs[2]),
        config_idx=2,
        seed=0,
        best_metric=0.4,
        best_step=50,
    )
    with pytest.raises(
        ValueError, match="successful results from a different protocol"
    ):
        _validate_results_dir_hpo_protocol(
            results_dir=paths["results_dir"],
            protocol=_study_protocol(config_12),
            config=config_12,
        )


def test_validate_results_dir_rejects_campaign_wide_study_drift(tmp_path):
    arm_name = "feature_attention_raw_component_dagformer_quadratic"
    configs = enumerate_hpo_configs(arm_name)
    config_2, config_12 = (configs[index] for index in (2, 12))
    protocol_2 = _study_protocol(config_2)
    protocol_2["study"]["selected_step_field"] = "terminal_step"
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
    with pytest.raises(
        ValueError, match="successful results from a different protocol"
    ):
        _validate_results_dir_hpo_protocol(
            results_dir=paths["results_dir"],
            protocol=_study_protocol(config_12),
            config=config_12,
        )


@pytest.mark.parametrize(
    "tamper",
    (
        "missing_study",
        "arm_name",
        "manifest_id",
        "operator_contract_payload",
        "config_operator_value",
    ),
)
def test_config_bound_study_protocol_rejects_operator_drift(tamper):
    config = dict(
        enumerate_hpo_configs("feature_attention_raw_component_dagformer_quadratic")[12]
    )
    protocol = _study_protocol(config)
    if tamper == "missing_study":
        protocol.pop("study")
    elif tamper == "arm_name":
        protocol["study"]["arm_name"] = "feature_attention_raw_line_dirgnn"
    elif tamper == "manifest_id":
        protocol["study"]["manifest_id"] = "another_study"
    elif tamper == "operator_contract_payload":
        protocol["study"]["operator_contract"]["hpo_config"][
            "dagformer_attention_backend"
        ] = "tampered"
    else:
        config["dagformer_attention_backend"] = "factorized"
    with pytest.raises(ValueError):
        _validate_config_bound_study_protocol(
            protocol=protocol, config=config, surface="tampered test protocol"
        )


@pytest.mark.parametrize("removed_field", sorted(DAGFORMER_REMOVED_CONFIG_FIELDS))
def test_config_bound_study_protocol_rejects_every_removed_dagformer_field(
    removed_field: str,
) -> None:
    config = dict(
        enumerate_hpo_configs("feature_attention_raw_component_dagformer_quadratic")[12]
    )
    protocol = _study_protocol(config)
    config[removed_field] = "legacy"
    with pytest.raises(ValueError, match="unsupported DAGformer options"):
        _validate_config_bound_study_protocol(
            protocol=protocol, config=config, surface="removed-field test protocol"
        )


def test_config_bound_protocol_rejects_removed_non_study_dagformer_field() -> None:
    with pytest.raises(ValueError, match="unsupported DAGformer options"):
        _validate_config_bound_study_protocol(
            protocol={},
            config={
                "backend": GRAPH_LEARNING_DAGFORMER,
                "dagformer_attention_backend": "factorized",
            },
            surface="legacy non-study test protocol",
        )


@pytest.mark.parametrize("backend", (GRAPH_LEARNING_DAGFORMER, GRAPH_LEARNING_DIRGNN))
def test_config_bound_protocol_accepts_current_non_study_backend_config(
    backend: str,
) -> None:
    _validate_config_bound_study_protocol(
        protocol={},
        config={"backend": backend},
        surface="current non-study test protocol",
    )


@pytest.mark.parametrize(
    "arm_name",
    (
        "feature_attention_raw_component_dagformer_quadratic",
        "feature_attention_raw_line_dirgnn",
    ),
)
def test_config_bound_study_protocol_accepts_current_backend_config(
    arm_name: str,
) -> None:
    config = enumerate_hpo_configs(arm_name)[12]
    _validate_config_bound_study_protocol(
        protocol=_study_protocol(config), config=config, surface="study test protocol"
    )


def _executable_selection_for(
    *,
    graph_learning: str,
    graph_connectivity: str,
    feature_alignment: str | None = None,
) -> ModularPipelineSelection:
    for entry in STUDY_MANIFEST.arms:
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
        f"No executable study configuration for graph_learning={graph_learning!r} graph_connectivity={graph_connectivity!r} feature_alignment={feature_alignment!r}."
    )


def _seed_line_graph_hpo_success(
    tmp_path,
    *,
    backend: str,
    modular_selection: ModularPipelineSelection | None,
    search_profile: str = "full",
    config_idx: int = 0,
    best_metric: float = 0.4,
) -> dict[str, object]:
    paths = get_line_graph_hpo_paths(
        tmp_path,
        backend,
        search_profile=search_profile,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    config = _hpo_config(
        backend,
        config_idx,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    protocol = _grouped_protocol(
        backend=backend,
        config=config,
        search_profile=search_profile,
        modular_selection=None
        if modular_selection is None
        else modular_selection.to_dict(),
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
    )
    return paths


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
                    {
                        "step": 1,
                        "metrics": {
                            OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.6,
                            "val_bce": 0.7,
                        },
                    },
                    {
                        "step": 2,
                        "metrics": {
                            OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.65,
                            "val_bce": 0.68,
                        },
                    },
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
                    {
                        "step": 1,
                        "metrics": {
                            OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.55,
                            "val_bce": 0.75,
                        },
                    }
                ],
                "losses": [1.1],
            }
        )
        + "\n"
    )
    protocol = _selection_test_protocol(
        n_folds=2, max_steps=2, eval_every_steps=1, patience_evals=10
    )
    fold_runs = [
        _bind_fold_metrics_artifact(
            fold_a_metrics,
            protocol=protocol,
            fold_index=0,
            train_case_ids=["4"],
            val_case_ids=["3"],
            best_step=1,
            best_metric=0.6,
            best_metrics={
                OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.6,
                "val_group_count": 1.0,
            },
        ),
        _bind_fold_metrics_artifact(
            fold_b_metrics,
            protocol=protocol,
            fold_index=1,
            train_case_ids=["3"],
            val_case_ids=["4"],
            best_step=1,
            best_metric=0.55,
            best_metrics={
                OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.55,
                "val_group_count": 1.0,
            },
        ),
    ]
    validation_case_results = _selected_grouped_cv_case_results(
        fold_runs,
        selected_step=1,
        selected_pipeline=PIPELINES[0],
        expected_case_ids=["3", "4"],
        selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=protocol,
    )
    fold_terminal_checkpoints = _fold_terminal_checkpoint_records(fold_runs)
    output_path = tmp_path / "grouped_metrics.json"
    _write_grouped_cv_metrics_artifact(
        output_path,
        fold_runs=fold_runs,
        backend="dagformer",
        case_ids=["3", "4"],
        best_step=1,
        best_metric=0.6,
        best_metrics={
            OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.6,
            **{pipeline_metric(*pipeline): 0.6 for pipeline in PIPELINES},
        },
        final_loss=0.8,
        final_metrics={OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.6},
        trainer_config={
            "config_idx": 0,
            "seed": 0,
            "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
        },
        protocol=protocol,
        validation_case_results=validation_case_results,
        fold_terminal_checkpoints=fold_terminal_checkpoints,
    )
    payload = json.loads(output_path.read_text())
    assert payload["metrics_path"] == str(output_path.resolve())
    assert payload[
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD
    ] == current_component_edge_pipeline_contract(
        parse_persisted_modular_pipeline_selection(protocol["modular_selection"])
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
    fold_a_metrics = _write_official_validation_history(
        tmp_path / "fold_a_metrics.json", [(10, 0.9), (20, 0.4)]
    )
    fold_b_metrics = _write_official_validation_history(
        tmp_path / "fold_b_metrics.json", [(10, 0.4), (20, 0.8)], val_group_count=3.0
    )
    protocol = _selection_test_protocol(
        n_folds=2, max_steps=20, eval_every_steps=10, patience_evals=10
    )
    best_step, best_metric, best_metrics = _select_bound_test_histories(
        [fold_a_metrics, fold_b_metrics], protocol=protocol, weights=[1.0, 3.0]
    )
    assert best_step == 20
    assert isinstance(best_step, int)
    assert best_metric == pytest.approx(0.7)
    assert best_metrics[OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC] == pytest.approx(0.7)
    assert best_metrics["val_group_count"] == pytest.approx(4.0)


def test_select_grouped_cv_common_step_uses_only_full_fold_coverage(tmp_path):
    fold_a_metrics = _write_official_validation_history(
        tmp_path / "fold_a_metrics.json", [(10, 0.9), (20, 0.8)]
    )
    fold_b_metrics = _write_official_validation_history(
        tmp_path / "fold_b_metrics.json", [(10, 0.4), (20, 0.8), (30, 0.99)]
    )
    protocol = _selection_test_protocol(
        n_folds=2, max_steps=30, eval_every_steps=10, patience_evals=1
    )
    with pytest.raises(ValueError, match="must end at max_steps"):
        _select_bound_test_histories(
            [fold_a_metrics, fold_b_metrics], protocol=protocol
        )


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([10, 10], id="duplicate"),
        pytest.param([20, 10], id="nonmonotone"),
        pytest.param([0], id="nonpositive"),
    ],
)
def test_select_grouped_cv_common_step_rejects_invalid_step_order(tmp_path, steps):
    metrics_path = _write_official_validation_history(
        tmp_path / "fold_metrics.json", [(step, 0.8) for step in steps]
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=20, eval_every_steps=10, patience_evals=10
    )
    with pytest.raises(ValueError, match="positive, unique, and strictly increasing"):
        _select_bound_test_histories([metrics_path], protocol=protocol)


@pytest.mark.parametrize(
    "step",
    [
        pytest.param(True, id="boolean"),
        pytest.param(10.5, id="fractional"),
        pytest.param("10", id="numeric-string"),
    ],
)
def test_select_grouped_cv_common_step_rejects_noninteger_steps(tmp_path, step):
    metrics_path = _write_official_validation_history(
        tmp_path / "fold_metrics.json", [(step, 0.8)]
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=10, eval_every_steps=10, patience_evals=10
    )
    with pytest.raises(ValueError, match="contains an invalid step"):
        _select_bound_test_histories([metrics_path], protocol=protocol)


@pytest.mark.parametrize(
    "metrics",
    [
        pytest.param({}, id="missing"),
        pytest.param({OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: "nan"}, id="nonfinite"),
    ],
)
def test_select_grouped_cv_common_step_rejects_invalid_selection_metric(
    tmp_path, metrics
):
    metrics_path = _write_validation_history(
        tmp_path / "fold_metrics.json",
        [
            {
                "step": 10,
                "metrics": metrics,
                "case_metrics": {"3": {OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.8}},
                "case_group_ids": {"3": "group-3"},
            }
        ],
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=10, eval_every_steps=10, patience_evals=10
    )
    with pytest.raises(ValueError, match="missing a finite selection metric"):
        _select_bound_test_histories([metrics_path], protocol=protocol)


def test_select_grouped_cv_common_step_rejects_missing_scheduled_evaluation(tmp_path):
    metrics_path = _write_official_validation_history(
        tmp_path / "fold_metrics.json", [(10, 0.6), (30, 0.8)]
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=30, eval_every_steps=10, patience_evals=10
    )
    with pytest.raises(ValueError, match="cover every scheduled evaluation"):
        _select_bound_test_histories([metrics_path], protocol=protocol)


def test_select_grouped_cv_common_step_rejects_unexplained_early_termination(tmp_path):
    metrics_path = _write_official_validation_history(
        tmp_path / "fold_metrics.json", [(10, 0.6), (20, 0.8)]
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=30, eval_every_steps=10, patience_evals=2
    )
    with pytest.raises(ValueError, match="must end at max_steps"):
        _select_bound_test_histories([metrics_path], protocol=protocol)


def test_full_fold_trajectory_can_extend_beyond_global_patience(tmp_path):
    metrics_path = _write_official_validation_history(
        tmp_path / "fold_metrics.json", [(10, 0.8), (20, 0.7), (30, 0.6)]
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=30, eval_every_steps=10, patience_evals=1
    )
    step, value, _ = _select_bound_test_histories([metrics_path], protocol=protocol)
    assert (step, value) == (10, 0.8)


def test_select_grouped_cv_common_step_breaks_ties_by_earliest_step(tmp_path):
    fold_a_metrics = _write_official_validation_history(
        tmp_path / "fold_a_metrics.json", [(10, 0.8), (20, 0.2), (30, 0.2)]
    )
    fold_b_metrics = _write_official_validation_history(
        tmp_path / "fold_b_metrics.json",
        [(10, 0.4), (20, 0.6), (30, 0.6)],
        val_group_count=3.0,
    )
    protocol = _selection_test_protocol(
        n_folds=2, max_steps=30, eval_every_steps=10, patience_evals=10
    )
    best_step, best_metric, best_metrics = _select_bound_test_histories(
        [fold_a_metrics, fold_b_metrics], protocol=protocol, weights=[1.0, 3.0]
    )
    assert protocol["duration_selection_tie_break"] == "earliest_common_step"
    assert best_step == 10
    assert isinstance(best_step, int)
    assert best_metric == pytest.approx(0.5)
    assert best_metrics[OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC] == pytest.approx(0.5)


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
    metrics_path = _write_official_validation_history(
        tmp_path / "fold_metrics.json", [(10, 0.8)], val_group_count=1.0
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=10, eval_every_steps=10, patience_evals=10
    )
    with pytest.raises(ValueError, match="val_group_count must equal"):
        fold_run = _bind_fold_metrics_artifact(
            metrics_path, protocol=protocol, val_group_count=2.0
        )
        _select_grouped_cv_common_step(
            [fold_run],
            backend="dagformer",
            config_idx=0,
            seed=0,
            protocol=protocol,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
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
    tmp_path, val_group_count
):
    metrics_path = _write_official_validation_history(
        tmp_path / "fold_metrics.json", [(10, 0.8)], val_group_count=val_group_count
    )
    protocol = _selection_test_protocol(
        n_folds=1, max_steps=10, eval_every_steps=10, patience_evals=10
    )
    with pytest.raises(ValueError, match="finite, positive real number"):
        _select_bound_test_histories([metrics_path], protocol=protocol)


def test_hpo_nested_config_fields_reject_reserved_metadata_keys():
    with pytest.raises(ValueError, match="reserved metadata keys"):
        _checked_hpo_nested_config_fields(
            {"learning_rate": 0.0001, "modular_selection": _hpo_selection().to_dict()},
            surface="test trainer_config",
        )


@pytest.mark.parametrize(
    "arm_name",
    (
        "feature_attention_raw_component_dagformer_quadratic",
        "feature_attention_raw_component_dagformer_no_edges_quadratic",
        "feature_attention_raw_component_dagformer_fully_connected_quadratic",
        "feature_attention_raw_component_dirgnn",
        "feature_attention_raw_component_dirgnn_no_edges",
        "feature_attention_raw_component_dirgnn_fully_connected",
    ),
)
def test_component_graph_study_arms_enumerate_their_grid(arm_name):
    arm = STUDY_MANIFEST.arm(arm_name)
    configs = enumerate_hpo_configs(arm_name)
    assert (
        arm.modular_selection.graph_representation
        == GRAPH_REPRESENTATION_COMPONENT_GRAPH
    )
    assert len(configs) == len(STUDY_MANIFEST.primary_configs(arm.grid))
    assert {config["study_arm_name"] for config in configs} == {arm_name}
    assert line_graph_hpo_alignment_input_dim(arm.modular_selection) == 96


def test_line_graph_hpo_result_contract_validates_seed(tmp_path):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer", config=config, max_steps=10, eval_every_steps=10
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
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
    tmp_path, field_name, invalid_value
):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer", config=config, max_steps=20, eval_every_steps=10
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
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


def test_line_graph_hpo_seed_result_rejects_arbitrary_selected_metric_mapping(tmp_path):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer", config=config, max_steps=10, eval_every_steps=10
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
    )
    payload["best_metrics"] = {**dict(payload["best_metrics"]), "auroc": 0.75}
    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


def test_line_graph_hpo_seed_result_rejects_grouped_artifact_fold_repoint(tmp_path):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer", config=config, max_steps=10, eval_every_steps=10
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
    )
    alternate_metrics_path = _write_official_validation_history(
        tmp_path / "alternate_fold_metrics.json", [(10, 0.5)]
    )
    alternate_fold_run = _bind_fold_metrics_artifact(
        alternate_metrics_path,
        protocol=protocol,
        seed=1,
        best_step=int(protocol["eval_every_steps"]),
        best_metric=0.5,
        best_metrics={"auroc": 0.5, "val_auroc": 0.5, "val_group_count": 1.0},
    )
    grouped_metrics_path = Path(str(payload["metrics_path"]))
    grouped_metrics = json.loads(grouped_metrics_path.read_text(encoding="utf-8"))
    grouped_metrics["fold_runs"][0]["metrics_path"] = alternate_fold_run["metrics_path"]
    grouped_metrics_path.write_text(
        json.dumps(grouped_metrics) + "\n", encoding="utf-8"
    )
    assert not line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )


@pytest.mark.parametrize("drift", ["missing"])
def test_line_graph_hpo_seed_result_rejects_fold_pipeline_contract_drift(
    tmp_path, drift
):
    selection = _hpo_selection("dirgnn")
    config = _hpo_config("dirgnn", 0, modular_selection=selection)
    protocol = _grouped_protocol(
        backend="dirgnn",
        config=config,
        modular_selection=selection.to_dict(),
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
    )
    fold_metrics_path = Path(payload["fold_runs"][0]["metrics_path"])
    fold_metrics = json.loads(fold_metrics_path.read_text(encoding="utf-8"))
    assert drift == "missing"
    fold_metrics.pop(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    fold_metrics_path.write_text(json.dumps(fold_metrics) + "\n", encoding="utf-8")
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
        backend="dagformer", config=config, n_folds=2, max_steps=10, eval_every_steps=10
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
    )
    second_metrics_path = Path(payload["fold_runs"][1]["metrics_path"])
    second_metrics = json.loads(second_metrics_path.read_text(encoding="utf-8"))
    second_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 0
    second_metrics_path.write_text(json.dumps(second_metrics) + "\n", encoding="utf-8")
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
    tmp_path, drift
):
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer", config=config, max_steps=10, eval_every_steps=10
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
    )
    grouped_metrics_path = Path(payload["metrics_path"])
    grouped_metrics = json.loads(grouped_metrics_path.read_text(encoding="utf-8"))
    if drift == "missing":
        grouped_metrics.pop(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    else:
        grouped_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 0
    grouped_metrics_path.write_text(
        json.dumps(grouped_metrics) + "\n", encoding="utf-8"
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
    """Reject a saved result whose protocol sets an unsupported endpoint readout."""

    selection = _hpo_selection("dirgnn")
    config = _hpo_config("dirgnn", 0, modular_selection=selection)
    protocol = _grouped_protocol(
        backend="dirgnn",
        config=config,
        modular_selection=selection.to_dict(),
        max_steps=10,
        eval_every_steps=10,
    )
    payload = _write_valid_seed_result_payload(
        tmp_path, config=config, protocol=protocol, seed=1
    )
    assert line_graph_hpo_result_matches_contract(
        payload,
        backend="dirgnn",
        config_idx=0,
        seed=1,
        protocol=protocol,
        config=config,
    )
    ablated_protocol = dict(protocol)
    ablated_protocol["endpoint_pooling"] = "fixed_mean"
    ablated_protocol["endpoint_combiner"] = "source_destination_product_absdiff_mlp"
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
        backend="dagformer", config=config, n_folds=2, max_steps=10, eval_every_steps=10
    )
    fold_runs = []
    for fold_index, train_case_ids, val_case_ids in (
        (0, ["3"], ["4"]),
        (1, ["4"], ["3"]),
    ):
        metrics_path = _write_official_validation_history(
            tmp_path / f"fold_{fold_index}_metrics.json", [(10, 0.5)]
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
        "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "selection_metric_contract_ok": True,
        "protocol": protocol,
        **_hpo_result_metadata(protocol),
        "config": config,
        "fold_run": swapped_fold_run,
        **_fold_result_mirror_fields(swapped_fold_run),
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
        backend="dagformer", config=config, max_steps=20, eval_every_steps=10
    )
    primary_metrics_path = _write_official_validation_history(
        tmp_path / "primary_fold_metrics.json", [(10, 0.5), (20, 0.4)]
    )
    alternate_metrics_path = _write_official_validation_history(
        tmp_path / "alternate_fold_metrics.json", [(10, 0.5), (20, 0.3)]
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
        "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "selection_metric_contract_ok": True,
        "protocol": protocol,
        **_hpo_result_metadata(protocol),
        "config": config,
        "fold_run": primary_fold_run,
        **_fold_result_mirror_fields(primary_fold_run),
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
        ("best_step", 10),
        ("best_metric", 0.45),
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
    _write_official_validation_history(metrics_path, [(10, 0.5)])
    config = {"hidden_dim": 64}
    protocol = _grouped_protocol(
        backend="dagformer", config=config, max_steps=10, eval_every_steps=10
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
        "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "selection_metric_contract_ok": True,
        "protocol": protocol,
        **_hpo_result_metadata(protocol),
        "config": config,
        "fold_run": fold_run,
        **_fold_result_mirror_fields(fold_run),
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


@pytest.fixture
def hpo_execution(monkeypatch, tmp_path):
    arm = STUDY_MANIFEST.arm("feature_attention_raw_component_dagformer_quadratic")
    case_ids = [str(case_id) for case_id in range(3, 8)]
    record = _split_record(
        n_folds=5,
        trainval_case_ids=tuple(case_ids),
        folds=tuple(
            (
                _split_record_fold(
                    fold_index=index,
                    train_case_ids=tuple(
                        (case_id for case_id in case_ids if case_id != val_case_id)
                    ),
                    val_case_ids=(val_case_id,),
                    val_group_ids=(f"group-{val_case_id}",),
                )
                for index, val_case_id in enumerate(case_ids)
            )
        ),
        case_to_leakage_group={case_id: f"group-{case_id}" for case_id in case_ids},
    )
    _patch_split_record(monkeypatch, record)
    monkeypatch.setattr(
        "config.study.LoadedStudyManifest.validate_cv_manifest",
        lambda *_args, **_kwargs: None,
    )
    stores = {case_id: _case_store_stub() for case_id in case_ids}
    select_stores = MagicMock(return_value=stores)
    runtime_stores = MagicMock(return_value=stores)
    preflight = MagicMock()
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.FeatureBankLayout",
        lambda *_args: SimpleNamespace(root=tmp_path / "features"),
    )
    monkeypatch.setattr("scripts.graph_learning_hpo.select_case_stores", select_stores)
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.select_runtime_interpbench_case_stores",
        runtime_stores,
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.preflight_support_pool_contracts", preflight
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.validate_store_metadata_compatibility",
        lambda *_args, **_kwargs: None,
    )
    setups = []

    def build_backend(_backend, **kwargs):
        model = MagicMock(spec=("graph_learner", "to"))
        model.graph_learner = SimpleNamespace(
            config=DAGformerConfig(
                hidden_channels=kwargs["hidden_dim"],
                num_layers=kwargs["num_layers"],
                num_heads=kwargs["num_heads"],
                dropout=kwargs["dropout"],
                use_bn=kwargs["use_bn"],
                max_context_edges_per_batch=kwargs["max_context_edges_per_batch"],
                fully_connected_eval_contexts_per_batch=kwargs[
                    "fully_connected_eval_contexts_per_batch"
                ],
            )
        )
        setup = SimpleNamespace(
            modular_selection=arm.modular_selection,
            top_k=None,
            feature_alignment_spec=None,
            graph_connectivity=arm.modular_selection.graph_connectivity,
            feature_metadata=SimpleNamespace(to_metadata_dict=dict),
            model=model,
            dagformer_operator_contract=current_dagformer_operator_contract(),
            dirgnn_operator_contract=None,
        )
        setups.append((setup, kwargs))
        return setup

    monkeypatch.setattr(
        "scripts.graph_learning_hpo.build_line_graph_backend", build_backend
    )

    def train(
        _train_stores,
        *,
        val_stores,
        validation_fns,
        validation_progress_callback,
        **_kwargs,
    ):
        assert isinstance(validation_fns, OfficialInterpBenchValidationCallbacks)
        assert set(validation_fns) == set(val_stores)
        case_id = next(iter(val_stores))
        validation_fns.score_vectors = {
            case_id: SimpleNamespace(
                scores=SimpleNamespace(tolist=lambda: [0.1, -0.2]),
                ordered_edge_identities=(),
            )
        }
        validation_progress_callback(
            SimpleNamespace(
                step=2,
                metrics={
                    "auroc": 0.9,
                    "val_selection_metric_value": 0.9,
                    "val_group_count": 1.0,
                },
                case_metrics={case_id: {OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.9}},
                case_group_ids={case_id: f"group-{case_id}"},
            )
        )
        return object()

    create_trainer = MagicMock(
        side_effect=lambda *_args, **_kwargs: SimpleNamespace(train=train)
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.create_line_graph_trainer", create_trainer
    )
    artifacts = []
    for index in range(5):
        best_step = 1 if index % 2 == 0 else 3
        history = [
            (1, 1.0 if best_step == 1 else 0.0),
            (2, 0.9),
            (3, 1.0 if best_step == 3 else 0.0),
            (4, 0.0),
            (5, 0.0),
        ]
        artifacts.append(
            SimpleNamespace(
                best_step=best_step,
                best_metric=1.0,
                final_loss=0.1 * (index + 1),
                best_metrics={"auroc": 1.0, "val_group_count": 1.0},
                final_metrics={"auroc": 0.0},
                checkpoint_path=str(tmp_path / f"fold-{index}.pt"),
                metrics_path=_write_official_validation_history(
                    tmp_path / f"fold-{index}.json", history
                ),
            )
        )
        path = Path(artifacts[-1].metrics_path)
        metrics = json.loads(path.read_text())
        metrics["losses"] = [index + 1 + step / 10 for step in range(1, 6)]
        metrics["train_history"] = [
            {"step": step, "metrics": {"bce": loss}}
            for step, loss in enumerate(metrics["losses"], start=1)
        ]
        path.write_text(json.dumps(metrics))
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.save_line_graph_run",
        _mock_save_line_graph_run_artifacts(artifacts),
    )

    def run(**overrides):
        return run_line_graph_grid_point(
            **{
                "backend": arm.grid,
                "study_arm_name": arm.name,
                "hpo_profile": "screening",
                "feature_bank_root": "/tmp/fb",
                "output_dir": str(tmp_path),
                "train_case_ids": list(case_ids),
                "val_case_ids": list(case_ids),
                "config_idx": 0,
                "seed": 0,
                "device": "cpu",
                "alignment_input_dim": None,
                "modular_selection": arm.modular_selection,
                "max_steps": 5,
                "eval_every_steps": 1,
                "patience_evals": 10,
                "telemetry_every_steps": 0,
                "expected_seeds": 1,
                "support_example_limit": 4,
                **overrides,
            }
        )

    return SimpleNamespace(
        run=run,
        arm=arm,
        record=record,
        stores=stores,
        setups=setups,
        create_trainer=create_trainer,
        select_stores=select_stores,
        runtime_stores=runtime_stores,
        preflight=preflight,
        root=tmp_path,
    )


def test_full_execution_and_fold_merge_preserve_selection_histories_and_checkpoints(
    hpo_execution,
):
    execution = hpo_execution
    payload = execution.run()
    assert "error" not in payload, payload.get("error")
    assert payload["best_step"] == 2
    assert payload["best_metric"] == pytest.approx(0.9)
    assert [fold["best_step"] for fold in payload["fold_runs"]] == [5] * 5
    assert payload["final_loss"] == pytest.approx(0.3)
    assert payload["fold_terminal_diagnostics_only"] is True
    assert payload["config"] == enumerate_hpo_configs(execution.arm.name)[0]
    assert payload["n_folds"] == 5
    assert payload["expected_n_seeds"] == 1
    assert payload["svd_rank_semantics"] == "none"
    assert payload["svd_rank_value"] is None
    before_history = json.loads(Path(payload["metrics_path"]).read_text())
    assert len(before_history["validation_history"]) == 5
    assert len(before_history["train_history"]) == 5
    assert before_history["losses"] == pytest.approx(
        [3 + step / 10 for step in range(1, 6)]
    )
    fold_histories = {
        fold["metrics_path"]: Path(fold["metrics_path"]).read_bytes()
        for fold in payload["fold_runs"]
    }
    for index, fold in enumerate(payload["fold_runs"]):
        assert Path(fold["checkpoint_path"]).is_file()
        path = line_graph_hpo_fold_result_path(
            execution.root, execution.arm.grid, 0, 0, index
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    **payload,
                    "fold_index": index,
                    "fold_run": fold,
                    **_fold_result_mirror_fields(fold),
                    "final_metrics": fold["final_metrics"],
                    "final_loss": fold["final_loss"],
                    "result_path": str(path),
                    "metrics_path": fold["metrics_path"],
                }
            )
        )
    Path(payload["result_path"]).unlink()
    merged = aggregate_line_graph_hpo_fold_results(
        backend=execution.arm.grid,
        study_arm_name=execution.arm.name,
        hpo_profile="screening",
        output_dir=str(execution.root),
        search_profile="full",
        config_idx=0,
        seed=0,
        modular_selection=execution.arm.modular_selection,
        expected_seeds=1,
    )
    for key in (
        "config",
        "protocol",
        "case_ids",
        "trainval_case_ids",
        "test_case_ids",
        "best_step",
        "best_metric",
        "best_metrics",
        "validation_case_results",
        "fold_terminal_checkpoints",
        "fold_runs",
        "final_metrics",
        "final_loss",
    ):
        assert merged[key] == payload[key], key
    after_history = json.loads(Path(merged["metrics_path"]).read_text())
    for key in (
        "validation_history",
        "train_history",
        "losses",
        "fold_runs",
        "validation_case_results",
        "fold_terminal_checkpoints",
    ):
        assert after_history[key] == before_history[key], key
    assert all(
        (Path(path).read_bytes() == content for path, content in fold_histories.items())
    )
    assert {row["case_id"] for row in merged["validation_case_results"]} == set(
        execution.stores
    )
    assert all(row["step"] == 2 for row in merged["validation_case_results"])


@pytest.mark.parametrize("fold_index", (None, 0))
def test_runtime_candidate_keeps_training_support_and_validation_scope(
    hpo_execution, fold_index
):
    execution = hpo_execution
    payload = execution.run(
        feature_source=FEATURE_SOURCE_RUNTIME,
        runtime_feature_device="cpu",
        runtime_feature_batch_size=2,
        fold_index=fold_index,
    )
    assert "error" not in payload, payload.get("error")
    assert execution.runtime_stores.call_args.kwargs == {
        "batch_size": 2,
        "materialize_device": "cpu",
        "train_support_size": 4,
        "val_support_size": 4,
    }
    assert execution.runtime_stores.call_args.args[0] == list(execution.stores)
    for call in execution.create_trainer.call_args_list:
        assert call.kwargs["support_example_limit"] == 4
        assert call.kwargs["validation_interpbench_example_count"] == 100
    assert payload["protocol"]["feature_source"] == FEATURE_SOURCE_RUNTIME
    assert payload["protocol"]["validation_support_scope"] == "sampled_eval"
    assert payload["protocol"]["validation_example_count"] == 100
    assert all(
        call.kwargs["splits"] == (FeatureBankSplit.TRAIN,)
        for call in execution.preflight.call_args_list
    )
    if fold_index is not None:
        assert set(execution.preflight.call_args.args[0]) == {"4", "5", "6", "7"}
    assert all((setup.top_k is None for setup, _kwargs in execution.setups))
    assert all(
        (kwargs["alignment_input_dim"] == 96 for _setup, kwargs in execution.setups)
    )


def test_candidate_reuses_matching_result_before_store_setup(hpo_execution):
    execution = hpo_execution
    first = execution.run()
    assert "error" not in first, first.get("error")
    execution.select_stores.reset_mock()
    execution.preflight.reset_mock()
    execution.create_trainer.reset_mock()
    second = execution.run()
    assert second == first
    execution.select_stores.assert_not_called()
    execution.preflight.assert_not_called()
    execution.create_trainer.assert_not_called()


def test_candidate_replaces_corrupt_result_but_protects_mismatched_success(
    hpo_execution,
):
    execution = hpo_execution
    path = line_graph_hpo_result_path(execution.root, execution.arm.grid, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{")
    first = execution.run()
    assert "error" not in first, first.get("error")
    first["protocol"]["support_example_limit"] = 3
    path.write_text(json.dumps(first))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Refusing to overwrite the successful result"):
        execution.run()
    assert path.read_bytes() == before


def test_candidate_records_setup_failure(hpo_execution):
    execution = hpo_execution
    execution.select_stores.side_effect = RuntimeError("store setup failed")
    payload = execution.run()
    assert payload["error_type"] == "RuntimeError", payload.get("error")
    assert "store setup failed" in payload["error"]


def test_candidate_releases_each_cuda_fold_model(hpo_execution, monkeypatch):
    execution = hpo_execution
    collect = MagicMock()
    empty_cache = MagicMock()
    monkeypatch.setattr("scripts.graph_learning_hpo.gc.collect", collect)
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.torch.cuda.is_available", lambda: True
    )
    monkeypatch.setattr(
        "scripts.graph_learning_hpo.torch.cuda.empty_cache", empty_cache
    )
    payload = execution.run(device="cuda")
    assert "error" not in payload, payload.get("error")
    assert collect.call_count == empty_cache.call_count == 5
    for setup, _kwargs in execution.setups:
        setup.model.to.assert_called_once_with("cpu")


@pytest.mark.parametrize("hpo_profile", ("screening", "full"))
def test_study_hpo_fold_task_allows_valid_shards_from_another_row(
    monkeypatch, tmp_path, hpo_profile
):
    arm_name = "feature_attention_raw_component_dagformer_quadratic"
    manifest = load_study_manifest(hpo_profile=hpo_profile)
    arm = manifest.arm(arm_name)
    configs = enumerate_hpo_configs(arm_name)
    first_config = configs[0]
    split_manifest = _split_record(
        n_folds=manifest.fold_count,
        trainval_case_ids=("3", "4"),
        test_case_ids=("67", "71"),
        held_out_skeleton_ids=("67", "71"),
    )
    _patch_split_record(monkeypatch, split_manifest)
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
        prewarm_support_cache=False,
        split_manifest=split_manifest,
        full_case_bank_ids=["3", "4"],
        n_folds=manifest.fold_count,
    )
    first_protocol["study"] = dict(
        _study_protocol(first_config, hpo_profile=hpo_profile)["study"]
    )
    paths = get_line_graph_hpo_paths(tmp_path, arm.grid)
    for fold_index in (0, 1):
        _write_valid_fold_result_file(
            paths["fold_results_dir"] / f"config_000_seed0_fold{fold_index:02d}.json",
            config=first_config,
            protocol=first_protocol,
            config_idx=0,
            seed=0,
            fold_index=fold_index,
        )
    with (
        patch(
            "scripts.graph_learning_hpo.select_case_stores",
            side_effect=RuntimeError("reached later-row training setup"),
        ) as mock_select_case_stores,
        patch("config.study.LoadedStudyManifest.validate_cv_manifest"),
        patch(
            "scripts.graph_learning_hpo.aggregate_line_graph_hpo_fold_results",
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
            precomputed_split_manifest=split_manifest,
            precomputed_full_case_bank_ids=["3", "4"],
            study_arm_name=arm_name,
            hpo_profile=hpo_profile,
        )
    assert payload["error_type"] == "RuntimeError", payload.get("error")
    assert "reached later-row training setup" in payload["error"]
    assert payload["protocol"]["study"]["arm_name"] == arm_name
    assert _hpo_protocol_science_identity(
        first_protocol
    ) == _hpo_protocol_science_identity(payload["protocol"])
    mock_select_case_stores.assert_called_once()
    mock_aggregate_folds.assert_called_once()


@pytest.mark.parametrize("tamper", ("protocol", "config", "fold"))
def test_screening_fold_result_contract_rejects_identity_tamper(tmp_path, tamper):
    arm_name = "feature_attention_raw_component_dagformer_quadratic"
    manifest = load_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    config = enumerate_hpo_configs(arm_name)[0]
    protocol = _study_protocol(config, hpo_profile="screening")
    result_path = line_graph_hpo_fold_result_path(tmp_path, arm.grid, 0, 0, 0)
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
    if tamper == "protocol":
        tampered["protocol"]["study"]["selected_step_field"] = "terminal_step"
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


def test_aggregate_line_graph_hpo_fold_results_writes_seed_result_from_fold_shards(
    tmp_path,
):
    modular_selection = _hpo_selection()
    config = _hpo_config(
        "dagformer", 0, search_profile="full", modular_selection=modular_selection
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
        (0, 0.2, 50, [(50, 0.2), (100, 0.1)]),
        (1, 0.4, 100, [(50, 0.3), (100, 0.4)]),
    ):
        protocol = json.loads(json.dumps(base_protocol))
        protocol["feature_source"] = FEATURE_SOURCE_RUNTIME
        if fold_index == 0:
            protocol["validation_metric_spec"]["evaluation_spec_sha256"] = (
                LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC["evaluation_spec_sha256"]
            )
        fold_protocols.append(protocol)
        fold_result_path = line_graph_hpo_fold_result_path(
            tmp_path, "dagformer", 0, 0, fold_index
        )
        fold_result_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path = fold_result_path.parent / f"fold_{fold_index}_metrics.json"
        _write_official_validation_history(metrics_path, validation_history)
        val_case_id = str(3 + fold_index)
        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        for row in metrics_payload["validation_history"]:
            row["case_metrics"] = {
                val_case_id: {
                    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: row["metrics"][
                        OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
                    ]
                }
            }
            row["case_group_ids"] = {val_case_id: f"group-{val_case_id}"}
        metrics_path.write_text(json.dumps(metrics_payload) + "\n", encoding="utf-8")
        checkpoint_path = fold_result_path.parent / f"fold_{fold_index}_best.pt"
        checkpoint_path.write_bytes(f"checkpoint-{fold_index}".encode())
        fold_run = _bind_fold_metrics_artifact(
            metrics_path,
            protocol=protocol,
            fold_index=fold_index,
            train_case_ids=[str(4 - fold_index)],
            val_case_ids=[val_case_id],
            best_step=best_step,
            best_metric=best_metric,
            best_metrics={"auroc": best_metric, "val_group_count": 1.0},
            checkpoint_path=checkpoint_path,
        )
        fold_run.update(
            {
                "val_group_ids": [f"group-{val_case_id}"],
                "diagnostics": {"n_val_leakage_groups": 1, "n_val_cases": 1},
                "final_metrics": {"auroc": best_metric + 0.1},
                "final_loss": 0.5 - best_metric,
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
                    "trainval_case_ids": ["3", "4"],
                    "test_case_ids": ["67"],
                    "modular_selection": modular_selection.to_dict(),
                    "alignment_input_dim": None,
                    "feature_attention_max_batch_size": None,
                    "protocol": protocol,
                    **_hpo_result_metadata(protocol),
                    "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
                    "selection_metric_contract_ok": True,
                    "validation_metric_spec": dict(
                        LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC
                    ),
                    "expected_n_seeds": 1,
                    "support_example_limit": 4,
                    "n_folds": 2,
                    "cv_manifest": {"n_folds": 2},
                    "fold_run": fold_run,
                    "best_metric": fold_run["best_metric"],
                    "best_step": fold_run["best_step"],
                    "best_metrics": dict(fold_run["best_metrics"]),
                    "best_case_metrics": dict(fold_run["best_case_metrics"]),
                    "validation_case_group_ids": dict(
                        fold_run["validation_case_group_ids"]
                    ),
                    "final_metrics": {"auroc": best_metric + 0.1},
                    "final_loss": 0.5 - best_metric,
                    "checkpoint_path": fold_run["checkpoint_path"],
                    "checkpoint_policy": fold_run["checkpoint_policy"],
                    "checkpoint_saved": fold_run["checkpoint_saved"],
                    "terminal_checkpoint": dict(fold_run["terminal_checkpoint"]),
                    "result_path": str(fold_result_path),
                    "metrics_path": fold_run["metrics_path"],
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
        study_arm_name="feature_attention_raw_component_dagformer_quadratic",
    )
    result_path = line_graph_hpo_result_path(tmp_path, "dagformer", 0, 0)
    assert result_path.exists()
    assert payload["best_metric"] == pytest.approx(0.25)
    assert payload["best_step"] == 50
    assert isinstance(payload["best_step"], int)
    assert payload["best_metrics"][
        OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
    ] == pytest.approx(0.25)
    assert payload["fold_terminal_diagnostics_only"] is True
    assert payload["final_loss"] == pytest.approx(0.2)
    assert len(payload["fold_runs"]) == 2
    assert payload["failed_fold_count"] == 0
    assert payload["metrics_path"]
    assert payload["svd_rank_semantics"] == "none"
    assert payload["svd_rank_value"] is None
    assert payload["protocol"]["validation_metric_spec"] == dict(
        LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC
    )
    assert [
        fold_run["protocol"]["validation_metric_spec"]["evaluation_spec_sha256"]
        for fold_run in payload["fold_runs"]
    ] == [
        LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC["evaluation_spec_sha256"],
        LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC["evaluation_spec_sha256"],
    ]
    assert line_graph_hpo_result_matches_contract(
        payload,
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=protocol,
        config=config,
    )
    drifted_fold_path = line_graph_hpo_fold_result_path(tmp_path, "dagformer", 0, 0, 1)
    drifted_fold_payload = json.loads(drifted_fold_path.read_text())
    rebound_metrics_path = Path(drifted_fold_payload["fold_run"]["metrics_path"])
    rebound_metrics_payload = json.loads(rebound_metrics_path.read_text())
    rebound_protocol = json.loads(json.dumps(fold_protocols[1]))
    rebound_protocol["case_ids"] = [*rebound_protocol["case_ids"], "5"]
    rebound_metrics_payload["trainer_config"]["protocol"] = rebound_protocol
    rebound_metrics_path.write_text(
        json.dumps(rebound_metrics_payload) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match the requested settings"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
            study_arm_name="feature_attention_raw_component_dagformer_quadratic",
        )
    rebound_metrics_payload["trainer_config"]["protocol"] = fold_protocols[1]
    rebound_metrics_path.write_text(
        json.dumps(rebound_metrics_payload) + "\n", encoding="utf-8"
    )
    drifted_fold_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 0
    drifted_fold_path.write_text(
        json.dumps(drifted_fold_payload) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match the requested settings"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
            study_arm_name="feature_attention_raw_component_dagformer_quadratic",
        )
    drifted_fold_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]["contract_version"] = 1
    drifted_fold_payload["selection_metric"] = "bce"
    drifted_fold_path.write_text(
        json.dumps(drifted_fold_payload) + "\n", encoding="utf-8"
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
            study_arm_name="feature_attention_raw_component_dagformer_quadratic",
        )


def test_aggregate_line_graph_hpo_fold_results_rejects_duplicate_fold_identity(
    tmp_path,
):
    modular_selection = _hpo_selection()
    config = _hpo_config(
        "dagformer", 0, search_profile="full", modular_selection=modular_selection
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
    with pytest.raises(ValueError, match="Duplicate fold result"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
            study_arm_name="feature_attention_raw_component_dagformer_quadratic",
        )


def test_aggregate_line_graph_hpo_fold_results_writes_failure_table_for_failed_fold(
    tmp_path,
):
    modular_selection = _hpo_selection()
    config = _hpo_config(
        "dagformer", 0, search_profile="full", modular_selection=modular_selection
    )
    success_protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        modular_selection=modular_selection.to_dict(),
    )
    success_protocol["feature_source"] = FEATURE_SOURCE_RUNTIME
    failed_protocol = json.loads(json.dumps(success_protocol))
    success_path = line_graph_hpo_fold_result_path(tmp_path, "dagformer", 0, 0, 0)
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
    failed_path = line_graph_hpo_fold_result_path(tmp_path, "dagformer", 0, 0, 1)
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
                "selection_metric": failed_protocol["selection_metric"],
                "error_type": "RuntimeError",
                "error": "CUDA out of memory",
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
        study_arm_name="feature_attention_raw_component_dagformer_quadratic",
    )
    assert payload["error_type"] == "FailedFoldResults"
    assert payload["config_state"] == "failed"
    assert payload["missing_folds"] == []
    assert payload["successful_fold_count"] == 1
    assert payload["failed_fold_count"] == 1
    assert payload["failed_folds"][0]["path"] == str(failed_path)
    failed_payload = json.loads(failed_path.read_text())
    failed_payload["protocol"]["support_example_limit"] = 999
    failed_path.write_text(json.dumps(failed_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different grouped cross-validation protocol"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
            study_arm_name="feature_attention_raw_component_dagformer_quadratic",
        )


def test_aggregate_line_graph_hpo_fold_results_preserves_all_failed_budget(tmp_path):
    modular_selection = _hpo_selection()
    config = _hpo_config(
        "dagformer", 0, search_profile="full", modular_selection=modular_selection
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        modular_selection=modular_selection.to_dict(),
    )
    for fold_index in range(2):
        failed_path = line_graph_hpo_fold_result_path(
            tmp_path, "dagformer", 0, 0, fold_index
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
        study_arm_name="feature_attention_raw_component_dagformer_quadratic",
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
    tmp_path, failed_budget
):
    modular_selection = _hpo_selection()
    config = _hpo_config(
        "dagformer", 0, search_profile="full", modular_selection=modular_selection
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=2,
        modular_selection=modular_selection.to_dict(),
    )
    success_path = line_graph_hpo_fold_result_path(tmp_path, "dagformer", 0, 0, 0)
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
    failed_path = line_graph_hpo_fold_result_path(tmp_path, "dagformer", 0, 0, 1)
    failed_payload = {
        "backend": "dagformer",
        "search_profile": "full",
        "config_idx": 0,
        "seed": 0,
        "fold_index": 1,
        "config": config,
        "protocol": protocol,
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
    with pytest.raises(ValueError, match="fold results have different values of"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
            study_arm_name="feature_attention_raw_component_dagformer_quadratic",
        )


def test_aggregate_line_graph_hpo_fold_results_rejects_all_failed_protocol_tamper(
    tmp_path,
):
    arm_name = "feature_attention_raw_component_dagformer_quadratic"
    manifest = load_study_manifest(hpo_profile="screening")
    arm = manifest.arm(arm_name)
    config_idx = manifest.selected_config_indices(arm.grid)[0]
    config = enumerate_hpo_configs(arm_name)[config_idx]
    protocol = _study_protocol(config, hpo_profile="screening")
    protocol["study"]["selected_step_field"] = "terminal_step"
    for fold_index in manifest.grouped_fold_indices:
        failed_path = line_graph_hpo_fold_result_path(
            tmp_path,
            arm.grid,
            config_idx,
            0,
            fold_index,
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
        match="study settings differ from the study manifest: \\['selected_step_field'\\]",
    ):
        aggregate_line_graph_hpo_fold_results(
            backend=arm.grid,
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=config_idx,
            seed=0,
            modular_selection=arm.modular_selection,
            expected_seeds=1,
            study_arm_name=arm_name,
            hpo_profile="screening",
        )


def test_aggregate_line_graph_hpo_fold_results_reuses_existing_seed_result(tmp_path):
    modular_selection = _hpo_selection()
    config = _hpo_config(
        "dagformer", 0, search_profile="full", modular_selection=modular_selection
    )
    protocol = _grouped_protocol(
        backend="dagformer",
        config=config,
        n_folds=1,
        modular_selection=modular_selection.to_dict(),
    )
    fold_result_path = line_graph_hpo_fold_result_path(tmp_path, "dagformer", 0, 0, 0)
    _write_valid_fold_result_file(
        fold_result_path,
        config=config,
        protocol=protocol,
        config_idx=0,
        seed=0,
        fold_index=0,
        best_step=int(protocol["eval_every_steps"]),
    )
    result_path = line_graph_hpo_result_path(tmp_path, "dagformer", 0, 0)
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
    payload = aggregate_line_graph_hpo_fold_results(
        backend="dagformer",
        output_dir=str(tmp_path),
        search_profile="full",
        config_idx=0,
        seed=0,
        modular_selection=modular_selection,
        expected_seeds=1,
        study_arm_name="feature_attention_raw_component_dagformer_quadratic",
    )
    assert payload["best_metric"] == 0.3


def test_aggregate_line_graph_hpo_fold_results_rejects_stale_seed_result_protocol(
    tmp_path,
):
    modular_selection = _hpo_selection()
    config = _hpo_config(
        "dagformer", 0, search_profile="full", modular_selection=modular_selection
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
    fold_result_path = line_graph_hpo_fold_result_path(tmp_path, "dagformer", 0, 0, 0)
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
    result_path = line_graph_hpo_result_path(tmp_path, "dagformer", 0, 0)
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
    with pytest.raises(ValueError, match="Refusing to overwrite the successful result"):
        aggregate_line_graph_hpo_fold_results(
            backend="dagformer",
            output_dir=str(tmp_path),
            search_profile="full",
            config_idx=0,
            seed=0,
            modular_selection=modular_selection,
            expected_seeds=1,
            study_arm_name="feature_attention_raw_component_dagformer_quadratic",
        )
