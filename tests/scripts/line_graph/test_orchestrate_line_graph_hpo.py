from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from config.line_graph_hpo import (
    LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    count_line_graph_hpo_configs,
    get_line_graph_hpo_config,
    line_graph_hpo_alignment_input_dim,
)
from mi.data.feature_bank import INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    default_modular_pipeline_selection,
    modular_pipeline_selection_from_mapping,
)
from mi.importance.training.line_graph_experiment import (
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    current_component_edge_pipeline_contract,
)
from scripts.line_graph.orchestrate_line_graph_hpo import (
    LAUNCH_SOURCE_CHECKOUT_FILENAME,
    _repo_root,
    _require_frozen_checkout_if_requested,
    _selection_subset_manifest,
    get_incomplete_line_graph_hpo_fold_tasks,
    get_incomplete_line_graph_hpo_tasks,
    main,
    parse_args,
)
from scripts.line_graph.utils import FrozenSourceCheckoutError
from scripts.line_graph.line_graph_grid_search import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
    _write_grouped_cv_metrics_artifact,
    line_graph_hpo_fold_result_path,
    line_graph_hpo_result_path,
)
from tests.scripts.line_graph.source_checkout_fixtures import (
    fake_source_checkout,
    patch_source_checkout_provenance,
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


@pytest.fixture(autouse=True)
def _use_fast_source_checkout(monkeypatch):
    patch_source_checkout_provenance(
        monkeypatch,
        "scripts.line_graph.orchestrate_line_graph_hpo.build_source_checkout_provenance",
        "scripts.line_graph.line_graph_hpo_utils.build_source_checkout_provenance",
    )


def _current_hpo_result_metadata(protocol: dict[str, object]) -> dict[str, object]:
    selection = modular_pipeline_selection_from_mapping(
        dict(protocol["modular_selection"])
    )
    assert selection is not None
    metadata: dict[str, object] = {
        "modular_selection": selection.to_dict(),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                selection,
                endpoint_pooling=protocol.get("endpoint_pooling"),
                endpoint_combiner=protocol.get("endpoint_combiner"),
            )
        ),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": selection.graph_connectivity,
        "is_graph_agnostic_control": selection.is_graph_agnostic_control,
    }
    # A feature-attention protocol records its alignment width on the result as
    # well as in the protocol, and the reuse gate compares both against the
    # selection contract.
    alignment_input_dim = protocol.get("alignment_input_dim")
    if alignment_input_dim is not None:
        metadata["alignment_input_dim"] = alignment_input_dim
    return metadata


def _write_bound_fold_metrics(
    metrics_path,
    *,
    protocol: dict[str, object],
    config_idx: int,
    seed: int,
    fold_index: int,
    best_metric: float = 0.1,
) -> dict[str, object]:
    max_steps = int(protocol["max_steps"])
    eval_every_steps = int(protocol["eval_every_steps"])
    scheduled_steps = list(range(eval_every_steps, max_steps + 1, eval_every_steps))
    if not scheduled_steps or scheduled_steps[-1] != max_steps:
        scheduled_steps.append(max_steps)
    best_step = scheduled_steps[0]
    terminal_position = min(
        int(protocol["patience_evals"]),
        len(scheduled_steps) - 1,
    )
    observed_steps = scheduled_steps[: terminal_position + 1]
    selection_metric = str(protocol["selection_metric"])
    train_case_ids = list(protocol["case_ids"])
    val_case_ids = list(protocol["case_ids"])
    best_metrics = {
        selection_metric: best_metric,
        f"val_{selection_metric}": best_metric,
        "val_group_count": 1.0,
    }
    resolved_metrics_path = metrics_path.resolve()
    resolved_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_metrics_path.write_text(
        json.dumps(
            {
                "backend": str(protocol["backend"]),
                "metrics_path": str(resolved_metrics_path),
                **_current_hpo_result_metadata(protocol),
                "case_ids": train_case_ids,
                "trainer_config": {
                    "backend": str(protocol["backend"]),
                    "config_idx": config_idx,
                    "seed": seed,
                    "fold_index": fold_index,
                    "case_ids": list(protocol["case_ids"]),
                    "train_case_ids": train_case_ids,
                    "val_case_ids": val_case_ids,
                    "modular_selection": dict(protocol["modular_selection"]),
                    "selection_metric": selection_metric,
                    "max_steps": protocol["max_steps"],
                    "eval_every_steps": protocol["eval_every_steps"],
                    "patience_evals": protocol["patience_evals"],
                    "early_stopping_min_delta": protocol[
                        "early_stopping_min_delta"
                    ],
                    "protocol": dict(protocol),
                },
                "best_step": best_step,
                "best_metric": best_metric,
                "best_metrics": best_metrics,
                "final_loss": 0.3,
                "final_metrics": {selection_metric: best_metric},
                "validation_history": [
                    {
                        "step": step,
                        "metrics": {
                            selection_metric: (
                                best_metric if position == 0 else best_metric - 0.1
                            ),
                            f"val_{selection_metric}": (
                                best_metric if position == 0 else best_metric - 0.1
                            ),
                            "val_group_count": 1.0,
                        },
                    }
                    for position, step in enumerate(observed_steps)
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Mirrors the fold_payload the grouped-CV runner builds, which carries the
    # protocol on every fold run. The aggregator requires it and refuses a fold
    # run without one, so a double that omits it can never reach the checks it
    # exists to exercise.
    return {
        "fold_index": fold_index,
        "train_case_ids": train_case_ids,
        "val_case_ids": val_case_ids,
        "protocol": dict(protocol),
        "best_metric": best_metric,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "final_metrics": {selection_metric: best_metric},
        "final_loss": 0.3,
        "diagnostics": {"n_val_leakage_groups": 1.0},
        "metrics_path": str(resolved_metrics_path),
    }


def _write_success_result(
    result_path,
    *,
    backend: str,
    config_idx: int,
    seed: int,
    search_profile: str = "full",
    modular_selection=None,
    protocol: dict[str, object] | None = None,
    config: dict[str, object] | None = None,
):
    resolved_protocol = (
        _requested_protocol(modular_selection=modular_selection)
        if protocol is None
        else protocol
    )
    resolved_config = (
        get_line_graph_hpo_config(
            backend,
            config_idx,
            search_profile=search_profile,
            modular_selection=modular_selection,
        )
        if config is None
        else config
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fold_runs = [
        _write_bound_fold_metrics(
            result_path.parent
            / f"{result_path.stem}_fold_{fold_index}_metrics.json",
            protocol=resolved_protocol,
            config_idx=config_idx,
            seed=seed,
            fold_index=fold_index,
        )
        for fold_index in range(int(resolved_protocol["n_folds"]))
    ]
    selected_step = int(fold_runs[0]["best_step"])
    selected_metric = float(fold_runs[0]["best_metric"])
    selected_metrics = dict(fold_runs[0]["best_metrics"])
    selected_metrics["val_group_count"] = float(len(fold_runs))
    metrics_path = _write_grouped_cv_metrics_artifact(
        result_path.parent / f"{result_path.stem}_metrics.json",
        fold_runs=fold_runs,
        backend=backend,
        case_ids=list(resolved_protocol["case_ids"]),
        best_step=selected_step,
        best_metric=selected_metric,
        best_metrics=selected_metrics,
        final_loss=0.3,
        final_metrics={},
        trainer_config={
            "backend": backend,
            "config_idx": config_idx,
            "seed": seed,
            "case_ids": list(resolved_protocol["case_ids"]),
            "modular_selection": dict(resolved_protocol["modular_selection"]),
            "selection_metric": str(resolved_protocol["selection_metric"]),
            "max_steps": resolved_protocol["max_steps"],
            "eval_every_steps": resolved_protocol["eval_every_steps"],
            "patience_evals": resolved_protocol["patience_evals"],
            "early_stopping_min_delta": resolved_protocol[
                "early_stopping_min_delta"
            ],
        },
        protocol=resolved_protocol,
        tracking={},
    )
    result_path.write_text(
        json.dumps(
            {
                "backend": backend,
                "search_profile": search_profile,
                "protocol": resolved_protocol,
                **_current_hpo_result_metadata(resolved_protocol),
                "config_idx": config_idx,
                "seed": seed,
                "config": resolved_config,
                "selection_metric": str(resolved_protocol["selection_metric"]),
                "best_metric": selected_metric,
                "best_step": selected_step,
                "best_metrics": selected_metrics,
                "selection_metric_contract_ok": True,
                "n_folds": int(resolved_protocol["n_folds"]),
                "metrics_path": str(metrics_path),
                "fold_runs": fold_runs,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_success_fold_result(
    result_path,
    *,
    backend: str,
    config_idx: int,
    seed: int,
    fold_index: int,
    search_profile: str = "full",
    modular_selection=None,
    protocol: dict[str, object],
):
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fold_run = _write_bound_fold_metrics(
        result_path.parent / f"{result_path.stem}_metrics.json",
        protocol=protocol,
        config_idx=config_idx,
        seed=seed,
        fold_index=fold_index,
    )
    result_path.write_text(
        json.dumps(
            {
                "backend": backend,
                "search_profile": search_profile,
                "protocol": protocol,
                **_current_hpo_result_metadata(protocol),
                "config_idx": config_idx,
                "seed": seed,
                "fold_index": fold_index,
                "config": get_line_graph_hpo_config(
                    backend,
                    config_idx,
                    search_profile=search_profile,
                    modular_selection=modular_selection,
                ),
                "selection_metric": str(protocol["selection_metric"]),
                "selection_metric_contract_ok": True,
                "n_folds": int(protocol["n_folds"]),
                "fold_run": fold_run,
                "metrics_path": fold_run["metrics_path"],
                "best_metric": fold_run["best_metric"],
                "best_step": fold_run["best_step"],
                "best_metrics": fold_run["best_metrics"],
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _requested_protocol(*, modular_selection=None) -> dict[str, object]:
    resolved_selection = (
        default_modular_pipeline_selection()
        if modular_selection is None
        else modular_selection
    )
    feature_attention = (
        resolved_selection.feature_alignment == FEATURE_ALIGNMENT_FEATURE_ATTENTION
    )
    return {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "backend": "dagformer",
        "search_profile": "full",
        "feature_bank_root": "/tmp/fb",
        "case_ids": ["3", "4"],
        "feature_bank_identity": {
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": ["3", "4"],
            "case_manifest_hashes": {"3": "hash-3", "4": "hash-4"},
            "combined_sha256": "combined",
        },
        "selection_metric": "auroc",
        "n_folds": 10,
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": resolved_selection.graph_connectivity,
        "is_graph_agnostic_control": resolved_selection.is_graph_agnostic_control,
        "modular_selection": (
            default_modular_pipeline_selection().to_dict()
            if modular_selection is None
            else modular_selection.to_dict()
        ),
        # A feature-attention protocol must carry the whole contract:
        # the validator requires the contract token and every knob, and the
        # orchestrator resolves a zero --alignment-input-dim to the
        # dimension before recording it. A non-feature-attention protocol must
        # carry none of them.
        "alignment_input_dim": (
            line_graph_hpo_alignment_input_dim(resolved_selection)
            if feature_attention
            else None
        ),
        "feature_attention_contract": (
            FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
            if feature_attention
            else None
        ),
        "feature_attention_max_batch_size": (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
            if feature_attention
            else None
        ),
        "feature_attention_role_dim": (
            LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM if feature_attention else None
        ),
        "feature_attention_num_layers": (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            if feature_attention
            else None
        ),
        "feature_attention_num_heads": (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            if feature_attention
            else None
        ),
        "support_example_limit": 4,
        "max_steps": 1000,
        "eval_every_steps": 50,
        "patience_evals": 10,
        "early_stopping_min_delta": 0.0,
        "prewarm_support_cache": True,
        "structural_split_spec_path": "/tmp/split.json",
        "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
        "held_out_skeleton_ids": ["67"],
        "train_support_scope": "support_example_limit",
        "validation_support_scope": "sampled_eval",
        "validation_example_count": INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
        "source_checkout": fake_source_checkout(),
    }


def _requested_study_contract_kwargs() -> dict[str, object]:
    protocol = _requested_protocol()
    return {
        "feature_bank_root": protocol["feature_bank_root"],
        "train_case_ids": list(protocol["case_ids"]),
        "val_case_ids": list(protocol["case_ids"]),
        "modular_selection": default_modular_pipeline_selection(),
        "alignment_input_dim": protocol["alignment_input_dim"],
        "max_steps": protocol["max_steps"],
        "eval_every_steps": protocol["eval_every_steps"],
        "patience_evals": protocol["patience_evals"],
        "prewarm_support_cache": protocol["prewarm_support_cache"],
        "structural_split_spec": protocol["structural_split_spec_path"],
    }


def test_get_incomplete_line_graph_hpo_tasks_detects_missing_and_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "out"
    dag_dir = output_dir / "line_graph_hpo" / "dagformer" / "results"
    dag_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(),
    )
    _write_success_result(
        dag_dir / "config_000.json",
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=_requested_protocol(),
    )
    (dag_dir / "config_001.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "config_idx": 1,
                "seed": 0,
                "config": get_line_graph_hpo_config("dagformer", 1),
                "protocol": _requested_protocol(),
                "error": "boom",
            }
        )
        + "\n"
    )

    tasks = get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        feature_bank_root="/tmp/fb",
        train_case_ids=["3", "4"],
        val_case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        max_steps=1000,
        eval_every_steps=50,
        patience_evals=10,
        prewarm_support_cache=True,
        structural_split_spec="/tmp/split.json",
    )

    assert ("dagformer", 0, 0) not in tasks
    assert ("dagformer", 1, 0) in tasks


def test_get_incomplete_line_graph_hpo_fold_tasks_skips_complete_fold_shards(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    modular_selection = default_modular_pipeline_selection()
    protocol = _requested_protocol(modular_selection=modular_selection)
    protocol["n_folds"] = 2
    fold0_path = line_graph_hpo_fold_result_path(
        output_dir,
        "dagformer",
        0,
        0,
        0,
        modular_selection=modular_selection,
    )
    fold0_path.parent.mkdir(parents=True, exist_ok=True)
    _write_success_fold_result(
        fold0_path,
        backend="dagformer",
        config_idx=0,
        seed=0,
        fold_index=0,
        modular_selection=modular_selection,
        protocol=protocol,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: protocol,
    )

    tasks = get_incomplete_line_graph_hpo_fold_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        feature_bank_root="/tmp/fb",
        train_case_ids=["3", "4"],
        val_case_ids=["3", "4"],
        modular_selection=modular_selection,
        alignment_input_dim=None,
        max_steps=1000,
        eval_every_steps=50,
        patience_evals=10,
        prewarm_support_cache=True,
        structural_split_spec="/tmp/split.json",
        allowed_config_indices={"dagformer": {0}},
    )

    assert ("dagformer", 0, 0, 0) not in tasks
    assert ("dagformer", 0, 0, 1) in tasks


def test_parse_args_uses_heavy_job_defaults(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            "/tmp/out",
        ],
    )

    args = parse_args()

    assert args.partition == "gpu_primary,gpu_secondary"
    assert args.gres == "gpu:1"
    assert args.resource_routing == "auto"
    assert args.high_memory_partition == "gpu_highmem"
    assert args.high_memory_gres == "gpu:H100:1"
    assert args.retry_cuda_oom is True
    assert args.oom_retry_partition == "gpu_highmem"
    assert args.oom_retry_gres == "gpu:H100:1"
    assert args.feature_source == "runtime"
    assert args.time_limit is None
    assert args.aggregate_time_limit is None
    assert args.prewarm_support_cache is False
    assert args.support_example_limit == 4
    assert args.validation_example_count == INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
    assert args.max_steps == LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS
    assert args.eval_every_steps == LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS
    assert args.patience_evals == LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS
    assert args.early_stopping_min_delta == LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA
    assert args.aggregate_gres == ""
    assert args.graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("max_steps", True, id="boolean-max-steps"),
        pytest.param("max_steps", 1000.5, id="fractional-max-steps"),
        pytest.param("eval_every_steps", 50.5, id="fractional-cadence"),
        pytest.param("patience_evals", True, id="boolean-patience"),
        pytest.param("early_stopping_min_delta", True, id="boolean-min-delta"),
    ],
)
def test_get_incomplete_line_graph_hpo_tasks_rejects_coercible_schedule_values(
    tmp_path,
    field_name,
    invalid_value,
):
    schedule = {
        "max_steps": LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
        "eval_every_steps": LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
        "patience_evals": LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
        "early_stopping_min_delta": LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
        field_name: invalid_value,
    }

    with pytest.raises(ValueError):
        get_incomplete_line_graph_hpo_tasks(
            str(tmp_path),
            ["dagformer"],
            search_profile="smoke",
            n_seeds=1,
            feature_source="runtime",
            train_case_ids=["3"],
            val_case_ids=["4"],
            modular_selection=default_modular_pipeline_selection(),
            prewarm_support_cache=False,
            **schedule,
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("support_example_limit", True, id="boolean-support-count"),
        pytest.param(
            "support_example_limit",
            LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT + 0.5,
            id="fractional-support-count",
        ),
        pytest.param("validation_example_count", True, id="boolean-validation-count"),
        pytest.param(
            "validation_example_count",
            INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT + 0.5,
            id="fractional-validation-count",
        ),
    ],
)
def test_get_incomplete_line_graph_hpo_tasks_rejects_coercible_maintained_counts(
    tmp_path,
    field_name,
    invalid_value,
):
    counts = {
        "support_example_limit": LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
        "validation_example_count": INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
        field_name: invalid_value,
    }

    with pytest.raises(ValueError, match="literal positive integer"):
        get_incomplete_line_graph_hpo_tasks(
            str(tmp_path),
            ["dagformer"],
            search_profile="smoke",
            n_seeds=1,
            feature_source="runtime",
            train_case_ids=["3"],
            val_case_ids=["4"],
            modular_selection=default_modular_pipeline_selection(),
            max_steps=LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
            eval_every_steps=LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
            patience_evals=LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
            prewarm_support_cache=False,
            **counts,
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param(
            "support_example_limit",
            LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT + 0.5,
            id="fractional-support-count",
        ),
        pytest.param(
            "validation_example_count",
            INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT + 0.5,
            id="fractional-validation-count",
        ),
    ],
)
def test_get_incomplete_line_graph_hpo_fold_tasks_inherits_eager_contract_validation(
    tmp_path,
    field_name,
    invalid_value,
):
    counts = {field_name: invalid_value}

    with pytest.raises(ValueError, match="literal positive integer"):
        get_incomplete_line_graph_hpo_fold_tasks(
            str(tmp_path),
            ["dagformer"],
            search_profile="smoke",
            n_seeds=1,
            feature_source="runtime",
            train_case_ids=["3"],
            val_case_ids=["4"],
            modular_selection=default_modular_pipeline_selection(),
            max_steps=LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
            eval_every_steps=LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
            patience_evals=LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
            prewarm_support_cache=False,
            **counts,
        )


def test_orchestrate_line_graph_hpo_split_folds_submits_fold_and_aggregate_arrays(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    protocol = _requested_protocol()
    protocol["n_folds"] = 2

    def _fake_submit_slurm_array(**kwargs):
        calls.append(kwargs)
        if kwargs["phase"] == "line_graph_hpo_fold":
            return ("fold-job", len(kwargs["tasks"]))
        return ("aggregate-job", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: protocol,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--search-profile",
            "full",
            "--config-indices-json",
            str(config_indices_path),
            "--split-folds",
            "--gres",
            "gpu:h100:1",
            "--aggregate-gres",
            "gpu:1",
        ],
    )

    main()

    assert [call["phase"] for call in calls] == [
        "line_graph_hpo_fold",
        "line_graph_hpo_fold_aggregate",
    ]
    assert calls[0]["field_names"] == ["backend", "config_idx", "seed", "fold_index"]
    assert calls[0]["gres"] == "gpu:h100:1"
    assert calls[0]["tasks"] == [
        ("dagformer", 0, 0, 0),
        ("dagformer", 0, 0, 1),
    ]
    assert calls[0]["max_parallel_tasks"] is None
    assert calls[1]["field_names"] == ["backend", "config_idx", "seed"]
    assert calls[1]["tasks"] == [("dagformer", 0, 0)]
    assert calls[1]["dependency_job_ids"] == ["fold-job"]
    assert calls[1]["dependency_type"] == "afterany"
    assert calls[1]["partition"] == "cpu_partition"
    assert calls[1]["gres"] == "gpu:1"
    assert "max_parallel_tasks" not in calls[1]
    assert "--aggregate-fold-results" in calls[1]["extra_cli_args"]


def test_orchestrate_line_graph_hpo_writes_and_passes_frozen_source_checkout(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    frozen_checkout = _source_checkout("launch")
    source_calls = {"count": 0}

    def _fake_source_checkout():
        source_calls["count"] += 1
        return frozen_checkout

    def _fake_protocol(**kwargs):
        protocol = _requested_protocol()
        protocol["n_folds"] = 2
        protocol["source_checkout"] = kwargs["source_checkout"]
        return protocol

    def _fake_submit_slurm_array(**kwargs):
        calls.append(kwargs)
        if kwargs["phase"] == "line_graph_hpo_fold":
            return ("fold-job", len(kwargs["tasks"]))
        return ("aggregate-job", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_source_checkout_provenance",
        _fake_source_checkout,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        _fake_protocol,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--search-profile",
            "full",
            "--config-indices-json",
            str(config_indices_path),
            "--split-folds",
        ],
    )

    main()

    source_checkout_path = tmp_path / "out" / LAUNCH_SOURCE_CHECKOUT_FILENAME
    assert source_calls["count"] == 1
    assert json.loads(source_checkout_path.read_text()) == frozen_checkout
    assert [call["phase"] for call in calls] == [
        "line_graph_hpo_fold",
        "line_graph_hpo_fold_aggregate",
    ]
    for call in calls:
        extra_args = call["extra_cli_args"]
        assert extra_args[extra_args.index("--source-checkout-json") + 1] == str(
            source_checkout_path
        )


def test_orchestrate_line_graph_hpo_rejects_non_normal_qos(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path / "out"),
            "--qos",
            "priority_qos",
        ],
    )

    with pytest.raises(ValueError, match="--qos must be normal"):
        main()


def test_orchestrate_line_graph_hpo_rejects_explicit_walltime(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--time-limit",
            "1-00:00:00",
        ],
    )

    with pytest.raises(ValueError, match="cluster default walltime"):
        main()


def test_orchestrate_line_graph_hpo_rejects_explicit_aggregate_walltime(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--aggregate-time-limit",
            "1-00:00:00",
        ],
    )

    with pytest.raises(ValueError, match="cluster default walltime"):
        main()


def test_orchestrate_line_graph_hpo_rejects_array_concurrency_cap(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--max-parallel-tasks",
            "4",
        ],
    )

    with pytest.raises(ValueError, match="uncapped SLURM arrays"):
        main()


def test_orchestrate_line_graph_hpo_all_maintained_selections_fans_out(
    tmp_path,
    monkeypatch,
):
    launched: list[object] = []

    def _fake_launch_one_selection(args):
        launched.append(args)

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo._launch_one_selection",
        _fake_launch_one_selection,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--search-profile",
            "coarse",
            "--all-maintained-selections",
            "--dry-run",
        ],
    )

    main()

    assert [args.output_dir for args in launched] == [
        str(tmp_path / "out" / entry.name)
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]
    assert [
        (
            args.feature_creation,
            args.feature_alignment,
            args.graph_transformation,
            args.graph_connectivity,
            args.backends,
            args.alignment_input_dim,
        )
        for args in launched
    ] == [
        (
            entry.modular_selection.feature_creation,
            entry.modular_selection.feature_alignment,
            entry.modular_selection.graph_transformation,
            entry.modular_selection.graph_connectivity,
            entry.modular_selection.graph_learning,
            int(entry.alignment_input_dim or 0),
        )
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]
    manifest = json.loads(
        (tmp_path / "out" / "maintained_hpo_launch.json").read_text()
    )
    assert manifest["mode"] == "all_maintained_selections"
    assert manifest["walltime_policy"] == "cluster_default"
    assert manifest["array_concurrency_policy"] == "uncapped"
    assert manifest["preemption_policy"] == "slurm_requeue_retryable"
    assert set(manifest["backends"]) == {
        entry.modular_selection.graph_learning
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    }
    assert [row["name"] for row in manifest["selections"]] == [
        entry.name for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]
    assert manifest["selection_count"] == len(
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    )
    assert "selection_name_filter" not in manifest
    # No named reproducibility subset is defined, but the launch contract still
    # carries the (empty) field on the manifest and on every row.
    assert manifest["selection_subsets"] == _selection_subset_manifest() == {}
    assert all(
        row["selection_subsets"] == [] for row in manifest["selections"]
    )
    dirgnn_rows = [
        row
        for row in manifest["selections"]
        if row["backend"] == GRAPH_LEARNING_DIRGNN
    ]
    assert len(LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES) == 10
    assert len(LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES) == 10
    assert len(dirgnn_rows) == 4
    assert all(
        row["modular_selection"]["feature_creation"] == FEATURE_CREATION_RAW
        and row["modular_selection"]["feature_alignment"]
        == FEATURE_ALIGNMENT_FEATURE_ATTENTION
        for row in manifest["selections"]
    )
    for row in manifest["selections"]:
        backend = row["backend"]
        assert list(row["backend_paths"]) == [backend]
        assert row["backend_paths"][backend]["grid_dir"] == str(
            tmp_path
            / "out"
            / row["name"]
            / "line_graph_hpo"
            / "coarse"
            / backend
        )
        assert row["fold_results_dirs"][backend] == str(
            tmp_path
            / "out"
            / row["name"]
            / "line_graph_hpo"
            / "coarse"
            / backend
            / "fold_results"
        )
        assert row["backend_summaries"][backend] == str(
            tmp_path
            / "out"
            / row["name"]
            / "line_graph_hpo"
            / "coarse"
            / backend
            / "summary.json"
        )
        assert row["result_dirs"][backend] == str(
            tmp_path
            / "out"
            / row["name"]
            / "line_graph_hpo"
            / "coarse"
            / backend
            / "results"
        )


def test_orchestrate_line_graph_hpo_all_maintained_selection_name_filter_preserves_catalog_order(
    tmp_path,
    monkeypatch,
):
    launched: list[object] = []

    def _fake_launch_one_selection(args):
        launched.append(args)

    requested_entries = [
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES[3],
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES[1],
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES[0],
    ]
    expected_entries = [
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES[0],
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES[1],
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES[3],
    ]
    selection_names_path = tmp_path / "selection_names.json"
    selection_names_path.write_text(
        json.dumps([entry.name for entry in requested_entries]) + "\n"
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo._launch_one_selection",
        _fake_launch_one_selection,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--all-maintained-selections",
            "--all-maintained-selection-names-json",
            str(selection_names_path),
            "--dry-run",
        ],
    )

    main()

    expected_names = [entry.name for entry in expected_entries]
    assert [args.output_dir for args in launched] == [
        str(tmp_path / "out" / name) for name in expected_names
    ]
    manifest = json.loads(
        (tmp_path / "out" / "maintained_hpo_launch.json").read_text()
    )
    assert manifest["selection_count"] == len(expected_entries)
    assert [row["name"] for row in manifest["selections"]] == expected_names
    assert manifest["selection_name_filter"] == {
        "source_path": str(selection_names_path),
        "requested_selection_names": [entry.name for entry in requested_entries],
        "selected_selection_names": expected_names,
        "selected_selection_name_sha256": hashlib.sha256(
            json.dumps(expected_names, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def test_orchestrate_line_graph_hpo_all_maintained_selection_name_filter_supports_dirgnn_backend(
    tmp_path,
    monkeypatch,
):
    launched: list[object] = []
    dirgnn_entries = [
        entry
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
        if entry.modular_selection.graph_learning == GRAPH_LEARNING_DIRGNN
    ]
    assert dirgnn_entries
    selection_names_path = tmp_path / "selection_names.json"
    selection_names_path.write_text(
        json.dumps([entry.name for entry in dirgnn_entries]) + "\n"
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo._launch_one_selection",
        lambda args: launched.append(args),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--search-profile",
            "coarse",
            "--all-maintained-selections",
            "--all-maintained-selection-names-json",
            str(selection_names_path),
            "--dry-run",
        ],
    )

    main()

    expected_names = [entry.name for entry in dirgnn_entries]
    assert [args.backends for args in launched] == [GRAPH_LEARNING_DIRGNN] * len(
        dirgnn_entries
    )
    manifest = json.loads(
        (tmp_path / "out" / "maintained_hpo_launch.json").read_text()
    )
    assert manifest["backends"] == [GRAPH_LEARNING_DIRGNN]
    assert manifest["selection_count"] == len(dirgnn_entries)
    assert [row["name"] for row in manifest["selections"]] == expected_names
    assert [
        row["modular_selection"]["graph_learning"]
        for row in manifest["selections"]
    ] == [GRAPH_LEARNING_DIRGNN] * len(dirgnn_entries)


@pytest.mark.parametrize(
    ("payload", "as_json", "match"),
    (
        (
            [
                LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES[0].name,
                LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES[0].name,
            ],
            True,
            "Duplicate maintained HPO selection names",
        ),
        (["not_a_maintained_hpo_selection"], True, "maintained HPO selection catalog"),
        ([], True, "at least one maintained HPO selection name"),
        ("not a json array", True, "must contain a JSON array"),
        ([LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES[0].name, 1], True, "item 1"),
        ("{", False, "must contain a JSON array"),
    ),
)
def test_orchestrate_line_graph_hpo_all_maintained_selection_name_filter_rejects_invalid_json(
    tmp_path,
    monkeypatch,
    payload,
    as_json,
    match,
):
    launched: list[object] = []
    selection_names_path = tmp_path / "selection_names.json"
    text = json.dumps(payload) + "\n" if as_json else str(payload)
    selection_names_path.write_text(text)
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo._launch_one_selection",
        lambda args: launched.append(args),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--all-maintained-selections",
            "--all-maintained-selection-names-json",
            str(selection_names_path),
        ],
    )

    with pytest.raises(ValueError, match=match):
        main()
    assert launched == []
    assert not (tmp_path / "out").exists()


def test_orchestrate_line_graph_hpo_selection_name_filter_requires_all_maintained(
    tmp_path,
    monkeypatch,
):
    selection_names_path = tmp_path / "selection_names.json"
    selection_names_path.write_text(
        json.dumps([LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES[0].name]) + "\n"
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--all-maintained-selection-names-json",
            str(selection_names_path),
        ],
    )

    with pytest.raises(ValueError, match="requires --all-maintained-selections"):
        main()


def test_orchestrate_line_graph_hpo_all_maintained_selections_rejects_selection_specific_inputs(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--all-maintained-selections",
            "--selection-summary",
            str(tmp_path / "summary.json"),
        ],
    )

    with pytest.raises(ValueError, match="selection-specific"):
        main()


def test_orchestrate_line_graph_hpo_all_maintained_selections_rejects_custom_backends(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            GRAPH_LEARNING_DIRGNN,
            "--all-maintained-selections",
        ],
    )

    with pytest.raises(ValueError, match="owns the backend"):
        main()


# --feature-creation and --feature-alignment are absent here. The guard detects an
# explicit selection flag by comparing its value against the default, and each of those
# two admits exactly one value, which is that default. Passing it is indistinguishable
# from omitting it, so a case for either would assert a rejection the orchestrator
# cannot make. The tripwire below fires when that stops being true.
@pytest.mark.parametrize(
    "extra_args",
    (
        ["--graph-transformation", GRAPH_TRANSFORMATION_HETEROGRAPH],
        ["--graph-connectivity", GRAPH_CONNECTIVITY_NO_EDGES],
        ["--alignment-input-dim", "96"],
        ["--top-k-configs", "2"],
    ),
)
def test_orchestrate_line_graph_hpo_all_maintained_selections_rejects_explicit_selection_flags(
    tmp_path,
    monkeypatch,
    extra_args,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--all-maintained-selections",
            *extra_args,
        ],
    )

    with pytest.raises(ValueError, match="all-maintained-selections"):
        main()


def _argparse_admissible_choices(stderr: str) -> list[str]:
    """Reads the parser's own choices out of the error text.
    Both the quoted and unquoted renderings are accepted, so this does not pin one Python
    version's phrasing.
    """
    _, _, tail = stderr.partition("choose from")
    listed = tail.split(")", 1)[0]
    return [value.strip().strip("'\"") for value in listed.split(",") if value.strip()]


def test_single_choice_selection_flags_cannot_be_told_apart_from_their_defaults(
    capsys,
):
    """``--feature-creation`` and ``--feature-alignment`` admit one value each, which is
    also their default, so the guard cannot distinguish a caller who passed the flag from
    one who omitted it.
    Those two cases are therefore absent from the parametrization above.

    This test fails the moment either flag admits a second value.
    The fix is then to restore the two cases and give both arguments a sentinel default,
    so the guard detects a passed flag by its presence and not by its value.
    """
    minimal = ["--feature-bank-root", "/tmp/fb", "--output-dir", "/tmp/out"]
    defaults = parse_args(minimal)
    explicit = parse_args(
        [
            *minimal,
            "--feature-creation",
            FEATURE_CREATION_RAW,
            "--feature-alignment",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        ]
    )

    assert vars(explicit) == vars(defaults)

    for flag, field in (
        ("--feature-creation", "feature_creation"),
        ("--feature-alignment", "feature_alignment"),
    ):
        with pytest.raises(SystemExit):
            parse_args([*minimal, flag, "not-a-maintained-value"])
        assert _argparse_admissible_choices(capsys.readouterr().err) == [
            getattr(defaults, field)
        ]


def test_get_incomplete_line_graph_hpo_tasks_treats_corrupt_json_as_incomplete(tmp_path):
    output_dir = tmp_path / "out"
    dag_dir = output_dir / "line_graph_hpo" / "dagformer" / "results"
    dag_dir.mkdir(parents=True)
    (dag_dir / "config_000.json").write_text("{not-json\n")

    tasks = get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        **_requested_study_contract_kwargs(),
    )

    assert ("dagformer", 0, 0) in tasks


def test_get_incomplete_line_graph_hpo_tasks_rejects_stale_modular_selection(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    stale_selection = default_modular_pipeline_selection()
    requested_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(modular_selection=requested_selection)
        | {"alignment_input_dim": line_graph_hpo_alignment_input_dim(requested_selection)},
    )
    result_path = line_graph_hpo_result_path(
        output_dir,
        "dagformer",
        0,
        0,
        modular_selection=requested_selection,
    )
    result_path.parent.mkdir(parents=True)
    _write_success_result(
        result_path,
        backend="dagformer",
        config_idx=0,
        seed=0,
        modular_selection=stale_selection,
        protocol=_requested_protocol(modular_selection=stale_selection),
    )

    with pytest.raises(ValueError, match="different study contract"):
        get_incomplete_line_graph_hpo_tasks(
            str(output_dir),
            ["dagformer"],
            search_profile="full",
            n_seeds=1,
            modular_selection=requested_selection,
            feature_bank_root="/tmp/fb",
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            alignment_input_dim=line_graph_hpo_alignment_input_dim(requested_selection),
            max_steps=1000,
            eval_every_steps=50,
            patience_evals=10,
            prewarm_support_cache=True,
            structural_split_spec="/tmp/split.json",
        )


def test_get_incomplete_line_graph_hpo_tasks_rejects_stale_feature_bank_root(tmp_path, monkeypatch):
    output_dir = tmp_path / "out"
    dag_dir = output_dir / "line_graph_hpo" / "dagformer" / "results"
    dag_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(),
    )
    _write_success_result(
        dag_dir / "config_000.json",
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=_requested_protocol() | {"feature_bank_root": "/tmp/old_fb"},
    )

    with pytest.raises(ValueError, match="different study contract"):
        get_incomplete_line_graph_hpo_tasks(
            str(output_dir),
            ["dagformer"],
            search_profile="full",
            n_seeds=1,
            feature_bank_root="/tmp/fb",
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            modular_selection=default_modular_pipeline_selection(),
            alignment_input_dim=None,
            max_steps=1000,
            eval_every_steps=50,
            patience_evals=10,
            prewarm_support_cache=True,
            structural_split_spec="/tmp/split.json",
        )


def test_get_incomplete_line_graph_hpo_tasks_rejects_stale_error_protocol(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    dag_dir = output_dir / "line_graph_hpo" / "dagformer" / "results"
    dag_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(),
    )
    (dag_dir / "config_000.json").write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "config_idx": 0,
                "seed": 0,
                "config": get_line_graph_hpo_config("dagformer", 0),
                "protocol": _requested_protocol() | {"feature_bank_root": "/tmp/old_fb"},
                "error": "old failure",
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="failed line-graph HPO results"):
        get_incomplete_line_graph_hpo_tasks(
            str(output_dir),
            ["dagformer"],
            search_profile="full",
            n_seeds=1,
            feature_bank_root="/tmp/fb",
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            modular_selection=default_modular_pipeline_selection(),
            alignment_input_dim=None,
            max_steps=1000,
            eval_every_steps=50,
            patience_evals=10,
            prewarm_support_cache=True,
            structural_split_spec="/tmp/split.json",
        )


def test_get_incomplete_line_graph_hpo_fold_tasks_rejects_stale_error_protocol(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    modular_selection = default_modular_pipeline_selection()
    protocol = _requested_protocol(modular_selection=modular_selection)
    protocol["n_folds"] = 2
    fold0_path = line_graph_hpo_fold_result_path(
        output_dir,
        "dagformer",
        0,
        0,
        0,
        modular_selection=modular_selection,
    )
    fold0_path.parent.mkdir(parents=True, exist_ok=True)
    fold0_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "config_idx": 0,
                "seed": 0,
                "fold_index": 0,
                "config": get_line_graph_hpo_config("dagformer", 0),
                "protocol": protocol | {"feature_bank_root": "/tmp/old_fb"},
                "error": "CUDA out of memory",
                "cuda_oom": {"is_cuda_oom": True},
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: protocol,
    )

    with pytest.raises(ValueError, match="failed fold-shard HPO result"):
        get_incomplete_line_graph_hpo_fold_tasks(
            str(output_dir),
            ["dagformer"],
            search_profile="full",
            n_seeds=1,
            feature_bank_root="/tmp/fb",
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            modular_selection=modular_selection,
            alignment_input_dim=None,
            max_steps=1000,
            eval_every_steps=50,
            patience_evals=10,
            prewarm_support_cache=True,
            structural_split_spec="/tmp/split.json",
            allowed_config_indices={"dagformer": {0}},
        )


def test_get_incomplete_line_graph_hpo_tasks_rejects_stale_config_mapping(tmp_path, monkeypatch):
    output_dir = tmp_path / "out"
    dag_dir = output_dir / "line_graph_hpo" / "dagformer" / "results"
    dag_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(),
    )
    _write_success_result(
        dag_dir / "config_000.json",
        backend="dagformer",
        config_idx=0,
        seed=0,
        protocol=_requested_protocol(),
        config={"learning_rate": 9.9},
    )

    tasks = get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        feature_bank_root="/tmp/fb",
        train_case_ids=["3", "4"],
        val_case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        max_steps=1000,
        eval_every_steps=50,
        patience_evals=10,
        prewarm_support_cache=True,
        structural_split_spec="/tmp/split.json",
    )

    assert ("dagformer", 0, 0) in tasks


def test_get_incomplete_line_graph_hpo_tasks_interleaves_backends_by_config(tmp_path):
    tasks = get_incomplete_line_graph_hpo_tasks(
        str(tmp_path / "out"),
        ["dagformer"],
        search_profile="coarse",
        n_seeds=1,
        **_requested_study_contract_kwargs(),
    )

    assert tasks[:3] == [
        ("dagformer", 0, 0),
        ("dagformer", 1, 0),
        ("dagformer", 2, 0),
    ]


def test_get_incomplete_line_graph_hpo_tasks_can_filter_allowed_config_indices(tmp_path):
    tasks = get_incomplete_line_graph_hpo_tasks(
        str(tmp_path / "out"),
        ["dagformer"],
        search_profile="coarse",
        n_seeds=2,
        allowed_config_indices={"dagformer": {1}},
        **_requested_study_contract_kwargs(),
    )

    assert ("dagformer", 1, 0) in tasks
    assert ("dagformer", 1, 1) in tasks
    assert ("dagformer", 0, 0) not in tasks


def test_get_incomplete_line_graph_hpo_tasks_passes_support_example_limit_to_protocol(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    result_path = line_graph_hpo_result_path(
        output_dir,
        "dagformer",
        0,
        0,
        search_profile="coarse",
    )
    result_path.parent.mkdir(parents=True)
    protocol = _requested_protocol() | {
        "search_profile": "coarse",
        "prewarm_support_cache": False,
        "support_example_limit": 4,
    }
    _write_success_result(
        result_path,
        backend="dagformer",
        config_idx=0,
        seed=0,
        search_profile="coarse",
        protocol=protocol,
        config=get_line_graph_hpo_config("dagformer", 0, search_profile="coarse"),
    )
    captured = {}

    def _fake_build_protocol(**kwargs):
        captured.update(kwargs)
        return protocol

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        _fake_build_protocol,
    )

    tasks = get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="coarse",
        n_seeds=1,
        feature_bank_root="/tmp/fb",
        train_case_ids=["3", "4"],
        val_case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        max_steps=1000,
        eval_every_steps=50,
        patience_evals=10,
        prewarm_support_cache=False,
        support_example_limit=4,
        structural_split_spec="/tmp/split.json",
    )

    assert captured["support_example_limit"] == 4
    assert ("dagformer", 0, 0) not in tasks


def test_get_incomplete_line_graph_hpo_tasks_rejects_nondefault_validation_example_count(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    result_path = line_graph_hpo_result_path(
        output_dir,
        "dagformer",
        0,
        0,
        search_profile="coarse",
    )
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps({"error": "fixture forces validation of the requested contract"})
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: pytest.fail("non-default validation count should fail early"),
    )

    with pytest.raises(ValueError, match="validation_example_count=100"):
        get_incomplete_line_graph_hpo_tasks(
            str(output_dir),
            ["dagformer"],
            search_profile="coarse",
            n_seeds=1,
            feature_bank_root="/tmp/fb",
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            modular_selection=default_modular_pipeline_selection(),
            alignment_input_dim=None,
            max_steps=1000,
            eval_every_steps=50,
            patience_evals=10,
            prewarm_support_cache=False,
            validation_example_count=123,
            structural_split_spec="/tmp/split.json",
        )


def test_get_incomplete_line_graph_hpo_tasks_passes_feature_attention_batch_size_to_protocol(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    result_path = line_graph_hpo_result_path(
        output_dir,
        "dagformer",
        0,
        0,
        search_profile="full",
    )
    result_path.parent.mkdir(parents=True)
    protocol = _requested_protocol() | {"feature_attention_max_batch_size": 4}
    _write_success_result(
        result_path,
        backend="dagformer",
        config_idx=0,
        seed=0,
        search_profile="full",
        protocol=protocol,
        config=get_line_graph_hpo_config("dagformer", 0, search_profile="full"),
    )
    captured = {}

    def _fake_build_protocol(**kwargs):
        captured.update(kwargs)
        return protocol

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        _fake_build_protocol,
    )

    get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        feature_bank_root="/tmp/fb",
        train_case_ids=["3", "4"],
        val_case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        feature_attention_max_batch_size=4,
        max_steps=1000,
        eval_every_steps=50,
        patience_evals=10,
        prewarm_support_cache=True,
        structural_split_spec="/tmp/split.json",
    )

    assert captured["feature_attention_max_batch_size"] == 4


def test_get_incomplete_line_graph_hpo_tasks_skips_active_marker(tmp_path, monkeypatch):
    output_dir = tmp_path / "out"
    marker_dir = output_dir / "line_graph_hpo" / "dagformer" / "_in_progress"
    marker_dir.mkdir(parents=True)
    protocol = _requested_protocol()
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=default_modular_pipeline_selection(),
    )
    (marker_dir / "config_000.json").write_text(
        json.dumps(
            {
                "job_id": "2459999_0",
                "protocol": protocol,
                "config": config,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.slurm_job_is_active",
        lambda job_id: job_id == "2459999_0",
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: protocol,
    )

    tasks = get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        feature_bank_root="/tmp/fb",
        train_case_ids=["3", "4"],
        val_case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=64,
        max_steps=1000,
        eval_every_steps=50,
        patience_evals=10,
        prewarm_support_cache=True,
    )

    assert ("dagformer", 0, 0) not in tasks


def test_get_incomplete_line_graph_hpo_tasks_rejects_active_mismatched_marker(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    marker_dir = output_dir / "line_graph_hpo" / "dagformer" / "_in_progress"
    marker_dir.mkdir(parents=True)
    stale_protocol = _requested_protocol() | {"feature_source": "feature_bank"}
    requested_protocol = _requested_protocol() | {"feature_source": "runtime"}
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="full",
        modular_selection=default_modular_pipeline_selection(),
    )
    (marker_dir / "config_000.json").write_text(
        json.dumps(
            {
                "job_id": "2459999_0",
                "protocol": stale_protocol,
                "config": config,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.slurm_job_is_active",
        lambda job_id: job_id == "2459999_0",
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: requested_protocol,
    )

    with pytest.raises(ValueError, match="does not match the requested study contract"):
        get_incomplete_line_graph_hpo_tasks(
            str(output_dir),
            ["dagformer"],
            search_profile="full",
            n_seeds=1,
            feature_bank_root="",
            train_case_ids=["3", "4"],
            val_case_ids=["3", "4"],
            modular_selection=default_modular_pipeline_selection(),
            alignment_input_dim=64,
            max_steps=1000,
            eval_every_steps=50,
            patience_evals=10,
            prewarm_support_cache=True,
            feature_source="runtime",
        )


def test_get_incomplete_line_graph_hpo_tasks_removes_aged_out_marker(
    tmp_path,
    monkeypatch,
):
    """Cancelled-pending and killed-worker leftovers share this marker state."""
    output_dir = tmp_path / "out"
    marker_dir = output_dir / "line_graph_hpo" / "dagformer" / "_in_progress"
    marker_dir.mkdir(parents=True)
    marker_path = marker_dir / "config_000.json"
    result_path = line_graph_hpo_result_path(output_dir, "dagformer", 0, 0)
    assert not result_path.exists()
    marker_path.write_text('{"job_id": "2459999_0"}\n')
    monkeypatch.setattr(
        "mi.cluster.slurm.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="slurm_load_jobs error: Invalid job id specified",
        ),
    )

    tasks = get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        **_requested_study_contract_kwargs(),
    )

    assert ("dagformer", 0, 0) in tasks
    assert not marker_path.exists()
    assert not result_path.exists()


def test_orchestrate_line_graph_hpo_submits_expected_array_without_case_override_flags(
    tmp_path,
    monkeypatch,
):
    captured = {}
    split_path = tmp_path / "custom_split.json"

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: {
            "search_profile": "coarse",
            "modular_selection": default_modular_pipeline_selection().to_dict(),
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--n-seeds",
            "2",
            "--structural-split-spec",
            str(split_path),
            "--dry-run",
        ],
    )

    main()

    assert captured["field_names"] == ["backend", "config_idx", "seed"]
    assert captured["phase"] == "line_graph_hpo"
    assert captured["script_module"] == "scripts.line_graph.line_graph_grid_search"
    assert captured["max_parallel_tasks"] is None
    assert captured["extra_cli_args"] == [
        "--feature-source",
        "runtime",
        "--source-checkout-json",
        str(tmp_path / LAUNCH_SOURCE_CHECKOUT_FILENAME),
        "--runtime-feature-device",
        "cpu",
        "--runtime-feature-batch-size",
        "8",
        "--require-curated-atb",
        "--search-profile",
        "coarse",
        "--device",
        "cuda:0",
        "--feature-alignment",
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        "--alignment-input-dim",
        "0",
        "--feature-attention-max-batch-size",
        str(LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE),
        "--feature-creation",
        "raw_features",
        "--graph-transformation",
        "line_digraph",
        "--graph-connectivity",
        "observed_connectivity",
        "--max-steps",
        "1000",
        "--eval-every-steps",
        "50",
        "--patience-evals",
        "10",
        "--early-stopping-min-delta",
        "0.0",
        "--telemetry-every-steps",
        "0",
        "--expected-seeds",
        "2",
        "--no-prewarm-support-cache",
        "--support-example-limit",
        "4",
        "--validation-example-count",
        str(INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT),
        "--structural-split-spec",
        str(split_path),
        "--wandb-mode",
        "disabled",
        "--wandb-project",
        "line-graph-circuit-learning",
        "--wandb-entity",
        "",
        "--wandb-group",
        "line-graph-hpo",
        "--wandb-tags",
        "",
        "--resource-class",
        "regular",
        "--resource-partition",
        "gpu_primary,gpu_secondary",
        "--resource-gres",
        "gpu:1",
        "--resource-mem",
        "128G",
        "--resource-cpus",
        "16",
    ]
    assert len(captured["tasks"]) == 2 * count_line_graph_hpo_configs(
        "dagformer",
        search_profile="coarse",
        modular_selection=default_modular_pipeline_selection(),
    )
    assert ("dagformer", 0, 0) in captured["tasks"]
    assert ("dagformer", 0, 1) in captured["tasks"]


@pytest.mark.parametrize(
    ("feature_creation", "graph_transformation", "alignment_input_dim"),
    (
        (FEATURE_CREATION_RAW, GRAPH_TRANSFORMATION_LINE_DIGRAPH, 96),
        (FEATURE_CREATION_RAW, GRAPH_TRANSFORMATION_HETEROGRAPH, 96),
    ),
)
def test_orchestrate_line_graph_hpo_auto_routes_high_memory_configs(
    tmp_path,
    monkeypatch,
    feature_creation: str,
    graph_transformation: str,
    alignment_input_dim: int,
):
    calls: list[dict[str, object]] = []
    selection = ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=graph_transformation,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    high_memory_idx = next(
        idx
        for idx in range(count_line_graph_hpo_configs(
            "dagformer",
            search_profile="full",
            modular_selection=selection,
        ))
        if get_line_graph_hpo_config(
            "dagformer",
            idx,
            search_profile="full",
            modular_selection=selection,
        )["hidden_dim"]
        == 128
        and get_line_graph_hpo_config(
            "dagformer",
            idx,
            search_profile="full",
            modular_selection=selection,
        )["num_layers"]
        == 3
    )
    regular_idx = next(
        idx
        for idx in range(count_line_graph_hpo_configs(
            "dagformer",
            search_profile="full",
            modular_selection=selection,
        ))
        if idx != high_memory_idx
    )
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(
        json.dumps({"dagformer": [regular_idx, high_memory_idx]}) + "\n"
    )

    def _fake_submit_slurm_array(**kwargs):
        calls.append(kwargs)
        return (f"job{len(calls)}", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--search-profile",
            "full",
            "--config-indices-json",
            str(config_indices_path),
            "--feature-alignment",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "--alignment-input-dim",
            str(alignment_input_dim),
            "--feature-creation",
            feature_creation,
            "--graph-transformation",
            graph_transformation,
            "--dry-run",
        ],
    )

    main()

    assert [call["phase"] for call in calls] == [
        "line_graph_hpo",
        "line_graph_hpo_high_memory",
    ]
    assert calls[0]["tasks"] == [("dagformer", regular_idx, 0)]
    assert calls[0]["partition"] == "gpu_primary,gpu_secondary"
    assert calls[0]["gres"] == "gpu:1"
    assert calls[1]["tasks"] == [("dagformer", high_memory_idx, 0)]
    assert calls[1]["partition"] == "gpu_highmem"
    assert calls[1]["gres"] == "gpu:H100:1"
    assert calls[1]["extra_cli_args"][
        calls[1]["extra_cli_args"].index("--resource-class") + 1
    ] == "high_memory"


def test_orchestrate_line_graph_hpo_coarse_lean_grid_stays_regular(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []

    def _fake_submit_slurm_array(**kwargs):
        calls.append(kwargs)
        return ("job1", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--feature-alignment",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "--alignment-input-dim",
            "96",
            "--feature-creation",
            FEATURE_CREATION_RAW,
            "--graph-transformation",
            GRAPH_TRANSFORMATION_HETEROGRAPH,
            "--dry-run",
        ],
    )

    main()

    assert [call["phase"] for call in calls] == ["line_graph_hpo"]
    assert len(calls[0]["tasks"]) == 3
    assert calls[0]["partition"] == "gpu_primary,gpu_secondary"
    assert calls[0]["gres"] == "gpu:1"
    assert calls[0]["extra_cli_args"][
        calls[0]["extra_cli_args"].index("--resource-class") + 1
    ] == "regular"


def test_orchestrate_line_graph_hpo_auto_routes_complete_dag_to_high_memory(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []

    def _fake_submit_slurm_array(**kwargs):
        calls.append(kwargs)
        return ("job1", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_source_checkout_provenance",
        lambda: _source_checkout("complete-dag"),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _requested_protocol(
            modular_selection=ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=default_modular_pipeline_selection().feature_alignment,
                graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                graph_learning=GRAPH_LEARNING_DAGFORMER,
                graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
            )
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--graph-connectivity",
            GRAPH_CONNECTIVITY_COMPLETE_DAG,
            "--dry-run",
        ],
    )

    main()

    assert [call["phase"] for call in calls] == ["line_graph_hpo_high_memory"]
    assert len(calls[0]["tasks"]) == 3
    assert calls[0]["partition"] == "gpu_highmem"
    assert calls[0]["gres"] == "gpu:H100:1"
    assert calls[0]["extra_cli_args"][
        calls[0]["extra_cli_args"].index("--resource-class") + 1
    ] == "high_memory"


def test_orchestrate_line_graph_hpo_promotes_retryable_cuda_oom_to_retry_tier(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    output_dir = tmp_path / "out"
    result_path = line_graph_hpo_result_path(
        output_dir,
        "dagformer",
        0,
        0,
        search_profile="coarse",
        modular_selection=default_modular_pipeline_selection(),
    )
    result_path.parent.mkdir(parents=True)
    protocol = _requested_protocol()
    protocol["search_profile"] = "coarse"
    config = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="coarse",
        modular_selection=default_modular_pipeline_selection(),
    )
    result_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "config_idx": 0,
                "seed": 0,
                "protocol": protocol,
                "config": config,
                "error_type": "OutOfMemoryError",
                "error": "CUDA out of memory",
                "cuda_oom": {"is_cuda_oom": True},
                "resource_request": {"resource_class": "regular"},
            }
        )
        + "\n"
    )

    def _fake_submit_slurm_array(**kwargs):
        calls.append(kwargs)
        return ("retry-job", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: protocol,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(output_dir),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--config-indices-json",
            str(config_indices_path),
            "--dry-run",
        ],
    )

    main()

    assert len(calls) == 1
    assert calls[0]["phase"] == "line_graph_hpo_oom_retry"
    assert calls[0]["partition"] == "gpu_highmem"
    assert calls[0]["gres"] == "gpu:H100:1"
    assert calls[0]["tasks"] == [("dagformer", 0, 0)]
    assert calls[0]["extra_cli_args"][
        calls[0]["extra_cli_args"].index("--resource-class") + 1
    ] == "oom_retry"


def test_get_incomplete_line_graph_hpo_tasks_passes_curated_atb_flag_to_protocol(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "out"
    dag_dir = output_dir / "line_graph_hpo" / "dagformer" / "results"
    dag_dir.mkdir(parents=True)
    captured = {}

    def _fake_protocol(**kwargs):
        captured.update(kwargs)
        return _requested_protocol() | {"require_curated_atb": kwargs["require_curated_atb"]}

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        _fake_protocol,
    )
    _write_success_result(
        dag_dir / "config_000.json",
        backend="dagformer",
        config_idx=0,
        seed=0,
        search_profile="full",
        protocol=_requested_protocol() | {"require_curated_atb": False},
    )

    tasks = get_incomplete_line_graph_hpo_tasks(
        str(output_dir),
        ["dagformer"],
        search_profile="full",
        n_seeds=1,
        feature_bank_root="/tmp/fb",
        train_case_ids=["3", "4"],
        val_case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection(),
        alignment_input_dim=None,
        max_steps=1000,
        eval_every_steps=50,
        patience_evals=10,
        prewarm_support_cache=True,
        support_example_limit=4,
        require_curated_atb=False,
    )

    assert captured["require_curated_atb"] is False
    assert ("dagformer", 0, 0) not in tasks


def test_orchestrate_line_graph_hpo_can_use_runtime_feature_source(
    tmp_path,
    monkeypatch,
):
    captured = {}
    resolved_case_kwargs = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    def _fake_resolve_case_ids(*_args, **kwargs):
        resolved_case_kwargs.update(kwargs)
        return (["3", "4"], ["3", "4"])

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        _fake_resolve_case_ids,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-source",
            "runtime",
            "--runtime-feature-device",
            "cpu",
            "--runtime-feature-batch-size",
            "4",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--dry-run",
        ],
    )

    main()

    assert resolved_case_kwargs["feature_source"] == "runtime"
    assert (
        captured["extra_cli_args"][
            captured["extra_cli_args"].index("--feature-source") + 1
        ]
        == "runtime"
    )
    assert "--feature-bank-root" not in captured["extra_cli_args"]
    assert captured["extra_cli_args"][
        captured["extra_cli_args"].index("--runtime-feature-device") + 1
    ] == "cpu"
    assert captured["extra_cli_args"][
        captured["extra_cli_args"].index("--runtime-feature-batch-size") + 1
    ] == "4"


def test_orchestrate_line_graph_hpo_forwards_support_example_limit(
    tmp_path,
    monkeypatch,
):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: {
            "search_profile": "coarse",
            "modular_selection": default_modular_pipeline_selection().to_dict(),
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--support-example-limit",
            "4",
            "--dry-run",
        ],
    )

    main()

    assert "--support-example-limit" in captured["extra_cli_args"]
    assert captured["extra_cli_args"][
        captured["extra_cli_args"].index("--support-example-limit") + 1
    ] == "4"


def test_orchestrate_line_graph_hpo_forwards_validation_example_count(
    tmp_path,
    monkeypatch,
):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: {
            "search_profile": "coarse",
            "modular_selection": default_modular_pipeline_selection().to_dict(),
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--validation-example-count",
            "100",
            "--dry-run",
        ],
    )

    main()

    assert captured["extra_cli_args"][
        captured["extra_cli_args"].index("--validation-example-count") + 1
    ] == "100"


def test_orchestrate_line_graph_hpo_forwards_profile_events(
    tmp_path,
    monkeypatch,
):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: {
            "search_profile": "coarse",
            "modular_selection": default_modular_pipeline_selection().to_dict(),
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--profile-events",
            "--profile-stage-interval-s",
            "30",
            "--dry-run",
        ],
    )

    main()

    assert "--profile-events" in captured["extra_cli_args"]
    assert captured["extra_cli_args"][
        captured["extra_cli_args"].index("--profile-stage-interval-s") + 1
    ] == "30.0"


def test_orchestrate_line_graph_hpo_rejects_zero_support_example_limit(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--support-example-limit",
            "0",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="--support-example-limit must be positive"):
        main()


def test_orchestrate_line_graph_hpo_rejects_negative_support_example_limit(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--support-example-limit",
            "-1",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="--support-example-limit must be positive"):
        main()


def test_orchestrate_line_graph_hpo_rejects_nonpositive_validation_example_count(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--validation-example-count",
            "0",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="--validation-example-count must be positive"):
        main()


def test_orchestrate_line_graph_hpo_rejects_nondefault_validation_example_count(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--validation-example-count",
            "101",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="--validation-example-count must equal 100"):
        main()


def test_orchestrate_line_graph_hpo_forwards_feature_attention_batch_size(
    tmp_path,
    monkeypatch,
):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    requested_protocol = _requested_protocol() | {"feature_source": "runtime"}
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: requested_protocol,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--feature-alignment",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "--alignment-input-dim",
            "96",
            "--feature-creation",
            FEATURE_CREATION_RAW,
            "--graph-transformation",
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            "--feature-attention-max-batch-size",
            "4",
            "--dry-run",
        ],
    )

    main()

    assert "--feature-attention-max-batch-size" in captured["extra_cli_args"]
    assert captured["extra_cli_args"][
        captured["extra_cli_args"].index("--feature-attention-max-batch-size") + 1
    ] == "4"


def test_orchestrate_line_graph_hpo_forwards_explicit_modular_selection(tmp_path, monkeypatch):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--feature-alignment",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "--alignment-input-dim",
            "96",
            "--feature-creation",
            "raw_features",
            "--graph-transformation",
            "line_digraph",
            "--dry-run",
        ],
    )

    main()

    assert "--feature-alignment" in captured["extra_cli_args"]
    assert FEATURE_ALIGNMENT_FEATURE_ATTENTION in captured["extra_cli_args"]
    assert "--alignment-input-dim" in captured["extra_cli_args"]
    assert "96" in captured["extra_cli_args"]


def test_orchestrate_line_graph_hpo_forwards_raw_heterograph_selection(
    tmp_path,
    monkeypatch,
):
    feature_creation = FEATURE_CREATION_RAW
    alignment_input_dim = 96
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--feature-alignment",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "--alignment-input-dim",
            str(alignment_input_dim),
            "--feature-creation",
            feature_creation,
            "--graph-transformation",
            GRAPH_TRANSFORMATION_HETEROGRAPH,
            "--dry-run",
        ],
    )

    main()

    assert "--feature-alignment" in captured["extra_cli_args"]
    assert FEATURE_ALIGNMENT_FEATURE_ATTENTION in captured["extra_cli_args"]
    assert "--feature-creation" in captured["extra_cli_args"]
    assert feature_creation in captured["extra_cli_args"]
    assert "--graph-transformation" in captured["extra_cli_args"]
    assert GRAPH_TRANSFORMATION_HETEROGRAPH in captured["extra_cli_args"]
    assert "--alignment-input-dim" in captured["extra_cli_args"]
    assert str(alignment_input_dim) in captured["extra_cli_args"]


def test_orchestrate_line_graph_hpo_writes_submission_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        lambda **kwargs: ("12345", len(kwargs["tasks"])),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    requested_protocol = _requested_protocol() | {"feature_source": "runtime"}
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: requested_protocol,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--n-seeds",
            "1",
        ],
    )

    main()

    marker = (
        tmp_path
        / "line_graph_hpo"
        / "coarse"
        / "dagformer"
        / "_in_progress"
        / "config_000.json"
    )
    payload = json.loads(marker.read_text())
    assert payload["protocol"] == requested_protocol
    assert payload["config"] == get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="coarse",
        modular_selection=default_modular_pipeline_selection(),
    )


def test_orchestrate_line_graph_hpo_defaults_case_sets_when_omitted(tmp_path, monkeypatch):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["2", "3", "4"], ["2", "3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--dry-run",
        ],
    )

    main()

    assert "--require-curated-atb" in captured["extra_cli_args"]
    assert "--train-case-ids" not in captured["extra_cli_args"]
    assert "--val-case-ids" not in captured["extra_cli_args"]


def test_orchestrate_line_graph_hpo_can_disable_curated_atb_requirement(tmp_path, monkeypatch):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--no-require-curated-atb",
            "--dry-run",
        ],
    )

    main()

    assert "--no-require-curated-atb" in captured["extra_cli_args"]


def test_orchestrate_line_graph_hpo_can_shortlist_from_summary(tmp_path, monkeypatch):
    captured = {}

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.select_line_graph_hpo_config_indices",
        lambda _summary, **_kwargs: [1, 2],
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: {
            "search_profile": "coarse",
            "modular_selection": default_modular_pipeline_selection().to_dict(),
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--selection-summary",
            "/tmp/summary.json",
            "--top-k-configs",
            "2",
            "--n-seeds",
            "1",
            "--gres",
            "gpu:h100:1",
            "--dry-run",
        ],
    )

    main()

    assert set(captured["tasks"]) == {("dagformer", 1, 0), ("dagformer", 2, 0)}
    assert captured["gres"] == "gpu:h100:1"


def test_orchestrate_line_graph_hpo_selection_summary_rejects_mismatched_modular_selection(
    tmp_path,
    monkeypatch,
):
    summary_path = tmp_path / "summary.json"
    protocol = _requested_protocol()
    protocol["search_profile"] = "coarse"
    coarse_config_0 = get_line_graph_hpo_config(
        "dagformer",
        0,
        search_profile="coarse",
    )
    summary_path.write_text(
        json.dumps(
            {
                "summaries": {
                    "dagformer": {
                        "selection_metric": "auroc",
                        "results": [
                            {
                                "config_idx": 0,
                                "config": coarse_config_0,
                                "mean_best_metric": 0.4,
                                "mean_best_step": 20.0,
                                "is_complete": True,
                                "selection_metric_contract_ok": True,
                                "protocol": protocol,
                                "modular_selection": protocol["modular_selection"],
                                COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                                    current_component_edge_pipeline_contract(
                                        default_modular_pipeline_selection()
                                    )
                                ),
                                "svd_processing": protocol["svd_processing"],
                                "graph_connectivity": protocol["graph_connectivity"],
                                "is_graph_agnostic_control": protocol[
                                    "is_graph_agnostic_control"
                                ],
                                "support_example_limit": protocol["support_example_limit"],
                                "source_checkout": protocol["source_checkout"],
                                # The row must satisfy the strict rank-attribution
                                # contract so the test reaches the intended
                                # mismatched-modular-selection rejection. The raw
                                # feature-attention path carries no retained rank.
                                "svd_rank_semantics": "none",
                                "svd_rank_value": None,
                            }
                        ],
                    }
                }
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: protocol,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--selection-summary",
            str(summary_path),
            "--top-k-configs",
            "1",
            "--feature-alignment",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "--feature-creation",
            "raw_features",
            "--graph-transformation",
            "structural_heterograph",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="does not match the requested modular selection"):
        main()


def test_orchestrate_line_graph_hpo_can_use_explicit_config_indices_json(tmp_path, monkeypatch):
    captured = {}
    config_indices_path = tmp_path / "config_indices.json"
    config_indices_path.write_text(
        json.dumps(
            {
                "dagformer": [1, 2],
            }
        )
        + "\n"
    )

    def _fake_submit_slurm_array(**kwargs):
        captured.update(kwargs)
        return ("12345", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--config-indices-json",
            str(config_indices_path),
            "--n-seeds",
            "1",
            "--dry-run",
        ],
    )

    main()

    assert set(captured["tasks"]) == {("dagformer", 1, 0), ("dagformer", 2, 0)}


def test_orchestrate_line_graph_hpo_rejects_config_indices_json_missing_requested_backend(
    tmp_path,
    monkeypatch,
):
    config_indices_path = tmp_path / "config_indices.json"
    config_indices_path.write_text(json.dumps({"dagfomer": [2, 4]}) + "\n")
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--config-indices-json",
            str(config_indices_path),
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="missing requested backends"):
        main()


def test_orchestrate_line_graph_hpo_rejects_out_of_range_config_indices_json(
    tmp_path,
    monkeypatch,
):
    config_indices_path = tmp_path / "config_indices.json"
    config_indices_path.write_text(json.dumps({"dagformer": [-1, 999]}) + "\n")
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "dagformer",
            "--search-profile",
            "coarse",
            "--config-indices-json",
            str(config_indices_path),
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="out-of-range indices"):
        main()


def test_orchestrate_line_graph_hpo_rejects_unsupported_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path),
            "--backends",
            "unsupported",
            "--search-profile",
            "coarse",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="Unsupported line-graph backend"):
        main()


# --------------------------------------------------------------------------- #
# Frozen-checkout launch gate wiring.
#
# These tests spy on ``require_frozen_source_checkout`` (the gate seam imported
# into the orchestrator) to verify how the two launch paths invoke it: the
# contract-derived pin map they forward, that a gate failure blocks submission,
# that a missing contract is rejected, that a development sweep skips the gate,
# and that an --all-maintained-selections fan-out runs the gate exactly once. The gate's own
# five checks are covered in test_require_frozen_source_checkout.py.
# --------------------------------------------------------------------------- #

# A placeholder frozen top-level commit: 40 hex in the form the gate validates,
# built from one repeated two-character block so it names no real object.
_FROZEN_COMMIT = "2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b"
# Two entries of the committed pin map are enough here: the gate is spied, so
# these tests only observe that the contract's entries reach it unchanged.
_SAMPLE_FREEZE_PIN_MAP = [
    {
        "path": "submodules/tabpfn",
        "gitlink": "6f438d1b4f52f9576f15bfc6fad11284c60712eb",
        "kind": "code",
    },
    {
        "path": "submodules/tracr",
        "gitlink": "98f4910e3966805c83d80eb087c7a4e3328171c6",
        "kind": "code",
    },
]


def _write_freeze_contract(path, pin_map):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"submodule_pin_map": pin_map}))


def _patch_frozen_commit_provenance(monkeypatch, frozen_commit):
    """Make the fake launch provenance record the frozen commit.

    A frozen launch additionally verifies that the resolved source-checkout
    contract records exactly the frozen commit, so frozen-launch success tests
    align the synthetic provenance with the commit under test.
    """
    payload = fake_source_checkout()
    payload["git"]["commit"] = frozen_commit
    patch_source_checkout_provenance(
        monkeypatch,
        "scripts.line_graph.orchestrate_line_graph_hpo.build_source_checkout_provenance",
        source_checkout=payload,
    )


def _fold_protocol():
    protocol = _requested_protocol()
    protocol["n_folds"] = 2
    return protocol


def _patch_line_graph_hpo_submission(monkeypatch, calls):
    def _fake_submit_slurm_array(**kwargs):
        calls.append(kwargs)
        if kwargs["phase"] == "line_graph_hpo_fold":
            return ("fold-job", len(kwargs["tasks"]))
        return ("aggregate-job", len(kwargs["tasks"]))

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.submit_slurm_array",
        _fake_submit_slurm_array,
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.resolve_line_graph_hpo_case_ids",
        lambda *_args, **_kwargs: (["3", "4"], ["3", "4"]),
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.build_line_graph_hpo_protocol",
        lambda **_kwargs: _fold_protocol(),
    )


def _spy_frozen_gate(monkeypatch, gate_calls):
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.require_frozen_source_checkout",
        lambda **kwargs: gate_calls.append(kwargs),
    )


def _single_selection_frozen_argv(
    tmp_path,
    config_indices_path,
    *,
    frozen_commit,
    contract_path,
    digest,
):
    return [
        "orchestrate_line_graph_hpo.py",
        "--feature-bank-root",
        "/tmp/fb",
        "--output-dir",
        str(tmp_path / "out"),
        "--backends",
        "dagformer",
        "--search-profile",
        "full",
        "--config-indices-json",
        str(config_indices_path),
        "--split-folds",
        "--frozen-commit",
        frozen_commit,
        "--freeze-contract-path",
        str(contract_path),
        "--freeze-manifest-digest",
        digest,
    ]


def test_orchestrate_line_graph_hpo_frozen_launch_invokes_gate_with_contract_pin_map(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []
    gate_calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    contract_path = tmp_path / "freeze.json"
    _write_freeze_contract(contract_path, _SAMPLE_FREEZE_PIN_MAP)
    digest = "a" * 64

    _spy_frozen_gate(monkeypatch, gate_calls)
    _patch_frozen_commit_provenance(monkeypatch, _FROZEN_COMMIT)
    _patch_line_graph_hpo_submission(monkeypatch, calls)
    monkeypatch.setattr(
        "sys.argv",
        _single_selection_frozen_argv(
            tmp_path,
            config_indices_path,
            frozen_commit=_FROZEN_COMMIT,
            contract_path=contract_path,
            digest=digest,
        ),
    )

    main()

    assert len(gate_calls) == 1
    kwargs = gate_calls[0]
    assert kwargs["frozen_commit"] == _FROZEN_COMMIT
    assert kwargs["submodule_pin_map"] == _SAMPLE_FREEZE_PIN_MAP
    assert kwargs["expected_manifest_digest"] == digest
    assert str(kwargs["freeze_contract_path"]) == str(contract_path)
    assert kwargs["root"] == _repo_root()
    assert [call["phase"] for call in calls] == [
        "line_graph_hpo_fold",
        "line_graph_hpo_fold_aggregate",
    ]


def test_orchestrate_line_graph_hpo_frozen_launch_gate_failure_blocks_submission(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    contract_path = tmp_path / "freeze.json"
    _write_freeze_contract(contract_path, _SAMPLE_FREEZE_PIN_MAP)

    def _raise_gate(**_kwargs):
        raise FrozenSourceCheckoutError("Launch working tree is not clean.")

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo.require_frozen_source_checkout",
        _raise_gate,
    )
    _patch_line_graph_hpo_submission(monkeypatch, calls)
    monkeypatch.setattr(
        "sys.argv",
        _single_selection_frozen_argv(
            tmp_path,
            config_indices_path,
            frozen_commit=_FROZEN_COMMIT,
            contract_path=contract_path,
            digest="a" * 64,
        ),
    )

    with pytest.raises(FrozenSourceCheckoutError, match="not clean"):
        main()

    assert calls == []
    # The gate runs before any launch state is created: a rejected frozen
    # launch must write neither the output directory nor a source-checkout
    # contract that a later retry could silently reuse.
    output_dir = tmp_path / "out"
    assert not (output_dir / LAUNCH_SOURCE_CHECKOUT_FILENAME).exists()
    assert not output_dir.exists()


def test_orchestrate_line_graph_hpo_frozen_launch_rejects_stale_source_contract(
    tmp_path,
    monkeypatch,
):
    # A frozen launch retried on an output root that already carries a
    # source-checkout contract from a different commit must fail before any
    # submission, instead of submitting workers doomed to fail the worker-side
    # identity gate.
    calls: list[dict[str, object]] = []
    gate_calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    contract_path = tmp_path / "freeze.json"
    _write_freeze_contract(contract_path, _SAMPLE_FREEZE_PIN_MAP)
    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)
    stale_contract = fake_source_checkout()
    assert stale_contract["git"]["commit"] != _FROZEN_COMMIT
    (output_dir / LAUNCH_SOURCE_CHECKOUT_FILENAME).write_text(
        json.dumps(stale_contract) + "\n"
    )

    _spy_frozen_gate(monkeypatch, gate_calls)
    _patch_line_graph_hpo_submission(monkeypatch, calls)
    monkeypatch.setattr(
        "sys.argv",
        _single_selection_frozen_argv(
            tmp_path,
            config_indices_path,
            frozen_commit=_FROZEN_COMMIT,
            contract_path=contract_path,
            digest="a" * 64,
        ),
    )

    with pytest.raises(ValueError, match="stale"):
        main()

    assert len(gate_calls) == 1
    assert calls == []


def test_orchestrate_line_graph_hpo_frozen_launch_rejects_same_commit_stale_digest(
    tmp_path,
    monkeypatch,
):
    # A pre-existing contract can record the frozen commit but a stale
    # source-tree digest (for example, written before submodule
    # initialization). Reusing it would pass a commit-only check and then doom
    # every worker against the worker-side identity gate, so the launcher must
    # compare the full digest against fresh provenance and refuse.
    calls: list[dict[str, object]] = []
    gate_calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    contract_path = tmp_path / "freeze.json"
    _write_freeze_contract(contract_path, _SAMPLE_FREEZE_PIN_MAP)
    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)
    stale_contract = fake_source_checkout(digest="stale-source-tree")
    stale_contract["git"]["commit"] = _FROZEN_COMMIT
    (output_dir / LAUNCH_SOURCE_CHECKOUT_FILENAME).write_text(
        json.dumps(stale_contract) + "\n"
    )

    _spy_frozen_gate(monkeypatch, gate_calls)
    # Fresh provenance records the frozen commit but a DIFFERENT source-tree
    # digest than the pre-existing contract.
    _patch_frozen_commit_provenance(monkeypatch, _FROZEN_COMMIT)
    _patch_line_graph_hpo_submission(monkeypatch, calls)
    monkeypatch.setattr(
        "sys.argv",
        _single_selection_frozen_argv(
            tmp_path,
            config_indices_path,
            frozen_commit=_FROZEN_COMMIT,
            contract_path=contract_path,
            digest="a" * 64,
        ),
    )

    with pytest.raises(ValueError, match="source-tree digest that differs"):
        main()

    assert len(gate_calls) == 1
    assert calls == []


def test_orchestrate_line_graph_hpo_frozen_launch_requires_freeze_contract_file(
    tmp_path,
    monkeypatch,
):
    calls: list[dict[str, object]] = []
    gate_calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")
    missing_contract = tmp_path / "absent_freeze.json"

    _spy_frozen_gate(monkeypatch, gate_calls)
    _patch_line_graph_hpo_submission(monkeypatch, calls)
    monkeypatch.setattr(
        "sys.argv",
        _single_selection_frozen_argv(
            tmp_path,
            config_indices_path,
            frozen_commit=_FROZEN_COMMIT,
            contract_path=missing_contract,
            digest="a" * 64,
        ),
    )

    with pytest.raises(ValueError, match="requires the committed freeze contract"):
        main()

    assert gate_calls == []
    assert calls == []


def test_orchestrate_line_graph_hpo_dev_launch_skips_frozen_gate(tmp_path, monkeypatch):
    calls: list[dict[str, object]] = []
    gate_calls: list[dict[str, object]] = []
    config_indices_path = tmp_path / "configs.json"
    config_indices_path.write_text(json.dumps({"dagformer": [0]}) + "\n")

    _spy_frozen_gate(monkeypatch, gate_calls)
    _patch_line_graph_hpo_submission(monkeypatch, calls)
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--feature-bank-root",
            "/tmp/fb",
            "--output-dir",
            str(tmp_path / "out"),
            "--backends",
            "dagformer",
            "--search-profile",
            "full",
            "--config-indices-json",
            str(config_indices_path),
            "--split-folds",
        ],
    )

    main()

    assert gate_calls == []
    assert [call["phase"] for call in calls] == [
        "line_graph_hpo_fold",
        "line_graph_hpo_fold_aggregate",
    ]


def test_orchestrate_line_graph_hpo_all_maintained_frozen_gate_runs_once(
    tmp_path,
    monkeypatch,
):
    gate_calls: list[dict[str, object]] = []
    child_marks: list[bool] = []
    contract_path = tmp_path / "freeze.json"
    _write_freeze_contract(contract_path, _SAMPLE_FREEZE_PIN_MAP)

    _spy_frozen_gate(monkeypatch, gate_calls)
    _patch_frozen_commit_provenance(monkeypatch, _FROZEN_COMMIT)

    def _fake_launch_one_selection(child_args):
        child_marks.append(getattr(child_args, "_frozen_checkout_verified", False))
        # A marked child must not re-run the gate: exercise the real skip path.
        _require_frozen_checkout_if_requested(child_args)

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_line_graph_hpo._launch_one_selection",
        _fake_launch_one_selection,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_line_graph_hpo.py",
            "--output-dir",
            str(tmp_path / "out"),
            "--search-profile",
            "coarse",
            "--all-maintained-selections",
            "--dry-run",
            "--frozen-commit",
            _FROZEN_COMMIT,
            "--freeze-contract-path",
            str(contract_path),
        ],
    )

    main()

    # Gate runs once at the parent; every child inherits the verified marker and
    # skips, so the git checks are not repeated per selection.
    assert len(gate_calls) == 1
    assert len(child_marks) == len(LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES)
    assert all(child_marks)
