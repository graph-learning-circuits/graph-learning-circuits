from __future__ import annotations

from contextlib import ExitStack
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from config.line_graph_hpo import (
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    line_graph_hpo_alignment_input_dim,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
    FeatureAttentionAlignmentSpec,
)
from mi.importance.modular_pipeline import (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
)
from mi.utils import paths as path_utils

import scripts.line_graph.compare_inductive_line_graph as script
from scripts.line_graph.compare_inductive_line_graph import main
from scripts.line_graph.line_graph_grid_search import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
)
from tests.scripts.line_graph.source_checkout_fixtures import (
    fake_source_checkout,
    patch_source_checkout_provenance,
)


def _fake_feature_bank_identity(
    layout,
    *,
    benchmark: str,
    case_ids,
) -> dict[str, object]:
    resolved_case_ids = [str(case_id) for case_id in case_ids]
    return {
        "identity_schema_version": 2,
        "feature_bank_root": str(layout.root),
        "benchmark": benchmark,
        "case_ids": resolved_case_ids,
        "case_manifest_hashes": {
            case_id: f"hash-{case_id}" for case_id in resolved_case_ids
        },
        "case_content_hashes": {
            case_id: f"content-{case_id}" for case_id in resolved_case_ids
        },
        "combined_sha256": "combined-train",
    }


@pytest.fixture(autouse=True)
def _use_fast_source_checkout(monkeypatch):
    patch_source_checkout_provenance(
        monkeypatch,
        "scripts.line_graph.line_graph_hpo_utils.build_source_checkout_provenance",
    )


MAINTAINED_ALIGNMENT_INPUT_DIM = line_graph_hpo_alignment_input_dim()


def _write_hpo_summary(path: Path, *, backend: str = "dagformer") -> Path:
    path.write_text(json.dumps({"backend": backend}) + "\n", encoding="utf-8")
    return path


def _hpo_protocol(
    tmp_path,
    *,
    case_ids: list[str],
    modular_selection: dict[str, str],
    full_case_bank_ids: list[str] | None = None,
    test_case_ids: list[str] | None = None,
    support_example_limit: int | None = 4,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
) -> dict[str, object]:
    return {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "feature_bank_root": str(tmp_path / "feature_bank"),
        "case_ids": list(case_ids),
        "full_case_bank_ids": list(case_ids if full_case_bank_ids is None else full_case_bank_ids),
        "test_case_ids": list(["67", "71"] if test_case_ids is None else test_case_ids),
        "feature_bank_identity": {
            "identity_schema_version": 2,
            "feature_bank_root": str(tmp_path / "feature_bank"),
            "benchmark": "interpbench",
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "case_content_hashes": {case_id: f"content-{case_id}" for case_id in case_ids},
            "combined_sha256": "combined-train",
        },
        "structural_split_spec_path": str(tmp_path / "split.json"),
        "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
        "modular_selection": dict(modular_selection),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": modular_selection["graph_connectivity"],
        "is_graph_agnostic_control": (
            modular_selection["graph_connectivity"] != "observed_connectivity"
        ),
        "support_example_limit": support_example_limit,
        "max_steps": LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
        "eval_every_steps": LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
        "patience_evals": LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
        "early_stopping_min_delta": LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
        "feature_attention_max_batch_size": feature_attention_max_batch_size,
        "feature_attention_role_dim": feature_attention_role_dim,
        "feature_attention_contract": (
            FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
            if script.feature_alignment_uses_feature_attention(
                str(modular_selection.get("feature_alignment", ""))
            )
            else None
        ),
        "feature_attention_num_layers": feature_attention_num_layers,
        "feature_attention_num_heads": feature_attention_num_heads,
        "train_support_scope": "support_example_limit",
        "validation_support_scope": "sampled_eval",
        "validation_example_count": 100,
        "source_checkout": fake_source_checkout(),
    }


def _with_stale_source_checkout(selection_row: dict[str, object]) -> dict[str, object]:
    stale = dict(selection_row)
    stale["source_checkout"] = dict(selection_row["source_checkout"])
    stale["source_checkout"]["source_tree_digest"] = dict(
        stale["source_checkout"]["source_tree_digest"]
    )
    stale["source_checkout"]["source_tree_digest"]["sha256"] = "stale-source-tree"
    stale_protocol = dict(selection_row["protocol"])
    stale_protocol["source_checkout"] = dict(stale["source_checkout"])
    stale["protocol"] = stale_protocol
    return stale


def _compare_args(tmp_path, **overrides) -> SimpleNamespace:
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "compare"),
        backends="dagformer",
        device="cpu",
        case_ids="67,71",
        require_curated_atb=True,
        hpo_summary=str(tmp_path / "hpo_summary.json"),
        require_complete_hpo=True,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
        feature_attention_max_batch_size=0,
        feature_attention_num_layers=1,
        feature_attention_num_heads=8,
        support_example_limit=0,
        feature_creation=script.FEATURE_CREATION_RAW,
        graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        max_steps=5,
        learning_rate=1e-3,
        weight_decay=0.0,
        eval_every_steps=0,
        patience_evals=0,
        cases_per_step=1,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        use_bn=True,
        use_gumbel=True,
        max_context_edges_per_batch=0,
        prewarm_support_cache=False,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


def _default_hpo_selection_for_args(
    tmp_path,
    *,
    args: SimpleNamespace,
    backend: str = "dagformer",
    hpo_case_ids: list[str] | None = None,
) -> dict[str, object]:
    modular_selection = script._cli_modular_selection(args)
    uses_feature_attention = script.feature_alignment_uses_feature_attention(
        modular_selection.feature_alignment
    )
    feature_attention_max_batch_size = (
        script.LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
        if uses_feature_attention
        else None
    )
    feature_attention_num_layers = (
        script.LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
        if uses_feature_attention
        else None
    )
    feature_attention_num_heads = (
        script.LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
        if uses_feature_attention
        else None
    )
    feature_attention_role_dim = (
        script.LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
        if uses_feature_attention
        else None
    )
    alignment_input_dim = (
        int(args.alignment_input_dim)
        if int(getattr(args, "alignment_input_dim", 0)) > 0
        else None
    )
    protocol = _hpo_protocol(
        tmp_path,
        case_ids=list(hpo_case_ids or ["3"]),
        modular_selection=modular_selection.to_dict(),
        test_case_ids=["67", "71"],
        support_example_limit=4,
        feature_attention_max_batch_size=feature_attention_max_batch_size,
        feature_attention_role_dim=feature_attention_role_dim,
        feature_attention_num_layers=feature_attention_num_layers,
        feature_attention_num_heads=feature_attention_num_heads,
    )
    if alignment_input_dim is not None:
        protocol["alignment_input_dim"] = alignment_input_dim
    selection: dict[str, object] = {
        "backend": backend,
        "config": {
            "top_k": int(args.top_k),
            "learning_rate": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "cases_per_step": int(args.cases_per_step),
            "hidden_dim": int(args.hidden_dim),
            "num_layers": int(args.num_layers),
            "num_heads": int(args.num_heads),
            "dropout": float(args.dropout),
            "use_bn": bool(args.use_bn),
            "use_gumbel": bool(args.use_gumbel),
            "max_context_edges_per_batch": int(args.max_context_edges_per_batch),
        },
        "mean_best_step": float(args.max_steps),
        "is_complete": True,
        "support_example_limit": 4,
        "modular_selection": modular_selection.to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": modular_selection.graph_connectivity,
        "is_graph_agnostic_control": modular_selection.is_graph_agnostic_control,
        "protocol": protocol,
        "source_checkout": protocol["source_checkout"],
    }
    if alignment_input_dim is not None:
        selection["alignment_input_dim"] = alignment_input_dim
    if feature_attention_max_batch_size is not None:
        selection["feature_attention_max_batch_size"] = feature_attention_max_batch_size
        selection["feature_attention_role_dim"] = feature_attention_role_dim
        selection["feature_attention_num_layers"] = feature_attention_num_layers
        selection["feature_attention_num_heads"] = feature_attention_num_heads
        selection["config"]["feature_attention_role_dim"] = feature_attention_role_dim
        selection["config"]["feature_attention_num_layers"] = feature_attention_num_layers
        selection["config"]["feature_attention_num_heads"] = feature_attention_num_heads
    return selection


def test_cli_rejects_retired_interpbench_reporting_arguments(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_inductive_line_graph.py",
            "--feature-bank-root",
            "feature-bank",
            "--output-dir",
            "output",
            "--interpbench-eval-root",
            "heldout-bank",
        ],
    )

    with pytest.raises(SystemExit):
        script.parse_args()


def _patch_minimal_compare_run(
    monkeypatch,
    tmp_path,
    *,
    args: SimpleNamespace,
    resolve_case_ids=None,
    training_scope_provenance=None,
    select_case_stores=None,
    write_comparison_summary=None,
    hpo_case_ids: list[str] | None = None,
):
    tracker = SimpleNamespace(
        log_metrics=lambda *args, **kwargs: None,
        log_summary=lambda *args, **kwargs: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
    monkeypatch.setattr(
        script,
        "parse_line_graph_backends",
        lambda *_args, **_kwargs: ["dagformer"],
    )
    monkeypatch.setattr(
        script,
        "resolve_maintained_interpbench_case_ids",
        resolve_case_ids
        or (
            lambda _layout, **kwargs: (
                ["3"] if kwargs["purpose"] == "train" else ["67", "71"]
            )
        ),
    )
    monkeypatch.setattr(
        script,
        "maintained_interpbench_structural_holdout_case_ids",
        lambda _layout: ["67", "71"],
    )
    monkeypatch.setattr(
        script,
        "load_line_graph_hpo_selection_row",
        lambda _path, *, backend, require_complete: _default_hpo_selection_for_args(
            tmp_path,
            args=args,
            backend=backend,
            hpo_case_ids=hpo_case_ids,
        ),
    )
    monkeypatch.setattr(
        script,
        "default_structural_split_spec_path",
        lambda: tmp_path / "split.json",
    )
    monkeypatch.setattr(
        script,
        "load_structural_split_spec",
        lambda _path: {"held_out_skeleton_ids": ["67"]},
    )
    monkeypatch.setattr(
        script,
        "select_case_stores",
        select_case_stores
        or (
            lambda _layout, **kwargs: {
                case_id: SimpleNamespace(
                    manifest=SimpleNamespace(
                        case_id=case_id,
                        graph=SimpleNamespace(num_edges=3),
                    )
                )
                for case_id in kwargs["case_ids"]
            }
        ),
    )
    monkeypatch.setattr(
        script,
        "build_feature_bank_content_identity",
        _fake_feature_bank_identity,
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
        _fake_feature_bank_identity,
    )
    monkeypatch.setattr(
        script,
        "assert_line_graph_run_artifacts_reusable",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(script, "preflight_support_pool_contracts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        script,
        "extract_line_graph_run_hparams",
        lambda _args: {
            "top_k": 8,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "cases_per_step": 1,
            "hidden_dim": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout": 0.1,
            "use_bn": True,
            "use_gumbel": True,
            "max_context_edges_per_batch": 0,
        },
    )
    monkeypatch.setattr(script, "apply_line_graph_hpo_overrides", lambda base, _overrides: base)
    monkeypatch.setattr(
        script,
        "build_line_graph_backend",
        lambda *_args, **_kwargs: SimpleNamespace(
            backend="dagformer",
            run_label="dagformer",
            checkpoint_name="line_graph_dagformer.pt",
            metrics_name="line_graph_dagformer_metrics.json",
            feature_alignment_spec=FeatureAttentionAlignmentSpec(
                input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
                feature_creation=script.FEATURE_CREATION_RAW,
                role_dim=script.LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
                role_slot_count=6,
            ),
            top_k=None,
            support_reduce="mean",
            model=SimpleNamespace(),
            predict_fn=None,
            modular_selection=ModularPipelineSelection(
                feature_creation=script.FEATURE_CREATION_RAW,
                feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                graph_learning="dagformer",
                graph_connectivity="observed_connectivity",
            ),
            feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
        ),
    )
    monkeypatch.setattr(script, "validate_store_metadata_compatibility", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(script, "default_run_provenance", lambda: {})
    monkeypatch.setattr(
        script,
        "_training_scope_provenance",
        training_scope_provenance
        or (
            lambda *, case_ids, data_root=None: {
                "training_scope_label": "interpbench_original_only",
                "training_scope_benchmark_family_counts": {
                    "interpbench": len(case_ids),
                    "additional_tracrbench": 0,
                },
                "training_has_additional_tracrbench": False,
                "training_is_original_only": True,
            }
        ),
    )
    monkeypatch.setattr(script, "build_run_tracker", lambda **_kwargs: tracker)
    monkeypatch.setattr(
        script,
        "create_line_graph_trainer",
        lambda *_args, **_kwargs: SimpleNamespace(train=lambda _stores: SimpleNamespace()),
    )
    monkeypatch.setattr(
        script,
        "save_line_graph_run",
        lambda _output_dir, **kwargs: SimpleNamespace(
            backend="dagformer",
            run_label="dagformer",
            case_ids=tuple(kwargs["case_ids"]),
            best_step=5,
            best_metric=0.9,
            best_metrics={"auroc": 0.9},
            final_metrics={},
            final_loss=0.1,
            checkpoint_path=str(tmp_path / "model.pt"),
            metrics_path=str(tmp_path / "metrics.json"),
            modular_selection=kwargs["setup"].modular_selection.to_dict(),
            feature_alignment_spec={},
            top_k=None,
            support_reduce="mean",
            feature_metadata={},
        ),
    )

    monkeypatch.setattr(
        script,
        "write_comparison_summary",
        write_comparison_summary or (lambda output_path, **_kwargs: output_path),
    )


def test_compare_rejects_home_output_when_data_dir_is_configured(
    monkeypatch,
    tmp_path,
):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    data_root = tmp_path / "data" / "mi"
    home_root = tmp_path / "home"
    home_root.mkdir()
    (repo_root / ".data_dir").write_text(str(data_root), encoding="utf-8")
    args = _compare_args(
        tmp_path,
        output_dir=str(home_root / "compare"),
    )
    path_utils.get_data_dir.cache_clear()
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(path_utils, "get_repo_root", lambda: repo_root)
    monkeypatch.setattr(Path, "home", lambda: home_root)

    try:
        with pytest.raises(ValueError, match="home directory"):
            main()
    finally:
        path_utils.get_data_dir.cache_clear()


def test_compare_requires_hpo_summary_before_heldout_eval(
    monkeypatch,
    tmp_path,
):
    args = _compare_args(tmp_path, hpo_summary="")
    monkeypatch.setattr(script, "parse_args", lambda: args)

    with pytest.raises(ValueError, match="requires --hpo-summary"):
        main()


def test_compare_rejects_incomplete_hpo_override(
    monkeypatch,
    tmp_path,
):
    args = _compare_args(tmp_path, require_complete_hpo=False)
    monkeypatch.setattr(script, "parse_args", lambda: args)

    with pytest.raises(ValueError, match="requires a seed-complete HPO selection"):
        main()


def test_compare_direct_feature_attention_uses_maintained_execution_defaults(
    monkeypatch,
    tmp_path,
):
    build_calls: list[dict[str, object]] = []
    trainer_calls: list[dict[str, object]] = []
    modular_selection = ModularPipelineSelection(
        feature_creation=script.FEATURE_CREATION_RAW,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning="dagformer",
        graph_connectivity="observed_connectivity",
    )
    alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    assert alignment_input_dim is not None
    args = _compare_args(
        tmp_path,
        feature_creation=script.FEATURE_CREATION_RAW,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        alignment_input_dim=alignment_input_dim,
    )
    setup = SimpleNamespace(
        run_label="dagformer_raw_feature_attention",
        backend="dagformer",
        checkpoint_name="line_graph_dagformer_raw_feature_attention.pt",
        metrics_name="line_graph_dagformer_raw_feature_attention_metrics.json",
        model=SimpleNamespace(),
        predict_fn=None,
        feature_alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=alignment_input_dim,
            feature_creation=script.FEATURE_CREATION_RAW,
            role_dim=16,
            role_slot_count=6,
        ),
        top_k=None,
        support_reduce="mean",
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
        modular_selection=modular_selection,
    )

    _patch_minimal_compare_run(monkeypatch, tmp_path, args=args)
    monkeypatch.setattr(
        script,
        "build_line_graph_backend",
        lambda _backend, **kwargs: build_calls.append(kwargs) or setup,
    )
    monkeypatch.setattr(
        script,
        "create_line_graph_trainer",
        lambda *_args, **kwargs: (
            trainer_calls.append(kwargs),
            SimpleNamespace(train=lambda _stores: SimpleNamespace()),
        )[-1],
    )

    main()

    assert len(build_calls) == 1
    assert build_calls[0]["feature_alignment"] == script.FEATURE_ALIGNMENT_FEATURE_ATTENTION
    assert build_calls[0]["alignment_input_dim"] == alignment_input_dim
    assert build_calls[0]["feature_attention_role_dim"] == 16
    assert build_calls[0]["feature_attention_num_layers"] == 1
    assert build_calls[0]["feature_attention_num_heads"] == 8
    assert (
        build_calls[0]["feature_attention_max_batch_size"]
        == script.LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    )
    assert build_calls[0]["top_k"] is None
    assert build_calls[0]["modular_selection"].to_dict() == modular_selection.to_dict()
    assert trainer_calls[0]["support_example_limit"] == 4


def test_compare_uses_hpo_modular_selection_for_builds(tmp_path):
    build_calls: list[dict[str, object]] = []
    summary_paths: list[Path] = []
    summary_calls: list[dict[str, object]] = []
    tracker_configs: list[dict[str, object]] = []
    hpo_summary = _write_hpo_summary(tmp_path / "hpo_summary.json")
    modular_selection = ModularPipelineSelection(
        feature_creation="raw_features",
        feature_alignment="feature_attention",
        graph_transformation="structural_heterograph",
        graph_learning="dagformer",
        graph_connectivity="observed_connectivity",
    )
    alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    assert alignment_input_dim is not None
    run_label = "dagformer_raw_feature_attention_structural_heterograph"
    setup = SimpleNamespace(
        run_label=run_label,
        backend="dagformer",
        checkpoint_name=f"line_graph_{run_label}.pt",
        metrics_name=f"line_graph_{run_label}_metrics.json",
        model=SimpleNamespace(),
        predict_fn=None,
        feature_alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=alignment_input_dim,
            feature_creation="raw_features",
            role_dim=16,
            role_slot_count=6,
        ),
        top_k=None,
        support_reduce="mean",
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
        modular_selection=modular_selection,
    )
    tracker = SimpleNamespace(
        log_metrics=lambda *args, **kwargs: None,
        log_summary=lambda *args, **kwargs: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )

    def _build_backend(_backend, **kwargs):
        build_calls.append(kwargs)
        return setup

    def _build_tracker(*, run_config, **kwargs):
        del kwargs
        tracker_configs.append(run_config)
        return tracker

    def _select_case_stores(_layout, **kwargs):
        return {case_id: SimpleNamespace() for case_id in kwargs["case_ids"]}

    def _resolve_case_ids(_layout, **kwargs):
        assert kwargs["purpose"] == "train"
        return ["3"]

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.load_line_graph_hpo_selection_row",
                return_value={
                    "backend": "dagformer",
                    "config": {
                        "cases_per_step": 4,
                        "feature_attention_role_dim": 16,
                        "feature_attention_num_layers": 1,
                        "feature_attention_num_heads": 8,
                    },
                    "alignment_input_dim": alignment_input_dim,
                    "feature_attention_role_dim": 16,
                    "feature_attention_num_layers": 1,
                    "feature_attention_num_heads": 8,
                    "mean_best_step": 25.0,
                    "is_complete": True,
                    "source_checkout": fake_source_checkout(),
                    "modular_selection": modular_selection.to_dict(),
                    "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                    "graph_connectivity": modular_selection.graph_connectivity,
                    "is_graph_agnostic_control": modular_selection.is_graph_agnostic_control,
                    "protocol": _hpo_protocol(
                        tmp_path,
                        case_ids=["3"],
                        modular_selection=modular_selection.to_dict(),
                        feature_attention_role_dim=16,
                        feature_attention_num_layers=1,
                        feature_attention_num_heads=8,
                    )
                    | {"alignment_input_dim": alignment_input_dim},
                },
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.FeatureBankLayout",
                return_value=SimpleNamespace(root=tmp_path / "feature_bank"),
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.build_feature_bank_content_identity",
                side_effect=_fake_feature_bank_identity,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
                side_effect=_fake_feature_bank_identity,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.assert_line_graph_run_artifacts_reusable",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.default_structural_split_spec_path",
                return_value=tmp_path / "split.json",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.load_structural_split_spec",
                return_value={"held_out_skeleton_ids": ["67"]},
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.resolve_maintained_interpbench_case_ids",
                side_effect=_resolve_case_ids,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.maintained_interpbench_structural_holdout_case_ids",
                return_value=["67", "71"],
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.select_case_stores",
                side_effect=_select_case_stores,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph._training_scope_provenance",
                return_value={
                    "training_scope_label": "interpbench_original_only",
                    "training_scope_benchmark_family_counts": {
                        "interpbench": 1,
                        "additional_tracrbench": 0,
                    },
                    "training_has_additional_tracrbench": False,
                    "training_is_original_only": True,
                },
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.preflight_support_pool_contracts",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.prewarm_support_pool_caches",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.build_line_graph_backend",
                side_effect=_build_backend,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.validate_store_metadata_compatibility",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.build_run_tracker",
                side_effect=_build_tracker,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.create_line_graph_trainer",
                return_value=SimpleNamespace(train=lambda stores: object()),
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.save_line_graph_run",
                return_value=SimpleNamespace(
                    backend="dagformer",
                    run_label=run_label,
                    case_ids=("3",),
                    best_step=10,
                    best_metric=0.2,
                    best_metrics={"auroc": 0.2},
                    final_metrics={},
                    final_loss=0.3,
                    checkpoint_path="/tmp/model.pt",
                    metrics_path="/tmp/metrics.json",
                    modular_selection=modular_selection.to_dict(),
                    feature_alignment_spec={
                        "alignment_kind": "feature_attention",
                        "feature_attention_contract": (
                            FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
                        ),
                    },
                    top_k=None,
                    support_reduce="mean",
                    feature_metadata={},
                ),
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.write_comparison_summary",
                side_effect=lambda output_path, **kwargs: (
                    summary_paths.append(Path(output_path)),
                    summary_calls.append(kwargs),
                    output_path,
                )[-1],
            )
        )
        stack.enter_context(
            patch.object(
                sys,
                "argv",
                [
                    "compare_inductive_line_graph.py",
                    "--feature-bank-root",
                    str(tmp_path / "feature_bank"),
                    "--output-dir",
                    str(tmp_path / "compare"),
                    "--hpo-summary",
                    str(hpo_summary),
                    "--alignment-input-dim",
                    str(alignment_input_dim),
                ],
            )
        )
        main()

    assert len(build_calls) == 1
    assert all(call["feature_alignment"] == "feature_attention" for call in build_calls)
    assert all(call["top_k"] is None for call in build_calls)
    assert all(call["modular_selection"].to_dict() == modular_selection.to_dict() for call in build_calls)
    assert tracker_configs[0]["run_label"] == run_label
    assert tracker_configs[0]["feature_creation"] == "raw_features"
    assert tracker_configs[0]["feature_alignment"] == "feature_attention"
    assert tracker_configs[0]["graph_transformation"] == "structural_heterograph"
    assert tracker_configs[0]["alignment_input_dim"] == alignment_input_dim
    assert tracker_configs[0]["top_k"] is None
    assert tracker_configs[0]["modular_selection"] == modular_selection.to_dict()
    assert summary_paths == [
        tmp_path
        / "compare"
        / "comparison_summary_raw_feature_attention_structural_heterograph.json"
    ]
    assert summary_calls[0]["heldout_evaluations"] is None


@pytest.mark.parametrize(
    ("graph_transformation", "graph_learning"),
    (
        pytest.param(
            script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_LEARNING_DAGFORMER,
            id="line_digraph_dagformer",
        ),
        pytest.param(
            script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_LEARNING_DIRGNN,
            id="line_digraph_dirgnn",
        ),
        pytest.param(
            script.GRAPH_TRANSFORMATION_HETEROGRAPH,
            GRAPH_LEARNING_DAGFORMER,
            id="structural_heterograph_dagformer",
        ),
        pytest.param(
            script.GRAPH_TRANSFORMATION_HETEROGRAPH,
            GRAPH_LEARNING_DIRGNN,
            id="structural_heterograph_dirgnn",
        ),
    ),
)
def test_compare_uses_hpo_raw_feature_attention_selection_for_builds(
    tmp_path,
    graph_transformation: str,
    graph_learning: str,
):
    build_calls: list[dict[str, object]] = []
    summary_calls: list[dict[str, object]] = []
    tracker_configs: list[dict[str, object]] = []
    trainer_calls: list[dict[str, object]] = []
    hpo_summary = _write_hpo_summary(
        tmp_path / "hpo_summary.json",
        backend=graph_learning,
    )
    modular_selection = ModularPipelineSelection(
        feature_creation=script.FEATURE_CREATION_RAW,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=graph_transformation,
        graph_learning=graph_learning,
        graph_connectivity="observed_connectivity",
    )
    alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    assert alignment_input_dim is not None
    run_label = (
        f"{graph_learning}_raw_feature_attention"
        + (
            "_structural_heterograph"
            if graph_transformation == script.GRAPH_TRANSFORMATION_HETEROGRAPH
            else ""
        )
    )
    setup = SimpleNamespace(
        run_label=run_label,
        backend=graph_learning,
        checkpoint_name=f"line_graph_{run_label}.pt",
        metrics_name=f"line_graph_{run_label}_metrics.json",
        model=SimpleNamespace(),
        predict_fn=None,
        feature_alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=alignment_input_dim,
            feature_creation=script.FEATURE_CREATION_RAW,
            role_dim=16,
            role_slot_count=alignment_input_dim // 16,
        ),
        top_k=None,
        support_reduce="mean",
        feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
        modular_selection=modular_selection,
    )
    tracker = SimpleNamespace(
        log_metrics=lambda *args, **kwargs: None,
        log_summary=lambda *args, **kwargs: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )

    def _build_backend(_backend, **kwargs):
        build_calls.append(kwargs)
        return setup

    def _build_tracker(*, run_config, **kwargs):
        del kwargs
        tracker_configs.append(run_config)
        return tracker

    def _select_case_stores(_layout, **kwargs):
        return {case_id: SimpleNamespace() for case_id in kwargs["case_ids"]}

    def _resolve_case_ids(_layout, **kwargs):
        assert kwargs["purpose"] == "train"
        return ["3"]

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.load_line_graph_hpo_selection_row",
                return_value={
                    "backend": graph_learning,
                    "config": {"cases_per_step": 4},
                    "alignment_input_dim": alignment_input_dim,
                    "mean_best_step": 25.0,
                    "is_complete": True,
                    "source_checkout": fake_source_checkout(),
                    "modular_selection": modular_selection.to_dict(),
                    "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                    "graph_connectivity": modular_selection.graph_connectivity,
                    "is_graph_agnostic_control": modular_selection.is_graph_agnostic_control,
                    "protocol": _hpo_protocol(
                        tmp_path,
                        case_ids=["3"],
                        modular_selection=modular_selection.to_dict(),
                        support_example_limit=4,
                        feature_attention_max_batch_size=1,
                        feature_attention_role_dim=16,
                        feature_attention_num_layers=1,
                        feature_attention_num_heads=8,
                    )
                    | {
                        "alignment_input_dim": alignment_input_dim,
                    },
                    "support_example_limit": 4,
                    "feature_attention_max_batch_size": 1,
                    "feature_attention_role_dim": 16,
                    "feature_attention_num_layers": 1,
                    "feature_attention_num_heads": 8,
                },
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.FeatureBankLayout",
                return_value=SimpleNamespace(root=tmp_path / "feature_bank"),
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.build_feature_bank_content_identity",
                side_effect=_fake_feature_bank_identity,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
                side_effect=_fake_feature_bank_identity,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.assert_line_graph_run_artifacts_reusable",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.default_structural_split_spec_path",
                return_value=tmp_path / "split.json",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.load_structural_split_spec",
                return_value={"held_out_skeleton_ids": ["67"]},
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.resolve_maintained_interpbench_case_ids",
                side_effect=_resolve_case_ids,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.maintained_interpbench_structural_holdout_case_ids",
                return_value=["67", "71"],
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.select_case_stores",
                side_effect=_select_case_stores,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph._training_scope_provenance",
                return_value={
                    "training_scope_label": "interpbench_original_only",
                    "training_scope_benchmark_family_counts": {
                        "interpbench": 1,
                        "additional_tracrbench": 0,
                    },
                    "training_has_additional_tracrbench": False,
                    "training_is_original_only": True,
                },
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.preflight_support_pool_contracts",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.prewarm_support_pool_caches",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.build_line_graph_backend",
                side_effect=_build_backend,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.validate_store_metadata_compatibility",
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.build_run_tracker",
                side_effect=_build_tracker,
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.create_line_graph_trainer",
                side_effect=lambda *args, **kwargs: (
                    trainer_calls.append(kwargs),
                    SimpleNamespace(train=lambda stores: object()),
                )[-1],
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.save_line_graph_run",
                return_value=SimpleNamespace(
                    backend=graph_learning,
                    run_label=setup.run_label,
                    case_ids=("3",),
                    best_step=10,
                    best_metric=0.2,
                    best_metrics={"auroc": 0.2},
                    final_metrics={},
                    final_loss=0.3,
                    checkpoint_path="/tmp/model.pt",
                    metrics_path="/tmp/metrics.json",
                    modular_selection=modular_selection.to_dict(),
                    feature_alignment_spec={
                        "alignment_kind": "feature_attention",
                        "input_dim": 12,
                        "feature_attention_contract": (
                            FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
                        ),
                    },
                    top_k=None,
                    support_reduce="mean",
                    feature_metadata={},
                ),
            )
        )
        stack.enter_context(
            patch(
                "scripts.line_graph.compare_inductive_line_graph.write_comparison_summary",
                side_effect=lambda output_path, **kwargs: summary_calls.append(kwargs) or output_path,
            )
        )
        stack.enter_context(
            patch.object(
                sys,
                "argv",
                [
                    "compare_inductive_line_graph.py",
                    "--feature-bank-root",
                    str(tmp_path / "feature_bank"),
                    "--output-dir",
                    str(tmp_path / "compare"),
                    "--hpo-summary",
                    str(hpo_summary),
                    "--alignment-input-dim",
                    str(alignment_input_dim),
                ],
            )
        )
        main()

    assert len(build_calls) == 1
    assert all(
        call["feature_alignment"] == script.FEATURE_ALIGNMENT_FEATURE_ATTENTION
        for call in build_calls
    )
    assert all(call["top_k"] is None for call in build_calls)
    assert all(call["feature_attention_max_batch_size"] == 1 for call in build_calls)
    assert all(call["feature_attention_role_dim"] == 16 for call in build_calls)
    assert all(call["feature_attention_num_layers"] == 1 for call in build_calls)
    assert all(call["feature_attention_num_heads"] == 8 for call in build_calls)
    assert all(call["modular_selection"].to_dict() == modular_selection.to_dict() for call in build_calls)
    assert trainer_calls[0]["support_example_limit"] == 4
    assert tracker_configs[0]["feature_creation"] == script.FEATURE_CREATION_RAW
    assert tracker_configs[0]["feature_alignment"] == script.FEATURE_ALIGNMENT_FEATURE_ATTENTION
    assert (
        tracker_configs[0]["graph_transformation"]
        == graph_transformation
    )
    assert tracker_configs[0]["graph_learning"] == graph_learning
    assert tracker_configs[0]["alignment_input_dim"] == alignment_input_dim
    assert tracker_configs[0]["support_example_limit"] == 4
    assert tracker_configs[0]["feature_attention_max_batch_size"] == 1
    assert tracker_configs[0]["feature_attention_role_dim"] == 16
    assert tracker_configs[0]["feature_attention_num_layers"] == 1
    assert tracker_configs[0]["feature_attention_num_heads"] == 8
    assert tracker_configs[0]["resolved_support_example_limit"] == 4
    assert tracker_configs[0]["resolved_feature_attention_max_batch_size"] == 1
    assert tracker_configs[0]["top_k"] is None
    assert tracker_configs[0]["modular_selection"] == modular_selection.to_dict()
    assert summary_calls[0]["heldout_evaluations"] is None


def test_compare_rejects_missing_feature_attention_alignment_input_dim_in_hpo_summary(tmp_path):
    hpo_summary = _write_hpo_summary(tmp_path / "hpo_summary.json")
    modular_selection = ModularPipelineSelection(
        feature_creation="raw_features",
        feature_alignment="feature_attention",
        graph_transformation="line_digraph",
        graph_learning="dagformer",
        graph_connectivity="observed_connectivity",
    )

    with (
        patch(
            "scripts.line_graph.compare_inductive_line_graph.load_line_graph_hpo_selection_row",
            return_value={
                "backend": "dagformer",
                "config": {"cases_per_step": 4},
                "mean_best_step": 25.0,
                "is_complete": True,
                "source_checkout": fake_source_checkout(),
                "modular_selection": modular_selection.to_dict(),
                "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                "graph_connectivity": modular_selection.graph_connectivity,
                "is_graph_agnostic_control": modular_selection.is_graph_agnostic_control,
                "protocol": _hpo_protocol(
                    tmp_path,
                    case_ids=["3"],
                    modular_selection=modular_selection.to_dict(),
                ),
            },
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.FeatureBankLayout",
            return_value=SimpleNamespace(root=tmp_path / "feature_bank"),
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.build_feature_bank_content_identity",
            side_effect=_fake_feature_bank_identity,
        ),
        patch(
            "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
            side_effect=_fake_feature_bank_identity,
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.assert_line_graph_run_artifacts_reusable",
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.default_structural_split_spec_path",
            return_value=tmp_path / "split.json",
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.load_structural_split_spec",
            return_value={"held_out_skeleton_ids": ["67"]},
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.resolve_maintained_interpbench_case_ids",
            side_effect=lambda _layout, **kwargs: (
                ["3"] if kwargs["purpose"] == "train" else ["67", "71"]
            ),
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.maintained_interpbench_structural_holdout_case_ids",
            return_value=["67", "71"],
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.select_case_stores",
            return_value={"3": SimpleNamespace()},
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.preflight_support_pool_contracts",
        ),
        patch(
            "scripts.line_graph.compare_inductive_line_graph.load_staged_circuit_cases",
            return_value=[SimpleNamespace(case_id="3", source="original")],
        ),
        patch.object(
            sys,
            "argv",
            [
                "compare_inductive_line_graph.py",
                "--feature-bank-root",
                str(tmp_path / "feature_bank"),
                "--output-dir",
                str(tmp_path / "compare"),
                "--hpo-summary",
                str(hpo_summary),
            ],
        ),
    ):
        with pytest.raises(ValueError, match="missing alignment_input_dim"):
            main()


def test_compare_resolves_explicit_case_ids_through_structural_guard(
    tmp_path,
    monkeypatch,
):
    calls: dict[str, list[dict[str, object]]] = {
        "resolved": [],
        "selected": [],
    }
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "compare"),
        backends="dagformer",
        device="cpu",
        case_ids="67,71",
        require_curated_atb=True,
        hpo_summary=str(tmp_path / "hpo_summary.json"),
        require_complete_hpo=True,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
        feature_attention_max_batch_size=0,
        feature_attention_num_layers=1,
        feature_attention_num_heads=8,
        support_example_limit=0,
        feature_creation=script.FEATURE_CREATION_RAW,
        graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        max_steps=5,
        learning_rate=1e-3,
        weight_decay=0.0,
        eval_every_steps=0,
        patience_evals=0,
        cases_per_step=1,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        use_bn=True,
        use_gumbel=True,
        max_context_edges_per_batch=0,
        prewarm_support_cache=False,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )

    tracker = SimpleNamespace(
        log_metrics=lambda *args, **kwargs: None,
        log_summary=lambda *args, **kwargs: None,
        log_artifact=lambda *args, **kwargs: None,
        run_info=lambda: {},
        finish=lambda: None,
    )

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
    monkeypatch.setattr(script, "parse_line_graph_backends", lambda *_args, **_kwargs: ["dagformer"])
    monkeypatch.setattr(
        script,
        "load_line_graph_hpo_selection_row",
        lambda _path, *, backend, require_complete: _default_hpo_selection_for_args(
            tmp_path,
            args=args,
            backend=backend,
        ),
    )
    monkeypatch.setattr(
        script,
        "validate_line_graph_hpo_study_contract",
        lambda **_kwargs: None,
    )

    def _resolve_case_ids(layout, **kwargs):
        calls["resolved"].append({"layout_root": str(layout.root), **kwargs})
        return ["3"] if kwargs["purpose"] == "train" else ["67", "71"]

    def _select_case_stores(layout, **kwargs):
        calls["selected"].append({"layout_root": str(layout.root), **kwargs})
        return {case_id: object() for case_id in kwargs["case_ids"]}

    monkeypatch.setattr(script, "resolve_maintained_interpbench_case_ids", _resolve_case_ids)
    monkeypatch.setattr(
        script,
        "maintained_interpbench_structural_holdout_case_ids",
        lambda _layout: ["67", "71"],
    )
    monkeypatch.setattr(script, "select_case_stores", _select_case_stores)
    monkeypatch.setattr(
        script,
        "build_feature_bank_content_identity",
        _fake_feature_bank_identity,
    )

    monkeypatch.setattr(script, "preflight_support_pool_contracts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        script,
        "load_staged_circuit_cases",
        lambda **_kwargs: [SimpleNamespace(case_id="3", source="original")],
    )
    monkeypatch.setattr(
        script,
        "extract_line_graph_run_hparams",
        lambda _args: {
            "top_k": 8,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "cases_per_step": 1,
            "hidden_dim": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout": 0.1,
            "use_bn": True,
            "use_gumbel": True,
            "max_context_edges_per_batch": 0,
        },
    )
    monkeypatch.setattr(script, "apply_line_graph_hpo_overrides", lambda base, _overrides: base)
    monkeypatch.setattr(
        script,
        "build_line_graph_backend",
        lambda *_args, **_kwargs: SimpleNamespace(
            backend="dagformer",
            run_label="dagformer",
            checkpoint_name="line_graph_dagformer.pt",
            metrics_name="line_graph_dagformer_metrics.json",
            feature_alignment_spec=None,
            top_k=8,
            support_reduce="mean",
            model=SimpleNamespace(),
            predict_fn=None,
            modular_selection=ModularPipelineSelection(
                feature_creation=script.FEATURE_CREATION_RAW,
                feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                graph_learning="dagformer",
                graph_connectivity="observed_connectivity",
            ),
            feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
        ),
    )
    monkeypatch.setattr(script, "validate_store_metadata_compatibility", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(script, "default_run_provenance", lambda: {})
    monkeypatch.setattr(script, "build_run_tracker", lambda **_kwargs: tracker)
    monkeypatch.setattr(
        script,
        "create_line_graph_trainer",
        lambda *_args, **_kwargs: SimpleNamespace(train=lambda stores: SimpleNamespace()),
    )
    monkeypatch.setattr(
        script,
        "save_line_graph_run",
        lambda output_dir, **kwargs: SimpleNamespace(
            backend="dagformer",
            run_label="dagformer",
            case_ids=tuple(kwargs["case_ids"]),
            best_step=5,
            best_metric=0.9,
            best_metrics={"auroc": 0.9},
            final_metrics={},
            final_loss=0.1,
            checkpoint_path=str(tmp_path / "model.pt"),
            metrics_path=str(tmp_path / "metrics.json"),
            modular_selection=kwargs["setup"].modular_selection.to_dict(),
            feature_alignment_spec={},
            top_k=8,
            support_reduce="mean",
            feature_metadata={},
        ),
    )
    monkeypatch.setattr(
        script,
        "write_comparison_summary",
        lambda output_path, **kwargs: output_path,
    )

    main()

    assert calls["resolved"] == [
        {
            "layout_root": str(tmp_path / "feature_bank"),
            "raw_case_ids": "67,71",
            "purpose": "train",
            "require_curated_atb": True,
        }
    ]
    assert calls["selected"][0] == {
        "layout_root": str(tmp_path / "feature_bank"),
        "benchmark": "interpbench",
        "case_ids": ["3"],
    }
    assert len(calls["selected"]) == 1


def test_compare_persists_training_scope_provenance_in_summary(tmp_path, monkeypatch):
    args = _compare_args(tmp_path)
    summary_path = (
        tmp_path / "compare" / "comparison_summary_raw_feature_attention.json"
    )

    def _write_summary(output_path, **kwargs):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "benchmark": kwargs["benchmark"],
                    "case_ids": list(kwargs["case_ids"]),
                    "training_benchmark": kwargs["benchmark"],
                    "training_case_ids": list(kwargs["case_ids"]),
                    "runs": [
                        {
                            "backend": run.backend,
                            "run_label": run.run_label,
                            "checkpoint_path": run.checkpoint_path,
                        }
                        for run in kwargs["runs"]
                    ],
                    "heldout_evaluations": kwargs["heldout_evaluations"],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return output_path

    _patch_minimal_compare_run(
        monkeypatch,
        tmp_path,
        args=args,
        resolve_case_ids=(
            lambda _layout, **kwargs: (
                ["3", "132"] if kwargs["purpose"] == "train" else ["67", "71"]
            )
        ),
        training_scope_provenance=(
            lambda *, case_ids, data_root=None: {
                "training_scope_label": "interpbench_with_additional_tracrbench",
                "training_scope_benchmark_family_counts": {
                    "interpbench": len(case_ids) - 1,
                    "additional_tracrbench": 1,
                },
                "training_has_additional_tracrbench": True,
                "training_is_original_only": False,
            }
        ),
        write_comparison_summary=_write_summary,
        hpo_case_ids=["3", "132"],
    )

    main()

    payload = json.loads(summary_path.read_text())
    assert payload["training_scope_label"] == "interpbench_with_additional_tracrbench"
    assert payload["training_scope_benchmark_family_counts"] == {
        "interpbench": 1,
        "additional_tracrbench": 1,
    }
    assert payload["training_has_additional_tracrbench"] is True
    assert payload["training_is_original_only"] is False


def test_compare_training_scope_provenance_uses_inferred_data_root(tmp_path, monkeypatch):
    args = _compare_args(tmp_path)
    captured: dict[str, object] = {}

    _patch_minimal_compare_run(
        monkeypatch,
        tmp_path,
        args=args,
        training_scope_provenance=(
            lambda *, case_ids, data_root=None: captured.update(
                {
                    "case_ids": list(case_ids),
                    "data_root": None if data_root is None else str(data_root),
                }
            )
            or {
                "training_scope_label": "interpbench_original_only",
                "training_scope_benchmark_family_counts": {
                    "interpbench": len(case_ids),
                    "additional_tracrbench": 0,
                },
                "training_has_additional_tracrbench": False,
                "training_is_original_only": True,
            }
        ),
    )
    monkeypatch.setattr(
        script,
        "infer_interpbench_data_root",
        lambda _layout: tmp_path / "staged_root",
    )

    main()

    assert captured["case_ids"] == ["3"]
    assert captured["data_root"] == str(tmp_path / "staged_root")


def test_compare_reuse_contract_requires_no_internal_validation(tmp_path, monkeypatch):
    args = _compare_args(tmp_path)
    captured: dict[str, object] = {}

    _patch_minimal_compare_run(
        monkeypatch,
        tmp_path,
        args=args,
    )
    monkeypatch.setattr(
        script,
        "assert_line_graph_run_artifacts_reusable",
        lambda **kwargs: captured.update(kwargs) or None,
    )

    main()

    assert captured["trainer_contract"]["eval_every_steps"] == 0
    assert captured["trainer_contract"]["patience_evals"] == 0


def test_compare_rejects_stale_hpo_source_checkout_before_building_backend(
    tmp_path,
    monkeypatch,
):
    args = _compare_args(tmp_path)
    stale_selection = _with_stale_source_checkout(
        _default_hpo_selection_for_args(tmp_path, args=args)
    )
    _patch_minimal_compare_run(monkeypatch, tmp_path, args=args)
    monkeypatch.setattr(
        script,
        "load_line_graph_hpo_selection_row",
        lambda *_args, **_kwargs: stale_selection,
    )
    monkeypatch.setattr(
        script,
        "build_line_graph_backend",
        lambda *_args, **_kwargs: pytest.fail("backend build should not run"),
    )

    with pytest.raises(ValueError, match="source tree does not match"):
        main()
