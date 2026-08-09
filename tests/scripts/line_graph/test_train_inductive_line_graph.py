from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from config.line_graph_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    line_graph_hpo_alignment_input_dim,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.modular_pipeline import (
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    modular_pipeline_selection_from_mapping,
)
from scripts.line_graph import train_inductive_line_graph as script
from scripts.line_graph.line_graph_grid_search import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
)
from tests.scripts.line_graph.source_checkout_fixtures import (
    fake_source_checkout,
    patch_source_checkout_provenance,
)


@pytest.fixture(autouse=True)
def _use_fast_source_checkout(monkeypatch):
    patch_source_checkout_provenance(
        monkeypatch,
        script,
        "scripts.line_graph.line_graph_hpo_utils.build_source_checkout_provenance",
    )


MAINTAINED_ALIGNMENT_INPUT_DIM = line_graph_hpo_alignment_input_dim()


def _hpo_protocol(
    tmp_path: Path,
    *,
    case_ids: list[str],
    modular_selection: dict[str, str],
    test_case_ids: list[str] | None = None,
    support_example_limit: int | None = 4,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
) -> dict[str, object]:
    selection = modular_pipeline_selection_from_mapping(modular_selection)
    assert selection is not None
    feature_attention_contract = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        if script.feature_alignment_uses_feature_attention(
            str(modular_selection.get("feature_alignment", ""))
        )
        else None
    )
    return {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "feature_bank_root": str(tmp_path / "feature_bank"),
        "case_ids": list(case_ids),
        "full_case_bank_ids": list(case_ids),
        "test_case_ids": ["67"] if test_case_ids is None else list(test_case_ids),
        "feature_bank_identity": {
            "feature_bank_root": str(tmp_path / "feature_bank"),
            "benchmark": "interpbench",
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": "interpbench-combined",
        },
        "structural_split_spec_path": str(tmp_path / "split.json"),
        "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
        "modular_selection": selection.to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": selection.graph_connectivity,
        "is_graph_agnostic_control": selection.is_graph_agnostic_control,
        "support_example_limit": support_example_limit,
        "max_steps": LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
        "eval_every_steps": LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
        "patience_evals": LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
        "early_stopping_min_delta": LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
        "feature_attention_role_dim": feature_attention_role_dim,
        "feature_attention_num_layers": feature_attention_num_layers,
        "feature_attention_num_heads": feature_attention_num_heads,
        "feature_attention_contract": feature_attention_contract,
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


def test_gcn_hpo_selection_cannot_silently_use_graphconv() -> None:
    selected_config = {"dirgnn_convolution": "gcn"}
    assert (
        script._resolve_training_dirgnn_convolution(
            requested="gcn",
            selected_config=selected_config,
            has_hpo_selection=True,
        )
        == "gcn"
    )
    with pytest.raises(ValueError, match="contradicts the selected HPO operator"):
        script._resolve_training_dirgnn_convolution(
            requested="graphconv",
            selected_config=selected_config,
            has_hpo_selection=True,
        )


def test_factorized_training_cli_rejects_missing_tau_before_output_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        script,
        "parse_args",
        lambda: SimpleNamespace(
            dagformer_attention_backend="factorized",
            dagformer_tau=None,
        ),
    )

    with pytest.raises(ValueError, match="must be explicit"):
        script.main()


@pytest.mark.parametrize("dagformer_tau", [0.25, 1.0])
def test_factorized_training_cli_accepts_explicit_temperature_before_output_setup(
    dagformer_tau: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OutputSetupReached(RuntimeError):
        pass

    monkeypatch.setattr(
        script,
        "parse_args",
        lambda: SimpleNamespace(
            dagformer_attention_backend="factorized",
            dagformer_tau=dagformer_tau,
            hpo_summary="",
            output_dir="unused",
        ),
    )
    monkeypatch.setattr(
        script,
        "ensure_output_dir_allowed",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OutputSetupReached()),
    )

    with pytest.raises(OutputSetupReached):
        script.main()


def test_train_main_resolves_explicit_case_ids_through_structural_guard(
    tmp_path,
    monkeypatch,
):
    calls: dict[str, object] = {}
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "run"),
        device="cpu",
        backend="dagformer",
        case_ids="67,71",
        require_curated_atb=True,
        hpo_summary="",
        require_complete_hpo=True,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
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
        support_example_limit=0,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )

    class FakeTracker:
        def run_info(self):
            return {}

        def log_summary(self, _summary):
            return None

        def log_artifact(self, *_args, **_kwargs):
            return None

        def finish(self):
            return None

    class FakeTrainer:
        def train(self, stores):
            calls["trained_stores"] = stores
            return SimpleNamespace()

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "validate_line_graph_backend", lambda backend, **_kwargs: backend)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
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

    def fake_resolve_case_ids(layout, **kwargs):
        calls["resolved"] = {"layout_root": str(layout.root), **kwargs}
        return ["3"]

    def fake_select_case_stores(layout, **kwargs):
        calls["selected"] = {"layout_root": str(layout.root), **kwargs}
        return {"3": object()}

    monkeypatch.setattr(script, "resolve_maintained_interpbench_case_ids", fake_resolve_case_ids)
    monkeypatch.setattr(script, "select_case_stores", fake_select_case_stores)
    monkeypatch.setattr(
        script,
        "build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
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
            feature_alignment_spec=None,
            top_k=8,
            modular_selection=None,
            feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
            dagformer_operator_contract=None,
        ),
    )
    monkeypatch.setattr(script, "validate_store_metadata_compatibility", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(script, "default_run_provenance", lambda: {})
    monkeypatch.setattr(script, "build_run_tracker", lambda **_kwargs: FakeTracker())
    monkeypatch.setattr(script, "create_line_graph_trainer", lambda *_args, **_kwargs: FakeTrainer())

    def fake_save_line_graph_run(output_dir, **kwargs):
        calls["saved"] = {
            "output_dir": Path(output_dir),
            "case_ids": list(kwargs["case_ids"]),
        }
        return SimpleNamespace(
            best_step=5,
            best_metric=0.9,
            final_loss=0.1,
            checkpoint_path=Path(output_dir) / "line_graph_dagformer.pt",
            metrics_path=Path(output_dir) / "line_graph_dagformer_metrics.json",
        )

    monkeypatch.setattr(script, "save_line_graph_run", fake_save_line_graph_run)

    script.main()

    assert calls["resolved"] == {
        "layout_root": str(Path(args.feature_bank_root)),
        "raw_case_ids": "67,71",
        "purpose": "train",
        "require_curated_atb": True,
    }
    assert calls["selected"] == {
        "layout_root": str(Path(args.feature_bank_root)),
        "benchmark": "interpbench",
        "case_ids": ["3"],
    }
    assert calls["saved"]["output_dir"] == Path(args.output_dir)
    assert calls["saved"]["case_ids"] == ["3"]


def test_train_main_can_use_runtime_interpbench_feature_source(tmp_path, monkeypatch):
    calls: dict[str, object] = {}
    unavailable_source_checkout = {
        "git": {
            "available": False,
            "error_type": "FileNotFoundError",
        },
        "source_tree_digest": dict(fake_source_checkout()["source_tree_digest"]),
    }
    modular_selection = script.ModularPipelineSelection(
        feature_creation=script.FEATURE_CREATION_RAW,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning="dagformer",
        graph_connectivity="observed_connectivity",
    )
    alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    assert alignment_input_dim is not None
    args = SimpleNamespace(
        feature_bank_root="",
        feature_source=script.FEATURE_SOURCE_RUNTIME,
        runtime_feature_device="cpu",
        runtime_feature_batch_size=4,
        output_dir=str(tmp_path / "run"),
        device="cpu",
        backend="dagformer",
        case_ids="3",
        require_curated_atb=True,
        hpo_summary="",
        require_complete_hpo=True,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=alignment_input_dim,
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
        support_example_limit=4,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )

    class FakeTracker:
        def run_info(self):
            return {}

        def log_summary(self, _summary):
            return None

        def log_artifact(self, *_args, **_kwargs):
            return None

        def finish(self):
            return None

    class FakeTrainer:
        def train(self, stores):
            calls["trained_stores"] = stores
            return SimpleNamespace()

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(
        script,
        "build_source_checkout_provenance",
        lambda: unavailable_source_checkout,
    )
    monkeypatch.setattr(script, "validate_line_graph_backend", lambda backend, **_kwargs: backend)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
    def fake_resolve_staged_case_ids(**kwargs):
        calls["resolved"] = kwargs
        return ["3"]

    def fake_select_runtime_stores(case_ids, **kwargs):
        calls["runtime_store_selection"] = {"case_ids": list(case_ids), **kwargs}
        return {"3": object()}

    monkeypatch.setattr(
        script,
        "resolve_staged_maintained_interpbench_case_ids",
        fake_resolve_staged_case_ids,
    )
    monkeypatch.setattr(
        script,
        "select_runtime_interpbench_case_stores",
        fake_select_runtime_stores,
    )
    monkeypatch.setattr(
        script,
        "build_runtime_interpbench_content_identity",
        lambda *, case_ids, **kwargs: {
            "feature_source": "runtime_interpbench",
            "benchmark": "interpbench",
            "case_ids": list(case_ids),
            "kwargs": kwargs,
            "combined_sha256": "runtime-combined",
        },
    )
    def fake_assert_reusable(**kwargs):
        calls["reusable"] = kwargs

    monkeypatch.setattr(script, "assert_line_graph_run_artifacts_reusable", fake_assert_reusable)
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

    def fake_build_line_graph_backend(*_args, **kwargs):
        calls["build_kwargs"] = kwargs
        return SimpleNamespace(
            backend="dagformer",
            run_label="dagformer_raw_feature_attention",
            checkpoint_name="line_graph_dagformer_raw_feature_attention.pt",
            metrics_name="line_graph_dagformer_raw_feature_attention_metrics.json",
            feature_alignment_spec=None,
            top_k=None,
            modular_selection=kwargs["modular_selection"],
            feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
            dagformer_operator_contract=None,
        )

    monkeypatch.setattr(
        script,
        "build_line_graph_backend",
        fake_build_line_graph_backend,
    )
    monkeypatch.setattr(script, "validate_store_metadata_compatibility", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(script, "default_run_provenance", lambda: {})
    def fake_build_run_tracker(**kwargs):
        calls["tracker"] = kwargs
        return FakeTracker()

    monkeypatch.setattr(script, "build_run_tracker", fake_build_run_tracker)
    monkeypatch.setattr(script, "create_line_graph_trainer", lambda *_args, **_kwargs: FakeTrainer())
    def fake_save_line_graph_run(output_dir, **kwargs):
        calls["saved"] = kwargs
        return SimpleNamespace(
            best_step=5,
            best_metric=0.9,
            final_loss=0.1,
            checkpoint_path=Path(output_dir) / "line_graph_dagformer_raw_feature_attention.pt",
            metrics_path=Path(output_dir) / "line_graph_dagformer_raw_feature_attention_metrics.json",
        )

    monkeypatch.setattr(script, "save_line_graph_run", fake_save_line_graph_run)

    script.main()

    assert calls["resolved"] == {
        "raw_case_ids": "3",
        "purpose": "train",
        "require_curated_atb": True,
    }
    assert calls["runtime_store_selection"] == {
        "case_ids": ["3"],
        "batch_size": 4,
        "materialize_device": "cpu",
        "train_support_size": 4,
        "val_support_size": 4,
    }
    assert calls["reusable"]["feature_bank_identity"]["feature_source"] == "runtime_interpbench"
    assert calls["reusable"]["feature_bank_identity"]["kwargs"] == {
        "train_support_size": 4,
        "val_support_size": 4,
    }
    assert calls["reusable"]["trainer_contract"]["feature_source"] == script.FEATURE_SOURCE_RUNTIME
    assert "source_checkout" in calls["reusable"]["trainer_contract"]
    assert calls["tracker"]["run_config"]["feature_source"] == script.FEATURE_SOURCE_RUNTIME
    assert calls["tracker"]["run_config"]["source_checkout"] == (
        calls["reusable"]["trainer_contract"]["source_checkout"]
    )
    assert calls["saved"]["trainer_args"]["feature_source"] == script.FEATURE_SOURCE_RUNTIME
    assert calls["saved"]["trainer_args"]["source_checkout"] == (
        calls["reusable"]["trainer_contract"]["source_checkout"]
    )
    assert calls["saved"]["trainer_args"]["source_checkout"] == (
        unavailable_source_checkout
    )


def test_post_hpo_stage_timing_is_one_atomic_jsonl_record(tmp_path: Path) -> None:
    store = SimpleNamespace(
        runtime_materialization_timing=lambda: {
            "schema_version": 1,
            "total_s": 4.0,
            "stages": {"runtime_case_materialization_s": 4.0},
            "metadata": {
                "materialization_count": 2,
                "cache_hit_count": 3,
            },
        },
    )
    payload = script._post_hpo_stage_timing(
        row={"task_index": 3, "arm_name": "arm", "seed": 2},
        stores={"3": store},
        outer_elapsed_s=10.0,
    )

    script._write_post_hpo_stage_timing(tmp_path, payload)

    lines = (tmp_path / script.STAGE_TIMING_FILENAME).read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == payload
    assert payload["runtime_case_materialization"]["total_s"] == 4.0
    assert payload["runtime_case_materialization"]["metadata"] == {
        "case_count": 1,
        "materialized_case_count": 1,
        "materialization_count": 2,
        "cache_hit_count": 3,
    }
    assert payload["outer_interval"] == "main_entry_through_training"


def test_train_main_uses_hpo_feature_attention_runtime_contract(tmp_path, monkeypatch):
    build_calls: list[dict[str, object]] = []
    save_calls: list[dict[str, object]] = []
    reusable_calls: list[dict[str, object]] = []
    hpo_contract_calls: list[dict[str, object]] = []
    hpo_loader_calls: list[dict[str, object]] = []
    promotion_calls: list[dict[str, object]] = []
    promotion_binding = {"artifact_kind": "log_post_hpo_promotion"}
    post_hpo_plan = {"artifact_kind": "log_post_hpo_plan"}
    post_hpo_row = {"task_index": 0}
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "run"),
        device="cpu",
        backend="dagformer",
        case_ids="",
        require_curated_atb=True,
        hpo_summary=str(tmp_path / "hpo_summary.json"),
        hpo_selection_source="parent_checkout",
        require_complete_hpo=True,
        log_post_hpo_plan=str(tmp_path / "post_hpo_plan.json"),
        log_post_hpo_task_index=0,
        checkpoint_policy="best",
        runtime_feature_device="cpu",
        runtime_feature_batch_size=8,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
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
        support_example_limit=0,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )

    class FakeTracker:
        def run_info(self):
            return {}

        def log_summary(self, _summary):
            return None

        def log_artifact(self, *_args, **_kwargs):
            return None

        def finish(self):
            return None

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "validate_line_graph_backend", lambda backend, **_kwargs: backend)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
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
        "maintained_interpbench_structural_holdout_case_ids",
        lambda _layout: ["67"],
    )
    monkeypatch.setattr(script, "resolve_maintained_interpbench_case_ids", lambda *_args, **_kwargs: ["3"])
    monkeypatch.setattr(script, "select_case_stores", lambda *_args, **_kwargs: {"3": object()})
    monkeypatch.setattr(
        script,
        "build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        script,
        "assert_line_graph_run_artifacts_reusable",
        lambda **kwargs: reusable_calls.append(kwargs),
    )
    monkeypatch.setattr(
        script,
        "validate_line_graph_hpo_study_contract",
        lambda **kwargs: hpo_contract_calls.append(kwargs),
    )
    modular_selection = script.ModularPipelineSelection(
        feature_creation=script.FEATURE_CREATION_RAW,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning="dagformer",
        graph_connectivity="observed_connectivity",
    )
    alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    assert alignment_input_dim is not None
    monkeypatch.setattr(script, "preflight_support_pool_contracts", lambda *_args, **_kwargs: None)
    def fake_load_hpo_selection_row(*args, **kwargs):
        hpo_loader_calls.append({"args": args, "kwargs": kwargs})
        return {
            "backend": "dagformer",
            "config": {"cases_per_step": 4, "feature_attention_role_dim": 16},
            "alignment_input_dim": alignment_input_dim,
            "feature_attention_role_dim": 16,
            "mean_best_step": 12.0,
            "is_complete": True,
            "source_checkout": fake_source_checkout(),
            "protocol": _hpo_protocol(
                tmp_path,
                case_ids=["3"],
                modular_selection={
                    "feature_creation": "raw_features",
                    "feature_alignment": "feature_attention",
                    "graph_transformation": "line_digraph",
                    "graph_learning": "dagformer",
                    "graph_connectivity": "observed_connectivity",
                },
                feature_attention_role_dim=16,
                feature_attention_num_layers=1,
                feature_attention_num_heads=8,
            )
            | {"alignment_input_dim": alignment_input_dim},
        }

    monkeypatch.setattr(
        script,
        "load_line_graph_hpo_selection_row",
        fake_load_hpo_selection_row,
    )
    monkeypatch.setattr(
        script,
        "load_log_post_hpo_plan",
        lambda path: post_hpo_plan
        if path == args.log_post_hpo_plan
        else pytest.fail("unexpected post-HPO plan path"),
    )
    monkeypatch.setattr(
        script,
        "load_log_post_hpo_plan_row",
        lambda plan, task_index: post_hpo_row
        if plan is post_hpo_plan and task_index == 0
        else pytest.fail("unexpected post-HPO plan row"),
    )

    def fake_require_training_binding(plan, row, **kwargs):
        promotion_calls.append(
            {
                "plan": plan,
                "row": row,
                "kwargs": kwargs,
            }
        )
        return promotion_binding

    monkeypatch.setattr(
        script,
        "require_log_post_hpo_training_binding",
        fake_require_training_binding,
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
        lambda *_args, **kwargs: build_calls.append(kwargs)
        or SimpleNamespace(
            backend="dagformer",
            run_label="dagformer_feature_attention",
            checkpoint_name="line_graph_dagformer_feature_attention.pt",
            metrics_name="line_graph_dagformer_feature_attention_metrics.json",
            feature_alignment_spec=None,
            top_k=None,
            modular_selection=kwargs["modular_selection"],
            feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
            dagformer_operator_contract=None,
        ),
    )
    monkeypatch.setattr(script, "validate_store_metadata_compatibility", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(script, "default_run_provenance", lambda: {})
    monkeypatch.setattr(script, "build_run_tracker", lambda **_kwargs: FakeTracker())
    monkeypatch.setattr(
        script,
        "create_line_graph_trainer",
        lambda *_args, **_kwargs: SimpleNamespace(train=lambda stores: SimpleNamespace()),
    )
    monkeypatch.setattr(
        script,
        "save_line_graph_run",
        lambda output_dir, **kwargs: save_calls.append(kwargs)
        or SimpleNamespace(
            best_step=5,
            best_metric=0.9,
            final_loss=0.1,
            checkpoint_path=Path(output_dir) / "line_graph_dagformer_feature_attention.pt",
            metrics_path=Path(output_dir) / "line_graph_dagformer_feature_attention_metrics.json",
        ),
    )

    script.main()

    assert build_calls[0]["feature_alignment"] == "feature_attention"
    assert build_calls[0]["alignment_input_dim"] == alignment_input_dim
    assert build_calls[0]["feature_attention_role_dim"] == 16
    assert build_calls[0]["feature_attention_num_layers"] == 1
    assert build_calls[0]["feature_attention_num_heads"] == 8
    assert build_calls[0]["top_k"] is None
    assert hpo_loader_calls[0]["kwargs"]["require_current_source_checkout"] is False
    assert hpo_contract_calls[0]["require_current_source_checkout"] is False
    assert hpo_contract_calls[0]["full_case_bank_ids"] == ["3"]
    assert hpo_contract_calls[0]["held_out_case_ids"] == ["67"]
    assert save_calls[0]["trainer_args"]["feature_creation"] == "raw_features"
    assert save_calls[0]["trainer_args"]["feature_alignment"] == "feature_attention"
    assert save_calls[0]["trainer_args"]["graph_transformation"] == "line_digraph"
    assert save_calls[0]["trainer_args"]["alignment_input_dim"] == alignment_input_dim
    assert save_calls[0]["trainer_args"]["feature_attention_role_dim"] == 16
    assert save_calls[0]["trainer_args"]["feature_attention_num_layers"] == 1
    assert save_calls[0]["trainer_args"]["feature_attention_num_heads"] == 8
    assert save_calls[0]["trainer_args"]["top_k"] is None
    assert save_calls[0]["trainer_args"]["hpo_selection_source"] == "parent_checkout"
    assert save_calls[0]["trainer_args"]["hpo_selection"]["protocol"]["modular_selection"] == {
        "feature_creation": "raw_features",
        "feature_alignment": "feature_attention",
        "graph_transformation": "line_digraph",
        "graph_learning": "dagformer",
        "graph_connectivity": "observed_connectivity",
    }
    expected_source_checkout = script.canonical_source_checkout_binding(
        fake_source_checkout()
    )
    assert promotion_calls == [
        {
            "plan": post_hpo_plan,
            "row": post_hpo_row,
            "kwargs": {
                "backend": "dagformer",
                "seed": 0,
                "hpo_selection": save_calls[0]["trainer_args"]["hpo_selection"],
                "hpo_summary_path": args.hpo_summary,
                "output_dir": args.output_dir,
                "feature_source": script.FEATURE_SOURCE_FEATURE_BANK,
                "feature_bank_root": args.feature_bank_root,
                "runtime_feature_device": "cpu",
                "runtime_feature_batch_size": 8,
                "device": "cpu",
                "hpo_selection_source": "parent_checkout",
                "checkpoint_policy": "best",
                "source_checkout": expected_source_checkout,
            },
        }
    ]
    assert save_calls[0]["trainer_args"]["source_checkout"] == expected_source_checkout
    assert (
        save_calls[0]["trainer_args"]["log_post_hpo_promotion"]
        == promotion_binding
    )
    assert reusable_calls[0]["trainer_contract"]["source_checkout"] == (
        expected_source_checkout
    )
    assert (
        reusable_calls[0]["trainer_contract"]["log_post_hpo_promotion"]
        == promotion_binding
    )


def test_train_main_rejects_incomplete_hpo_override(tmp_path, monkeypatch):
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "run"),
        device="cpu",
        backend="dagformer",
        case_ids="",
        require_curated_atb=True,
        hpo_summary=str(tmp_path / "hpo_summary.json"),
        require_complete_hpo=False,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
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
        support_example_limit=4,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
        checkpoint_policy="none",
        feature_attention_max_batch_size=0,
        memory_profile=False,
        progress_log=False,
        feature_source="feature_bank",
        runtime_feature_batch_size=8,
        runtime_feature_device="cpu",
    )
    monkeypatch.setattr(script, "parse_args", lambda: args)

    with pytest.raises(ValueError, match="requires a seed-complete HPO selection"):
        script.main()


def test_train_main_loads_direct_selection_from_canonical_plan(
    tmp_path,
    monkeypatch,
):
    args = SimpleNamespace(
        output_dir=str(tmp_path / "run"),
        backend="dagformer",
        eval_every_steps=0,
        patience_evals=0,
        hpo_summary="",
        require_complete_hpo=True,
        hpo_selection_source="parent_checkout",
        log_post_hpo_plan=str(tmp_path / "post_hpo_plan.json"),
        log_post_hpo_task_index=0,
        seed=0,
        feature_source="runtime",
        feature_bank_root="",
        case_ids="",
        require_curated_atb=True,
    )
    selected = {
        "backend": "dagformer",
        "config_idx": 21,
        "selected_common_step": 450,
        "config": {"log_study_arm_name": "arm"},
    }
    plan = {"artifact_kind": "log_post_hpo_plan"}
    row = {
        "selected_hpo_row": selected,
        "hpo_selection_evidence": {"fold_results": []},
    }
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(
        script,
        "ensure_output_dir_allowed",
        lambda value, **_kwargs: Path(value),
    )
    monkeypatch.setattr(
        script,
        "validate_line_graph_backend",
        lambda value, **_kwargs: value,
    )
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
    monkeypatch.setattr(
        script,
        "resolve_staged_maintained_interpbench_case_ids",
        lambda **_kwargs: ["3"],
    )
    monkeypatch.setattr(
        script,
        "load_log_post_hpo_plan",
        lambda path: plan if path == args.log_post_hpo_plan else None,
    )
    monkeypatch.setattr(
        script,
        "load_log_post_hpo_plan_row",
        lambda observed, index: row
        if observed is plan and index == 0
        else None,
    )
    monkeypatch.setattr(
        script,
        "load_line_graph_hpo_selection_row",
        lambda *_args, **_kwargs: pytest.fail(
            "Direct plan selection must not load an HPO summary."
        ),
    )

    def validate_metadata(value, **kwargs):
        calls.append(("metadata", (dict(value), kwargs)))
        raise RuntimeError("selection-loaded")

    monkeypatch.setattr(
        script,
        "validate_line_graph_hpo_selection_row_config",
        lambda *_args, **_kwargs: pytest.fail(
            "Direct selection config was already authenticated by the plan."
        ),
    )
    monkeypatch.setattr(
        script,
        "validate_line_graph_hpo_selection_metadata",
        validate_metadata,
    )

    with pytest.raises(RuntimeError, match="selection-loaded"):
        script.main()
    assert calls == [
        (
            "metadata",
            (
                selected,
                {
                    "surface": "Canonical LoG promotion plan selection",
                    "require_complete": True,
                    "require_current_source_checkout": False,
                },
            ),
        ),
    ]


def test_direct_projection_binding_uses_only_the_realized_checkpoint_operator() -> None:
    realized = "a" * 64
    script._require_log_study_projection_binding(
        selected_config={"dagformer_tau": 1.0},
        realized_projection_sha256=realized,
        direct_selection=True,
    )
    script._require_log_study_projection_binding(
        selected_config={
            "dagformer_tau": 1.0,
            "log_study_projection_manifest_sha256": realized,
        },
        realized_projection_sha256=realized,
        direct_selection=False,
    )

    with pytest.raises(ValueError, match="fold-local projection"):
        script._require_log_study_projection_binding(
            selected_config={
                "dagformer_tau": 1.0,
                "log_study_projection_manifest_sha256": "b" * 64,
            },
            realized_projection_sha256=realized,
            direct_selection=True,
        )
    with pytest.raises(ValueError, match="do not match the HPO row"):
        script._require_log_study_projection_binding(
            selected_config={
                "dagformer_tau": 1.0,
                "log_study_projection_manifest_sha256": "b" * 64,
            },
            realized_projection_sha256=realized,
            direct_selection=False,
        )


def test_log_study_dagformer_operator_binding_accepts_both_attention_backends() -> None:
    realized = "a" * 64
    script._require_log_study_dagformer_operator_binding(
        selected_config={
            "dagformer_attention_backend": script.DAGFORMER_ATTENTION_FACTORIZED,
            "dagformer_tau": 1.0,
        },
        operator_contract={
            "attention_backend": script.DAGFORMER_ATTENTION_FACTORIZED,
            "dagformer_tau": 1.0,
            "projection_manifest": {"manifest_sha256": realized},
        },
        direct_selection=True,
    )
    script._require_log_study_dagformer_operator_binding(
        selected_config={
            "dagformer_attention_backend": script.DAGFORMER_ATTENTION_QUADRATIC,
        },
        operator_contract={
            "attention_backend": script.DAGFORMER_ATTENTION_QUADRATIC,
            "dagformer_tau": None,
            "projection_manifest": None,
        },
        direct_selection=True,
    )


@pytest.mark.parametrize(
    ("selected_config_update", "operator_contract_update"),
    (
        pytest.param(
            {"dagformer_tau": 1.0},
            {},
            id="factorized_temperature",
        ),
        pytest.param(
            {"log_study_projection_manifest_sha256": "a" * 64},
            {},
            id="factorized_projection",
        ),
        pytest.param(
            {},
            {"attention_backend": script.DAGFORMER_ATTENTION_FACTORIZED},
            id="wrong_attention",
        ),
        pytest.param(
            {},
            {"projection_manifest": {"manifest_sha256": "a" * 64}},
            id="projection_manifest",
        ),
    ),
)
def test_quadratic_log_study_operator_binding_rejects_factorized_fields(
    selected_config_update: dict[str, object],
    operator_contract_update: dict[str, object],
) -> None:
    selected_config: dict[str, object] = {
        "dagformer_attention_backend": script.DAGFORMER_ATTENTION_QUADRATIC,
        **selected_config_update,
    }
    operator_contract: dict[str, object] = {
        "attention_backend": script.DAGFORMER_ATTENTION_QUADRATIC,
        "dagformer_tau": None,
        "projection_manifest": None,
        **operator_contract_update,
    }
    with pytest.raises(ValueError, match="quadratic LoG training changed"):
        script._require_log_study_dagformer_operator_binding(
            selected_config=selected_config,
            operator_contract=operator_contract,
            direct_selection=True,
        )


@pytest.mark.parametrize(
    ("graph_transformation", "graph_learning"),
    (
        pytest.param(
            script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            script.GRAPH_LEARNING_DAGFORMER,
            id="line_digraph_dagformer",
        ),
        pytest.param(
            script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            script.GRAPH_LEARNING_DIRGNN,
            id="line_digraph_dirgnn",
        ),
        pytest.param(
            script.GRAPH_TRANSFORMATION_HETEROGRAPH,
            script.GRAPH_LEARNING_DAGFORMER,
            id="structural_heterograph_dagformer",
        ),
        pytest.param(
            script.GRAPH_TRANSFORMATION_HETEROGRAPH,
            script.GRAPH_LEARNING_DIRGNN,
            id="structural_heterograph_dirgnn",
        ),
    ),
)
def test_train_main_uses_hpo_raw_feature_attention_runtime_contract(
    tmp_path,
    monkeypatch,
    graph_transformation: str,
    graph_learning: str,
):
    build_calls: list[dict[str, object]] = []
    save_calls: list[dict[str, object]] = []
    tracker_calls: list[dict[str, object]] = []
    artifact_calls: list[dict[str, object]] = []
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "run"),
        device="cpu",
        backend=graph_learning,
        case_ids="",
        require_curated_atb=True,
        hpo_summary=str(tmp_path / "hpo_summary.json"),
        require_complete_hpo=True,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
        feature_creation=script.FEATURE_CREATION_RAW,
        graph_transformation=graph_transformation,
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
        support_example_limit=0,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )

    class FakeTracker:
        def run_info(self):
            return {}

        def log_summary(self, _summary):
            return None

        def log_artifact(self, *args, **kwargs):
            artifact_calls.append({"args": args, "kwargs": kwargs})
            return None

        def finish(self):
            return None

    modular_selection = script.ModularPipelineSelection(
        feature_creation=script.FEATURE_CREATION_RAW,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=graph_transformation,
        graph_learning=graph_learning,
        graph_connectivity="observed_connectivity",
    )
    typed_selection = {
        "feature_creation": script.FEATURE_CREATION_RAW,
        "feature_alignment": script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        "graph_transformation": graph_transformation,
        "graph_connectivity": "observed_connectivity",
        "graph_learning": graph_learning,
    }
    alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    assert alignment_input_dim is not None
    expected_run_label = (
        f"{graph_learning}_raw_feature_attention"
        + (
            "_structural_heterograph"
            if graph_transformation == script.GRAPH_TRANSFORMATION_HETEROGRAPH
            else ""
        )
    )

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "validate_line_graph_backend", lambda backend, **_kwargs: backend)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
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
        "maintained_interpbench_structural_holdout_case_ids",
        lambda _layout: ["67"],
    )
    monkeypatch.setattr(script, "resolve_maintained_interpbench_case_ids", lambda *_args, **_kwargs: ["3"])
    monkeypatch.setattr(script, "select_case_stores", lambda *_args, **_kwargs: {"3": object()})
    monkeypatch.setattr(
        script,
        "build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        script,
        "assert_line_graph_run_artifacts_reusable",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(script, "preflight_support_pool_contracts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        script,
        "load_line_graph_hpo_selection_row",
        lambda *_args, **_kwargs: {
            "backend": "dagformer",
            "config": {"cases_per_step": 4, "feature_attention_role_dim": 16},
            "alignment_input_dim": alignment_input_dim,
            "feature_attention_role_dim": 16,
            "mean_best_step": 12.0,
            "is_complete": True,
            "source_checkout": fake_source_checkout(),
            "protocol": _hpo_protocol(
                tmp_path,
                case_ids=["3"],
                modular_selection=typed_selection,
                feature_attention_role_dim=16,
                feature_attention_num_layers=1,
                feature_attention_num_heads=8,
            )
            | {"alignment_input_dim": alignment_input_dim},
        },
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
        lambda *_args, **kwargs: build_calls.append(kwargs)
        or SimpleNamespace(
            backend="dagformer",
            run_label=expected_run_label,
            checkpoint_name=f"line_graph_{expected_run_label}.pt",
            metrics_name=f"line_graph_{expected_run_label}_metrics.json",
            feature_alignment_spec=None,
            top_k=None,
            modular_selection=kwargs["modular_selection"],
            feature_metadata=SimpleNamespace(to_metadata_dict=lambda: {}),
            dagformer_operator_contract=None,
        ),
    )
    monkeypatch.setattr(script, "validate_store_metadata_compatibility", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(script, "default_run_provenance", lambda: {})
    monkeypatch.setattr(
        script,
        "build_run_tracker",
        lambda **kwargs: tracker_calls.append(kwargs) or FakeTracker(),
    )
    monkeypatch.setattr(
        script,
        "create_line_graph_trainer",
        lambda *_args, **_kwargs: SimpleNamespace(train=lambda stores: SimpleNamespace()),
    )
    monkeypatch.setattr(
        script,
        "save_line_graph_run",
        lambda output_dir, **kwargs: save_calls.append(kwargs)
        or SimpleNamespace(
            best_step=5,
            best_metric=0.9,
            final_loss=0.1,
            checkpoint_path=Path(output_dir) / f"line_graph_{expected_run_label}.pt",
            metrics_path=Path(output_dir) / f"line_graph_{expected_run_label}_metrics.json",
        ),
    )

    script.main()

    assert build_calls[0]["feature_alignment"] == script.FEATURE_ALIGNMENT_FEATURE_ATTENTION
    assert build_calls[0]["alignment_input_dim"] == alignment_input_dim
    assert build_calls[0]["feature_attention_role_dim"] == 16
    assert build_calls[0]["feature_attention_num_layers"] == 1
    assert build_calls[0]["feature_attention_num_heads"] == 8
    assert build_calls[0]["top_k"] is None
    assert (
        build_calls[0]["modular_selection"].feature_creation
        == script.FEATURE_CREATION_RAW
    )
    assert build_calls[0]["modular_selection"].graph_transformation == graph_transformation
    assert (
        save_calls[0]["trainer_args"]["feature_creation"] == script.FEATURE_CREATION_RAW
    )
    assert (
        save_calls[0]["trainer_args"]["feature_alignment"]
        == script.FEATURE_ALIGNMENT_FEATURE_ATTENTION
    )
    assert (
        save_calls[0]["trainer_args"]["graph_transformation"]
        == graph_transformation
    )
    assert save_calls[0]["trainer_args"]["alignment_input_dim"] == alignment_input_dim
    assert save_calls[0]["trainer_args"]["feature_attention_role_dim"] == 16
    assert save_calls[0]["trainer_args"]["feature_attention_num_layers"] == 1
    assert save_calls[0]["trainer_args"]["feature_attention_num_heads"] == 8
    assert save_calls[0]["trainer_args"]["top_k"] is None
    assert save_calls[0]["checkpoint_policy"] == "none"
    assert save_calls[0]["trainer_args"]["hpo_selection"]["protocol"]["modular_selection"] == typed_selection
    assert tracker_calls[0]["wandb_config"].name == (
        f"line-graph-train-{expected_run_label}-seed0"
    )
    assert tracker_calls[0]["run_config"]["run_label"] == expected_run_label
    assert tracker_calls[0]["run_config"]["top_k"] is None
    assert [call["kwargs"]["name"] for call in artifact_calls] == [
        f"{expected_run_label}-seed0-metrics",
    ]


def test_train_main_rejects_missing_hpo_modular_metadata(tmp_path, monkeypatch):
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "run"),
        device="cpu",
        backend="dagformer",
        case_ids="",
        require_curated_atb=True,
        hpo_summary=str(tmp_path / "hpo_summary.json"),
        require_complete_hpo=True,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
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
        support_example_limit=0,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "validate_line_graph_backend", lambda backend, **_kwargs: backend)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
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
        "maintained_interpbench_structural_holdout_case_ids",
        lambda _layout: ["67"],
    )
    monkeypatch.setattr(script, "resolve_maintained_interpbench_case_ids", lambda *_args, **_kwargs: ["3"])
    monkeypatch.setattr(script, "select_case_stores", lambda *_args, **_kwargs: {"3": object()})
    monkeypatch.setattr(
        script,
        "build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        script,
        "assert_line_graph_run_artifacts_reusable",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(script, "preflight_support_pool_contracts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        script,
        "load_line_graph_hpo_selection_row",
        lambda *_args, **_kwargs: {
            "backend": "dagformer",
            "config": {"cases_per_step": 4},
            "mean_best_step": 12.0,
            "is_complete": True,
        },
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

    with pytest.raises(ValueError, match="missing modular_selection metadata"):
        script.main()


def test_train_main_rejects_stale_hpo_source_checkout_before_building_backend(
    tmp_path,
    monkeypatch,
):
    args = SimpleNamespace(
        feature_bank_root=str(tmp_path / "feature_bank"),
        output_dir=str(tmp_path / "run"),
        device="cpu",
        backend="dagformer",
        case_ids="",
        require_curated_atb=True,
        hpo_summary=str(tmp_path / "hpo_summary.json"),
        require_complete_hpo=True,
        top_k=8,
        feature_alignment=script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=MAINTAINED_ALIGNMENT_INPUT_DIM,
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
        support_example_limit=0,
        seed=0,
        telemetry_every_steps=0,
        wandb_mode="disabled",
        wandb_project="line-graph-circuit-learning",
        wandb_entity="",
        wandb_group="",
        wandb_tags="",
    )
    modular_selection = {
        "feature_creation": script.FEATURE_CREATION_RAW,
        "feature_alignment": script.FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        "graph_transformation": script.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        "graph_learning": "dagformer",
        "graph_connectivity": "observed_connectivity",
    }
    selection_row = {
        "backend": "dagformer",
        "config": {"top_k": 8},
        "alignment_input_dim": MAINTAINED_ALIGNMENT_INPUT_DIM,
        "feature_attention_role_dim": LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
        "mean_best_step": 12.0,
        "is_complete": True,
        "selection_metric_contract_ok": True,
        "support_example_limit": 4,
        "modular_selection": modular_selection,
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": "observed_connectivity",
        "is_graph_agnostic_control": False,
        # The row must be a valid feature-attention selection in
        # every other respect, so the only thing left to reject is the stale
        # source checkout stamped in below.
        "protocol": _hpo_protocol(
            tmp_path,
            case_ids=["3"],
            modular_selection=modular_selection,
            feature_attention_role_dim=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
        )
        | {"alignment_input_dim": MAINTAINED_ALIGNMENT_INPUT_DIM},
    }
    selection_row["source_checkout"] = selection_row["protocol"]["source_checkout"]
    stale_selection = _with_stale_source_checkout(selection_row)

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "validate_line_graph_backend", lambda backend, **_kwargs: backend)
    monkeypatch.setattr(script, "_set_global_seed", lambda _seed: None)
    monkeypatch.setattr(script, "load_line_graph_hpo_selection_row", lambda *_args, **_kwargs: stale_selection)
    monkeypatch.setattr(script, "resolve_maintained_interpbench_case_ids", lambda *_args, **_kwargs: ["3"])
    monkeypatch.setattr(script, "select_case_stores", lambda *_args, **_kwargs: {"3": object()})
    monkeypatch.setattr(script, "preflight_support_pool_contracts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(script, "maintained_interpbench_structural_holdout_case_ids", lambda _layout: ["67"])
    monkeypatch.setattr(script, "default_structural_split_spec_path", lambda: tmp_path / "split.json")
    monkeypatch.setattr(script, "load_structural_split_spec", lambda _path: {"held_out_skeleton_ids": ["67"]})
    monkeypatch.setattr(
        script,
        "build_feature_bank_content_identity",
        lambda layout, *, benchmark, case_ids: {
            "feature_bank_root": str(layout.root),
            "benchmark": benchmark,
            "case_ids": list(case_ids),
            "case_manifest_hashes": {case_id: f"hash-{case_id}" for case_id in case_ids},
            "combined_sha256": f"{benchmark}-combined",
        },
    )
    monkeypatch.setattr(
        script,
        "build_line_graph_backend",
        lambda *_args, **_kwargs: pytest.fail("backend build should not run"),
    )

    with pytest.raises(ValueError, match="source tree does not match"):
        script.main()
