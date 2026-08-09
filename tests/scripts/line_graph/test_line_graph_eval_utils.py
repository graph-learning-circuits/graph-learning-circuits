import json
from pathlib import Path

import pytest

import torch

import scripts.line_graph.line_graph_eval_utils as eval_utils
from mi.artifact_lock import build_artifact_lock_payload, write_artifact_lock
from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    FeatureTensorSpec,
    atomic_torch_save,
    write_feature_bank_manifest,
)
from scripts.line_graph.line_graph_eval_utils import (
    build_checkpoint_content_identity,
    build_feature_bank_content_identity,
    build_runtime_interpbench_content_identity,
    build_runtime_interpbench_sampled_eval_identity,
    canonical_mib_task_ids,
    combine_feature_bank_content_identities,
    checkpoint_eval_label,
    checkpoint_eval_summary_path,
    checkpoint_task_eval_output_path,
    evaluation_artifact_matches,
    infer_requested_task_ids,
    interpbench_eval_contract_artifact_matches,
    mib_task_schema_fields,
    normalize_checkpoint_specs,
    official_interpbench_eval_contract_from_payload,
    resolve_interpbench_benchmark_metadata,
    task_eval_in_progress_path,
    write_task_eval_in_progress_marker,
)


def _write_demo_feature_bank_case(layout: FeatureBankLayout, case_id: str) -> None:
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id=case_id,
        feature_version="demo_raw_feature_bank",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=1,
            num_edges=1,
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=1,
                tensors=(
                    FeatureTensorSpec(key="dummy", shape=(1,), dtype="float32"),
                ),
            ),
        ),
    )
    case_dir = layout.case_dir(manifest.benchmark, manifest.case_id)
    case_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        case_dir / "graph.pt",
        {"edge_index": torch.tensor([[0], [0]], dtype=torch.long)},
    )
    atomic_torch_save(
        case_dir / "train_support.pt",
        {"dummy": torch.zeros((1,), dtype=torch.float32)},
    )
    write_feature_bank_manifest(layout, manifest)


def test_normalize_checkpoint_specs_derives_stable_labels(tmp_path):
    checkpoint = Path(tmp_path) / "dagformer" / "line_graph_dagformer.pt"
    specs = normalize_checkpoint_specs([checkpoint])

    assert len(specs) == 1
    assert specs[0].checkpoint_path == checkpoint
    assert specs[0].label == "dagformer__line_graph_dagformer"


def test_normalize_checkpoint_specs_validates_label_count(tmp_path):
    checkpoint = Path(tmp_path) / "dagformer" / "line_graph_dagformer.pt"

    with pytest.raises(ValueError, match="checkpoint-label"):
        normalize_checkpoint_specs([checkpoint], ["dagformer", "dagformer_feature_attention"])


def test_normalize_checkpoint_specs_disambiguates_colliding_default_labels(tmp_path):
    left = Path(tmp_path) / "study_a" / "seed0" / "line_graph_dagformer.pt"
    right = Path(tmp_path) / "study_b" / "seed0" / "line_graph_dagformer.pt"

    specs = normalize_checkpoint_specs([left, right])

    assert len(specs) == 2
    assert specs[0].label.startswith("seed0__line_graph_dagformer__")
    assert specs[1].label.startswith("seed0__line_graph_dagformer__")
    assert specs[0].label != specs[1].label


def test_checkpoint_output_paths_use_safe_task_names(tmp_path):
    checkpoint = (
        Path(tmp_path)
        / "dagformer_feature_attention"
        / "line_graph_dagformer_feature_attention.pt"
    )
    spec = normalize_checkpoint_specs([checkpoint], ["Feature Attention Pilot"])[0]

    task_path = checkpoint_task_eval_output_path(tmp_path / "task_outputs", spec, "qwen2.5_ioi")
    summary_path = checkpoint_eval_summary_path(tmp_path / "task_outputs", spec)

    assert (
        checkpoint_eval_label(checkpoint, explicit_label="Feature Attention Pilot")
        == "Feature_Attention_Pilot"
    )
    assert (
        task_path
        == tmp_path / "task_outputs" / "Feature_Attention_Pilot" / "qwen2_5_ioi.json"
    )
    assert (
        summary_path
        == tmp_path / "task_outputs" / "Feature_Attention_Pilot" / "mib_eval.json"
    )


def test_write_task_eval_in_progress_marker_uses_safe_task_name(tmp_path):
    marker_path = write_task_eval_in_progress_marker(
        tmp_path / "task_outputs",
        "qwen2.5_ioi",
        job_id="2453794",
        status="submitted",
    )

    assert marker_path == task_eval_in_progress_path(tmp_path / "task_outputs", "qwen2.5_ioi")
    payload = marker_path.read_text()
    assert '"task_id": "qwen2.5_ioi"' in payload
    assert '"job_id": "2453794"' in payload
    assert '"status": "submitted"' in payload


def test_infer_requested_task_ids_from_phase_mapping(tmp_path):
    mapping_path = tmp_path / "tuesday_minimum_5seed_v1_deadbeef_task_mapping.json"
    mapping_path.write_text(
        (
            '{'
            '"phase":"tuesday_minimum_5seed_v1",'
            '"total_tasks":2,'
            '"tasks":{"0":{"task_id":"interpbench_ioi"},"1":{"task_id":"gpt2_ioi"}}'
            '}'
        )
    )

    assert infer_requested_task_ids(tmp_path) == ["gpt2_ioi", "interpbench_ioi"]


def test_canonical_mib_task_ids_reorders_and_dedupes_explicit_subset(monkeypatch):
    monkeypatch.setattr(
        eval_utils,
        "_default_mib_task_ids",
        lambda: ["interpbench_ioi", "gpt2_ioi", "qwen2.5_ioi"],
    )

    assert canonical_mib_task_ids(
        raw_task_ids="qwen2.5_ioi,gpt2_ioi,qwen2.5_ioi",
        surface="test",
    ) == ["gpt2_ioi", "qwen2.5_ioi"]


def test_mib_task_schema_fields_records_complete_task_coverage():
    fields = mib_task_schema_fields(
        requested_task_ids=["gpt2_ioi", "qwen2.5_ioi"],
        benchmark_task_ids=["interpbench_ioi", "gpt2_ioi", "qwen2.5_ioi"],
    )

    assert fields == {
        "benchmark_task_ids": ["interpbench_ioi", "gpt2_ioi", "qwen2.5_ioi"],
        "benchmark_case_ids": ["interpbench_ioi", "gpt2_ioi", "qwen2.5_ioi"],
        "expected_task_ids": ["gpt2_ioi", "qwen2.5_ioi"],
        "completed_task_ids": ["gpt2_ioi", "qwen2.5_ioi"],
        "missing_task_ids": [],
        "invalid_task_ids": [],
        "num_completed_tasks": 2,
        "num_expected_tasks": 2,
        "num_invalid_tasks": 0,
        "is_complete": True,
    }


def test_runtime_interpbench_identity_records_pool_sizes(monkeypatch, tmp_path):
    case_dir = tmp_path / "interpbench" / "case_3"
    case_dir.mkdir(parents=True)
    files = {
        "model": case_dir / "model.pt",
        "config": case_dir / "config.json",
        "edges": case_dir / "edges.json",
        "meta": case_dir / "meta.json",
        "manifest": case_dir / "manifest.json",
    }
    for label, path in files.items():
        path.write_text(label)

    monkeypatch.setattr(eval_utils, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        eval_utils,
        "resolve_interpbench_case_paths",
        lambda _case_id: type(
            "Paths",
            (),
            {
                "case_dir": case_dir,
                "model_path": files["model"],
                "config_path": files["config"],
                "edges_path": files["edges"],
                "meta_path": files["meta"],
                "manifest_path": files["manifest"],
            },
        )(),
    )

    support4 = build_runtime_interpbench_content_identity(
        case_ids=["3"],
        train_support_size=4,
        val_support_size=4,
    )
    support_default = build_runtime_interpbench_content_identity(case_ids=["3"])

    assert support4["identity_schema_version"] == 2
    assert support4["runtime_pool_sizes"]["train_support_size"] == 4
    assert support4["runtime_pool_sizes"]["val_support_size"] == 4
    assert support4["runtime_pool_sizes"]["train_query_size"] == 1
    assert support4["runtime_pool_sizes"]["val_query_size"] == 1
    assert support4["runtime_code_hashes"]
    assert support_default["runtime_pool_sizes"] == support4["runtime_pool_sizes"]
    assert support4["combined_sha256"] == support_default["combined_sha256"]


def test_runtime_interpbench_identity_can_record_full_validation_support(
    monkeypatch,
    tmp_path,
):
    case_dir = tmp_path / "interpbench" / "case_3"
    case_dir.mkdir(parents=True)
    files = {
        "model": case_dir / "model.pt",
        "config": case_dir / "config.json",
        "edges": case_dir / "edges.json",
        "meta": case_dir / "meta.json",
        "manifest": case_dir / "manifest.json",
    }
    for label, path in files.items():
        path.write_text(label)

    monkeypatch.setattr(eval_utils, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        eval_utils,
        "resolve_interpbench_case_paths",
        lambda _case_id: type(
            "Paths",
            (),
            {
                "case_dir": case_dir,
                "model_path": files["model"],
                "config_path": files["config"],
                "edges_path": files["edges"],
                "meta_path": files["meta"],
                "manifest_path": files["manifest"],
            },
        )(),
    )

    identity = build_runtime_interpbench_content_identity(
        case_ids=["3"],
        train_support_size=4,
        validation_example_count=100,
    )

    assert identity["runtime_support_contract"] == {
        "train_support_scope": "support_example_limit",
        "validation_support_scope": "sampled_eval",
        "validation_example_count": 100,
        "validation_sampling": "interpbench_get_clean_data_max_samples",
        "clean_sample_seed": 42,
        "corrupt_sample_seed": 43,
    }
    assert identity["runtime_pool_sizes"] == {
        "train_support_size": 4,
        "train_query_size": 1,
    }


def test_runtime_interpbench_code_identity_paths_include_task_loader():
    assert (
        "src/mi/data/interpbench.py"
        in eval_utils._RUNTIME_INTERPBENCH_CODE_IDENTITY_PATHS
    )


def test_runtime_interpbench_sampled_validation_identity_rejects_fixed_val_sizes():
    with pytest.raises(ValueError, match="fixed validation pool sizes"):
        build_runtime_interpbench_content_identity(
            case_ids=["3"],
            validation_example_count=100,
            val_support_size=4,
        )


def test_runtime_interpbench_sampled_eval_identity_is_not_fixed_pool_identity(
    monkeypatch,
    tmp_path,
):
    case_dir = tmp_path / "interpbench" / "case_3"
    case_dir.mkdir(parents=True)
    files = {
        "model": case_dir / "model.pt",
        "config": case_dir / "config.json",
        "edges": case_dir / "edges.json",
        "meta": case_dir / "meta.json",
        "manifest": case_dir / "manifest.json",
    }
    for label, path in files.items():
        path.write_text(label)

    monkeypatch.setattr(eval_utils, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        eval_utils,
        "resolve_interpbench_case_paths",
        lambda _case_id: type(
            "Paths",
            (),
            {
                "case_dir": case_dir,
                "model_path": files["model"],
                "config_path": files["config"],
                "edges_path": files["edges"],
                "meta_path": files["meta"],
                "manifest_path": files["manifest"],
            },
        )(),
    )

    fixed_pool = build_runtime_interpbench_content_identity(
        case_ids=["3"],
        train_support_size=4,
        val_support_size=4,
    )
    sampled_eval = build_runtime_interpbench_sampled_eval_identity(
        case_ids=["3"],
        example_count=100,
        support_splits=["val"],
    )

    assert sampled_eval["identity_schema_version"] == 4
    assert sampled_eval["runtime_eval_contract"] == "sampled_eval"
    assert sampled_eval["support_set_scope"] == "sampled_examples"
    assert sampled_eval["support_example_count"] == 100
    assert sampled_eval["support_chunking_semantics"] == "sampled_chunked_materialization"
    assert sampled_eval["support_splits"] == ["val"]
    assert sampled_eval["runtime_code_hashes"]
    assert "runtime_pool_sizes" not in sampled_eval
    assert sampled_eval["combined_sha256"] != fixed_pool["combined_sha256"]


def test_resolve_interpbench_benchmark_metadata_fails_closed(tmp_path, monkeypatch):
    layout = FeatureBankLayout(tmp_path / "feature_bank")
    monkeypatch.setattr(
        eval_utils,
        "maintained_interpbench_structural_holdout_case_ids",
        lambda _layout: (_ for _ in ()).throw(RuntimeError("missing manifest")),
    )

    with pytest.raises(ValueError, match="Refusing to fall back"):
        resolve_interpbench_benchmark_metadata(
            layout,
            case_ids=["67"],
            surface="test surface",
        )


def test_build_feature_bank_content_identity_hashes_selected_manifests(tmp_path):
    layout = FeatureBankLayout(tmp_path / "feature_bank")
    _write_demo_feature_bank_case(layout, "67")

    identity = build_feature_bank_content_identity(
        layout,
        benchmark="interpbench",
        case_ids=["67"],
    )

    assert identity["feature_bank_root"] == str(layout.root)
    assert identity["benchmark"] == "interpbench"
    assert identity["case_ids"] == ["67"]
    assert identity["identity_schema_version"] == 2
    assert identity["case_manifest_hashes"]["67"]
    assert identity["case_content_hashes"]["67"]
    assert identity["combined_sha256"]


def test_combine_feature_bank_content_identities_respects_expected_order():
    left = {
        "identity_schema_version": 2,
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["b"],
        "case_manifest_hashes": {"b": "hash-b"},
        "case_content_hashes": {"b": "content-b"},
        "combined_sha256": "left",
    }
    right = {
        "identity_schema_version": 2,
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["a"],
        "case_manifest_hashes": {"a": "hash-a"},
        "case_content_hashes": {"a": "content-a"},
        "combined_sha256": "right",
    }

    combined = combine_feature_bank_content_identities(
        [left, right],
        expected_case_ids=["a", "b"],
    )

    assert combined["case_ids"] == ["a", "b"]
    assert combined["case_manifest_hashes"] == {"a": "hash-a", "b": "hash-b"}
    assert combined["case_content_hashes"] == {"a": "content-a", "b": "content-b"}


def test_evaluation_artifact_matches_checks_feature_bank_identity(tmp_path):
    output_path = tmp_path / "eval.json"
    checkpoint_path = tmp_path / "model.pt"
    feature_bank_identity = {
        "identity_schema_version": 2,
        "feature_bank_root": "/tmp/fb",
        "benchmark": "mib",
        "case_ids": ["gpt2_ioi"],
        "case_manifest_hashes": {"gpt2_ioi": "hash-ioi"},
        "case_content_hashes": {"gpt2_ioi": "content-ioi"},
        "combined_sha256": "combined",
    }
    output_path.write_text(
        json.dumps(
            {
                "benchmark": "mib",
                "checkpoint": str(checkpoint_path),
                "case_ids": ["gpt2_ioi"],
                "feature_bank_identity": feature_bank_identity,
                "results": {"gpt2_ioi": {"val": {"cmd_minus_cpr": 0.3}}},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        feature_bank_identity=feature_bank_identity,
    )
    assert not evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        feature_bank_identity={**feature_bank_identity, "combined_sha256": "stale"},
    )


def test_build_checkpoint_content_identity_hashes_checkpoint_bytes(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    checkpoint_path.write_text("checkpoint-a", encoding="utf-8")

    baseline = build_checkpoint_content_identity(checkpoint_path)
    checkpoint_path.write_text("checkpoint-b", encoding="utf-8")
    updated = build_checkpoint_content_identity(checkpoint_path)

    assert baseline["identity_schema_version"] == 1
    assert baseline["num_bytes"] == updated["num_bytes"]
    assert baseline["file_sha256"] != updated["file_sha256"]


def test_build_checkpoint_content_identity_rejects_stale_locked_checkpoint(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    checkpoint_path = root / "line_graph_dagformer.pt"
    checkpoint_path.write_text("checkpoint-a", encoding="utf-8")
    write_artifact_lock(
        root / "artifact_lock.json",
        build_artifact_lock_payload(root, artifact_set="eval-utils"),
    )

    baseline = build_checkpoint_content_identity(checkpoint_path)

    checkpoint_path.write_text("checkpoint-b", encoding="utf-8")

    with pytest.raises(ValueError, match="artifact lock"):
        build_checkpoint_content_identity(checkpoint_path)
    assert baseline["file_sha256"]


def test_evaluation_artifact_matches_checks_checkpoint_identity(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    checkpoint_path.write_text("checkpoint-a", encoding="utf-8")
    checkpoint_identity = build_checkpoint_content_identity(checkpoint_path)
    output_path = tmp_path / "eval.json"
    output_path.write_text(
        json.dumps(
            {
                "benchmark": "mib",
                "checkpoint": str(checkpoint_path),
                "case_ids": ["gpt2_ioi"],
                "checkpoint_identity": checkpoint_identity,
                "results": {"gpt2_ioi": {"val": {"cmd_minus_cpr": 0.3}}},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        checkpoint_identity=checkpoint_identity,
    )
    assert not evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        checkpoint_identity={**checkpoint_identity, "file_sha256": "stale"},
    )


def test_evaluation_artifact_matches_rejects_stale_locked_eval_bytes(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    checkpoint_path = root / "line_graph_dagformer.pt"
    checkpoint_path.write_text("checkpoint", encoding="utf-8")
    checkpoint_identity = build_checkpoint_content_identity(checkpoint_path)
    payload = {
        "benchmark": "mib",
        "checkpoint": str(checkpoint_path),
        "case_ids": ["gpt2_ioi"],
        "checkpoint_identity": checkpoint_identity,
        "results": {"gpt2_ioi": {"val": {"cmd_minus_cpr": 0.3}}},
    }
    output_path = root / "eval.json"
    output_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    write_artifact_lock(
        root / "artifact_lock.json",
        build_artifact_lock_payload(root, artifact_set="eval-utils"),
    )

    assert evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        checkpoint_identity=checkpoint_identity,
    )

    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    assert not evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        checkpoint_identity=checkpoint_identity,
    )


def test_evaluation_artifact_matches_accepts_requested_split_subset(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    checkpoint_path.write_text("checkpoint", encoding="utf-8")
    output_path = tmp_path / "eval.json"
    output_path.write_text(
        json.dumps(
            {
                "benchmark": "mib",
                "checkpoint": str(checkpoint_path),
                "case_ids": ["gpt2_ioi"],
                "results": {
                    "gpt2_ioi": {
                        "val": {"cmd_minus_cpr": 0.3},
                        "test": {"cmd_minus_cpr": 0.4},
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        required_splits=("val",),
    )
    assert not evaluation_artifact_matches(
        output_path,
        benchmark="mib",
        checkpoint_path=checkpoint_path,
        case_ids=["gpt2_ioi"],
        required_splits=("train",),
    )


def test_interpbench_eval_contract_artifact_matches_full_contract_identity():
    contract = {
        "name": "paper_16",
        "version": 1,
        "scope": "paper_aligned",
        "kind": "explicit_case_ids",
        "case_ids": ["67", "71"],
        "structural_holdout_case_ids": ["67", "71", "39"],
    }
    payload = {
        "interpbench_eval_contract_name": "paper_16",
        "interpbench_eval_contract_version": 1,
        "interpbench_eval_contract_scope": "paper_aligned",
        "interpbench_eval_contract_kind": "explicit_case_ids",
        "interpbench_eval_contract_case_ids": ["71", "67"],
        "interpbench_structural_holdout_case_ids": ["39", "71", "67"],
    }

    assert interpbench_eval_contract_artifact_matches(payload, contract=contract)

    stale_payload = {
        **payload,
        "interpbench_eval_contract_case_ids": ["67"],
    }

    assert not interpbench_eval_contract_artifact_matches(
        stale_payload,
        contract=contract,
    )


def test_interpbench_eval_contract_artifact_matches_sampled_support_contract():
    contract = {
        "name": "paper_16",
        "version": 1,
        "scope": "paper_aligned",
        "kind": "explicit_case_ids",
        "case_ids": ["67", "71"],
        "support_set_scope": "sampled_examples",
        "support_example_count": 100,
        "support_chunking_semantics": "sampled_chunked_materialization",
    }
    payload = {
        "interpbench_eval_contract_name": "paper_16",
        "interpbench_eval_contract_version": 1,
        "interpbench_eval_contract_scope": "paper_aligned",
        "interpbench_eval_contract_kind": "explicit_case_ids",
        "interpbench_eval_contract_case_ids": ["71", "67"],
        "support_set_scope": "sampled_examples",
        "support_example_count": 100,
        "support_chunking_semantics": "sampled_chunked_materialization",
    }

    assert interpbench_eval_contract_artifact_matches(payload, contract=contract)
    assert not interpbench_eval_contract_artifact_matches(
        {**payload, "support_example_count": 250},
        contract=contract,
    )
    assert not interpbench_eval_contract_artifact_matches(
        {**payload, "support_set_scope": "full_split_exact"},
        contract=contract,
    )


def test_official_interpbench_eval_contract_from_payload_uses_configured_case_ids():
    payload = {
        "interpbench_eval_contract_name": "paper_16",
        "interpbench_eval_contract_version": 1,
        "interpbench_eval_contract_scope": "paper_aligned",
        "interpbench_eval_contract_kind": "explicit_case_ids",
        "interpbench_eval_contract_case_ids": ["67"],
    }

    contract = official_interpbench_eval_contract_from_payload(payload)

    assert contract is not None
    assert contract["name"] == "paper_16"
    assert contract["case_ids"] == [
        "3",
        "4",
        "8",
        "11",
        "13",
        "18",
        "19",
        "20",
        "21",
        "26",
        "29",
        "33",
        "34",
        "35",
        "36",
        "37",
    ]
