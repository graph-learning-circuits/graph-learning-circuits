from __future__ import annotations

import json

import pytest
import torch

from mi.data.feature_bank import (
    FEATURE_BANK_POOL_ORDER,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    FeatureTensorSpec,
    INTERPBENCH_RAW_FEATURE_VERSION,
    LineGraphFeatureMetadata,
    LineGraphGradientFamily,
    LineGraphRepresentationKind,
    LineGraphSupportStructure,
    atomic_torch_save,
    build_case_balanced_step_plan,
    default_line_graph_feature_metadata,
    feature_bank_case_content_hash,
    list_feature_bank_manifests,
    load_feature_bank_manifest,
    merge_feature_bank_manifest,
    missing_line_graph_feature_metadata_keys,
    require_complete_line_graph_feature_metadata,
    shared_feature_bank_metadata,
    write_feature_bank_manifest,
)

DEMO_FEATURE_VERSION = "demo_raw_feature_bank"


def test_feature_bank_does_not_export_file_io_helpers():
    import mi.data.feature_bank as feature_bank

    assert not hasattr(feature_bank, "atomic_write_text")
    assert not hasattr(feature_bank, "sha256_file")


def test_feature_bank_does_not_export_retired_feature_enum_aliases():
    import mi.data.feature_bank as feature_bank

    assert not hasattr(feature_bank, "FeatureGradientFamily")
    assert not hasattr(feature_bank, "FeatureRepresentationKind")
    assert not hasattr(feature_bank, "FeatureSupportStructure")
    assert not hasattr(feature_bank, "FeaturePositionAxisKind")
    assert not hasattr(feature_bank, "FeatureInputBoundaryKind")
    assert not hasattr(feature_bank, "FeaturePathAxisKind")


def _demo_manifest(case_id: str) -> FeatureBankCaseManifest:
    return FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id=case_id,
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=12,
            num_edges=34,
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(
                    FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),
                    FeatureTensorSpec(key="grad", shape=(4, 10, 32), dtype="float32"),
                ),
            ),
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_QUERY,
                relative_path="train_query.pt",
                example_count=16,
                tensors=(
                    FeatureTensorSpec(key="clean", shape=(16, 10, 32), dtype="float32"),
                ),
            ),
        ),
        metadata={"task_family": "tracr", "categorical": True},
    )


def _write_demo_case(layout: FeatureBankLayout, case_id: str) -> FeatureBankCaseManifest:
    manifest = _demo_manifest(case_id)
    case_dir = layout.case_dir(manifest.benchmark, manifest.case_id)
    case_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        case_dir / manifest.graph.relative_path,
        {"edge_index": torch.tensor([[0], [1]], dtype=torch.long)},
    )
    for shard in manifest.shards:
        atomic_torch_save(
            case_dir / shard.relative_path,
            {"dummy": torch.zeros((1,), dtype=torch.float32)},
        )
    write_feature_bank_manifest(layout, manifest)
    return manifest


def test_feature_bank_layout_uses_stable_paths(tmp_path):
    layout = FeatureBankLayout(tmp_path)

    assert layout.case_dir("interpbench", "42") == tmp_path / "interpbench" / "42"
    assert layout.manifest_path("interpbench", "42") == (
        tmp_path / "interpbench" / "42" / "manifest.json"
    )
    assert layout.graph_path("interpbench", "42") == tmp_path / "interpbench" / "42" / "graph.pt"
    assert layout.pool_path("interpbench", "42", FeatureBankPool.VAL_QUERY) == (
        tmp_path / "interpbench" / "42" / "val_query.pt"
    )
    assert layout.pool_path("mib", "gpt2_ioi", FeatureBankPool.TEST_BEHAVIOR) == (
        tmp_path / "mib" / "gpt2_ioi" / "test_behavior.pt"
    )


def test_feature_bank_manifest_roundtrip(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _demo_manifest("42")

    written_path = write_feature_bank_manifest(layout, manifest)
    loaded = load_feature_bank_manifest(layout, "interpbench", "42")

    assert written_path == tmp_path / "interpbench" / "42" / "manifest.json"
    assert loaded == manifest
    assert loaded.shard_for(FeatureBankPool.TRAIN_SUPPORT).example_count == 4


def test_feature_bank_manifest_rejects_parent_traversal_paths():
    with pytest.raises(ValueError, match="artifact paths"):
        FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="42",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="../graph.pt",
                num_nodes=12,
                num_edges=34,
            ),
            shards=(),
        )

    with pytest.raises(ValueError, match="artifact paths"):
        FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="42",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="graph.pt",
                num_nodes=12,
                num_edges=34,
            ),
            shards=(
                FeatureBankShard(
                    pool=FeatureBankPool.TRAIN_SUPPORT,
                    relative_path="..\\train_support.pt",
                    example_count=2,
                    tensors=(),
                ),
            ),
        )


def test_feature_bank_manifest_rejects_whitespace_padded_paths():
    with pytest.raises(ValueError, match="artifact paths"):
        FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="42",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path=" graph.pt ",
                num_nodes=12,
                num_edges=34,
            ),
            shards=(),
        )


def test_load_feature_bank_manifest_rejects_identity_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _write_demo_case(layout, "42")
    manifest_path = layout.manifest_path("interpbench", "42")
    payload = json.loads(manifest_path.read_text())
    payload["case_id"] = "43"
    manifest_path.write_text(json.dumps(payload) + "\n")

    with pytest.raises(ValueError, match="identity does not match"):
        load_feature_bank_manifest(layout, manifest.benchmark, manifest.case_id)


@pytest.mark.parametrize(
    "feature_version",
    [
        "interpbench_raw_component_v4",
        "interpbench_raw_v1",
        "mib_raw_component_v3",
        "mib_raw_v1",
    ],
)
def test_feature_bank_manifest_rejects_retired_feature_versions(feature_version: str):
    with pytest.raises(ValueError, match="Retired feature_version"):
        FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="42",
            feature_version=feature_version,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
            shards=(),
        )


def test_atomic_torch_save_writes_loadable_archive(tmp_path):
    path = tmp_path / "graph.pt"
    payload = {"edge_index": torch.tensor([[0], [1]], dtype=torch.long)}

    atomic_torch_save(path, payload)

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert torch.equal(loaded["edge_index"], payload["edge_index"])


def test_merge_feature_bank_manifest_combines_partial_shards(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    train_manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={"task_family": "tracr", "categorical": True},
    )
    val_manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_QUERY,
                relative_path="val_query.pt",
                example_count=8,
                tensors=(FeatureTensorSpec(key="clean", shape=(8, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={"task_family": "tracr", "categorical": True},
    )

    merged_once = merge_feature_bank_manifest(layout, train_manifest)
    merged_twice = merge_feature_bank_manifest(layout, val_manifest)

    assert [shard.pool for shard in merged_once.shards] == [FeatureBankPool.TRAIN_SUPPORT]
    assert [shard.pool for shard in merged_twice.shards] == [
        pool
        for pool in FEATURE_BANK_POOL_ORDER
        if pool in {FeatureBankPool.TRAIN_SUPPORT, FeatureBankPool.VAL_QUERY}
    ]
    assert merged_twice.shard_for(FeatureBankPool.TRAIN_SUPPORT).example_count == 4
    assert merged_twice.shard_for(FeatureBankPool.VAL_QUERY).example_count == 8
    assert load_feature_bank_manifest(layout, "interpbench", "42") == merged_twice


def test_merge_feature_bank_manifest_before_write_failure_does_not_publish_manifest(
    tmp_path,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _demo_manifest("42")

    def _fail_before_write(merged: FeatureBankCaseManifest) -> None:
        assert merged == manifest
        assert not layout.manifest_path("interpbench", "42").exists()
        raise RuntimeError("sidecar write failed")

    with pytest.raises(RuntimeError, match="sidecar write failed"):
        merge_feature_bank_manifest(
            layout,
            manifest,
            before_write=_fail_before_write,
        )

    assert not layout.manifest_path("interpbench", "42").exists()


def test_merge_feature_bank_manifest_accepts_added_ground_truth_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    existing_manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="interpbench_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "interpbench",
            "task_name": "ioi",
        },
    )
    incoming_manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="interpbench_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_QUERY,
                relative_path="val_query.pt",
                example_count=8,
                tensors=(FeatureTensorSpec(key="clean", shape=(8, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "interpbench",
            "task_name": "ioi",
            "ground_truth_provenance": "mib_hf_interpbench_graph_json",
            "ground_truth_format": "autocircuit_edge_mask_mapped_from_mib_eap_graph",
            "ground_truth_reference": "hf://mib-bench/interpbench/interpbench_graph.json",
            "ground_truth_evaluation": "mib_auroc",
        },
    )

    merge_feature_bank_manifest(layout, existing_manifest)
    merged = merge_feature_bank_manifest(layout, incoming_manifest)

    assert merged.metadata["ground_truth_provenance"] == "mib_hf_interpbench_graph_json"
    assert merged.shard_for(FeatureBankPool.TRAIN_SUPPORT).example_count == 4
    assert merged.shard_for(FeatureBankPool.VAL_QUERY).example_count == 8


def test_merge_feature_bank_manifest_rejects_incomplete_ground_truth_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="interpbench_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "interpbench",
            "task_name": "ioi",
            "ground_truth_provenance": "mib_hf_interpbench_graph_json",
        },
    )

    with pytest.raises(ValueError, match="incomplete ground-truth metadata"):
        merge_feature_bank_manifest(layout, manifest)


def test_merge_feature_bank_manifest_rejects_unknown_ground_truth_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="interpbench_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "interpbench",
            "task_name": "ioi",
            "ground_truth_source": "custom",
        },
    )

    with pytest.raises(ValueError, match="unknown ground-truth metadata keys"):
        merge_feature_bank_manifest(layout, manifest)


def test_merge_feature_bank_manifest_rejects_interpbench_ioi_behavior_only_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="interpbench_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "interpbench",
            "task_name": "ioi",
            "ground_truth_provenance": "none_behavior_only",
            "ground_truth_format": "none",
            "ground_truth_reference": "",
            "ground_truth_evaluation": "cmd_cpr",
        },
    )

    with pytest.raises(ValueError, match="unsupported ground-truth metadata"):
        merge_feature_bank_manifest(layout, manifest)


def test_merge_feature_bank_manifest_repairs_interpbench_ioi_behavior_only_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    existing_manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="interpbench_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "interpbench",
            "task_name": "ioi",
            "ground_truth_provenance": "none_behavior_only",
            "ground_truth_format": "none",
            "ground_truth_reference": "",
            "ground_truth_evaluation": "cmd_cpr",
        },
    )
    incoming_manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="interpbench_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_QUERY,
                relative_path="val_query.pt",
                example_count=8,
                tensors=(FeatureTensorSpec(key="clean", shape=(8, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "interpbench",
            "task_name": "ioi",
            "ground_truth_provenance": "mib_hf_interpbench_graph_json",
            "ground_truth_format": "autocircuit_edge_mask_mapped_from_mib_eap_graph",
            "ground_truth_reference": "hf://mib-bench/interpbench/interpbench_graph.json",
            "ground_truth_evaluation": "mib_auroc",
        },
    )

    write_feature_bank_manifest(layout, existing_manifest)
    merged = merge_feature_bank_manifest(layout, incoming_manifest)

    assert merged.metadata["ground_truth_provenance"] == "mib_hf_interpbench_graph_json"
    assert merged.shard_for(FeatureBankPool.TRAIN_SUPPORT).example_count == 4
    assert merged.shard_for(FeatureBankPool.VAL_QUERY).example_count == 8


def test_merge_feature_bank_manifest_rejects_natural_mib_ground_truth_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "gpt2",
            "task_name": "ioi",
            "ground_truth_provenance": "mib_hf_interpbench_graph_json",
            "ground_truth_format": "autocircuit_edge_mask_mapped_from_mib_eap_graph",
            "ground_truth_reference": "hf://mib-bench/interpbench/interpbench_graph.json",
            "ground_truth_evaluation": "mib_auroc",
        },
    )

    with pytest.raises(ValueError, match="unsupported ground-truth metadata"):
        merge_feature_bank_manifest(layout, manifest)


def test_merge_feature_bank_manifest_repairs_natural_mib_stale_ground_truth_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    existing_manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "gpt2",
            "task_name": "ioi",
            "ground_truth_provenance": "mib_hf_interpbench_graph_json",
            "ground_truth_format": "autocircuit_edge_mask_mapped_from_mib_eap_graph",
            "ground_truth_reference": "hf://mib-bench/interpbench/interpbench_graph.json",
            "ground_truth_evaluation": "mib_auroc",
        },
    )
    incoming_manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_QUERY,
                relative_path="val_query.pt",
                example_count=8,
                tensors=(FeatureTensorSpec(key="clean", shape=(8, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={
            **default_line_graph_feature_metadata(),
            "task_family": "mib",
            "model_name": "gpt2",
            "task_name": "ioi",
            "ground_truth_provenance": "none_behavior_only",
            "ground_truth_format": "none",
            "ground_truth_reference": "",
            "ground_truth_evaluation": "cmd_cpr",
        },
    )

    write_feature_bank_manifest(layout, existing_manifest)
    merged = merge_feature_bank_manifest(layout, incoming_manifest)

    assert merged.metadata["ground_truth_provenance"] == "none_behavior_only"
    assert merged.shard_for(FeatureBankPool.TRAIN_SUPPORT).example_count == 4
    assert merged.shard_for(FeatureBankPool.VAL_QUERY).example_count == 8


def test_load_feature_bank_manifest_rejects_retired_feature_version(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version=INTERPBENCH_RAW_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),),
            ),
        ),
        metadata={"task_family": "tracr", "categorical": True},
    )

    write_feature_bank_manifest(layout, manifest)
    manifest_path = layout.manifest_path("interpbench", "42")
    payload = json.loads(manifest_path.read_text())
    payload["feature_version"] = "interpbench_raw_v1"
    manifest_path.write_text(json.dumps(payload) + "\n")

    with pytest.raises(ValueError, match="Retired feature_version"):
        load_feature_bank_manifest(layout, "interpbench", "42")


def test_merge_feature_bank_manifest_rejects_contract_metadata_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    base_metadata = default_line_graph_feature_metadata()
    train_manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),),
            ),
        ),
        metadata=base_metadata,
    )
    mismatched_manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=12, num_edges=34),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_QUERY,
                relative_path="val_query.pt",
                example_count=8,
                tensors=(FeatureTensorSpec(key="clean", shape=(8, 10, 32), dtype="float32"),),
            ),
        ),
        metadata=default_line_graph_feature_metadata(
            support_structure=LineGraphSupportStructure.HIERARCHICAL,
        ),
    )

    merge_feature_bank_manifest(layout, train_manifest)

    with pytest.raises(ValueError, match="different contract metadata"):
        merge_feature_bank_manifest(layout, mismatched_manifest)


def test_merge_feature_bank_manifest_rejects_graph_hash_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    base_manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=12,
            num_edges=34,
            graph_hash="hash-a",
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=4,
                tensors=(FeatureTensorSpec(key="clean", shape=(4, 10, 32), dtype="float32"),),
            ),
        ),
        metadata=default_line_graph_feature_metadata(),
    )
    mismatched_graph_manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=12,
            num_edges=34,
            graph_hash="hash-b",
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_QUERY,
                relative_path="val_query.pt",
                example_count=8,
                tensors=(FeatureTensorSpec(key="clean", shape=(8, 10, 32), dtype="float32"),),
            ),
        ),
        metadata=default_line_graph_feature_metadata(),
    )

    merge_feature_bank_manifest(layout, base_manifest)

    with pytest.raises(ValueError, match="different graph specs"):
        merge_feature_bank_manifest(layout, mismatched_graph_manifest)


def test_feature_bank_graph_spec_compatibility_rejects_missing_hash_on_one_side():
    with_hash = FeatureBankGraphSpec(
        relative_path="graph.pt",
        num_nodes=12,
        num_edges=34,
        graph_hash="graph-hash",
    )
    without_hash = FeatureBankGraphSpec(
        relative_path="graph.pt",
        num_nodes=12,
        num_edges=34,
    )

    assert not with_hash.compatible_with(without_hash)
    assert not without_hash.compatible_with(with_hash)
    assert without_hash.compatible_with(
        FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=12,
            num_edges=34,
        )
    )


def test_feature_bank_manifest_reports_missing_pools():
    manifest = _demo_manifest("42")

    assert manifest.available_pools() == (
        FeatureBankPool.TRAIN_SUPPORT,
        FeatureBankPool.TRAIN_QUERY,
    )
    assert manifest.missing_pools(
        (
            FeatureBankPool.TRAIN_SUPPORT,
            FeatureBankPool.VAL_QUERY,
            FeatureBankPool.TEST_BEHAVIOR,
        )
    ) == (
        FeatureBankPool.VAL_QUERY,
        FeatureBankPool.TEST_BEHAVIOR,
    )


def test_list_feature_bank_manifests_reads_all_cases(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    write_feature_bank_manifest(layout, _demo_manifest("3"))
    write_feature_bank_manifest(layout, _demo_manifest("7"))

    manifests = list_feature_bank_manifests(layout, "interpbench")

    assert [manifest.case_id for manifest in manifests] == ["3", "7"]


def test_feature_bank_case_content_hash_covers_graph_and_shards(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _write_demo_case(layout, "42")

    baseline = feature_bank_case_content_hash(layout, manifest.benchmark, manifest.case_id)
    atomic_torch_save(
        layout.pool_path(manifest.benchmark, manifest.case_id, FeatureBankPool.TRAIN_SUPPORT),
        {"dummy": torch.ones((1,), dtype=torch.float32)},
    )
    updated = feature_bank_case_content_hash(layout, manifest.benchmark, manifest.case_id)

    assert baseline["manifest_sha256"] == updated["manifest_sha256"]
    assert baseline["content_sha256"] != updated["content_sha256"]


def test_feature_bank_manifest_rejects_duplicate_pools():
    try:
        FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="42",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(
                FeatureBankShard(
                    pool=FeatureBankPool.TRAIN_SUPPORT,
                    relative_path="a.pt",
                    example_count=1,
                    tensors=(),
                ),
                FeatureBankShard(
                    pool=FeatureBankPool.TRAIN_SUPPORT,
                    relative_path="b.pt",
                    example_count=1,
                    tensors=(),
                ),
            ),
        )
    except ValueError as exc:
        assert "Duplicate feature-bank shard" in str(exc)
    else:
        raise AssertionError("Expected duplicate feature-bank pools to raise ValueError.")


def test_case_balanced_step_plan_visits_each_case_once_per_cycle():
    steps = build_case_balanced_step_plan(
        ["case_c", "case_a", "case_b"],
        cases_per_step=2,
        cycles=2,
        seed=7,
    )

    flattened = [case_id for step in steps for case_id in step]
    assert len(flattened) == 6
    assert flattened.count("case_a") == 2
    assert flattened.count("case_b") == 2
    assert flattened.count("case_c") == 2
    assert all(1 <= len(step) <= 2 for step in steps)


def test_case_balanced_step_plan_drop_last_removes_partial_step():
    steps = build_case_balanced_step_plan(
        ["case_a", "case_b", "case_c"],
        cases_per_step=2,
        cycles=1,
        seed=0,
        drop_last=True,
    )

    assert len(steps) == 1
    assert len(steps[0]) == 2


def test_default_line_graph_feature_metadata_tracks_current_single_point_baseline():
    metadata = default_line_graph_feature_metadata(
        gradient_family=LineGraphGradientFamily.SINGLE_POINT,
        representation_kind=LineGraphRepresentationKind.RAW_COMPONENT,
    )

    assert metadata["dynamic_payload_format"] == "grouped_edge_component_states"
    assert metadata["gradient_family"] == "single_point"
    assert metadata["representation_kind"] == "raw_component"
    assert metadata["support_structure"] == "explicit"
    assert metadata["position_axis_kind"] == "explicit_masked"
    assert metadata["input_boundary_kind"] == "token_position_coefficients"
    assert metadata["path_axis_kind"] == "singleton"
    assert metadata["path_schedule_kind"] == "single_point"
    assert metadata["path_schedule_steps"] == 1


@pytest.mark.parametrize(
    "representation_kind",
    [
        "retired_single_gradient",
        "retired_path_bank",
    ],
)
def test_line_graph_feature_metadata_rejects_retired_representation_alias(representation_kind: str):
    metadata = default_line_graph_feature_metadata()
    retired_metadata = {
        **metadata,
        "representation_kind": representation_kind,
    }

    with pytest.raises(ValueError, match=representation_kind):
        LineGraphFeatureMetadata.from_metadata(retired_metadata)


def test_shared_feature_bank_metadata_normalizes_missing_contract_keys():
    manifest_missing = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata={"task_family": "tracr"},
    )
    manifest_explicit = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="4",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata={
            **default_line_graph_feature_metadata(
                gradient_family=LineGraphGradientFamily.SINGLE_POINT,
                representation_kind=LineGraphRepresentationKind.RAW_COMPONENT,
            ),
            "task_family": "tracr",
        },
    )

    shared = shared_feature_bank_metadata((manifest_missing, manifest_explicit))

    assert shared["gradient_family"] == "single_point"
    assert shared["representation_kind"] == "raw_component"
    assert shared["support_structure"] == "explicit"
    assert shared["position_axis_kind"] == "explicit_masked"
    assert shared["input_boundary_kind"] == "token_position_coefficients"
    assert shared["path_axis_kind"] == "singleton"
    assert shared["path_schedule_kind"] == "single_point"
    assert shared["path_schedule_steps"] == 1


def test_missing_line_graph_feature_metadata_keys_reports_absent_contract_fields():
    missing = missing_line_graph_feature_metadata_keys({"task_family": "tracr"})

    assert missing == (
        "dynamic_payload_format",
        "gradient_family",
        "representation_kind",
        "support_structure",
        "position_axis_kind",
        "input_boundary_kind",
        "path_axis_kind",
        "path_schedule_kind",
        "path_schedule_steps",
    )


def test_require_complete_line_graph_feature_metadata_rejects_missing_contract_keys():
    with pytest.raises(
        ValueError,
        match="missing required line-graph feature-contract metadata keys",
    ):
        require_complete_line_graph_feature_metadata(
            {"task_family": "tracr"},
            surface="demo manifest",
        )
