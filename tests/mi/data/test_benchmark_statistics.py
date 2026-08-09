from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from mi.data.benchmark_statistics import (
    FeatureBankSourceStatistics,
    GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT,
    GRAPH_STATISTICS_SOURCE_SIDECAR,
    _graph_statistics_sidecar_path,
    _graph_statistics_sidecar_payload,
    _statistics_edge_record_from_mapping,
    _statistics_edge_record_from_record,
    benchmark_case_statistics_from_dict,
    benchmark_case_statistics_from_store,
    benchmark_statistics_payload,
    case_task_metadata_for_case,
    ground_truth_circuit_statistics,
    load_graph_statistics_sidecar,
    model_statistics_for_case,
    raw_circuit_statistics,
    write_graph_statistics_sidecar,
)
from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    FeatureTensorSpec,
    write_feature_bank_manifest,
)
from mi.file_io import sha256_file
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    raw_graph_artifact_hash,
)


def _edge(
    edge_idx: int,
    src_idx: int,
    dst_idx: int,
    src_name: str,
    dst_name: str,
    *,
    source_dim: int = 2,
    shared_dim: int = 3,
    dest_dim: int = 4,
    seq_idx: int | None = None,
) -> RawGraphEdgeRecord:
    src_module_name = src_name
    src_head_idx = None
    if src_name == "a0.h0":
        src_module_name = "blocks.0.attn.hook_result"
        src_head_idx = 0
    return RawGraphEdgeRecord(
        edge_idx=edge_idx,
        src_idx=src_idx,
        dst_idx=dst_idx,
        src_name=src_name,
        dst_name=dst_name,
        src_module_name=src_module_name,
        dst_module_name=dst_name,
        src_head_idx=src_head_idx,
        dst_head_idx=None,
        write_matrix=torch.ones(source_dim, shared_dim),
        read_matrix=torch.ones(shared_dim, dest_dim),
        seq_idx=seq_idx,
    )


def test_statistics_edge_record_preserves_optional_sequence_index():
    record = {
        "edge_idx": 0,
        "src_idx": 0,
        "dst_idx": 1,
        "src_name": "source",
        "dst_name": "destination",
        "src_module_name": "source.module",
        "dst_module_name": "destination.module",
        "src_head_idx": None,
        "dst_head_idx": None,
        "write_matrix": torch.eye(2),
        "read_matrix": torch.eye(2),
    }

    assert _statistics_edge_record_from_mapping(record).seq_idx is None
    assert _statistics_edge_record_from_mapping({**record, "seq_idx": 4}).seq_idx == 4
    assert _statistics_edge_record_from_record(
        _edge(0, 0, 1, "source", "destination", seq_idx=5)
    ).seq_idx == 5


def _raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32),
        node_names=("input", "a0.h0", "m0", "logits"),
        edge_records=(
            _edge(0, 0, 1, "input", "a0.h0"),
            _edge(1, 1, 2, "a0.h0", "m0", source_dim=4),
            _edge(2, 2, 3, "m0", "logits"),
        ),
        num_nodes=4,
        num_edges=3,
    )


def _raw_graph_without_ground_truth() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        ground_truth_mask=None,
        node_names=("input", "a0.h0", "logits"),
        edge_records=(
            _edge(0, 0, 1, "input", "a0.h0"),
            _edge(1, 1, 2, "a0.h0", "logits"),
        ),
        num_nodes=3,
        num_edges=2,
    )


def _raw_graph_with_edges_without_ground_truth() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        ground_truth_mask=None,
        node_names=("input", "a0.h0", "m0", "logits"),
        edge_records=(
            _edge(0, 0, 1, "input", "a0.h0"),
            _edge(1, 1, 2, "a0.h0", "m0", source_dim=4),
            _edge(2, 2, 3, "m0", "logits"),
        ),
        num_nodes=4,
        num_edges=3,
    )


def _raw_graph_payload_with_duplicate_writer(
    *,
    second_write_shape: tuple[int, int],
) -> dict[str, object]:
    return {
        "edge_index": torch.tensor([[0, 0], [1, 2]], dtype=torch.long),
        "ground_truth_mask": None,
        "node_names": ["input", "a0.h0", "logits"],
        "num_nodes": 3,
        "num_edges": 2,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "input",
                "dst_name": "a0.h0",
                "src_module_name": "input",
                "dst_module_name": "a0.h0",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.ones(2, 3),
                "read_matrix": torch.ones(3, 4),
            },
            {
                "edge_idx": 1,
                "src_idx": 0,
                "dst_idx": 2,
                "src_name": "input",
                "dst_name": "logits",
                "src_module_name": "input",
                "dst_module_name": "logits",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.zeros(second_write_shape),
                "read_matrix": torch.ones(3, 4),
            },
        ],
    }


def test_raw_circuit_statistics_counts_types_and_operator_shapes():
    stats = raw_circuit_statistics(_raw_graph())

    assert stats.node_count == 4
    assert stats.edge_count == 3
    assert stats.density_directed_no_self == 0.25
    assert stats.node_type_counts == {
        "attention": 1,
        "input": 1,
        "mlp": 1,
        "output": 1,
    }
    assert stats.edge_type_counts == {
        "attention->mlp": 1,
        "input->attention": 1,
        "mlp->output": 1,
    }
    assert stats.self_loop_count == 0
    assert stats.isolated_node_count == 0
    assert stats.in_degree.maximum == 1.0
    assert stats.out_degree.maximum == 1.0
    assert stats.source_dim.maximum == 4.0
    assert stats.operator_shape_counts["2x3x4:dense:vocab=0:pos=0"] == 2
    assert stats.line_graph.node_count == 3
    assert stats.line_graph.edge_count == 2
    assert stats.line_graph.pivot_node_type_counts == {"attention": 1, "mlp": 1}
    assert stats.layer_module_head.layer_counts == {
        "input": 1,
        "layer_0": 2,
        "output": 1,
    }
    assert stats.layer_module_head.module_type_counts == {
        "attention": 1,
        "input": 1,
        "mlp": 1,
        "output": 1,
    }
    assert stats.layer_module_head.head_counts == {"layer_0:head_0": 1}


def test_ground_truth_statistics_counts_edges_and_nodes():
    stats = ground_truth_circuit_statistics(_raw_graph())

    assert stats.has_ground_truth is True
    assert stats.edge_count == 2
    assert stats.node_count == 4
    assert stats.edge_fraction == 2 / 3
    assert stats.node_fraction == 1.0
    assert stats.density_directed_no_self == 1 / 6
    assert stats.self_loop_count == 0
    assert stats.weakly_connected_component_count == 2
    assert stats.largest_weakly_connected_component_node_count == 2
    assert stats.largest_weakly_connected_component_edge_count == 1
    assert stats.mask_contract == "serialized_mask"
    assert stats.mask_shape == (3,)
    assert stats.node_type_counts == {
        "attention": 1,
        "input": 1,
        "mlp": 1,
        "output": 1,
    }
    assert stats.edge_type_counts == {
        "input->attention": 1,
        "mlp->output": 1,
    }
    assert stats.operator_shape_counts == {
        "2x3x4:dense:vocab=0:pos=0": 2,
    }
    assert stats.source_state_kind_counts == {"dense": 2}
    assert stats.in_degree.count == 4
    assert stats.in_degree.mean == 0.5
    assert stats.out_degree.count == 4
    assert stats.out_degree.mean == 0.5
    assert stats.line_graph.node_count == 2
    assert stats.line_graph.edge_count == 0
    assert stats.layer_module_head.layer_counts == {
        "input": 1,
        "layer_0": 2,
        "output": 1,
    }


def test_ground_truth_statistics_uses_half_threshold_for_float_masks():
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        ground_truth_mask=torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32),
        node_names=("input", "a0.h0", "m0", "logits"),
        edge_records=(
            _edge(0, 0, 1, "input", "a0.h0"),
            _edge(1, 1, 2, "a0.h0", "m0"),
            _edge(2, 2, 3, "m0", "logits"),
        ),
        num_nodes=4,
        num_edges=3,
    )

    stats = ground_truth_circuit_statistics(raw_graph)

    assert stats.edge_count == 1
    assert stats.node_count == 2
    assert stats.density_directed_no_self == 0.5
    assert stats.weakly_connected_component_count == 1
    assert stats.edge_type_counts == {"mlp->output": 1}


def test_ground_truth_density_excludes_self_loops():
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [0, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 1.0], dtype=torch.float32),
        node_names=("input", "a0.h0", "logits"),
        edge_records=(
            _edge(0, 0, 0, "input", "input"),
            _edge(1, 1, 2, "a0.h0", "logits"),
        ),
        num_nodes=3,
        num_edges=2,
    )

    stats = ground_truth_circuit_statistics(raw_graph)

    assert stats.edge_count == 2
    assert stats.self_loop_count == 1
    assert stats.density_directed_no_self == 1 / 6


def test_ground_truth_statistics_distinguishes_missing_from_empty_mask():
    missing = ground_truth_circuit_statistics(
        _raw_graph_without_ground_truth(),
        benchmark="mib",
        case_id="gpt2_ioi",
    )
    empty = ground_truth_circuit_statistics(
        RawGraphArtifact(
            edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
            ground_truth_mask=torch.zeros(2, dtype=torch.float32),
            node_names=("input", "a0.h0", "logits"),
            edge_records=(
                _edge(0, 0, 1, "input", "a0.h0"),
                _edge(1, 1, 2, "a0.h0", "logits"),
            ),
            num_nodes=3,
            num_edges=2,
        ),
        benchmark="mib",
        case_id="interpbench_ioi",
    )

    assert missing.has_ground_truth is False
    assert missing.mask_contract == "behavior_only"
    assert missing.provenance == "none_behavior_only"
    assert empty.has_ground_truth is True
    assert empty.edge_count == 0
    assert empty.mask_contract == "serialized_mask"
    assert empty.mask_shape == (2,)
    assert empty.provenance == "mib_hf_interpbench_graph_json"


def test_ground_truth_statistics_rejects_interpbench_missing_mask():
    with pytest.raises(ValueError, match="must include a serialized ground_truth_mask"):
        ground_truth_circuit_statistics(
            _raw_graph_without_ground_truth(),
            benchmark="interpbench",
            case_id="1",
        )


def test_ground_truth_statistics_treats_natural_mib_masks_as_behavior_only():
    stats = ground_truth_circuit_statistics(
        _raw_graph(),
        benchmark="mib",
        case_id="gpt2_ioi",
    )

    assert stats.has_ground_truth is False
    assert stats.edge_count == 0
    assert stats.node_count == 0
    assert stats.mask_contract == "behavior_only"
    assert stats.mask_shape == ()
    assert stats.line_graph.node_count == 0
    assert stats.layer_module_head.layer_counts == {}


def test_ground_truth_statistics_rejects_serialized_mib_metadata_without_mask():
    with pytest.raises(ValueError, match="claims a serialized ground-truth mask"):
        ground_truth_circuit_statistics(
            _raw_graph_without_ground_truth(),
            benchmark="mib",
            case_id="interpbench_ioi",
            metadata={
                "ground_truth_provenance": "mib_hf_interpbench_graph_json",
                "ground_truth_format": "autocircuit_edge_mask_mapped_from_mib_eap_graph",
                "ground_truth_reference": "hf://mib-bench/interpbench/interpbench_graph.json",
                "ground_truth_evaluation": "mib_auroc",
            },
        )


def test_ground_truth_statistics_rejects_unknown_mib_ground_truth_metadata():
    with pytest.raises(ValueError, match="unknown ground-truth fields"):
        ground_truth_circuit_statistics(
            _raw_graph_without_ground_truth(),
            benchmark="mib",
            case_id="interpbench_ioi",
            metadata={"ground_truth_source": "custom"},
        )


def test_benchmark_case_statistics_from_store_records_source_hashes(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="qwen2.5_mcqa",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash="graph-hash",
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_SUPPORT,
                relative_path="val_support.pt",
                example_count=5,
                tensors=(
                    FeatureTensorSpec(
                        key="source_clean_group_0",
                        shape=(5, 3, 2),
                        dtype="torch.float32",
                    ),
                ),
            ),
        ),
        metadata={
            "ground_truth_provenance": "cached_mib_edge_mask",
            "ground_truth_format": "autocircuit_edge_mask",
            "ground_truth_reference": "",
            "ground_truth_evaluation": "auroc",
        },
    )
    write_feature_bank_manifest(layout, manifest)
    torch.save(
        _raw_graph_with_edges_without_ground_truth(),
        layout.graph_path("mib", "qwen2.5_mcqa"),
    )
    store = SimpleNamespace(
        layout=layout,
        manifest=manifest,
        load_raw_graph=_raw_graph,
    )

    row = benchmark_case_statistics_from_store(store, target_set="mib_quick")
    payload = benchmark_statistics_payload([row], source={"kind": "test"})

    assert payload["schema_version"] == 4
    assert payload["inventory"]["selected_case_ids"]["mib"] == ["qwen2.5_mcqa"]
    assert payload["inventory"]["mib"]["quick_case_ids"] == [
        "interpbench_ioi",
        "gpt2_ioi",
        "qwen2.5_ioi",
        "qwen2.5_mcqa",
    ]
    assert row.model.model_family == "qwen2.5"
    assert row.model.model_id == "Qwen/Qwen2.5-0.5B"
    assert row.model.field_sources["parameter_count"] == "mib_model_metadata"
    assert row.case_metadata.case_id == "qwen2.5_mcqa"
    assert row.case_metadata.case_name == "qwen2.5_mcqa"
    assert row.case_metadata.model_name == "qwen2.5"
    assert row.case_metadata.task_name == "mcqa"
    assert row.case_metadata.metric_name == "cmd_cpr"
    assert row.feature_bank is not None
    assert row.feature_bank.manifest_path == "mib/qwen2.5_mcqa/manifest.json"
    assert row.feature_bank.graph_path == "mib/qwen2.5_mcqa/graph.pt"
    assert row.feature_bank.graph_hash == "graph-hash"
    assert (
        row.feature_bank.graph_statistics_source
        == GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT
    )
    assert row.ground_truth.has_ground_truth is False
    assert row.ground_truth.mask_contract == "behavior_only"
    assert row.ground_truth.provenance == "none_behavior_only"
    assert row.split_inventory.available_pools == ("val_support",)
    assert row.split_inventory.pool_example_counts == {"val_support": 5}
    assert row.split_inventory.split_pool_counts == {"validation": 1}
    assert row.split_inventory.role_pool_counts == {"support": 1}
    assert row.split_inventory.pool_tensor_counts == {"val_support": 1}
    assert payload["summary"]["case_count"] == 1
    assert payload["summary"]["ground_truth_case_count"] == 0
    assert payload["summary"]["raw_density_directed_no_self"]["mean"] == 0.25
    assert payload["summary"]["ground_truth_node_count"]["max"] is None
    assert payload["summary"]["raw_node_type_counts"]["attention"] == 1
    assert payload["summary"]["split_pool_counts"] == {"validation": 1}
    assert payload["summary"]["role_pool_counts"] == {"support": 1}
    assert payload["summary"]["feature_bank_shard_pool_counts"] == {"val_support": 1}
    assert payload["summary"]["graph_statistics_source_counts"] == {
        GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT: 1,
    }
    assert payload["inventory"]["mib"]["artifact_coverage"]["quick"] == {
        "expected_case_count": 4,
        "selected_case_count": 1,
        "covered_case_count": 1,
        "expected_case_ids": [
            "interpbench_ioi",
            "gpt2_ioi",
            "qwen2.5_ioi",
            "qwen2.5_mcqa",
        ],
        "covered_case_ids": ["qwen2.5_mcqa"],
        "missing_case_ids": [
            "interpbench_ioi",
            "gpt2_ioi",
            "qwen2.5_ioi",
        ],
        "unexpected_case_ids": [],
        "covers_expected": False,
        "exact_match": False,
    }
    json.dumps(payload)


def test_benchmark_case_statistics_uses_shape_only_graph_loading(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=3,
            num_edges=2,
            graph_hash="graph-hash",
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    torch.save(
        _raw_graph_payload_with_duplicate_writer(second_write_shape=(2, 3)),
        layout.graph_path("mib", "gpt2_ioi"),
    )
    store = SimpleNamespace(layout=layout, manifest=manifest)

    row = benchmark_case_statistics_from_store(store, target_set="mib_quick")

    assert row.raw_circuit.edge_count == 2
    assert row.raw_circuit.source_dim.maximum == 2.0
    assert row.raw_circuit.operator_shape_counts == {
        "2x3x4:dense:vocab=0:pos=0": 2,
    }


def test_benchmark_case_statistics_prefers_graph_statistics_sidecar(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path / "bank")
    raw_graph = _raw_graph_with_edges_without_ground_truth()
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=raw_graph_artifact_hash(raw_graph),
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("mib", "gpt2_ioi")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"graph bytes are not deserialized on the sidecar path")
    write_graph_statistics_sidecar(
        layout,
        manifest,
        raw_graph,
    )

    def _unexpected_graph_load(path):
        raise AssertionError(f"unexpected graph load: {path}")

    monkeypatch.setattr(
        "mi.data.benchmark_statistics._torch_load_raw_graph_payload",
        _unexpected_graph_load,
    )

    row = benchmark_case_statistics_from_store(
        SimpleNamespace(layout=layout, manifest=manifest),
        target_set="mib_quick",
    )

    assert row.raw_circuit.node_count == 4
    assert row.raw_circuit.edge_count == 3
    assert row.ground_truth.mask_contract == "behavior_only"
    assert row.feature_bank is not None
    assert row.feature_bank.graph_sha256 == sha256_file(graph_path)
    assert row.feature_bank.graph_statistics_source == GRAPH_STATISTICS_SOURCE_SIDECAR


def test_benchmark_case_statistics_requires_graph_statistics_sidecar_before_graph_load(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=None,
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("mib", "gpt2_ioi")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"legacy graph that must not be deserialized")

    def _unexpected_graph_load(path):
        raise AssertionError(f"unexpected graph load: {path}")

    monkeypatch.setattr(
        "mi.data.benchmark_statistics._torch_load_raw_graph_payload",
        _unexpected_graph_load,
    )

    with pytest.raises(ValueError, match="Missing graph statistics sidecar"):
        benchmark_case_statistics_from_store(
            SimpleNamespace(layout=layout, manifest=manifest),
            target_set="mib_quick",
            require_graph_statistics_sidecar=True,
        )


def test_graph_statistics_sidecar_rejects_manifest_identity_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    raw_graph = _raw_graph_with_edges_without_ground_truth()
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=raw_graph_artifact_hash(raw_graph),
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("mib", "gpt2_ioi")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"graph bytes")
    payload = _graph_statistics_sidecar_payload(
        layout,
        manifest,
        raw_graph,
    )
    payload["case_id"] = "qwen2.5_ioi"
    _graph_statistics_sidecar_path(layout, manifest).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="case_id does not match"):
        load_graph_statistics_sidecar(layout, manifest)


def test_graph_statistics_sidecar_rejects_malformed_json(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    raw_graph = _raw_graph_with_edges_without_ground_truth()
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=raw_graph_artifact_hash(raw_graph),
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("mib", "gpt2_ioi")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"graph bytes")
    _graph_statistics_sidecar_path(layout, manifest).write_text(
        "{not valid json\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_graph_statistics_sidecar(layout, manifest)


def test_graph_statistics_sidecar_rejects_stale_graph_file(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    raw_graph = _raw_graph_with_edges_without_ground_truth()
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=raw_graph_artifact_hash(raw_graph),
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("mib", "gpt2_ioi")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"original graph bytes")
    write_graph_statistics_sidecar(
        layout,
        manifest,
        raw_graph,
    )
    graph_path.write_bytes(b"replacement graph bytes")

    with pytest.raises(ValueError, match="graph_sha256 does not match"):
        load_graph_statistics_sidecar(layout, manifest)


def test_graph_statistics_sidecar_rejects_raw_graph_hash_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    raw_graph = _raw_graph_with_edges_without_ground_truth()
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash="not-the-raw-graph-hash",
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("mib", "gpt2_ioi")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"graph bytes")

    with pytest.raises(ValueError, match="content hash does not match"):
        write_graph_statistics_sidecar(layout, manifest, raw_graph)


def test_graph_statistics_sidecar_rejects_ground_truth_metadata_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    raw_graph = _raw_graph()
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version="interpbench_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=raw_graph_artifact_hash(raw_graph),
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("interpbench", "42")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"graph bytes")
    write_graph_statistics_sidecar(layout, manifest, raw_graph)

    manifest_with_different_ground_truth_metadata = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version="interpbench_raw_component",
        graph=manifest.graph,
        shards=(),
        metadata={
            "ground_truth_provenance": "custom_edges",
            "ground_truth_format": "custom_mask",
            "ground_truth_reference": "custom reference",
            "ground_truth_evaluation": "custom metric",
        },
    )

    with pytest.raises(ValueError, match="ground-truth metadata does not match"):
        load_graph_statistics_sidecar(
            layout,
            manifest_with_different_ground_truth_metadata,
        )


def test_graph_statistics_sidecar_rejects_stale_manifest_model_metadata(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    raw_graph = _raw_graph()
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version="interpbench_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=raw_graph_artifact_hash(raw_graph),
        ),
        shards=(),
        metadata={
            "model_id": "fixture-model",
            "n_layers": 1,
            "n_heads": 1,
            "d_model": 3,
        },
    )
    write_feature_bank_manifest(layout, manifest)
    graph_path = layout.graph_path("interpbench", "42")
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(b"graph bytes")
    write_graph_statistics_sidecar(layout, manifest, raw_graph)

    manifest_with_changed_model_metadata = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="42",
        feature_version="interpbench_raw_component",
        graph=manifest.graph,
        shards=(),
        metadata={
            "model_id": "fixture-model",
            "n_layers": 2,
            "n_heads": 1,
            "d_model": 3,
        },
    )

    with pytest.raises(ValueError, match="model metadata field n_layers"):
        load_graph_statistics_sidecar(
            layout,
            manifest_with_changed_model_metadata,
        )


def test_benchmark_case_statistics_rejects_shape_inconsistent_statistics_view(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=3,
            num_edges=2,
            graph_hash="graph-hash",
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    torch.save(
        _raw_graph_payload_with_duplicate_writer(second_write_shape=(4, 3)),
        layout.graph_path("mib", "gpt2_ioi"),
    )
    store = SimpleNamespace(layout=layout, manifest=manifest)

    with pytest.raises(ValueError, match="inconsistent shape"):
        benchmark_case_statistics_from_store(store, target_set="mib_quick")


def test_benchmark_case_statistics_validates_direct_raw_graph_artifacts(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=3,
            num_edges=2,
            graph_hash="graph-hash",
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.VAL_SUPPORT,
                relative_path="val_support.pt",
                example_count=5,
                tensors=(),
            ),
        ),
    )
    write_feature_bank_manifest(layout, manifest)
    corrupt_raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=None,
        node_names=("input", "a0.h0", "logits"),
        edge_records=(
            _edge(0, 0, 1, "input", "a0.h0"),
            _edge(1, 1, 2, "a0.h0", "logits"),
        ),
        num_nodes=3,
        num_edges=2,
    )
    torch.save(corrupt_raw_graph, layout.graph_path("mib", "gpt2_ioi"))
    store = SimpleNamespace(layout=layout, manifest=manifest)

    with pytest.raises(ValueError, match="edge_index column count"):
        benchmark_case_statistics_from_store(store, target_set="mib_quick")


def test_benchmark_case_statistics_accepts_legacy_manifest_without_graph_hash(tmp_path):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=None,
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    torch.save(
        _raw_graph_with_edges_without_ground_truth(),
        layout.graph_path("mib", "gpt2_ioi"),
    )
    store = SimpleNamespace(
        layout=layout,
        manifest=manifest,
        load_raw_graph=lambda: (_ for _ in ()).throw(
            AssertionError("legacy statistics path should load the graph directly")
        ),
    )

    row = benchmark_case_statistics_from_store(store, target_set="mib_quick")

    assert row.raw_circuit.node_count == 4
    assert row.feature_bank is not None
    assert row.feature_bank.manifest_path == "mib/gpt2_ioi/manifest.json"
    assert row.feature_bank.graph_path == "mib/gpt2_ioi/graph.pt"
    assert row.feature_bank.graph_hash is None
    assert (
        row.feature_bank.graph_statistics_source
        == GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT
    )


def test_benchmark_case_statistics_rejects_unknown_graph_statistics_source(
    tmp_path,
):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=None,
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    torch.save(
        _raw_graph_with_edges_without_ground_truth(),
        layout.graph_path("mib", "gpt2_ioi"),
    )
    row = benchmark_case_statistics_from_store(
        SimpleNamespace(layout=layout, manifest=manifest),
        target_set="mib_quick",
    )
    payload = row.to_dict()
    assert payload["feature_bank"] is not None
    payload["feature_bank"]["graph_statistics_source"] = "mistyped_source"

    with pytest.raises(ValueError, match="graph_statistics_source"):
        benchmark_case_statistics_from_dict(payload)


def test_benchmark_case_statistics_accepts_older_rows_without_graph_statistics_source(
    tmp_path,
):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=None,
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    torch.save(
        _raw_graph_with_edges_without_ground_truth(),
        layout.graph_path("mib", "gpt2_ioi"),
    )
    row = benchmark_case_statistics_from_store(
        SimpleNamespace(layout=layout, manifest=manifest),
        target_set="mib_quick",
    )
    payload = row.to_dict()
    assert payload["feature_bank"] is not None
    del payload["feature_bank"]["graph_statistics_source"]

    parsed = benchmark_case_statistics_from_dict(payload)

    assert parsed.feature_bank is not None
    assert parsed.feature_bank.graph_statistics_source == ""


def test_benchmark_case_statistics_accepts_older_rows_without_case_metadata(
    tmp_path,
):
    layout = FeatureBankLayout(tmp_path / "bank")
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id="gpt2_ioi",
        feature_version="mib_raw_component",
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=3,
            graph_hash=None,
        ),
        shards=(),
        metadata={},
    )
    write_feature_bank_manifest(layout, manifest)
    torch.save(
        _raw_graph_with_edges_without_ground_truth(),
        layout.graph_path("mib", "gpt2_ioi"),
    )
    row = benchmark_case_statistics_from_store(
        SimpleNamespace(layout=layout, manifest=manifest),
        target_set="mib_quick",
    )
    payload = row.to_dict()
    del payload["case_metadata"]

    parsed = benchmark_case_statistics_from_dict(payload)

    assert parsed.case_metadata.case_id == "gpt2_ioi"
    assert parsed.case_metadata.model_name == "gpt2"
    assert parsed.case_metadata.task_name == "ioi"


def test_feature_bank_source_statistics_rejects_unknown_graph_statistics_source():
    with pytest.raises(ValueError, match="graph_statistics_source"):
        FeatureBankSourceStatistics(
            feature_version="mib_raw_component",
            manifest_path="mib/gpt2_ioi/manifest.json",
            graph_path="mib/gpt2_ioi/graph.pt",
            manifest_sha256="m" * 64,
            graph_sha256="g" * 64,
            graph_statistics_source="mistyped_source",
        )


def test_model_statistics_for_case_reads_cached_shape_metadata():
    stats = model_statistics_for_case(
        "interpbench",
        "4",
        metadata={
            "model_id": "case-4-model",
            "parameter_count": 17,
            "n_layers": 2,
            "n_heads": 4,
            "d_model": 32,
        },
    )

    assert stats.model_id == "case-4-model"
    assert stats.parameter_count == 17
    assert stats.n_layers == 2
    assert stats.n_heads == 4
    assert stats.d_model == 32


def test_model_statistics_for_interpbench_derives_shape_metadata_from_raw_graph():
    stats = model_statistics_for_case(
        "interpbench",
        "4",
        raw_graph=_raw_graph(),
    )

    assert stats.n_layers == 1
    assert stats.n_heads == 1
    assert stats.d_model == 3
    assert stats.d_mlp == 4
    assert stats.field_sources["n_layers"] == "raw_graph"
    assert stats.field_sources["n_heads"] == "raw_graph"


def test_case_task_metadata_for_interpbench_prefers_manifest_fields():
    stats = case_task_metadata_for_case(
        "interpbench",
        "4",
        metadata={
            "case_name": "sort",
            "metric_name": "kl",
            "model_id": "case-4-model",
        },
    )

    assert stats.case_id == "4"
    assert stats.case_name == "sort"
    assert stats.task_name == "sort"
    assert stats.model_name == "case-4-model"
    assert stats.metric_name == "kl"
    assert stats.field_sources["case_name"] == "manifest.case_name"
    assert stats.field_sources["model_name"] == "manifest.model_id"


def test_case_task_metadata_for_mib_uses_task_id_contract():
    stats = case_task_metadata_for_case("mib", "llama3_arithmetic_addition")

    assert stats.case_id == "llama3_arithmetic_addition"
    assert stats.case_name == "llama3_arithmetic_addition"
    assert stats.model_name == "llama3"
    assert stats.task_name == "arithmetic_addition"
    assert stats.metric_name == "cmd_cpr"


def test_model_statistics_for_mib_case_uses_registry_metadata():
    stats = model_statistics_for_case("mib", "qwen2.5_ioi")

    assert stats.model_id == "Qwen/Qwen2.5-0.5B"
    assert stats.model_family == "qwen2.5"
    assert stats.parameter_count == 494_032_768
    assert stats.field_sources["parameter_count"] == "mib_model_metadata"
    assert stats.n_layers == 24
    assert stats.n_heads == 14
    assert stats.d_model == 896
    assert stats.d_mlp == 4864
    assert stats.n_ctx == 32_768
    assert stats.d_vocab == 151_936


def test_model_statistics_for_mib_case_prefers_manifest_metadata():
    stats = model_statistics_for_case(
        "mib",
        "qwen2.5_ioi",
        metadata={
            "model_id": "custom-qwen",
            "model_family": "custom-family",
            "parameter_count": 7,
            "n_layers": 2,
            "n_heads": 3,
            "d_model": 5,
            "d_mlp": 11,
            "n_ctx": 13,
            "d_vocab": 17,
        },
    )

    assert stats.model_id == "custom-qwen"
    assert stats.model_family == "custom-family"
    assert stats.parameter_count == 7
    assert stats.field_sources["parameter_count"] == "manifest"
    assert stats.n_layers == 2
    assert stats.n_heads == 3
    assert stats.d_model == 5
    assert stats.d_mlp == 11
    assert stats.n_ctx == 13
    assert stats.d_vocab == 17


def test_model_statistics_for_mib_case_respects_explicit_unknown_metadata():
    stats = model_statistics_for_case(
        "mib",
        "qwen2.5_ioi",
        metadata={"parameter_count": None, "n_layers": None},
    )

    assert stats.model_id == "Qwen/Qwen2.5-0.5B"
    assert stats.parameter_count is None
    assert stats.n_layers is None
    assert stats.field_sources["parameter_count"] == "manifest"
    assert stats.field_sources["n_layers"] == "manifest"
    assert stats.n_heads == 14


def test_model_statistics_for_unknown_mib_case_safely_falls_back():
    stats = model_statistics_for_case("mib", "unknown_ioi")

    assert stats.model_id == "unknown"
    assert stats.model_family == "unknown"
    assert stats.parameter_count is None
    assert stats.n_layers is None
