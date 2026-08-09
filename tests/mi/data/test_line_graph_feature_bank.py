from __future__ import annotations

import pytest
import torch

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    default_line_graph_feature_metadata,
    tensor_specs_from_payload,
    write_feature_bank_manifest,
)
from mi.data.line_graph_feature_bank import (
    FeatureBankCaseStore,
    LineGraphSplit,
    NeuronPromptPool,
    RawPromptPool,
    subset_prompt_pool_examples,
)
from mi.graphs.neuron_graph import (
    NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED,
)
from mi.importance.feature_alignment import (
    FeatureAttentionAlignmentSpec,
    NeuronFeatureAlignmentSpec,
)
from mi.importance.modular_pipeline import (
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash

DEMO_LINE_GRAPH_FEATURE_VERSION = "line_graph_demo_feature_bank"


def _prompt_payload(
    *,
    batch_size: int,
    clean_offset: float,
) -> dict[str, torch.Tensor]:
    source_clean = torch.tensor(
        [
            [
                [[1.0 + clean_offset, 0.5, 0.0], [0.0, 1.0, 1.0]],
                [[0.2 + clean_offset, 0.4, 0.6], [1.0, 0.0, 0.5]],
            ],
            [
                [[1.2 + clean_offset, 0.2, 0.1], [0.1, 1.1, 0.9]],
                [[0.4 + clean_offset, 0.6, 0.8], [0.8, 0.2, 0.3]],
            ],
        ],
        dtype=torch.float32,
    )[:batch_size]
    source_corrupt = source_clean + 0.25
    dest_grad = torch.tensor(
        [
            [
                [[0.5, 1.0], [1.0, 0.5]],
                [[1.0, 0.0], [0.5, 1.0]],
            ],
            [
                [[0.75, 1.25], [1.25, 0.75]],
                [[1.1, 0.2], [0.6, 1.1]],
            ],
        ],
        dtype=torch.float32,
    )[:batch_size]
    clean_inputs = torch.arange(batch_size * 4, dtype=torch.long).reshape(batch_size, 4)
    corrupt_inputs = clean_inputs + 100 + int(clean_offset * 10)
    return {
        "position_mask": torch.ones(batch_size, 2, dtype=torch.bool),
        "edge_source_state_indices_group_0": torch.tensor([0, 1], dtype=torch.long),
        "edge_dest_state_indices_group_0": torch.tensor([0, 1], dtype=torch.long),
        "source_clean_group_0": source_clean,
        "source_corrupt_group_0": source_corrupt,
        "dest_grad_group_0": dest_grad,
        "clean_inputs": clean_inputs,
        "corrupt_inputs": corrupt_inputs,
    }


def _behavior_payload(*, batch_size: int, offset: int) -> dict[str, torch.Tensor]:
    clean_inputs = torch.arange(batch_size * 4, dtype=torch.long).reshape(batch_size, 4) + offset
    corrupt_inputs = clean_inputs + 50
    baseline_outputs = torch.arange(batch_size * 12, dtype=torch.float32).reshape(batch_size, 4, 3)
    return {
        "clean_inputs": clean_inputs,
        "corrupt_inputs": corrupt_inputs,
        "baseline_outputs": baseline_outputs + float(offset),
    }


def _add_complete_role_tensors(payload: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = dict(payload)
    out["source_grad_group_0"] = payload["source_clean_group_0"] + 1.5
    out["dest_clean_group_0"] = payload["dest_grad_group_0"] + 2.5
    out["dest_corrupt_group_0"] = payload["dest_grad_group_0"] + 3.5
    return out


def _complete_role_demo_manifest(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
) -> FeatureBankCaseManifest:
    shards: list[FeatureBankShard] = []
    for shard in manifest.shards:
        shard_path = layout.case_dir(manifest.benchmark, manifest.case_id) / shard.relative_path
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        if shard.pool in {
            FeatureBankPool.TRAIN_SUPPORT,
            FeatureBankPool.TRAIN_QUERY,
            FeatureBankPool.VAL_SUPPORT,
            FeatureBankPool.VAL_QUERY,
            FeatureBankPool.TEST_SUPPORT,
            FeatureBankPool.TEST_QUERY,
        }:
            payload = _add_complete_role_tensors(payload)
            torch.save(payload, shard_path)
        shards.append(
            FeatureBankShard(
                pool=shard.pool,
                relative_path=shard.relative_path,
                example_count=shard.example_count,
                tensors=tensor_specs_from_payload(payload),
            )
        )
    complete_manifest = FeatureBankCaseManifest(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        feature_version=manifest.feature_version,
        graph=manifest.graph,
        shards=tuple(shards),
        metadata=default_line_graph_feature_metadata(
            dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
        ),
    )
    write_feature_bank_manifest(layout, complete_manifest)
    return complete_manifest


def _replace_prompt_payload(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
    *,
    pool: FeatureBankPool,
    payload: dict[str, torch.Tensor],
) -> FeatureBankCaseManifest:
    shard_path = layout.pool_path(manifest.benchmark, manifest.case_id, pool)
    torch.save(payload, shard_path)
    shards = tuple(
        FeatureBankShard(
            pool=shard.pool,
            relative_path=shard.relative_path,
            example_count=(
                int(payload["clean_inputs"].shape[0])
                if shard.pool is pool
                else shard.example_count
            ),
            tensors=(
                tensor_specs_from_payload(payload)
                if shard.pool is pool
                else shard.tensors
            ),
        )
        for shard in manifest.shards
    )
    replaced = FeatureBankCaseManifest(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        feature_version=manifest.feature_version,
        graph=manifest.graph,
        shards=shards,
        metadata=dict(manifest.metadata),
    )
    write_feature_bank_manifest(layout, replaced)
    return replaced


def _square_prompt_payload(
    *,
    batch_size: int,
    clean_offset: float,
) -> dict[str, torch.Tensor]:
    payload = _prompt_payload(batch_size=batch_size, clean_offset=clean_offset)
    payload["source_clean_group_0"] = payload["source_clean_group_0"][..., :2]
    payload["source_corrupt_group_0"] = payload["source_corrupt_group_0"][..., :2]
    return _add_complete_role_tensors(payload)


def _build_neuron_demo_case(layout: FeatureBankLayout) -> FeatureBankCaseManifest:
    case_dir = layout.case_dir("interpbench", "neuron_demo")
    case_dir.mkdir(parents=True, exist_ok=True)

    graph_payload = {
        "edge_index": torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0, 0.0], dtype=torch.float32),
        "node_names": ["n0", "n1", "n2"],
        "num_nodes": 3,
        "num_edges": 2,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "n0",
                "dst_name": "n1",
                "src_module_name": "src0",
                "dst_module_name": "dst1",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.eye(2, dtype=torch.float32),
                "read_matrix": torch.eye(2, dtype=torch.float32),
            },
            {
                "edge_idx": 1,
                "src_idx": 1,
                "dst_idx": 2,
                "src_name": "n1",
                "dst_name": "n2",
                "src_module_name": "src1",
                "dst_module_name": "dst2",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.eye(2, dtype=torch.float32),
                "read_matrix": torch.eye(2, dtype=torch.float32),
            },
        ],
    }
    torch.save(graph_payload, layout.graph_path("interpbench", "neuron_demo"))

    shard_payloads = {
        FeatureBankPool.TRAIN_SUPPORT: _square_prompt_payload(
            batch_size=1,
            clean_offset=0.0,
        ),
        FeatureBankPool.TRAIN_QUERY: _square_prompt_payload(
            batch_size=2,
            clean_offset=1.0,
        ),
        FeatureBankPool.VAL_SUPPORT: _square_prompt_payload(
            batch_size=1,
            clean_offset=2.0,
        ),
        FeatureBankPool.VAL_QUERY: _square_prompt_payload(
            batch_size=1,
            clean_offset=3.0,
        ),
        FeatureBankPool.TEST_SUPPORT: _square_prompt_payload(
            batch_size=1,
            clean_offset=4.0,
        ),
        FeatureBankPool.TEST_QUERY: _square_prompt_payload(
            batch_size=1,
            clean_offset=5.0,
        ),
        FeatureBankPool.TRAIN_BEHAVIOR: _behavior_payload(batch_size=2, offset=10),
        FeatureBankPool.VAL_BEHAVIOR: _behavior_payload(batch_size=1, offset=20),
        FeatureBankPool.TEST_BEHAVIOR: _behavior_payload(batch_size=1, offset=30),
    }

    shards: list[FeatureBankShard] = []
    for pool, payload in shard_payloads.items():
        shard_path = layout.pool_path("interpbench", "neuron_demo", pool)
        torch.save(payload, shard_path)
        shards.append(
            FeatureBankShard(
                pool=pool,
                relative_path=shard_path.name,
                example_count=int(next(iter(payload.values())).shape[0]),
                tensors=tensor_specs_from_payload(payload),
            )
        )

    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="neuron_demo",
        feature_version=DEMO_LINE_GRAPH_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=3,
            num_edges=2,
            graph_hash=raw_graph_artifact_hash(graph_payload),
        ),
        shards=tuple(shards),
        metadata=default_line_graph_feature_metadata(
            dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
        ),
    )
    write_feature_bank_manifest(layout, manifest)
    return manifest


def _build_demo_case(layout: FeatureBankLayout) -> FeatureBankCaseManifest:
    case_dir = layout.case_dir("interpbench", "demo")
    case_dir.mkdir(parents=True, exist_ok=True)

    graph_payload = {
        "edge_index": torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0, 0.0], dtype=torch.float32),
        "node_names": ["n0", "n1", "n2"],
        "num_nodes": 3,
        "num_edges": 2,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "n0",
                "dst_name": "n1",
                "src_module_name": "src0",
                "dst_module_name": "dst1",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.tensor(
                    [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                    dtype=torch.float32,
                ),
                "read_matrix": torch.tensor(
                    [[1.0, 0.0], [0.5, 1.0]],
                    dtype=torch.float32,
                ),
            },
            {
                "edge_idx": 1,
                "src_idx": 1,
                "dst_idx": 2,
                "src_name": "n1",
                "dst_name": "n2",
                "src_module_name": "src1",
                "dst_module_name": "dst2",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.tensor(
                    [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
                    dtype=torch.float32,
                ),
                "read_matrix": torch.tensor(
                    [[1.0, 0.5], [0.0, 1.0]],
                    dtype=torch.float32,
                ),
            },
        ],
    }
    torch.save(graph_payload, layout.graph_path("interpbench", "demo"))

    shard_payloads = {
        FeatureBankPool.TRAIN_SUPPORT: _prompt_payload(batch_size=1, clean_offset=0.0),
        FeatureBankPool.TRAIN_QUERY: _prompt_payload(batch_size=2, clean_offset=1.0),
        FeatureBankPool.VAL_SUPPORT: _prompt_payload(batch_size=1, clean_offset=2.0),
        FeatureBankPool.VAL_QUERY: _prompt_payload(batch_size=1, clean_offset=3.0),
        FeatureBankPool.TEST_SUPPORT: _prompt_payload(batch_size=1, clean_offset=4.0),
        FeatureBankPool.TEST_QUERY: _prompt_payload(batch_size=1, clean_offset=5.0),
        FeatureBankPool.TRAIN_BEHAVIOR: _behavior_payload(batch_size=2, offset=10),
        FeatureBankPool.VAL_BEHAVIOR: _behavior_payload(batch_size=1, offset=20),
        FeatureBankPool.TEST_BEHAVIOR: _behavior_payload(batch_size=1, offset=30),
    }

    shards: list[FeatureBankShard] = []
    for pool, payload in shard_payloads.items():
        shard_path = layout.pool_path("interpbench", "demo", pool)
        torch.save(payload, shard_path)
        shards.append(
            FeatureBankShard(
                pool=pool,
                relative_path=shard_path.name,
                example_count=int(next(iter(payload.values())).shape[0]),
                tensors=tensor_specs_from_payload(payload),
            )
        )

    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="demo",
        feature_version=DEMO_LINE_GRAPH_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=3,
            num_edges=2,
            graph_hash=raw_graph_artifact_hash(graph_payload),
        ),
        shards=tuple(shards),
        metadata=default_line_graph_feature_metadata(),
    )
    write_feature_bank_manifest(layout, manifest)
    return manifest


def _raw_alignment_spec() -> FeatureAttentionAlignmentSpec:
    return FeatureAttentionAlignmentSpec(
        input_dim=12,
        feature_creation=FEATURE_CREATION_RAW,
        role_dim=2,
        role_slot_count=6,
    )


def test_feature_bank_case_store_loads_graph_connectivity_controls(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    observed_pool = store.load_raw_prompt_pool(FeatureBankPool.TRAIN_SUPPORT)
    no_edges_raw_pool = store.load_raw_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    complete_raw_pool = store.load_raw_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    )
    no_edges_episode = store.load_support_episode(
        LineGraphSplit.TEST,
        alignment_spec=_raw_alignment_spec(),
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert observed_pool.line_graph.graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED
    assert int(observed_pool.line_graph.edge_index.shape[1]) == 1
    assert no_edges_raw_pool.line_graph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
    assert int(no_edges_raw_pool.line_graph.edge_index.shape[1]) == 0
    assert (
        complete_raw_pool.line_graph.graph_connectivity
        == GRAPH_CONNECTIVITY_COMPLETE_DAG
    )
    assert int(complete_raw_pool.line_graph.edge_index.shape[1]) == 1
    assert no_edges_episode.support.line_graph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES


def test_feature_bank_case_store_separates_connectivity_cache_entries(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    first = store.load_raw_prompt_pool(FeatureBankPool.TRAIN_SUPPORT)
    original = store.load_raw_prompt_pool.__globals__["build_directed_line_graph"]
    calls = {"line_graph": 0}

    def count_line_graph(*args, **kwargs):
        calls["line_graph"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank.build_directed_line_graph",
        count_line_graph,
    )

    controlled = store.load_raw_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    second_observed = store.load_raw_prompt_pool(FeatureBankPool.TRAIN_SUPPORT)

    assert calls == {"line_graph": 1}
    assert torch.equal(first.line_graph.edge_index, second_observed.line_graph.edge_index)
    assert int(controlled.line_graph.edge_index.shape[1]) == 0


def test_feature_bank_case_store_rejects_raw_graph_manifest_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    mismatched_manifest = FeatureBankCaseManifest(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        feature_version=manifest.feature_version,
        graph=FeatureBankGraphSpec(
            relative_path=manifest.graph.relative_path,
            num_nodes=manifest.graph.num_nodes,
            num_edges=manifest.graph.num_edges,
            graph_hash="wrong-graph-hash",
        ),
        shards=manifest.shards,
        metadata=dict(manifest.metadata),
    )
    write_feature_bank_manifest(layout, mismatched_manifest)
    store = FeatureBankCaseStore(layout, mismatched_manifest)

    with pytest.raises(ValueError, match="does not match manifest graph spec"):
        store.load_raw_graph()


def test_feature_bank_case_store_rejects_sequence_index_hash_mismatch(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    graph_path = layout.graph_path(manifest.benchmark, manifest.case_id)
    graph_payload = torch.load(graph_path, map_location="cpu", weights_only=True)
    graph_payload["edge_records"][0]["seq_idx"] = 7
    torch.save(graph_payload, graph_path)

    store = FeatureBankCaseStore(layout, manifest)

    with pytest.raises(ValueError, match="does not match manifest graph spec"):
        store.load_raw_graph()


def test_feature_bank_case_store_rejects_incomplete_complete_role_prompt_payload(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    complete_role_manifest = FeatureBankCaseManifest(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        feature_version=manifest.feature_version,
        graph=manifest.graph,
        shards=manifest.shards,
        metadata=default_line_graph_feature_metadata(
            dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
        ),
    )
    write_feature_bank_manifest(layout, complete_role_manifest)
    store = FeatureBankCaseStore(layout, complete_role_manifest)

    with pytest.raises(ValueError, match="complete-role grouped-edge payload contract"):
        store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT)


def test_feature_bank_case_store_rejects_feature_attention_without_feature_creation(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    with pytest.raises(ValueError, match="requires explicit feature_creation metadata"):
        store.load_aligned_prompt_pool(
            FeatureBankPool.TRAIN_SUPPORT,
            alignment_spec=FeatureAttentionAlignmentSpec(input_dim=8),
        )


def test_feature_bank_case_store_loads_raw_prompt_pool_for_raw_feature_attention(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    aligned_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_QUERY,
        alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation=FEATURE_CREATION_RAW,
            role_dim=2,
            role_slot_count=6,
        ),
    )

    assert isinstance(aligned_pool, RawPromptPool)
    assert aligned_pool.pool is FeatureBankPool.TRAIN_QUERY
    assert aligned_pool.num_examples == 2
    assert len(aligned_pool.group_payloads) == 1
    assert torch.equal(aligned_pool.node_labels, torch.tensor([1.0, 0.0], dtype=torch.float32))
    assert store._pool_cache == {}
    assert store._raw_prompt_pool_cache == {}


def test_feature_bank_case_store_loads_raw_prompt_pool_for_feature_attention(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    aligned_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_QUERY,
        alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation="raw_features",
            role_dim=2,
            role_slot_count=6,
        ),
    )

    assert isinstance(aligned_pool, RawPromptPool)
    assert aligned_pool.pool is FeatureBankPool.TRAIN_QUERY
    assert len(aligned_pool.group_payloads) == 1


def test_feature_bank_case_store_loads_complete_role_raw_prompt_pool_for_heterograph(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _complete_role_demo_manifest(layout, _build_demo_case(layout))
    store = FeatureBankCaseStore(layout, manifest)

    aligned_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_QUERY,
        alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation="raw_features",
            role_dim=2,
            role_slot_count=6,
        ),
    )

    assert isinstance(aligned_pool, RawPromptPool)
    assert len(aligned_pool.group_payloads) == 1
    payload_group = aligned_pool.group_payloads[0]
    assert payload_group.source_grad is not None
    assert payload_group.dest_clean is not None
    assert payload_group.dest_corrupt is not None


def test_feature_bank_case_store_loads_neuron_prompt_pool(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_neuron_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    aligned_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_QUERY,
        alignment_spec=NeuronFeatureAlignmentSpec(input_dim=3),
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert isinstance(aligned_pool, NeuronPromptPool)
    assert aligned_pool.pool is FeatureBankPool.TRAIN_QUERY
    assert aligned_pool.num_examples == 2
    assert aligned_pool.neuron_graph.num_neurons == 6
    assert aligned_pool.neuron_graph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
    assert torch.equal(
        aligned_pool.edge_labels,
        torch.tensor([1.0, 0.0], dtype=torch.float32),
    )
    assert aligned_pool.group_payloads[0].source_grad is not None
    assert aligned_pool.group_payloads[0].dest_clean is not None
    assert aligned_pool.group_payloads[0].dest_corrupt is not None
    assert store._pool_cache == {}
    assert store._neuron_prompt_pool_cache == {}


def test_feature_bank_preserves_factorized_neuron_artifact_through_cache_move(
    tmp_path,
) -> None:
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_neuron_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    first_pool = store.load_neuron_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        message_implementation=NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED,
    )
    second_pool = store.load_neuron_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        message_implementation=NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED,
    )

    for prompt_pool in (first_pool, second_pool):
        neuron_graph = prompt_pool.neuron_graph
        assert (
            neuron_graph.message_implementation
            == NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED
        )
        assert neuron_graph.num_neuron_edges > 0
        assert neuron_graph.neuron_edge_index.numel() == 0
        assert neuron_graph.neuron_edge_weight.numel() == 0
        assert neuron_graph.operator_factor_groups
        assert all(
            not group.write_factors.requires_grad
            and not group.read_factors.requires_grad
            for group in neuron_graph.operator_factor_groups
        )
    assert len(store._neuron_prompt_pool_cache) == 1
    assert any(
        NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED in str(cache_token)
        for cache_token in store._neuron_prompt_pool_cache
    )


def test_neuron_feature_alignment_reuses_only_the_cpu_payload_cache(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_neuron_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    original_disk_load = store._load_pool_payload_from_disk
    disk_loads = 0

    def _count_disk_load(pool):
        nonlocal disk_loads
        disk_loads += 1
        return original_disk_load(pool)

    def _reject_line_graph_build(*args, **kwargs):
        del args, kwargs
        raise AssertionError("Neuron loading must not build a discarded line graph.")

    monkeypatch.setattr(store, "_load_pool_payload_from_disk", _count_disk_load)
    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank.build_directed_line_graph",
        _reject_line_graph_build,
    )
    alignment_spec = NeuronFeatureAlignmentSpec(input_dim=3)

    first_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        alignment_spec=alignment_spec,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    second_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        alignment_spec=alignment_spec,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert isinstance(first_pool, NeuronPromptPool)
    assert isinstance(second_pool, NeuronPromptPool)
    assert first_pool is not second_pool
    assert first_pool.neuron_graph is not second_pool.neuron_graph
    assert disk_loads == 1
    assert set(store._pool_cache) == {FeatureBankPool.TRAIN_SUPPORT}
    assert all(
        tensor.device.type == "cpu"
        for tensor in store._pool_cache[FeatureBankPool.TRAIN_SUPPORT].values()
    )
    assert store._neuron_prompt_pool_cache == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_neuron_feature_alignment_builds_active_tensors_on_cuda(
    tmp_path,
    monkeypatch,
) -> None:
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_neuron_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    def _reject_line_graph_build(*args, **kwargs):
        del args, kwargs
        raise AssertionError("Neuron loading must not build a discarded line graph.")

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank.build_directed_line_graph",
        _reject_line_graph_build,
    )

    prompt_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        alignment_spec=NeuronFeatureAlignmentSpec(input_dim=3),
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        device="cuda",
    )

    assert isinstance(prompt_pool, NeuronPromptPool)
    assert prompt_pool.neuron_graph.neuron_edge_index.device.type == "cuda"
    assert prompt_pool.neuron_graph.neuron_edge_weight.device.type == "cuda"
    assert prompt_pool.position_mask.device.type == "cuda"
    assert prompt_pool.clean_inputs.device.type == "cuda"
    assert prompt_pool.corrupt_inputs.device.type == "cuda"
    assert prompt_pool.group_payloads[0].dest_grad.device.type == "cpu"


def test_feature_bank_case_store_loads_complete_role_raw_sampled_eval_for_heterograph(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _complete_role_demo_manifest(layout, _build_demo_case(layout))
    store = FeatureBankCaseStore(layout, manifest)
    calls: list[tuple[str, int, int, str]] = []

    def _fake_eval_payload(
        case_id,
        *,
        raw_graph,
        example_count,
        batch_size,
        pool,
        device="cpu",
    ):
        del raw_graph
        del device
        calls.append((case_id, example_count, batch_size, pool.value))
        return _add_complete_role_tensors(_prompt_payload(batch_size=2, clean_offset=9.0))

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank._materialize_interpbench_eval_payload",
        _fake_eval_payload,
    )

    support_episode = store.load_support_episode(
        LineGraphSplit.VAL,
        alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation="raw_features",
            role_dim=2,
            role_slot_count=6,
        ),
        interpbench_eval_example_count=3,
        support_materialize_batch_size=5,
    )

    assert isinstance(support_episode.support, RawPromptPool)
    assert support_episode.support.pool is FeatureBankPool.VAL_SUPPORT
    assert support_episode.support.num_examples == 2
    assert support_episode.support.group_payloads is not None
    payload_group = support_episode.support.group_payloads[0]
    assert payload_group.source_grad is not None
    assert payload_group.dest_clean is not None
    assert payload_group.dest_corrupt is not None
    assert calls == [("demo", 3, 5, "val_support")]


def test_feature_bank_case_store_requires_complete_metadata_before_loading_prompt_pool(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    incomplete_manifest = FeatureBankCaseManifest(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        feature_version=manifest.feature_version,
        graph=manifest.graph,
        shards=manifest.shards,
        metadata={"dynamic_payload_format": "grouped_edge_component_states"},
    )
    write_feature_bank_manifest(layout, incomplete_manifest)
    store = FeatureBankCaseStore(layout, incomplete_manifest)

    with pytest.raises(ValueError, match="missing required line-graph feature-contract metadata keys"):
        store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT)


def test_feature_bank_case_store_rejects_unknown_dynamic_payload_format(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    invalid_manifest = FeatureBankCaseManifest(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        feature_version=manifest.feature_version,
        graph=manifest.graph,
        shards=manifest.shards,
        metadata={
            **default_line_graph_feature_metadata(),
            "dynamic_payload_format": "grouped_edge_component_states_future",
        },
    )
    write_feature_bank_manifest(layout, invalid_manifest)
    store = FeatureBankCaseStore(layout, invalid_manifest)

    with pytest.raises(ValueError, match="dynamic_payload_format must be one of"):
        store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT)


def test_raw_feature_attention_reuses_only_the_cpu_payload_cache(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    original_disk_load = store._load_pool_payload_from_disk
    disk_loads = 0

    def _count_disk_load(pool):
        nonlocal disk_loads
        disk_loads += 1
        return original_disk_load(pool)

    monkeypatch.setattr(store, "_load_pool_payload_from_disk", _count_disk_load)
    alignment_spec = FeatureAttentionAlignmentSpec(
        input_dim=12,
        feature_creation=FEATURE_CREATION_RAW,
        role_dim=2,
        role_slot_count=6,
    )

    first_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        alignment_spec=alignment_spec,
    )
    second_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        alignment_spec=alignment_spec,
    )

    assert isinstance(first_pool, RawPromptPool)
    assert isinstance(second_pool, RawPromptPool)
    assert first_pool is not second_pool
    assert first_pool.line_graph is not second_pool.line_graph
    assert disk_loads == 1
    assert set(store._pool_cache) == {FeatureBankPool.TRAIN_SUPPORT}
    assert all(
        tensor.device.type == "cpu"
        for tensor in store._pool_cache[FeatureBankPool.TRAIN_SUPPORT].values()
    )
    assert store._raw_prompt_pool_cache == {}


def test_direct_raw_prompt_pool_keeps_existing_device_move_before_grouping(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    original_move = store.load_raw_prompt_pool.__globals__["_move_tensor_dict"]
    original_group = store.load_raw_prompt_pool.__globals__[
        "load_grouped_edge_dynamic_payload"
    ]
    calls: list[str] = []

    def _record_move(payload, device):
        calls.append("move")
        return original_move(payload, device)

    def _record_group(raw_graph, payload):
        calls.append("group")
        return original_group(raw_graph, payload)

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank._move_tensor_dict",
        _record_move,
    )
    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank.load_grouped_edge_dynamic_payload",
        _record_group,
    )

    raw_pool = store.load_raw_prompt_pool(
        FeatureBankPool.TRAIN_SUPPORT,
        cacheable=False,
        example_limit=1,
    )

    assert isinstance(raw_pool, RawPromptPool)
    assert calls[-2:] == ["move", "group"]


def test_feature_bank_case_store_rejects_prompt_pool_missing_shared_position_mask(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    payload_path = layout.pool_path(
        manifest.benchmark,
        manifest.case_id,
        FeatureBankPool.TRAIN_QUERY,
    )
    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    del payload["position_mask"]
    torch.save(payload, payload_path)

    with pytest.raises(ValueError, match="missing shared position_mask"):
        store.load_raw_prompt_pool(FeatureBankPool.TRAIN_QUERY)


def test_feature_bank_case_store_rejects_fully_masked_prompt_pool(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    payload_path = layout.pool_path(
        manifest.benchmark,
        manifest.case_id,
        FeatureBankPool.TRAIN_QUERY,
    )
    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    payload["position_mask"] = torch.zeros_like(payload["position_mask"], dtype=torch.bool)
    torch.save(payload, payload_path)

    with pytest.raises(ValueError, match="at least one valid support position"):
        store.load_raw_prompt_pool(FeatureBankPool.TRAIN_QUERY)


def test_feature_bank_case_store_rejects_prompt_pool_mixed_dense_and_token_sources(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    payload_path = layout.pool_path(
        manifest.benchmark,
        manifest.case_id,
        FeatureBankPool.TRAIN_SUPPORT,
    )
    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    payload["source_clean_token_ids_group_0"] = torch.tensor([[0, 1]], dtype=torch.long)
    payload["source_corrupt_token_ids_group_0"] = torch.tensor([[1, 0]], dtype=torch.long)
    payload["source_vocab_size_group_0"] = torch.tensor(8, dtype=torch.long)
    payload["source_pos_size_group_0"] = torch.tensor(0, dtype=torch.long)
    torch.save(payload, payload_path)
    store = FeatureBankCaseStore(layout, manifest)

    with pytest.raises(ValueError, match="mixes dense and token-position source payloads"):
        store.load_raw_prompt_pool(FeatureBankPool.TRAIN_SUPPORT)


def test_subset_prompt_pool_examples_supports_grouped_raw_prompt_pools(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    raw_pool = store.load_raw_prompt_pool(FeatureBankPool.TRAIN_QUERY)

    subset = subset_prompt_pool_examples(raw_pool, example_indices=[1])

    assert isinstance(subset, RawPromptPool)
    assert subset.num_examples == 1
    assert torch.equal(subset.clean_inputs, raw_pool.clean_inputs[1:2])
    assert torch.equal(subset.corrupt_inputs, raw_pool.corrupt_inputs[1:2])
    assert torch.equal(subset.position_mask, raw_pool.position_mask[1:2])
    assert torch.equal(
        subset.group_payloads[0].dest_grad,
        raw_pool.group_payloads[0].dest_grad[1:2],
    )


def test_subset_prompt_pool_examples_supports_cpu_group_payloads_on_device_pool(
    tmp_path,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    raw_pool = store.load_aligned_prompt_pool(
        FeatureBankPool.TRAIN_QUERY,
        alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation=FEATURE_CREATION_RAW,
            role_dim=2,
            role_slot_count=6,
        ),
        device="meta",
    )

    subset = subset_prompt_pool_examples(raw_pool, example_indices=[1])

    assert isinstance(subset, RawPromptPool)
    assert subset.clean_inputs.device.type == "meta"
    assert subset.position_mask.device.type == "meta"
    assert subset.group_payloads[0].dest_grad.device.type == "cpu"
    assert subset.group_payloads[0].position_mask.device.type == "cpu"


def test_feature_bank_case_store_loads_train_val_and_test_episodes(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    train_episode = store.load_episode(
        LineGraphSplit.TRAIN,
        alignment_spec=_raw_alignment_spec(),
    )
    val_episode = store.load_episode(
        LineGraphSplit.VAL,
        alignment_spec=_raw_alignment_spec(),
    )
    test_episode = store.load_episode(
        LineGraphSplit.TEST,
        alignment_spec=_raw_alignment_spec(),
    )

    assert isinstance(train_episode.support, RawPromptPool)
    assert isinstance(train_episode.query, RawPromptPool)
    assert train_episode.support.pool is FeatureBankPool.TRAIN_SUPPORT
    assert train_episode.query.pool is FeatureBankPool.TRAIN_QUERY
    assert train_episode.behavior.pool is FeatureBankPool.TRAIN_BEHAVIOR
    assert train_episode.behavior.num_examples == 2

    assert isinstance(val_episode.support, RawPromptPool)
    assert isinstance(val_episode.query, RawPromptPool)
    assert val_episode.support.pool is FeatureBankPool.VAL_SUPPORT
    assert val_episode.query.pool is FeatureBankPool.VAL_QUERY
    assert val_episode.behavior.pool is FeatureBankPool.VAL_BEHAVIOR
    assert val_episode.behavior.num_examples == 1

    assert isinstance(test_episode.support, RawPromptPool)
    assert isinstance(test_episode.query, RawPromptPool)
    assert test_episode.support.pool is FeatureBankPool.TEST_SUPPORT
    assert test_episode.query.pool is FeatureBankPool.TEST_QUERY
    assert test_episode.behavior.pool is FeatureBankPool.TEST_BEHAVIOR
    assert test_episode.behavior.num_examples == 1


def test_feature_bank_case_store_loads_support_only_episode_without_query_or_behavior(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    support_episode = store.load_support_episode(
        LineGraphSplit.TEST,
        alignment_spec=_raw_alignment_spec(),
    )

    assert isinstance(support_episode.support, RawPromptPool)
    assert support_episode.support.pool is FeatureBankPool.TEST_SUPPORT
    assert support_episode.query is support_episode.support
    assert support_episode.behavior.pool is FeatureBankPool.TEST_BEHAVIOR
    assert support_episode.behavior.num_examples == 0


def test_feature_bank_case_store_loads_support_only_episode_with_example_limit(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    unlimited_support = store.load_support_episode(
        LineGraphSplit.TEST,
        alignment_spec=_raw_alignment_spec(),
    )

    limited_support = store.load_support_episode(
        LineGraphSplit.TEST,
        alignment_spec=_raw_alignment_spec(),
        support_example_limit=1,
    )

    assert isinstance(limited_support.support, RawPromptPool)
    assert limited_support.support.num_examples == 1
    assert limited_support.query is limited_support.support
    assert torch.equal(
        limited_support.support.clean_inputs,
        unlimited_support.support.clean_inputs[:1],
    )
    assert torch.equal(
        limited_support.support.position_mask,
        unlimited_support.support.position_mask[:1],
    )
    assert limited_support.behavior.num_examples == 0


def test_feature_attention_support_limit_slices_payload_before_device_move(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _complete_role_demo_manifest(layout, _build_demo_case(layout))
    manifest = _replace_prompt_payload(
        layout,
        manifest,
        pool=FeatureBankPool.TEST_SUPPORT,
        payload=_add_complete_role_tensors(_prompt_payload(batch_size=2, clean_offset=4.0)),
    )
    store = FeatureBankCaseStore(layout, manifest)
    original_move = store.load_raw_prompt_pool.__globals__["_move_tensor_dict"]
    original_group = store.load_raw_prompt_pool.__globals__[
        "load_grouped_edge_dynamic_payload"
    ]
    moved_example_counts: list[int] = []
    grouped_example_counts: list[int] = []

    def _record_move(payload, device):
        moved_example_counts.append(int(payload["clean_inputs"].shape[0]))
        assert payload["source_clean_group_0"].shape[0] == 1
        assert payload["source_corrupt_group_0"].shape[0] == 1
        assert payload["dest_grad_group_0"].shape[0] == 1
        assert payload["source_grad_group_0"].shape[0] == 1
        assert payload["dest_clean_group_0"].shape[0] == 1
        assert payload["dest_corrupt_group_0"].shape[0] == 1
        assert payload["edge_source_state_indices_group_0"].shape[0] == 2
        return original_move(payload, device)

    def _record_group(raw_graph, payload):
        example_count = int(payload["clean_inputs"].shape[0])
        grouped_example_counts.append(example_count)
        if example_count == 1:
            assert payload["source_clean_group_0"].shape[0] == 1
            assert payload["source_corrupt_group_0"].shape[0] == 1
            assert payload["dest_grad_group_0"].shape[0] == 1
            assert payload["source_grad_group_0"].shape[0] == 1
            assert payload["dest_clean_group_0"].shape[0] == 1
            assert payload["dest_corrupt_group_0"].shape[0] == 1
        assert all(value.device.type == "cpu" for value in payload.values())
        return original_group(raw_graph, payload)

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank._move_tensor_dict",
        _record_move,
    )
    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank.load_grouped_edge_dynamic_payload",
        _record_group,
    )

    support_episode = store.load_support_episode(
        LineGraphSplit.TEST,
        alignment_spec=_raw_alignment_spec(),
        support_example_limit=1,
    )

    assert isinstance(support_episode.support, RawPromptPool)
    assert support_episode.support.num_examples == 1
    assert grouped_example_counts[-1] == 1
    assert moved_example_counts == []
    assert all(
        payload_group.dest_grad.device.type == "cpu"
        for payload_group in support_episode.support.group_payloads
    )


def test_feature_bank_case_store_rejects_support_example_limit_too_large(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    with pytest.raises(ValueError, match="support_example_limit exceeds"):
        store.load_support_episode(
            LineGraphSplit.TEST,
            alignment_spec=_raw_alignment_spec(),
            support_example_limit=3,
        )


def test_feature_bank_case_store_loads_interpbench_sampled_eval_episode_on_demand(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    calls: list[tuple[str, int, int, str]] = []

    def _fake_eval_payload(
        case_id,
        *,
        raw_graph,
        example_count,
        batch_size,
        pool,
        device="cpu",
    ):
        del raw_graph
        del device
        calls.append((case_id, example_count, batch_size, pool.value))
        return _prompt_payload(batch_size=2, clean_offset=9.0)

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank._materialize_interpbench_eval_payload",
        _fake_eval_payload,
    )

    support_episode = store.load_support_episode(
        LineGraphSplit.VAL,
        alignment_spec=_raw_alignment_spec(),
        interpbench_eval_example_count=3,
        support_materialize_batch_size=5,
    )

    assert isinstance(support_episode.support, RawPromptPool)
    assert support_episode.support.pool is FeatureBankPool.VAL_SUPPORT
    assert support_episode.support.num_examples == 2
    assert torch.equal(
        support_episode.support.clean_inputs,
        _prompt_payload(batch_size=2, clean_offset=9.0)["clean_inputs"],
    )
    assert calls == [("demo", 3, 5, "val_support")]


def test_feature_bank_case_store_rejects_removed_full_support_flag(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)

    with pytest.raises(ValueError, match="full_support=True has been removed"):
        store.load_support_episode(
            LineGraphSplit.VAL,
            alignment_spec=_raw_alignment_spec(),
            full_support=True,
        )


def test_feature_attention_sampled_eval_caches_cpu_payload_after_active_device_materialization(
    tmp_path,
    monkeypatch,
):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    materialize_devices: list[str] = []

    def _fake_eval_payload(
        case_id,
        *,
        raw_graph,
        example_count,
        batch_size,
        pool,
        device="cpu",
    ):
        del case_id
        del raw_graph
        del example_count
        del batch_size
        del pool
        materialize_devices.append(str(device))
        return _prompt_payload(batch_size=2, clean_offset=9.0)

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank._materialize_interpbench_eval_payload",
        _fake_eval_payload,
    )

    alignment_spec = FeatureAttentionAlignmentSpec(
        input_dim=12,
        feature_creation=FEATURE_CREATION_RAW,
        role_dim=2,
        role_slot_count=6,
    )
    first_pool = store.load_interpbench_eval_support_pool(
        LineGraphSplit.VAL,
        alignment_spec=alignment_spec,
        example_count=3,
        support_materialize_batch_size=5,
        device="meta",
    )
    second_pool = store.load_interpbench_eval_support_pool(
        LineGraphSplit.VAL,
        alignment_spec=alignment_spec,
        example_count=3,
        support_materialize_batch_size=5,
        device="meta",
    )

    assert isinstance(first_pool, RawPromptPool)
    assert isinstance(second_pool, RawPromptPool)
    assert first_pool is not second_pool
    assert first_pool.line_graph is not second_pool.line_graph
    assert materialize_devices == ["meta"]
    assert store._raw_prompt_pool_cache == {}
    assert len(store._dynamic_prompt_pool_cache) == 1
    assert all(
        tensor.device.type == "cpu"
        for payload in store._dynamic_prompt_pool_cache.values()
        for tensor in payload.values()
    )
    assert first_pool.clean_inputs.device.type == "meta"
    assert second_pool.clean_inputs.device.type == "meta"
    assert first_pool.group_payloads[0].dest_grad.device.type == "cpu"
    assert second_pool.group_payloads[0].dest_grad.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_neuron_sampled_eval_materializes_once_on_cuda_and_caches_cpu_payload(
    tmp_path,
    monkeypatch,
) -> None:
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_neuron_demo_case(layout)
    store = FeatureBankCaseStore(layout, manifest)
    materialize_devices: list[str] = []

    def _fake_eval_payload(
        case_id,
        *,
        raw_graph,
        example_count,
        batch_size,
        pool,
        device="cpu",
    ):
        del case_id, raw_graph, example_count, batch_size, pool
        materialize_devices.append(str(device))
        return _square_prompt_payload(batch_size=2, clean_offset=9.0)

    monkeypatch.setattr(
        "mi.data.line_graph_feature_bank._materialize_interpbench_eval_payload",
        _fake_eval_payload,
    )
    alignment_spec = NeuronFeatureAlignmentSpec(input_dim=3)

    first_pool = store.load_interpbench_eval_support_pool(
        LineGraphSplit.TEST,
        alignment_spec=alignment_spec,
        example_count=3,
        support_materialize_batch_size=5,
        device="cuda",
    )
    second_pool = store.load_interpbench_eval_support_pool(
        LineGraphSplit.TEST,
        alignment_spec=alignment_spec,
        example_count=3,
        support_materialize_batch_size=5,
        device="cuda",
    )

    assert isinstance(first_pool, NeuronPromptPool)
    assert isinstance(second_pool, NeuronPromptPool)
    assert first_pool is not second_pool
    assert first_pool.neuron_graph is not second_pool.neuron_graph
    assert materialize_devices == ["cuda"]
    assert store._neuron_prompt_pool_cache == {}
    assert len(store._dynamic_prompt_pool_cache) == 1
    assert all(
        tensor.device.type == "cpu"
        for payload in store._dynamic_prompt_pool_cache.values()
        for tensor in payload.values()
    )
    assert first_pool.clean_inputs.device.type == "cuda"
    assert second_pool.clean_inputs.device.type == "cuda"
    assert first_pool.neuron_graph.neuron_edge_index.device.type == "cuda"
    assert second_pool.neuron_graph.neuron_edge_index.device.type == "cuda"
    assert first_pool.group_payloads[0].dest_grad.device.type == "cpu"
    assert second_pool.group_payloads[0].dest_grad.device.type == "cpu"


def test_feature_bank_case_store_rejects_prompt_pool_missing_group_tensors(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    broken_path = layout.pool_path("interpbench", "demo", FeatureBankPool.TRAIN_SUPPORT)
    broken_payload = torch.load(broken_path, map_location="cpu", weights_only=True)
    del broken_payload["source_clean_group_0"]
    del broken_payload["source_corrupt_group_0"]
    torch.save(broken_payload, broken_path)
    store = FeatureBankCaseStore(layout, manifest)

    with pytest.raises(ValueError, match="Prompt-pool shard does not satisfy the grouped-edge payload contract"):
        store.load_raw_prompt_pool(FeatureBankPool.TRAIN_SUPPORT)


def test_feature_bank_case_store_reports_missing_pools_for_incomplete_manifest(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    manifest = _build_demo_case(layout)
    incomplete_manifest = FeatureBankCaseManifest(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        feature_version=manifest.feature_version,
        graph=manifest.graph,
        shards=tuple(
            shard
            for shard in manifest.shards
            if shard.pool is not FeatureBankPool.VAL_BEHAVIOR
        ),
        metadata=dict(manifest.metadata),
    )
    write_feature_bank_manifest(layout, incomplete_manifest)
    store = FeatureBankCaseStore(layout, incomplete_manifest)

    try:
        store.load_episode(LineGraphSplit.VAL)
    except RuntimeError as exc:
        assert "missing pools ['val_behavior']" in str(exc)
    else:
        raise AssertionError("Expected incomplete feature bank to raise RuntimeError.")
