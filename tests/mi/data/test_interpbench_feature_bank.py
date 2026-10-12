from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mi.data.feature_bank import (
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    FeatureBankLayout,
    FeatureBankPool,
    load_feature_bank_manifest,
)
from mi.data.interpbench_case_adapter import (
    InterpBenchBehaviorPool,
    InterpBenchPromptPool,
)
from mi.data.interpbench_feature_bank import (
    _validate_rebuilt_raw_graph_matches_cached,
    build_autocircuit_raw_graph_payload,
    materialize_behavior_pool_payload,
    materialize_interpbench_case_feature_bank,
    materialize_prompt_pool_payload,
)
from mi.graphs.edge_payload import (
    grouped_edge_payload_keys,
    grouped_edge_position_mask_key,
)
from mi.graphs.raw_graph_artifact import coerce_raw_graph_artifact


def test_materialize_prompt_pool_payload_concatenates_batches():
    prompt_pool = InterpBenchPromptPool(
        clean_inputs=torch.arange(12).reshape(3, 4),
        corrupt_inputs=torch.arange(12, 24).reshape(3, 4),
        answers=torch.zeros(3, 1),
        wrong_answers=torch.ones(3, 1),
        prompt_dataloader=[
            SimpleNamespace(batch_id=0),
            SimpleNamespace(batch_id=1),
        ],
    )

    class FakeExtractor:
        patch_model = SimpleNamespace(wrapped_model=SimpleNamespace())

        def extract_batch(self, batch):
            size = 2 if batch.batch_id == 0 else 1
            clean_node = torch.full((size, 2, 3), float(batch.batch_id + 1))
            corrupt_node = torch.full((size, 2, 3), float(batch.batch_id + 2))
            grad_node = torch.full((size, 2, 2), float(batch.batch_id + 3))
            from mi.graphs.component_space_features import (
                ComponentEdgeFeatures,
                DenseComponentNodeState,
            )

            return ComponentEdgeFeatures(
                clean_by_node=[DenseComponentNodeState(clean_node), None],
                corrupt_by_node=[DenseComponentNodeState(corrupt_node), None],
                grad_by_node=[None, DenseComponentNodeState(grad_node)],
                position_mask=torch.ones(size, 2, dtype=torch.long),
            )

    raw_graph_payload = {
        "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0]),
        "node_names": ["src", "dst"],
        "num_nodes": 2,
        "num_edges": 1,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "src",
                "dst_name": "dst",
                "src_module_name": "src",
                "dst_module_name": "dst",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.randn(3, 2),
                "read_matrix": torch.randn(2, 2),
            }
        ],
    }

    payload = materialize_prompt_pool_payload(
        prompt_pool,
        pool=FeatureBankPool.TRAIN_SUPPORT,
        extractor=FakeExtractor(),
        raw_graph_payload=raw_graph_payload,
    )

    assert payload["position_mask"].shape == (3, 2)
    assert payload["source_clean_group_0"].shape == (3, 1, 2, 3)
    assert payload["source_corrupt_group_0"].shape == (3, 1, 2, 3)
    assert payload["dest_grad_group_0"].shape == (3, 1, 2, 2)
    assert torch.equal(
        payload["source_clean_group_0"][:, 0, 0, :],
        torch.tensor(
            [
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [2.0, 2.0, 2.0],
            ]
        ),
    )
    assert torch.equal(payload["clean_inputs"], prompt_pool.clean_inputs)
    assert torch.equal(payload["corrupt_inputs"], prompt_pool.corrupt_inputs)


def test_materialize_prompt_pool_payload_requires_complete_roles_when_requested():
    prompt_pool = InterpBenchPromptPool(
        clean_inputs=torch.arange(4).reshape(1, 4),
        corrupt_inputs=torch.arange(4, 8).reshape(1, 4),
        answers=torch.zeros(1, 1),
        wrong_answers=torch.ones(1, 1),
        prompt_dataloader=[SimpleNamespace(size=1)],
    )

    class FakeExtractor:
        patch_model = SimpleNamespace(wrapped_model=SimpleNamespace())

        def extract_batch(self, batch):
            from mi.graphs.component_space_features import (
                ComponentEdgeFeatures,
                DenseComponentNodeState,
            )

            return ComponentEdgeFeatures(
                clean_by_node=[
                    DenseComponentNodeState(torch.full((batch.size, 2, 3), 1.0)),
                    None,
                ],
                corrupt_by_node=[
                    DenseComponentNodeState(torch.full((batch.size, 2, 3), 2.0)),
                    None,
                ],
                grad_by_node=[
                    None,
                    DenseComponentNodeState(torch.full((batch.size, 2, 2), 3.0)),
                ],
                position_mask=torch.ones(batch.size, 2, dtype=torch.bool),
            )

    raw_graph_payload = {
        "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0]),
        "node_names": ["src", "dst"],
        "num_nodes": 2,
        "num_edges": 1,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "src",
                "dst_name": "dst",
                "src_module_name": "src",
                "dst_module_name": "dst",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.randn(3, 2),
                "read_matrix": torch.randn(2, 2),
            }
        ],
    }

    with pytest.raises(ValueError, match="missing grouped tensors"):
        materialize_prompt_pool_payload(
            prompt_pool,
            pool=FeatureBankPool.TRAIN_SUPPORT,
            extractor=FakeExtractor(),
            raw_graph_payload=raw_graph_payload,
            require_complete_component_roles=True,
        )


def test_validate_rebuilt_raw_graph_matches_cached_rejects_stale_graph():
    cached = coerce_raw_graph_artifact(
        {
            "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
            "ground_truth_mask": torch.tensor([1.0]),
            "node_names": ["src", "dst"],
            "num_nodes": 2,
            "num_edges": 1,
            "edge_records": [
                {
                    "edge_idx": 0,
                    "src_idx": 0,
                    "dst_idx": 1,
                    "src_name": "src",
                    "dst_name": "dst",
                    "src_module_name": "src",
                    "dst_module_name": "dst",
                    "src_head_idx": None,
                    "dst_head_idx": None,
                    "write_matrix": torch.eye(2),
                    "read_matrix": torch.eye(2),
                }
            ],
        }
    )
    rebuilt = {
        "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([0.0]),
        "node_names": ["src", "dst"],
        "num_nodes": 2,
        "num_edges": 1,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "src",
                "dst_name": "dst",
                "src_module_name": "src",
                "dst_module_name": "dst",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.eye(2),
                "read_matrix": torch.eye(2),
            }
        ],
    }

    with pytest.raises(
        ValueError, match="does not match the graph in the feature bank"
    ):
        _validate_rebuilt_raw_graph_matches_cached(
            case_id="demo",
            expected_raw_graph=cached,
            rebuilt_raw_graph_payload=rebuilt,
        )


def test_materialize_prompt_pool_payload_is_batch_partition_invariant():
    clean_inputs = torch.arange(16).reshape(4, 4)
    corrupt_inputs = torch.arange(16, 32).reshape(4, 4)

    def _prompt_pool(batch_partitions: list[list[int]]) -> InterpBenchPromptPool:
        return InterpBenchPromptPool(
            clean_inputs=clean_inputs,
            corrupt_inputs=corrupt_inputs,
            answers=torch.zeros(4, 1),
            wrong_answers=torch.ones(4, 1),
            prompt_dataloader=[
                SimpleNamespace(
                    example_indices=torch.tensor(indices, dtype=torch.long),
                )
                for indices in batch_partitions
            ],
        )

    class FakeExtractor:
        patch_model = SimpleNamespace(wrapped_model=SimpleNamespace())

        def extract_batch(self, batch):
            indices = batch.example_indices.to(torch.float32)
            batch_size = int(indices.shape[0])
            index_values = indices.reshape(batch_size, 1, 1)
            clean_node = index_values + torch.tensor(
                [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
                dtype=torch.float32,
            )
            corrupt_node = clean_node + 10.0
            grad_node = index_values + torch.tensor(
                [[[0.5, 1.5], [2.5, 3.5]]],
                dtype=torch.float32,
            )
            from mi.graphs.component_space_features import (
                ComponentEdgeFeatures,
                DenseComponentNodeState,
            )

            return ComponentEdgeFeatures(
                clean_by_node=[DenseComponentNodeState(clean_node), None],
                corrupt_by_node=[DenseComponentNodeState(corrupt_node), None],
                grad_by_node=[None, DenseComponentNodeState(grad_node)],
                position_mask=torch.ones(batch_size, 2, dtype=torch.long),
            )

    raw_graph_payload = {
        "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0]),
        "node_names": ["src", "dst"],
        "num_nodes": 2,
        "num_edges": 1,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "src",
                "dst_name": "dst",
                "src_module_name": "src",
                "dst_module_name": "dst",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.randn(3, 2),
                "read_matrix": torch.randn(2, 2),
            }
        ],
    }

    payload_two_two = materialize_prompt_pool_payload(
        _prompt_pool([[0, 1], [2, 3]]),
        pool=FeatureBankPool.TRAIN_SUPPORT,
        extractor=FakeExtractor(),
        raw_graph_payload=raw_graph_payload,
    )
    payload_three_one = materialize_prompt_pool_payload(
        _prompt_pool([[0, 1, 2], [3]]),
        pool=FeatureBankPool.TRAIN_SUPPORT,
        extractor=FakeExtractor(),
        raw_graph_payload=raw_graph_payload,
    )
    payload_shuffled = materialize_prompt_pool_payload(
        _prompt_pool([[2, 0], [3, 1]]),
        pool=FeatureBankPool.TRAIN_SUPPORT,
        extractor=FakeExtractor(),
        raw_graph_payload=raw_graph_payload,
    )

    assert set(payload_two_two) == set(payload_three_one)
    for key in payload_two_two:
        assert torch.equal(payload_two_two[key], payload_three_one[key]), key
        assert torch.equal(payload_two_two[key], payload_shuffled[key]), key


def test_materialize_behavior_pool_payload_keeps_baseline_outputs():
    behavior_pool = InterpBenchBehaviorPool(
        clean_inputs=torch.arange(8).reshape(2, 4),
        corrupt_inputs=torch.arange(8, 16).reshape(2, 4),
        baseline_outputs=torch.randn(2, 4, 3),
        dataloader=[],
    )

    payload = materialize_behavior_pool_payload(
        behavior_pool,
        pool=FeatureBankPool.VAL_BEHAVIOR,
    )

    assert torch.equal(payload["clean_inputs"], behavior_pool.clean_inputs)
    assert torch.equal(payload["corrupt_inputs"], behavior_pool.corrupt_inputs)
    assert torch.equal(payload["baseline_outputs"], behavior_pool.baseline_outputs)


def test_materialize_prompt_pool_payload_keeps_static_group_metadata_unbatched(
    monkeypatch,
):
    prompt_pool = InterpBenchPromptPool(
        clean_inputs=torch.arange(12).reshape(3, 4),
        corrupt_inputs=torch.arange(12, 24).reshape(3, 4),
        answers=torch.zeros(3, 1),
        wrong_answers=torch.ones(3, 1),
        prompt_dataloader=[
            SimpleNamespace(batch_id=0, size=2),
            SimpleNamespace(batch_id=1, size=1),
        ],
    )
    keys = grouped_edge_payload_keys(0)

    class FakeExtractor:
        patch_model = SimpleNamespace(wrapped_model=SimpleNamespace())

        def extract_batch(self, batch):
            return SimpleNamespace(
                position_mask=torch.ones(batch.size, 4, dtype=torch.bool),
            )

    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.coerce_raw_graph_artifact",
        lambda payload: payload,
    )

    def _fake_build_grouped_edge_dynamic_payload(_raw_graph, batch_features):
        batch_size = int(batch_features.position_mask.shape[0])
        return {
            grouped_edge_position_mask_key(): torch.ones(
                batch_size, 4, dtype=torch.bool
            ),
            keys["edge_source_state_indices"]: torch.tensor(
                [0, 1, 0, 1], dtype=torch.long
            ),
            keys["edge_dest_state_indices"]: torch.tensor(
                [0, 0, 1, 1], dtype=torch.long
            ),
            keys["source_clean_token_ids"]: torch.arange(
                batch_size * 4, dtype=torch.long
            ).reshape(batch_size, 4),
            keys["source_corrupt_token_ids"]: torch.arange(
                batch_size * 4, batch_size * 8, dtype=torch.long
            ).reshape(batch_size, 4),
            keys["source_vocab_size"]: torch.tensor(17, dtype=torch.long),
            keys["source_pos_size"]: torch.tensor(4, dtype=torch.long),
            keys["dest_grad"]: torch.ones(batch_size, 1, 4, 3, dtype=torch.float32),
        }

    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.build_grouped_edge_dynamic_payload",
        _fake_build_grouped_edge_dynamic_payload,
    )

    payload = materialize_prompt_pool_payload(
        prompt_pool,
        pool=FeatureBankPool.TRAIN_SUPPORT,
        extractor=FakeExtractor(),
        raw_graph_payload={"num_nodes": 2, "num_edges": 4, "edge_records": []},
    )

    assert payload[grouped_edge_position_mask_key()].shape == (3, 4)
    assert payload[keys["source_clean_token_ids"]].shape == (3, 4)
    assert payload[keys["dest_grad"]].shape == (3, 1, 4, 3)
    assert payload[keys["edge_source_state_indices"]].shape == (4,)
    assert payload[keys["edge_dest_state_indices"]].shape == (4,)
    assert payload[keys["source_vocab_size"]].shape == ()
    assert payload[keys["source_pos_size"]].shape == ()


def test_prompt_pool_dataloader_clamps_batch_size_to_pool_size():
    from mi.data.interpbench_case_adapter import _build_prompt_pool

    pool = _build_prompt_pool(
        clean_inputs=torch.arange(4).reshape(1, 4),
        corrupt_inputs=torch.arange(4, 8).reshape(1, 4),
        answers=torch.zeros(1, 1),
        wrong_answers=torch.ones(1, 1),
        batch_size=8,
    )

    batches = list(pool.prompt_dataloader)

    assert pool.prompt_dataloader.batch_size == 1
    assert len(batches) == 1
    assert batches[0].clean.shape[0] == 1


def test_build_autocircuit_raw_graph_payload_keeps_exact_operator_factors(monkeypatch):
    src = SimpleNamespace(
        module_name="blocks.0.attn.hook_result", head_idx=1, name="A0.1"
    )
    dst = SimpleNamespace(
        module_name="blocks.1.hook_q_input", head_idx=1, name="A1.1.Q"
    )
    edge = SimpleNamespace(src=src, dest=dst, seq_idx=3)
    graph_data = SimpleNamespace(
        idx_to_edge={0: edge},
        node_to_idx={
            (src.module_name, src.head_idx): 2,
            (dst.module_name, dst.head_idx): 5,
        },
        data=SimpleNamespace(edge_index=torch.tensor([[2], [5]], dtype=torch.long)),
        node_names=["input", "a0.h0", "a0.h1", "a1.h0.q", "a1.h0.k", "a1.h1.q"],
        num_nodes=6,
        num_edges=1,
        get_ground_truth_mask=lambda: torch.tensor([1.0]),
    )
    monkeypatch.setattr(
        "mi.graphs.operator_features.resolve_auto_write_matrix",
        lambda model, node: torch.arange(6, dtype=torch.float32).reshape(2, 3),
    )
    monkeypatch.setattr(
        "mi.graphs.operator_features.resolve_auto_read_matrix",
        lambda model, node: torch.arange(12, dtype=torch.float32).reshape(3, 4),
    )

    payload = build_autocircuit_raw_graph_payload(
        patch_model=SimpleNamespace(),
        graph_data=graph_data,
    )

    assert torch.equal(
        payload["edge_index"], torch.tensor([[2], [5]], dtype=torch.long)
    )
    assert torch.equal(payload["ground_truth_mask"], torch.tensor([1.0]))
    assert payload["edge_records"][0]["src_idx"] == 2
    assert payload["edge_records"][0]["dst_idx"] == 5
    assert payload["edge_records"][0]["seq_idx"] == 3
    assert payload["edge_records"][0]["write_matrix"].shape == (2, 3)
    assert payload["edge_records"][0]["read_matrix"].shape == (3, 4)


def test_materialize_interpbench_case_feature_bank_writes_manifest_and_shards(
    tmp_path, monkeypatch
):
    class FakeExtractor:
        patch_model = SimpleNamespace(wrapped_model=SimpleNamespace())

        def extract_batch(self, batch):
            from mi.graphs.component_space_features import (
                ComponentEdgeFeatures,
                DenseComponentNodeState,
            )

            return ComponentEdgeFeatures(
                clean_by_node=[
                    DenseComponentNodeState(torch.full((batch.size, 2, 3), 1.0)),
                    DenseComponentNodeState(torch.full((batch.size, 2, 2), 4.0)),
                ],
                corrupt_by_node=[
                    DenseComponentNodeState(torch.full((batch.size, 2, 3), 2.0)),
                    DenseComponentNodeState(torch.full((batch.size, 2, 2), 5.0)),
                ],
                grad_by_node=[
                    DenseComponentNodeState(torch.full((batch.size, 2, 3), 6.0)),
                    DenseComponentNodeState(torch.full((batch.size, 2, 2), 3.0)),
                ],
                position_mask=torch.ones(batch.size, 2, dtype=torch.long),
            )

    def make_prompt_pool(num_examples: int) -> InterpBenchPromptPool:
        return InterpBenchPromptPool(
            clean_inputs=torch.arange(num_examples * 4).reshape(num_examples, 4),
            corrupt_inputs=torch.arange(num_examples * 4, num_examples * 8).reshape(
                num_examples, 4
            ),
            answers=torch.zeros(num_examples, 1),
            wrong_answers=torch.ones(num_examples, 1),
            prompt_dataloader=[SimpleNamespace(size=num_examples)],
        )

    fake_pools = SimpleNamespace(
        case_name="sort",
        benchmark_case=SimpleNamespace(is_categorical=lambda: True),
        train_support=make_prompt_pool(1),
        train_query=make_prompt_pool(2),
        val_support=make_prompt_pool(1),
        val_query=make_prompt_pool(2),
        train_behavior=InterpBenchBehaviorPool(
            clean_inputs=torch.zeros(2, 4),
            corrupt_inputs=torch.ones(2, 4),
            baseline_outputs=torch.randn(2, 4, 5),
            dataloader=[],
        ),
        val_behavior=InterpBenchBehaviorPool(
            clean_inputs=torch.zeros(2, 4),
            corrupt_inputs=torch.ones(2, 4),
            baseline_outputs=torch.randn(2, 4, 5),
            dataloader=[],
        ),
    )
    fake_graph_data = SimpleNamespace(num_nodes=2, num_edges=1)

    class FakeBuilder:
        def build(self, patch_model, ground_truth_edges=None):
            del patch_model, ground_truth_edges
            return fake_graph_data

    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.load_interpbench_task",
        lambda case_id, device: SimpleNamespace(
            case_id=case_id, model=SimpleNamespace()
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.build_interpbench_training_label_graph",
        lambda task, device: (
            SimpleNamespace(wrapped_model=SimpleNamespace()),
            {"edge"},
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.CircuitGraphBuilder", FakeBuilder
    )
    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.build_interpbench_example_pools",
        lambda *args, **kwargs: fake_pools,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.describe_interpbench_behavior_metric",
        lambda case_name, is_categorical: "kl",
    )
    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.AutoCircuitComponentFeatureExtractor",
        lambda **kwargs: FakeExtractor(),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.build_autocircuit_raw_graph_payload",
        lambda **kwargs: {
            "edge_index": torch.tensor([[0], [1]]),
            "ground_truth_mask": torch.tensor([1.0]),
            "node_names": ["src", "dst"],
            "num_nodes": 2,
            "num_edges": 1,
            "edge_records": [
                {
                    "edge_idx": 0,
                    "src_idx": 0,
                    "dst_idx": 1,
                    "src_name": "src",
                    "dst_name": "dst",
                    "src_module_name": "src",
                    "dst_module_name": "dst",
                    "src_head_idx": None,
                    "dst_head_idx": None,
                    "write_matrix": torch.randn(3, 2),
                    "read_matrix": torch.randn(2, 2),
                }
            ],
        },
    )

    layout = FeatureBankLayout(tmp_path)
    manifest = materialize_interpbench_case_feature_bank(
        "42",
        layout=layout,
        batch_size=2,
        train_query_size=2,
        val_query_size=2,
        train_support_size=1,
        val_support_size=1,
    )

    loaded = load_feature_bank_manifest(layout, "interpbench", "42")

    assert manifest == loaded
    assert loaded.metadata["case_name"] == "sort"
    assert loaded.metadata["metric_name"] == "kl"
    assert (
        loaded.metadata["dynamic_payload_format"]
        == GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
    )
    assert loaded.metadata["gradient_family"] == "single_point"
    assert loaded.metadata["representation_kind"] == "raw_component"
    assert loaded.metadata["support_structure"] == "explicit"
    assert loaded.metadata["position_axis_kind"] == "explicit_masked"
    assert loaded.metadata["input_boundary_kind"] == "token_position_coefficients"
    assert loaded.metadata["path_axis_kind"] == "singleton"
    assert loaded.metadata["path_schedule_kind"] == "single_point"
    assert loaded.metadata["path_schedule_steps"] == 1
    assert (
        loaded.metadata["ground_truth_provenance"]
        == "official_interpbench_get_gt_circuit"
    )
    assert (
        loaded.metadata["ground_truth_format"]
        == "official_promoted_labels_duplicated_to_raw_constituents"
    )
    assert (
        loaded.metadata["ground_truth_reference"]
        == "circuits_benchmark.utils.iit._acdc_utils.get_gt_circuit"
    )
    assert (
        loaded.metadata["ground_truth_evaluation"] == "interpbench_promoted_head_auroc"
    )
    assert (
        loaded.metadata["officially_dropped_raw_edges"] == "excluded_from_supervision"
    )
    assert loaded.shard_for(FeatureBankPool.TRAIN_QUERY).example_count == 2
    assert (tmp_path / "interpbench" / "42" / "graph.pt").exists()
    assert (tmp_path / "interpbench" / "42" / "train_support.pt").exists()
    train_support_payload = torch.load(
        tmp_path / "interpbench" / "42" / "train_support.pt",
        weights_only=True,
    )
    assert train_support_payload["position_mask"].shape == (1, 2)
    assert train_support_payload["source_clean_group_0"].shape == (1, 1, 2, 3)
    val_behavior_payload = torch.load(
        tmp_path / "interpbench" / "42" / "val_behavior.pt",
        weights_only=True,
    )
    assert "baseline_outputs" in val_behavior_payload


def test_materialize_interpbench_case_feature_bank_rejects_retired_version_before_writes(
    tmp_path,
    monkeypatch,
):
    def fail_load(*args, **kwargs):
        raise AssertionError(
            "Unsupported feature versions must fail before the case loads."
        )

    monkeypatch.setattr(
        "mi.data.interpbench_feature_bank.load_interpbench_task", fail_load
    )

    layout = FeatureBankLayout(tmp_path)
    with pytest.raises(ValueError, match="Unsupported feature_version"):
        materialize_interpbench_case_feature_bank(
            "42",
            layout=layout,
            batch_size=2,
            feature_version="interpbench_raw_v1",
        )

    assert not (tmp_path / "interpbench").exists()
