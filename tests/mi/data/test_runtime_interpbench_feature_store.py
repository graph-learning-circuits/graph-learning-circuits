from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import mi.data.runtime_interpbench_feature_store as runtime_feature_store
from mi.data.feature_bank import FeatureBankPool
from mi.data.runtime_interpbench_feature_store import (
    RuntimeInterpBenchCaseStore,
    select_runtime_interpbench_case_stores,
    summarize_runtime_interpbench_materialization,
)
from mi.data.line_graph_feature_bank import LineGraphSplit, RawPromptPool
from mi.importance.feature_alignment import FeatureAttentionAlignmentSpec
from mi.importance.modular_pipeline import FEATURE_CREATION_RAW


def test_cpu_runtime_materialization_does_not_flush_cuda_allocator(monkeypatch) -> None:
    empty_cache_calls: list[None] = []
    monkeypatch.setattr(runtime_feature_store.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        runtime_feature_store.torch.cuda,
        "empty_cache",
        lambda: empty_cache_calls.append(None),
    )

    runtime_feature_store._empty_cuda_cache_after_materialization("cpu")

    assert empty_cache_calls == []


def test_cuda_runtime_materialization_may_flush_cuda_allocator(monkeypatch) -> None:
    empty_cache_calls: list[None] = []
    monkeypatch.setattr(runtime_feature_store.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        runtime_feature_store.torch.cuda,
        "empty_cache",
        lambda: empty_cache_calls.append(None),
    )

    runtime_feature_store._empty_cuda_cache_after_materialization("cuda:0")

    assert empty_cache_calls == [None]


def test_runtime_materialization_synchronizes_device_boundaries(
    monkeypatch,
    tmp_path,
) -> None:
    synchronized_devices: list[str] = []
    raw_graph = runtime_feature_store.coerce_raw_graph_artifact(_graph_payload())
    monkeypatch.setattr(runtime_feature_store, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        runtime_feature_store,
        "synchronize_runtime_devices",
        lambda device: synchronized_devices.append(str(device)),
    )
    monkeypatch.setattr(
        runtime_feature_store,
        "_empty_cuda_cache_after_materialization",
        lambda _device: None,
    )
    monkeypatch.setattr(
        RuntimeInterpBenchCaseStore,
        "_load_patch_model_graph",
        lambda _self, _details: (
            object(),
            object(),
            object(),
            raw_graph,
        ),
    )
    store = RuntimeInterpBenchCaseStore(
        "3",
        batch_size=4,
        materialize_device="cuda:0",
    )

    assert store.load_raw_graph() is raw_graph
    assert synchronized_devices == ["cuda:0", "cuda:0"]


def _graph_payload() -> dict[str, object]:
    return {
        "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0], dtype=torch.float32),
        "node_names": ["n0", "n1"],
        "num_nodes": 2,
        "num_edges": 1,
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
        ],
    }


def _prompt_payload(batch_size: int) -> dict[str, torch.Tensor]:
    source_clean = torch.arange(
        batch_size * 1 * 2 * 2,
        dtype=torch.float32,
    ).reshape(batch_size, 1, 2, 2)
    source_corrupt = source_clean + 0.5
    dest_grad = source_clean + 1.0
    return {
        "position_mask": torch.ones(batch_size, 2, dtype=torch.bool),
        "edge_source_state_indices_group_0": torch.tensor([0], dtype=torch.long),
        "edge_dest_state_indices_group_0": torch.tensor([0], dtype=torch.long),
        "source_clean_group_0": source_clean,
        "source_corrupt_group_0": source_corrupt,
        "dest_grad_group_0": dest_grad,
        "source_grad_group_0": source_clean + 1.5,
        "dest_clean_group_0": source_clean + 2.5,
        "dest_corrupt_group_0": source_clean + 3.5,
        "clean_inputs": torch.arange(batch_size * 3, dtype=torch.long).reshape(batch_size, 3),
        "corrupt_inputs": torch.arange(batch_size * 3, dtype=torch.long).reshape(batch_size, 3) + 10,
    }


def _behavior_payload(batch_size: int) -> dict[str, torch.Tensor]:
    return {
        "clean_inputs": torch.arange(batch_size * 3, dtype=torch.long).reshape(batch_size, 3),
        "corrupt_inputs": torch.arange(batch_size * 3, dtype=torch.long).reshape(batch_size, 3) + 10,
        "baseline_outputs": torch.zeros(batch_size, 3, 2),
    }


def test_runtime_interpbench_store_materializes_in_memory(monkeypatch, tmp_path):
    calls: dict[str, int] = {"load_task": 0, "prompt": 0, "behavior": 0}
    synchronized_devices: list[str] = []

    class FakeBuilder:
        def build(self, _patch_model, *, ground_truth_edges):
            return SimpleNamespace(
                idx_to_edge={},
                data=SimpleNamespace(edge_index=torch.tensor([[0], [1]], dtype=torch.long)),
                num_nodes=2,
                num_edges=1,
                node_names=["n0", "n1"],
                get_ground_truth_mask=lambda: torch.tensor([1.0]),
            )

    class FakeBenchmarkCase:
        def is_categorical(self) -> bool:
            return True

    fake_pool_objects = {
        FeatureBankPool.TRAIN_SUPPORT: SimpleNamespace(name="train_support"),
        FeatureBankPool.TRAIN_QUERY: SimpleNamespace(name="train_query"),
        FeatureBankPool.VAL_SUPPORT: SimpleNamespace(name="val_support"),
        FeatureBankPool.VAL_QUERY: SimpleNamespace(name="val_query"),
        FeatureBankPool.TRAIN_BEHAVIOR: SimpleNamespace(name="train_behavior"),
        FeatureBankPool.VAL_BEHAVIOR: SimpleNamespace(name="val_behavior"),
    }

    def fake_load_task(case_id: str, *, device: str):
        calls["load_task"] += 1
        return SimpleNamespace(case_id=case_id, device=device)

    def fake_materialize_prompt_pool(prompt_pool, **kwargs):
        calls["prompt"] += 1
        del kwargs
        return _prompt_payload(2 if prompt_pool.name == "train_support" else 1)

    def fake_materialize_behavior_pool(behavior_pool, **kwargs):
        calls["behavior"] += 1
        del behavior_pool, kwargs
        return _behavior_payload(1)

    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.load_interpbench_task",
        fake_load_task,
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.build_interpbench_training_label_graph",
        lambda task, *, device: (SimpleNamespace(zero_grad=lambda **_kwargs: None), {"edge"}),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.CircuitGraphBuilder",
        lambda: FakeBuilder(),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.build_autocircuit_raw_graph_payload",
        lambda **_kwargs: _graph_payload(),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.build_interpbench_requested_pools",
        lambda *_args, pools, **_kwargs: SimpleNamespace(
            case_name="demo",
            benchmark_case=FakeBenchmarkCase(),
            pools={FeatureBankPool(pool): fake_pool_objects[FeatureBankPool(pool)] for pool in pools},
        ),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.describe_interpbench_behavior_metric",
        lambda *_args, **_kwargs: "accuracy",
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.materialize_prompt_pool_payload",
        fake_materialize_prompt_pool,
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.materialize_behavior_pool_payload",
        fake_materialize_behavior_pool,
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.get_data_dir",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        runtime_feature_store,
        "synchronize_runtime_devices",
        lambda device: synchronized_devices.append(str(device)),
    )

    store = RuntimeInterpBenchCaseStore(
        "3",
        batch_size=4,
        materialize_device="cpu",
    )

    payload = store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT)
    raw_graph = store.load_raw_graph()
    episode = store.load_support_episode(
        LineGraphSplit.TRAIN,
        alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation=FEATURE_CREATION_RAW,
            role_dim=2,
            role_slot_count=6,
        ),
        support_example_limit=1,
    )

    assert calls == {"load_task": 1, "prompt": 1, "behavior": 0}
    assert raw_graph.num_edges == 1
    assert payload["clean_inputs"].shape[0] == 2
    assert isinstance(episode.support, RawPromptPool)
    assert episode.support.num_examples == 1
    assert store.layout.root == tmp_path / "runtime_feature_store"
    timing = store.runtime_materialization_timing()
    assert timing["schema_version"] == 1
    assert timing["metadata"]["materialization_count"] == 1
    assert timing["metadata"]["cache_hit_count"] >= 2
    summary = summarize_runtime_interpbench_materialization([store])
    assert summary["total_s"] == timing["total_s"]
    assert summary["metadata"]["case_count"] == 1
    assert summary["metadata"]["materialized_case_count"] == 1
    assert synchronized_devices == ["cpu", "cpu"]

    behavior = store.load_pool_payload(FeatureBankPool.TRAIN_BEHAVIOR)

    assert behavior["clean_inputs"].shape[0] == 1
    assert calls == {"load_task": 2, "prompt": 1, "behavior": 1}
    assert synchronized_devices == ["cpu", "cpu", "cpu", "cpu"]


def test_uncacheable_runtime_pool_payload_is_not_retained(monkeypatch, tmp_path):
    calls: dict[str, int] = {"prompt": 0}

    class FakeBenchmarkCase:
        def is_categorical(self) -> bool:
            return True

    raw_graph = runtime_feature_store.coerce_raw_graph_artifact(_graph_payload())

    monkeypatch.setattr(
        RuntimeInterpBenchCaseStore,
        "_load_patch_model_graph",
        lambda self, details: (
            SimpleNamespace(case_id=self.manifest.case_id),
            SimpleNamespace(zero_grad=lambda **_kwargs: None),
            SimpleNamespace(),
            raw_graph,
        ),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.build_interpbench_requested_pools",
        lambda *_args, pools, **_kwargs: SimpleNamespace(
            case_name="demo",
            benchmark_case=FakeBenchmarkCase(),
            pools={
                FeatureBankPool(pool): SimpleNamespace(name=FeatureBankPool(pool).value)
                for pool in pools
            },
        ),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.describe_interpbench_behavior_metric",
        lambda *_args, **_kwargs: "accuracy",
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.AutoCircuitComponentFeatureExtractor",
        lambda **_kwargs: object(),
    )

    def fake_materialize_prompt_pool(*_args, **_kwargs):
        calls["prompt"] += 1
        return _prompt_payload(2)

    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.materialize_prompt_pool_payload",
        fake_materialize_prompt_pool,
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.get_data_dir",
        lambda: tmp_path,
    )

    store = RuntimeInterpBenchCaseStore(
        "3",
        batch_size=4,
        materialize_device="cpu",
    )

    first = store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT, cacheable=False)
    second = store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT, cacheable=False)

    assert first["clean_inputs"].shape == second["clean_inputs"].shape
    assert FeatureBankPool.TRAIN_SUPPORT not in store._runtime_pool_payloads
    assert calls == {"prompt": 2}

    store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT, cacheable=True)
    store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT, cacheable=True)

    assert FeatureBankPool.TRAIN_SUPPORT in store._runtime_pool_payloads
    assert calls == {"prompt": 3}

    store.load_pool_payload(FeatureBankPool.TRAIN_SUPPORT, cacheable=False)

    assert FeatureBankPool.TRAIN_SUPPORT in store._runtime_pool_payloads
    assert calls == {"prompt": 4}
    timing = store.runtime_materialization_timing()
    assert timing["metadata"]["materialization_count"] == 4
    assert timing["metadata"]["cache_hit_count"] == 1


def test_runtime_interpbench_load_raw_graph_does_not_build_fixed_prompt_pools(
    monkeypatch,
    tmp_path,
):
    calls: dict[str, int] = {"load_task": 0, "prompt_pools": 0}

    class FakeBuilder:
        def build(self, _patch_model, *, ground_truth_edges):
            del ground_truth_edges
            return SimpleNamespace(
                idx_to_edge={},
                data=SimpleNamespace(edge_index=torch.tensor([[0], [1]], dtype=torch.long)),
                num_nodes=2,
                num_edges=1,
                node_names=["n0", "n1"],
                get_ground_truth_mask=lambda: torch.tensor([1.0]),
            )

    def fake_load_task(case_id: str, *, device: str):
        calls["load_task"] += 1
        return SimpleNamespace(case_id=case_id, device=device)

    def fail_fixed_prompt_pool_materialization(*_args, **_kwargs):
        calls["prompt_pools"] += 1
        raise AssertionError("load_raw_graph must not build fixed prompt pools")

    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.load_interpbench_task",
        fake_load_task,
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.build_interpbench_training_label_graph",
        lambda task, *, device: (SimpleNamespace(zero_grad=lambda **_kwargs: None), {"edge"}),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.CircuitGraphBuilder",
        lambda: FakeBuilder(),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.build_autocircuit_raw_graph_payload",
        lambda **_kwargs: _graph_payload(),
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.build_interpbench_requested_pools",
        fail_fixed_prompt_pool_materialization,
    )
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.get_data_dir",
        lambda: tmp_path,
    )

    store = RuntimeInterpBenchCaseStore(
        "3",
        batch_size=4,
        materialize_device="cpu",
    )

    raw_graph = store.load_raw_graph()

    assert raw_graph.num_edges == 1
    assert calls == {"load_task": 1, "prompt_pools": 0}


def test_select_runtime_interpbench_case_stores_respects_support_sizes(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.get_data_dir",
        lambda: tmp_path,
    )

    stores = select_runtime_interpbench_case_stores(
        ["3"],
        batch_size=4,
        materialize_device="cpu",
        train_support_size=4,
        val_support_size=5,
    )

    store = stores["3"]
    assert store.manifest.metadata["train_support_size"] == 4
    assert store.manifest.metadata["val_support_size"] == 5
    assert store.manifest.metadata["train_query_size"] == 1
    assert store.manifest.metadata["val_query_size"] == 1
    assert store.manifest.shards[0].example_count == 4
    assert store.layout.root == tmp_path / "runtime_feature_store"


def test_removed_full_support_episode_flag_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "mi.data.runtime_interpbench_feature_store.get_data_dir",
        lambda: tmp_path,
    )
    store = RuntimeInterpBenchCaseStore(
        "3",
        batch_size=4,
        materialize_device="cpu",
    )

    with pytest.raises(ValueError, match="full_support=True has been removed"):
        store.load_support_episode(
            LineGraphSplit.VAL,
            full_support=True,
            support_example_limit=1,
        )
