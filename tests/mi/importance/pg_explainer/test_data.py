from __future__ import annotations

from types import SimpleNamespace

import torch

from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.pg_explainer import data


def _raw_graph(num_edges: int = 2) -> RawGraphArtifact:
    records = tuple(
        RawGraphEdgeRecord(
            edge_idx=index,
            src_idx=0,
            dst_idx=index + 1,
            src_name="source",
            dst_name=f"dest_{index}",
            src_module_name="source",
            dst_module_name=f"dest_{index}",
            src_head_idx=None,
            dst_head_idx=None,
            write_matrix=torch.eye(1),
            read_matrix=torch.eye(1),
        )
        for index in range(num_edges)
    )
    return RawGraphArtifact(
        edge_index=torch.tensor(
            [[0] * num_edges, list(range(1, num_edges + 1))],
            dtype=torch.long,
        ),
        ground_truth_mask=torch.tensor([1.0, 0.0])[:num_edges],
        node_names=("source", *(f"dest_{index}" for index in range(num_edges))),
        edge_records=records,
        num_nodes=num_edges + 1,
        num_edges=num_edges,
    )


def test_load_case_uses_official_sp_request_and_first_1000(monkeypatch):
    patch_model = torch.nn.Linear(2, 2)
    graph_data = SimpleNamespace(num_edges=2)
    full_pool = SimpleNamespace(
        clean_inputs=torch.zeros(1_200, 2, dtype=torch.long),
        corrupt_inputs=torch.ones(1_200, 2, dtype=torch.long),
    )
    optimizer_pool = SimpleNamespace(prompt_dataloader=("batch",))
    calls = {}

    monkeypatch.setattr(data, "load_interpbench_task", lambda case_id, device: "task")
    monkeypatch.setattr(
        data,
        "build_interpbench_training_label_graph",
        lambda task, device: (patch_model, {"edge"}),
    )

    class Builder:
        def build(self, model, ground_truth_edges):
            assert model is patch_model
            assert ground_truth_edges == {"edge"}
            return graph_data

    monkeypatch.setattr(data, "CircuitGraphBuilder", Builder)
    monkeypatch.setattr(
        data,
        "build_autocircuit_raw_graph_payload",
        lambda **kwargs: {"raw_graph": "payload"},
    )
    monkeypatch.setattr(
        data,
        "coerce_raw_graph_artifact",
        lambda payload: _raw_graph(),
    )

    def build_pool(task, **kwargs):
        calls["build"] = kwargs
        return full_pool

    def subset(pool, *, example_indices, batch_size):
        calls["subset"] = (pool, tuple(example_indices), batch_size)
        return optimizer_pool

    monkeypatch.setattr(data, "build_interpbench_eval_prompt_pool", build_pool)
    monkeypatch.setattr(data, "subset_interpbench_prompt_pool", subset)

    case = data.load_interpbench_pg_case("3", device="cpu", batch_size=64)

    assert calls["build"]["example_count"] == 1_200
    assert calls["build"]["clean_seed"] == 42
    assert calls["build"]["corrupt_seed"] == 43
    assert calls["subset"][1] == tuple(range(1_000))
    assert calls["subset"][2] == 64
    assert case.optimizer_pool is optimizer_pool
    assert case.requested_example_count == 1_200
    assert case.returned_example_count == 1_200
    assert case.optimizer_example_count == 1_000
    assert all(not parameter.requires_grad for parameter in patch_model.parameters())


def test_load_case_uses_all_of_a_small_finite_official_population(monkeypatch):
    patch_model = torch.nn.Linear(2, 2)
    graph_data = SimpleNamespace(num_edges=2)
    optimizer_pool = SimpleNamespace(prompt_dataloader=("batch",))
    calls = {}
    monkeypatch.setattr(data, "load_interpbench_task", lambda case_id, device: "task")
    monkeypatch.setattr(
        data,
        "build_interpbench_training_label_graph",
        lambda task, device: (patch_model, set()),
    )
    monkeypatch.setattr(
        data,
        "CircuitGraphBuilder",
        lambda: SimpleNamespace(build=lambda *args, **kwargs: graph_data),
    )
    monkeypatch.setattr(
        data,
        "build_autocircuit_raw_graph_payload",
        lambda **kwargs: {"raw_graph": "payload"},
    )
    monkeypatch.setattr(
        data,
        "coerce_raw_graph_artifact",
        lambda payload: _raw_graph(),
    )
    monkeypatch.setattr(
        data,
        "build_interpbench_eval_prompt_pool",
        lambda *args, **kwargs: SimpleNamespace(
            clean_inputs=torch.zeros(256, 2),
            corrupt_inputs=torch.zeros(256, 2),
        ),
    )

    def subset(pool, *, example_indices, batch_size):
        calls["subset"] = (tuple(example_indices), batch_size)
        return optimizer_pool

    monkeypatch.setattr(data, "subset_interpbench_prompt_pool", subset)
    case = data.load_interpbench_pg_case("3", device="cpu")
    assert calls["subset"] == (tuple(range(256)), 32)
    assert case.returned_example_count == 256
    assert case.optimizer_example_count == 256
    assert case.optimizer_pool is optimizer_pool


def test_static_operator_features_preserve_complete_edge_order():
    graph_data = SimpleNamespace(
        num_edges=3,
        data=SimpleNamespace(
            edge_attr=torch.tensor(
                [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                dtype=torch.float64,
            )
        ),
    )
    features = data.build_edge_features(graph_data)
    assert features.dtype == torch.float32
    assert features.tolist() == [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]


def test_output_slice_is_flattened_to_valid_pg_rows():
    logits = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    flattened = data._flatten_output_logits(
        logits,
        output_slice=(slice(None), slice(1, None)),
    )
    assert flattened.shape == (4, 4)
    assert torch.equal(flattened, logits[:, 1:].reshape(4, 4))


def test_scalar_output_slice_is_retained_for_regression_faithfulness():
    logits = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3, 1)
    flattened = data._flatten_output_logits(
        logits,
        output_slice=(slice(None), slice(1, None)),
    )
    assert flattened.shape == (4, 1)
    assert torch.equal(flattened, logits[:, 1:].reshape(4, 1))
