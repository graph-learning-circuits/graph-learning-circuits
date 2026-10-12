from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mi.evaluation import official_interpbench_prediction as prediction
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
    raw_graph_payload,
)


def _raw_graph() -> RawGraphArtifact:
    record = RawGraphEdgeRecord(
        edge_idx=0,
        src_idx=0,
        dst_idx=1,
        src_name="src",
        dst_name="dst",
        src_module_name="src.module",
        dst_module_name="dst.module",
        src_head_idx=None,
        dst_head_idx=0,
        write_matrix=torch.eye(2),
        read_matrix=torch.eye(2),
    )
    return RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0], dtype=torch.float32),
        node_names=("src", "dst"),
        edge_records=(record,),
        num_nodes=2,
        num_edges=1,
    )


def _store(raw_graph: RawGraphArtifact, *, benchmark: str = "interpbench"):
    return SimpleNamespace(
        manifest=SimpleNamespace(benchmark=benchmark, case_id="3"),
        load_support_episode=lambda *_args, **_kwargs: object(),
        load_raw_graph=lambda: raw_graph,
    )


def _setup(scores: torch.Tensor):
    return SimpleNamespace(
        model=torch.nn.Identity(),
        feature_alignment_spec=None,
        top_k=None,
        graph_connectivity="observed_connectivity",
        support_reduce="mean",
        predict_fn=lambda *_args, **_kwargs: scores,
    )


def test_raw_graph_serialization_round_trips_exactly() -> None:
    graph = _raw_graph()
    restored = coerce_raw_graph_artifact(raw_graph_payload(graph))
    assert raw_graph_artifact_hash(restored) == raw_graph_artifact_hash(graph)


def test_prediction_returns_ordered_raw_edge_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_graph = _raw_graph()
    monkeypatch.setattr(
        prediction,
        "require_line_graph_setup_launch_ready",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        prediction,
        "preflight_support_pool_contracts",
        lambda *_args, **_kwargs: None,
    )

    observed_graph, score_vector = prediction.predict_official_interpbench_score_vector(
        setup=_setup(torch.tensor([0.5])),
        store=_store(raw_graph),
        device="cuda:0",
        eval_example_count=100,
        support_materialize_batch_size=8,
    )

    assert observed_graph is raw_graph
    assert score_vector.case_id == "3"
    assert score_vector.scores.tolist() == [0.5]


def test_prediction_requires_one_cuda_device() -> None:
    with pytest.raises(ValueError, match="requires device cuda:0"):
        prediction.predict_official_interpbench_score_vector(
            setup=_setup(torch.tensor([0.5])),
            store=_store(_raw_graph()),
            device="cpu",
            eval_example_count=100,
            support_materialize_batch_size=8,
        )


def test_prediction_requires_an_interpbench_store() -> None:
    with pytest.raises(ValueError, match="requires an InterpBench store"):
        prediction.predict_official_interpbench_score_vector(
            setup=_setup(torch.tensor([0.5])),
            store=_store(_raw_graph(), benchmark="mib"),
            device="cuda:0",
            eval_example_count=100,
            support_materialize_batch_size=8,
        )


def test_prediction_rejects_a_score_vector_of_the_wrong_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        prediction,
        "require_line_graph_setup_launch_ready",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        prediction,
        "preflight_support_pool_contracts",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(ValueError, match="one score for every raw edge"):
        prediction.predict_official_interpbench_score_vector(
            setup=_setup(torch.tensor([0.5, 0.25])),
            store=_store(_raw_graph()),
            device="cuda:0",
            eval_example_count=100,
            support_materialize_batch_size=8,
        )
