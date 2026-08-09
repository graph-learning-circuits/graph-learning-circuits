from __future__ import annotations

import pytest
import torch

from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.pg_explainer.evaluation import (
    build_official_interpbench_score_vector,
    evaluate_development_scores,
)


def _raw_graph() -> RawGraphArtifact:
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
        for index in range(2)
    )
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 0], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("source", "dest_0", "dest_1"),
        edge_records=records,
        num_nodes=3,
        num_edges=2,
    )


def test_development_auroc_and_density_are_separate_from_official_evaluation():
    auroc, density = evaluate_development_scores(
        torch.tensor([0.9, 0.1]),
        _raw_graph(),
    )
    assert auroc == 1.0
    assert density == pytest.approx(0.5)


def test_official_vector_keeps_complete_raw_scores(monkeypatch):
    monkeypatch.setattr(
        "mi.importance.pg_explainer.evaluation.ordered_raw_edge_identities",
        lambda raw_graph: ({"edge_idx": 0}, {"edge_idx": 1}),
    )
    vector = build_official_interpbench_score_vector(
        case_id="3",
        scores=torch.tensor([0.9, 0.1]),
        raw_graph=_raw_graph(),
        prediction_provenance={"procedure_id": "test"},
    )
    assert vector.case_id == "3"
    assert vector.scores.dtype == torch.float64
    assert vector.scores.tolist() == [0.8999999761581421, 0.10000000149011612]
    assert vector.ordered_edge_identities == ({"edge_idx": 0}, {"edge_idx": 1})
