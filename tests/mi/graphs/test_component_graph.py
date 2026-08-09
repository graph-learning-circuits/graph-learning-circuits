from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from mi.graphs.component_graph import build_component_graph
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord


def _raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("source", "middle", "destination"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="source",
                dst_name="middle",
                src_module_name="source",
                dst_module_name="middle",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=1,
                dst_idx=2,
                src_name="middle",
                dst_name="destination",
                src_module_name="middle",
                dst_module_name="destination",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
        ),
        num_nodes=3,
        num_edges=2,
    )


def test_component_graph_observed_preserves_exact_raw_topology_and_inventory() -> None:
    raw_graph = _raw_graph()

    graph = build_component_graph(
        raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )

    assert graph.raw_graph is raw_graph
    assert graph.message_edge_index is raw_graph.edge_index
    assert graph.component_edge_index is raw_graph.edge_index
    assert graph.raw_graph.ground_truth_mask is raw_graph.ground_truth_mask
    assert graph.num_nodes == raw_graph.num_nodes
    assert graph.num_edges == raw_graph.num_edges


def test_component_graph_no_edges_removes_only_message_topology() -> None:
    raw_graph = _raw_graph()

    graph = build_component_graph(
        raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert graph.message_edge_index.shape == (2, 0)
    assert graph.message_edge_index.dtype == raw_graph.edge_index.dtype
    assert graph.message_edge_index.device == raw_graph.edge_index.device
    assert graph.component_edge_index is raw_graph.edge_index
    assert graph.raw_graph is raw_graph


def test_component_graph_rejects_noncanonical_connectivity() -> None:
    with pytest.raises(ValueError, match="observed connectivity and no-edge"):
        build_component_graph(
            _raw_graph(),
            graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        )


def test_component_graph_rejects_malformed_raw_inventory() -> None:
    raw_graph = _raw_graph()
    malformed = replace(raw_graph, edge_index=raw_graph.edge_index.flip(1))

    with pytest.raises(ValueError, match="edge_index columns must match"):
        build_component_graph(
            malformed,
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        )


def test_component_graph_rejects_non_raw_graph_payload() -> None:
    with pytest.raises(TypeError, match="RawGraphArtifact"):
        build_component_graph(  # type: ignore[arg-type]
            object(),
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        )
