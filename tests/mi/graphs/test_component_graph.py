from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from mi.graphs.component_graph import build_component_graph
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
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


def test_component_graph_fully_connected_uses_every_ordered_nonself_pair() -> None:
    component_graph = build_component_graph(
        _raw_graph(),
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )

    assert component_graph.graph_connectivity == GRAPH_CONNECTIVITY_FULLY_CONNECTED
    observed_pairs = sorted(
        zip(
            component_graph.message_edge_index[0].tolist(),
            component_graph.message_edge_index[1].tolist(),
            strict=True,
        )
    )
    assert observed_pairs == [
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
    ]
    # The edges to score are still the edges of the raw graph.
    assert torch.equal(
        component_graph.component_edge_index,
        _raw_graph().edge_index,
    )


def _cyclic_raw_graph() -> RawGraphArtifact:
    """Return a cyclic raw graph of two components that feed each other."""
    names = ("first", "second")
    records = tuple(
        RawGraphEdgeRecord(
            edge_idx=index,
            src_idx=src,
            dst_idx=dst,
            src_name=names[src],
            dst_name=names[dst],
            src_module_name=names[src],
            dst_module_name=names[dst],
            src_head_idx=None,
            dst_head_idx=None,
            write_matrix=torch.eye(2),
            read_matrix=torch.eye(2),
        )
        for index, (src, dst) in enumerate(((0, 1), (1, 0)))
    )
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=names,
        edge_records=records,
        num_nodes=2,
        num_edges=2,
    )


def test_component_graph_fully_connected_does_not_encode_acyclicity() -> None:
    component_graph = build_component_graph(
        _cyclic_raw_graph(),
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )

    assert component_graph.message_edge_index.tolist() == [[0, 1], [1, 0]]


def test_component_graph_rejects_noncanonical_connectivity() -> None:
    with pytest.raises(ValueError, match="Unsupported graph_connectivity"):
        build_component_graph(
            _raw_graph(),
            graph_connectivity="line_digraph_only",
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
