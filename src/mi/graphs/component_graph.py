"""Component graphs with separate edges for message passing and for scoring."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    empty_edge_index_like,
    fully_connected_edge_index,
    normalize_graph_connectivity,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact, validate_raw_graph_artifact


@dataclass(frozen=True)
class ComponentGraph:
    """Component graph with separate edge indices for message passing and for scoring."""

    raw_graph: RawGraphArtifact
    graph_connectivity: str
    message_edge_index: Tensor
    component_edge_index: Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.raw_graph.num_nodes)

    @property
    def num_edges(self) -> int:
        return int(self.raw_graph.num_edges)


def build_component_graph(
    raw_graph: RawGraphArtifact,
    *,
    graph_connectivity: str,
) -> ComponentGraph:
    """Build a component graph with message passing edges set by ``graph_connectivity``.

    With ``observed_connectivity``, messages pass along the edges of ``raw_graph``.
    With ``no_edges``, the graph has no message passing edges.
    With ``fully_connected``, messages pass between every ordered pair of distinct components.
    The edges to score are always the edges of ``raw_graph``.
    """
    if not isinstance(raw_graph, RawGraphArtifact):
        raise TypeError("component_graph requires a RawGraphArtifact.")
    validate_raw_graph_artifact(raw_graph)
    connectivity = normalize_graph_connectivity(graph_connectivity)
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        message_edge_index = raw_graph.edge_index
    elif connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        message_edge_index = empty_edge_index_like(raw_graph.edge_index)
    elif connectivity == GRAPH_CONNECTIVITY_FULLY_CONNECTED:
        message_edge_index = fully_connected_edge_index(
            int(raw_graph.num_nodes),
            include_self_loops=False,
            device=raw_graph.edge_index.device,
        )
    else:
        raise ValueError(f"Unsupported graph_connectivity {connectivity!r}.")
    return ComponentGraph(
        raw_graph=raw_graph,
        graph_connectivity=connectivity,
        message_edge_index=message_edge_index,
        component_edge_index=raw_graph.edge_index,
    )
