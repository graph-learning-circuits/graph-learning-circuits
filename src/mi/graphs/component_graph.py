"""The untransformed component graph, kept as a comparison for the other two.

Message passing runs between components, and each supervised edge is scored by
reading its two endpoints, so the graph the learner sees is the circuit graph
itself rather than a transform of it.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    empty_edge_index_like,
    normalize_graph_connectivity,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact, validate_raw_graph_artifact


@dataclass(frozen=True)
class ComponentGraph:
    """Original component nodes with separate message and readout edge indices."""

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
    """Build the component topology, with message and readout edges kept apart.

    Under observed connectivity both are the original directed edge index.
    The no-edge control empties the message edges only: readout, labels, and
    evaluation still need the original edge tensor, so removing it would change
    what is being scored rather than what the learner can see.
    """
    if not isinstance(raw_graph, RawGraphArtifact):
        raise TypeError("component_graph requires a RawGraphArtifact.")
    validate_raw_graph_artifact(raw_graph)
    connectivity = normalize_graph_connectivity(graph_connectivity)
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        message_edge_index = raw_graph.edge_index
    elif connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        message_edge_index = empty_edge_index_like(raw_graph.edge_index)
    else:
        raise ValueError(
            "component_graph supports observed connectivity and no-edge controls, "
            f"got {connectivity!r}."
        )
    return ComponentGraph(
        raw_graph=raw_graph,
        graph_connectivity=connectivity,
        message_edge_index=message_edge_index,
        component_edge_index=raw_graph.edge_index,
    )


__all__ = ["ComponentGraph", "build_component_graph"]
