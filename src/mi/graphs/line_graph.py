"""Directed line graphs of component graphs.

Each component edge becomes a node of the line graph.
In the observed line graph, an edge joins two component edges that compose.
The ``no_edges`` control has the same nodes and no edges, and the ``fully_connected``
control joins every ordered pair of distinct nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    fully_connected_edge_index,
    normalize_graph_connectivity,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    _block_index_from_module_name,
    validate_raw_graph_artifact,
)


def _validate_component_topology(topology: RawGraphArtifact) -> None:
    if not isinstance(topology, RawGraphArtifact):
        raise TypeError("Directed line graphs require a RawGraphArtifact.")
    validate_raw_graph_artifact(topology)


@dataclass(frozen=True)
class DirectedLineGraph:
    """Directed line graph whose nodes are the edges of a component graph.

    ``pivot_node_index`` holds one component graph node for each line graph edge.
    When the two component edges meet at a node, it is that node.
    When they compose through an attention head or MLP, it is the destination node of the incoming edge.
    The ``fully_connected`` control sets every entry to -1.
    """

    edge_index: Tensor
    pivot_node_index: Tensor
    num_nodes: int
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


@dataclass(frozen=True)
class _LineGraphCompositionGroup:
    """Line graph edges from each incoming edge to each outgoing edge of one group."""

    incoming_edges: tuple[int, ...]
    outgoing_edges: tuple[int, ...]
    pivot_by_incoming: tuple[int, ...]


def _incoming_line_transition_key(
    record: RawGraphEdgeRecord,
) -> tuple[str, int, int] | tuple[str, int] | None:
    module_name = record.dst_module_name
    block_index = _block_index_from_module_name(module_name)
    if block_index is None:
        return None
    if module_name.endswith(
        (
            "hook_q_input",
            "hook_k_input",
            "hook_v_input",
            "attn.hook_q",
            "attn.hook_k",
            "attn.hook_v",
        )
    ):
        if record.dst_head_idx is None:
            return None
        return ("attn", block_index, int(record.dst_head_idx))
    if "hook_mlp_in" in module_name:
        return ("mlp", block_index)
    return None


def _outgoing_line_transition_key(
    record: RawGraphEdgeRecord,
) -> tuple[str, int, int] | tuple[str, int] | None:
    module_name = record.src_module_name
    block_index = _block_index_from_module_name(module_name)
    if block_index is None:
        return None
    if "attn.hook_result" in module_name:
        if record.src_head_idx is None:
            return None
        return ("attn", block_index, int(record.src_head_idx))
    if "hook_mlp_out" in module_name:
        return ("mlp", block_index)
    return None


def _line_graph_composition_groups(
    raw_graph: RawGraphArtifact,
) -> tuple[_LineGraphCompositionGroup, ...]:
    """Return the composition groups without listing every edge pair."""
    _validate_component_topology(raw_graph)
    edge_by_idx = {record.edge_idx: record for record in raw_graph.edge_records}
    outgoing_by_node: dict[int, list[int]] = {}
    incoming_by_node: dict[int, list[int]] = {}
    incoming_by_transition: dict[tuple[str, int, int] | tuple[str, int], list[int]] = {}
    outgoing_by_transition: dict[tuple[str, int, int] | tuple[str, int], list[int]] = {}
    for record in raw_graph.edge_records:
        outgoing_by_node.setdefault(record.src_idx, []).append(record.edge_idx)
        incoming_by_node.setdefault(record.dst_idx, []).append(record.edge_idx)
        incoming_key = _incoming_line_transition_key(record)
        if incoming_key is not None:
            incoming_by_transition.setdefault(incoming_key, []).append(record.edge_idx)
        outgoing_key = _outgoing_line_transition_key(record)
        if outgoing_key is not None:
            outgoing_by_transition.setdefault(outgoing_key, []).append(record.edge_idx)

    groups: list[_LineGraphCompositionGroup] = []
    for pivot_node in sorted(set(outgoing_by_node).intersection(incoming_by_node)):
        incoming_edges = tuple(sorted(incoming_by_node[pivot_node]))
        groups.append(
            _LineGraphCompositionGroup(
                incoming_edges=incoming_edges,
                outgoing_edges=tuple(sorted(outgoing_by_node[pivot_node])),
                pivot_by_incoming=(int(pivot_node),) * len(incoming_edges),
            )
        )
    for transition_key in sorted(
        set(incoming_by_transition).intersection(outgoing_by_transition)
    ):
        incoming_edges = tuple(sorted(incoming_by_transition[transition_key]))
        groups.append(
            _LineGraphCompositionGroup(
                incoming_edges=incoming_edges,
                outgoing_edges=tuple(sorted(outgoing_by_transition[transition_key])),
                pivot_by_incoming=tuple(
                    int(edge_by_idx[incoming_edge].dst_idx)
                    for incoming_edge in incoming_edges
                ),
            )
        )
    return tuple(groups)


def _build_fully_connected_directed_line_graph(
    raw_graph: RawGraphArtifact,
    *,
    edge_device: torch.device | str | None = None,
    pivot_device: torch.device | str | None = None,
) -> DirectedLineGraph:
    """Build the ``fully_connected`` control, which joins every ordered pair of distinct nodes."""
    _validate_component_topology(raw_graph)
    edge_index = fully_connected_edge_index(
        int(raw_graph.num_edges),
        include_self_loops=False,
        device=edge_device,
    )
    return DirectedLineGraph(
        edge_index=edge_index,
        pivot_node_index=torch.full(
            (int(edge_index.shape[1]),),
            -1,
            dtype=torch.long,
            device=pivot_device,
        ),
        num_nodes=int(raw_graph.num_edges),
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )


def _build_no_edge_directed_line_graph(
    raw_graph: RawGraphArtifact,
    *,
    edge_device: torch.device | str | None = None,
    pivot_device: torch.device | str | None = None,
) -> DirectedLineGraph:
    """Build the ``no_edges`` control, which has no edges."""
    _validate_component_topology(raw_graph)
    return DirectedLineGraph(
        edge_index=torch.empty((2, 0), dtype=torch.long, device=edge_device),
        pivot_node_index=torch.empty((0,), dtype=torch.long, device=pivot_device),
        num_nodes=int(raw_graph.num_edges),
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )


def _build_observed_directed_line_graph(
    raw_graph: RawGraphArtifact,
    *,
    edge_device: torch.device | str | None = None,
    pivot_device: torch.device | str | None = None,
) -> DirectedLineGraph:
    groups = _line_graph_composition_groups(raw_graph)

    line_edge_to_pivot: dict[tuple[int, int], int] = {}
    for group in groups:
        for incoming_edge, pivot_node in zip(
            group.incoming_edges,
            group.pivot_by_incoming,
            strict=True,
        ):
            for outgoing_edge in group.outgoing_edges:
                line_edge_to_pivot.setdefault(
                    (incoming_edge, outgoing_edge),
                    int(pivot_node),
                )

    line_edges = list(line_edge_to_pivot)
    pivot_nodes = [line_edge_to_pivot[line_edge] for line_edge in line_edges]

    if line_edges:
        edge_index = torch.tensor(
            line_edges,
            dtype=torch.long,
            device=edge_device,
        ).transpose(0, 1)
        pivot_tensor = torch.tensor(
            pivot_nodes,
            dtype=torch.long,
            device=pivot_device,
        )
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=edge_device)
        pivot_tensor = torch.zeros((0,), dtype=torch.long, device=pivot_device)

    return DirectedLineGraph(
        edge_index=edge_index,
        pivot_node_index=pivot_tensor,
        num_nodes=raw_graph.num_edges,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )


def _build_directed_line_graph(
    raw_graph: RawGraphArtifact,
    connectivity: str,
    *,
    edge_device: torch.device | str | None,
    pivot_device: torch.device | str | None,
) -> DirectedLineGraph:
    builder = {
        GRAPH_CONNECTIVITY_OBSERVED: _build_observed_directed_line_graph,
        GRAPH_CONNECTIVITY_NO_EDGES: _build_no_edge_directed_line_graph,
        GRAPH_CONNECTIVITY_FULLY_CONNECTED: _build_fully_connected_directed_line_graph,
    }[connectivity]
    return builder(raw_graph, edge_device=edge_device, pivot_device=pivot_device)


def build_directed_line_graph(
    raw_graph: RawGraphArtifact,
    *,
    graph_connectivity: str | None = None,
) -> DirectedLineGraph:
    """Build the directed line graph of ``raw_graph``.

    Two component edges compose when the first ends at the node where the second starts.
    They also compose when the first enters an attention head or MLP and the second leaves the same head or MLP.
    """
    return _build_directed_line_graph(
        raw_graph,
        normalize_graph_connectivity(graph_connectivity),
        edge_device=raw_graph.edge_index.device,
        pivot_device=raw_graph.edge_index.device,
    )
