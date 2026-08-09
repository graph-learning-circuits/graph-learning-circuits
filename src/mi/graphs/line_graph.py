"""Directed line-graph construction over a raw component graph.

Each observed component edge becomes a node, and two such nodes are joined
when the edges they stand for compose.
Message passing then runs between edges rather than between components, which
is what makes an edge's own neighbourhood available to the learner scoring it.

Three connectivity conditions are built here: the observed one, an empty
control, and the complete DAG over the topological order.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
from torch import Tensor

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    complete_dag_edge_index_from_order,
    normalize_graph_connectivity,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    validate_raw_graph_artifact,
)

@dataclass(frozen=True)
class DirectedLineGraph:
    """Directed line graph where original edges become nodes.

    `pivot_node_index` records the raw graph node that witnesses each composable
    edge pair.
    For exact raw-node composition this is the shared raw node index.
    For internal reader->writer composition inside one MLP block or attention
    head, this is the incoming edge's destination reader node index.
    """

    edge_index: Tensor
    pivot_node_index: Tensor
    num_nodes: int
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED
    topological_order: Tensor | None = None
    complete_dag_materialized: bool = True

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


@dataclass(frozen=True)
class _LineGraphCompositionGroup:
    """Compact all-incoming-to-all-outgoing line-graph dependency group."""

    incoming_edges: tuple[int, ...]
    outgoing_edges: tuple[int, ...]
    pivot_by_incoming: tuple[int, ...]


def validate_directed_line_graph(
    line_graph: DirectedLineGraph,
    *,
    raw_graph: RawGraphArtifact,
) -> None:
    """Fail closed on stale transformed-edge identifiers in one directed line graph."""
    validate_raw_graph_artifact(raw_graph)
    if int(line_graph.num_nodes) != int(raw_graph.num_edges):
        raise ValueError(
            "Directed line graph num_nodes must match raw_graph.num_edges, "
            f"got {int(line_graph.num_nodes)} vs {int(raw_graph.num_edges)}."
        )
    graph_connectivity = normalize_graph_connectivity(line_graph.graph_connectivity)
    topological_order = line_graph.topological_order
    if topological_order is not None:
        if topological_order.ndim != 1 or int(topological_order.numel()) != int(
            line_graph.num_nodes
        ):
            raise ValueError(
                "Directed line graph topological_order must contain every transformed "
                f"node once, got {tuple(topological_order.shape)} for "
                f"{int(line_graph.num_nodes)} nodes."
            )
        if topological_order.dtype != torch.long:
            raise ValueError("Directed line graph topological_order must use torch.long.")
        if int(line_graph.num_nodes) > 0:
            expected_order_values = torch.arange(
                int(line_graph.num_nodes),
                dtype=torch.long,
                device=topological_order.device,
            )
            if not torch.equal(
                torch.sort(topological_order).values,
                expected_order_values,
            ):
                raise ValueError(
                    "Directed line graph topological_order must be a permutation of "
                    "the transformed node identifiers."
                )
    if line_graph.edge_index.ndim != 2 or line_graph.edge_index.shape[0] != 2:
        raise ValueError(
            "Directed line graph edge_index must have shape [2, E], "
            f"got {tuple(line_graph.edge_index.shape)}."
        )
    if line_graph.pivot_node_index.ndim != 1:
        raise ValueError(
            "Directed line graph pivot_node_index must have shape [E], "
            f"got {tuple(line_graph.pivot_node_index.shape)}."
        )
    if int(line_graph.pivot_node_index.shape[0]) != int(line_graph.edge_index.shape[1]):
        raise ValueError(
            "Directed line graph pivot_node_index length must match edge_index columns, "
            f"got {int(line_graph.pivot_node_index.shape[0])} vs {int(line_graph.edge_index.shape[1])}."
        )
    if line_graph.edge_index.numel():
        min_edge = int(line_graph.edge_index.min().item())
        max_edge = int(line_graph.edge_index.max().item())
        if min_edge < 0 or max_edge >= int(raw_graph.num_edges):
            raise ValueError(
                "Directed line graph edge_index references transformed edges outside [0, num_edges), "
                f"got min={min_edge} max={max_edge} for num_edges={int(raw_graph.num_edges)}."
            )
    if line_graph.pivot_node_index.numel():
        min_pivot = int(line_graph.pivot_node_index.min().item())
        max_pivot = int(line_graph.pivot_node_index.max().item())
        if min_pivot < 0 or max_pivot >= int(raw_graph.num_nodes):
            raise ValueError(
                "Directed line graph pivot_node_index references raw nodes outside [0, num_nodes), "
                f"got min={min_pivot} max={max_pivot} for num_nodes={int(raw_graph.num_nodes)}."
            )
    if graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        if int(line_graph.edge_index.shape[1]) != 0 or int(line_graph.pivot_node_index.shape[0]) != 0:
            raise ValueError("no_edges directed line graphs must not contain line-graph edges.")
    if graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        expected_observed = _build_observed_directed_line_graph(
            raw_graph,
            edge_device=line_graph.edge_index.device,
            pivot_device=line_graph.pivot_node_index.device,
        )
        if not torch.equal(line_graph.edge_index, expected_observed.edge_index):
            raise ValueError(
                "observed_connectivity directed line graphs must match the canonical "
                "observed line graph for the raw graph; this preserves the canonical "
                "composition."
            )
        if not torch.equal(line_graph.pivot_node_index, expected_observed.pivot_node_index):
            raise ValueError(
                "observed_connectivity pivot_node_index must match the canonical "
                "observed line graph for the raw graph."
            )
    if graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
        order = _canonical_line_graph_topological_order(raw_graph)
        if topological_order is not None:
            expected_order = torch.tensor(
                order,
                dtype=torch.long,
                device=topological_order.device,
            )
            if not torch.equal(topological_order, expected_order):
                raise ValueError(
                    "complete_dag topological_order must match the canonical observed-line-graph order."
                )
        if not bool(line_graph.complete_dag_materialized):
            if int(line_graph.edge_index.shape[1]) != 0 or int(
                line_graph.pivot_node_index.shape[0]
            ) != 0:
                raise ValueError(
                    "Implicit complete_dag line graphs must not materialize pair edges or pivots."
                )
            if topological_order is None:
                raise ValueError(
                    "Implicit complete_dag line graphs require a canonical topological_order."
                )
            return
        expected_edge_index = complete_dag_edge_index_from_order(
            order,
            device=line_graph.edge_index.device,
        )
        observed_edges = {
            (int(src), int(dst))
            for src, dst in zip(
                line_graph.edge_index[0].tolist(),
                line_graph.edge_index[1].tolist(),
                strict=True,
            )
        }
        expected_edges = {
            (int(src), int(dst))
            for src, dst in zip(
                expected_edge_index[0].tolist(),
                expected_edge_index[1].tolist(),
                strict=True,
            )
        }
        if len(observed_edges) != int(line_graph.edge_index.shape[1]) or observed_edges != expected_edges:
            raise ValueError("complete_dag directed line graphs must contain every forward edge exactly once.")
        for src_edge, pivot_node in zip(
            line_graph.edge_index[0].tolist(),
            line_graph.pivot_node_index.tolist(),
            strict=True,
        ):
            expected_pivot = int(raw_graph.edge_records[int(src_edge)].dst_idx)
            if int(pivot_node) != expected_pivot:
                raise ValueError(
                    "complete_dag pivot_node_index must use the source edge destination node; "
                    f"edge {int(src_edge)} expected pivot {expected_pivot}, got {int(pivot_node)}."
                )


def apply_line_graph_connectivity_control(
    line_graph: DirectedLineGraph,
    raw_graph: RawGraphArtifact,
    *,
    graph_connectivity: str | None,
    materialize_complete_dag: bool = True,
) -> DirectedLineGraph:
    """Rebuild the line graph under one connectivity control.

    Every control rebuilds from ``raw_graph``, so ``line_graph`` supplies the
    target devices rather than the topology.
    The no-edge control keeps the nodes and drops every edge.
    The complete-DAG control produces every forward edge under the topological
    order, unless ``materialize_complete_dag`` is off, which leaves the edges
    empty for backends that consume the order directly.
    """
    connectivity = normalize_graph_connectivity(graph_connectivity)
    if connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        controlled = _build_no_edge_directed_line_graph(
            raw_graph,
            edge_device=line_graph.edge_index.device,
            pivot_device=line_graph.pivot_node_index.device,
        )
        validate_directed_line_graph(controlled, raw_graph=raw_graph)
        return controlled
    if connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
        controlled = _build_complete_dag_directed_line_graph(
            raw_graph,
            edge_device=line_graph.edge_index.device,
            pivot_device=line_graph.pivot_node_index.device,
            materialize_complete_dag=materialize_complete_dag,
        )
        validate_directed_line_graph(controlled, raw_graph=raw_graph)
        return controlled
    validate_directed_line_graph(line_graph, raw_graph=raw_graph)
    observed = _build_observed_directed_line_graph(
        raw_graph,
        edge_device=line_graph.edge_index.device,
        pivot_device=line_graph.pivot_node_index.device,
    )
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        return observed
    raise AssertionError(f"Unhandled graph_connectivity {connectivity!r}.")


def _line_graph_block_index(module_name: str) -> int | None:
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "blocks":
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _incoming_line_transition_key(
    record: RawGraphEdgeRecord,
) -> tuple[str, int, int] | tuple[str, int] | None:
    module_name = record.dst_module_name
    block_index = _line_graph_block_index(module_name)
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
    block_index = _line_graph_block_index(module_name)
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
    """Return compact canonical composition constraints without pair expansion."""
    validate_raw_graph_artifact(raw_graph)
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


def _canonical_line_graph_topological_order(
    raw_graph: RawGraphArtifact,
) -> tuple[int, ...]:
    """Topologically order line nodes from compact Cartesian group constraints."""
    groups = _line_graph_composition_groups(raw_graph)
    num_nodes = int(raw_graph.num_edges)
    incoming_group_memberships: list[list[int]] = [[] for _ in range(num_nodes)]
    unresolved_groups = [0] * num_nodes
    remaining_incoming = [len(group.incoming_edges) for group in groups]
    for group_index, group in enumerate(groups):
        for source in group.incoming_edges:
            incoming_group_memberships[source].append(group_index)
        for destination in group.outgoing_edges:
            unresolved_groups[destination] += 1

    ready = deque(
        node for node, dependency_count in enumerate(unresolved_groups)
        if dependency_count == 0
    )
    order: list[int] = []
    while ready:
        node = ready.popleft()
        order.append(node)
        newly_ready: set[int] = set()
        for group_index in incoming_group_memberships[node]:
            remaining_incoming[group_index] -= 1
            if remaining_incoming[group_index] != 0:
                continue
            for destination in groups[group_index].outgoing_edges:
                unresolved_groups[destination] -= 1
                if unresolved_groups[destination] == 0:
                    newly_ready.add(destination)
        ready.extend(sorted(newly_ready))
    if len(order) != num_nodes:
        raise ValueError("Graph connectivity must be acyclic for a complete-DAG control.")
    return tuple(order)


def _build_complete_dag_directed_line_graph(
    raw_graph: RawGraphArtifact,
    *,
    edge_device: torch.device | str | None = None,
    pivot_device: torch.device | str | None = None,
    materialize_complete_dag: bool,
) -> DirectedLineGraph:
    """Build a complete-DAG control from compact line-composition constraints."""
    order = _canonical_line_graph_topological_order(raw_graph)
    edge_index = (
        complete_dag_edge_index_from_order(order, device=edge_device)
        if materialize_complete_dag
        else torch.empty((2, 0), dtype=torch.long, device=edge_device)
    )
    if int(edge_index.shape[1]) == 0:
        pivot_node_index = torch.empty((0,), dtype=torch.long, device=pivot_device)
    else:
        pivot_node_index = torch.tensor(
            [
                int(raw_graph.edge_records[int(source_edge)].dst_idx)
                for source_edge in edge_index[0].tolist()
            ],
            dtype=torch.long,
            device=pivot_device,
        )
    return DirectedLineGraph(
        edge_index=edge_index,
        pivot_node_index=pivot_node_index,
        num_nodes=int(raw_graph.num_edges),
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        topological_order=torch.tensor(order, dtype=torch.long, device=edge_device),
        complete_dag_materialized=bool(materialize_complete_dag),
    )


def _build_no_edge_directed_line_graph(
    raw_graph: RawGraphArtifact,
    *,
    edge_device: torch.device | str | None = None,
    pivot_device: torch.device | str | None = None,
) -> DirectedLineGraph:
    """Build the no-edge control without constructing observed line pairs."""
    validate_raw_graph_artifact(raw_graph)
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


def build_directed_line_graph(
    raw_graph: RawGraphArtifact,
    *,
    graph_connectivity: str | None = None,
    materialize_complete_dag: bool = True,
) -> DirectedLineGraph:
    """Turn each component edge into a node, joining edges that compose.

    The raw graph keeps a component's reader nodes (``hook_q_input``,
    ``hook_k_input``, ``hook_v_input``, ``hook_mlp_in``) distinct from the
    writer nodes that follow them (``attn.hook_result``, ``hook_mlp_out``).
    Requiring the shared endpoint to be one raw node therefore never fires: an
    edge into a head's reader and the edge out of that head's writer meet at no
    common node, and the line graph comes out empty on the cached bank.

    Two edges compose when either the first ends at the raw node the second
    starts from, or the first ends at an internal reader whose component the
    second leaves from as a writer.
    """
    connectivity = normalize_graph_connectivity(graph_connectivity)
    if connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        line_graph = _build_no_edge_directed_line_graph(
            raw_graph,
            edge_device=raw_graph.edge_index.device,
            pivot_device=raw_graph.edge_index.device,
        )
        validate_directed_line_graph(line_graph, raw_graph=raw_graph)
        return line_graph
    if connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
        line_graph = _build_complete_dag_directed_line_graph(
            raw_graph,
            edge_device=raw_graph.edge_index.device,
            pivot_device=raw_graph.edge_index.device,
            materialize_complete_dag=materialize_complete_dag,
        )
        validate_directed_line_graph(line_graph, raw_graph=raw_graph)
        return line_graph
    line_graph = _build_observed_directed_line_graph(raw_graph)
    validate_directed_line_graph(line_graph, raw_graph=raw_graph)
    return apply_line_graph_connectivity_control(
        line_graph,
        raw_graph,
        graph_connectivity=connectivity,
        materialize_complete_dag=materialize_complete_dag,
    )


