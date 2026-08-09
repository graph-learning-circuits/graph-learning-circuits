"""Graph-connectivity controls for graph-agnostic comparisons."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any


GRAPH_CONNECTIVITY_OBSERVED = "observed_connectivity"
GRAPH_CONNECTIVITY_NO_EDGES = "no_edges"
GRAPH_CONNECTIVITY_COMPLETE_DAG = "complete_dag"
GRAPH_CONNECTIVITY_CHOICES = (
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
)
GRAPH_AGNOSTIC_CONNECTIVITY_CHOICES = frozenset(
    {
        GRAPH_CONNECTIVITY_NO_EDGES,
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
    }
)


def normalize_graph_connectivity(value: object | None) -> str:
    """Return a supported graph-connectivity control name."""
    if value is None or str(value).strip() == "":
        return GRAPH_CONNECTIVITY_OBSERVED
    resolved = str(value).strip()
    if resolved == "observed":
        resolved = GRAPH_CONNECTIVITY_OBSERVED
    if resolved not in GRAPH_CONNECTIVITY_CHOICES:
        raise ValueError(
            f"Unsupported graph_connectivity {value!r}. "
            f"Expected one of {GRAPH_CONNECTIVITY_CHOICES}."
        )
    return resolved


def parse_persisted_graph_connectivity(value: object, *, field_name: str = "graph_connectivity") -> str:
    """Parse graph-connectivity metadata persisted in strict run artifacts."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} metadata must be one canonical string.")
    if value not in GRAPH_CONNECTIVITY_CHOICES:
        raise ValueError(
            f"{field_name} metadata must be one of {GRAPH_CONNECTIVITY_CHOICES}, "
            f"got {value!r}."
        )
    return value


def is_graph_agnostic_connectivity(value: object | None) -> bool:
    """Return whether one connectivity choice removes known circuit edges."""
    return normalize_graph_connectivity(value) in GRAPH_AGNOSTIC_CONNECTIVITY_CHOICES


def parse_persisted_graph_agnostic_flag(
    value: object,
    *,
    graph_connectivity: str,
    field_name: str = "is_graph_agnostic_control",
) -> bool:
    """Parse and validate the persisted graph-agnostic-control boolean."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} metadata must be a boolean.")
    expected = is_graph_agnostic_connectivity(graph_connectivity)
    if value != expected:
        raise ValueError(
            f"{field_name} metadata is inconsistent with graph_connectivity."
        )
    return value


def empty_edge_index_like(edge_index: Tensor) -> Tensor:
    """Return an empty edge-index tensor preserving dtype and device."""
    return edge_index.new_empty((2, 0))


def topological_order_from_edge_index(
    edge_index: Tensor,
    *,
    num_nodes: int,
) -> tuple[int, ...]:
    """Return a deterministic topological order for a directed graph."""
    resolved_num_nodes = int(num_nodes)
    if resolved_num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {resolved_num_nodes}.")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            "edge_index must have shape [2, E], "
            f"got {tuple(edge_index.shape)}."
        )
    if resolved_num_nodes == 0:
        if int(edge_index.shape[1]) != 0:
            raise ValueError("edge_index references edges but num_nodes is zero.")
        return ()
    if edge_index.numel():
        min_node = int(edge_index.min().item())
        max_node = int(edge_index.max().item())
        if min_node < 0 or max_node >= resolved_num_nodes:
            raise ValueError(
                "edge_index references nodes outside [0, num_nodes), "
                f"got min={min_node} max={max_node} for num_nodes={resolved_num_nodes}."
            )

    successors: list[list[int]] = [[] for _ in range(resolved_num_nodes)]
    indegree = [0] * resolved_num_nodes
    seen_edges: set[tuple[int, int]] = set()
    for src, dst in zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True):
        edge = (int(src), int(dst))
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        successors[edge[0]].append(edge[1])
        indegree[edge[1]] += 1
    ready = deque(node for node, degree in enumerate(indegree) if degree == 0)
    order: list[int] = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for dst in sorted(successors[node]):
            indegree[dst] -= 1
            if indegree[dst] == 0:
                ready.append(dst)
    if len(order) != resolved_num_nodes:
        raise ValueError("Graph connectivity must be acyclic for a complete-DAG control.")
    return tuple(order)


def complete_dag_edge_index_from_order(
    order: tuple[int, ...],
    *,
    device: object | str | None = None,
) -> Tensor:
    """Return all forward edges under a topological order."""
    import torch

    if not order:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    edges = [
        (int(src), int(dst))
        for src_index, src in enumerate(order)
        for dst in order[src_index + 1 :]
    ]
    if not edges:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.tensor(edges, dtype=torch.long, device=device).transpose(0, 1)


__all__ = [
    "GRAPH_AGNOSTIC_CONNECTIVITY_CHOICES",
    "GRAPH_CONNECTIVITY_CHOICES",
    "GRAPH_CONNECTIVITY_COMPLETE_DAG",
    "GRAPH_CONNECTIVITY_NO_EDGES",
    "GRAPH_CONNECTIVITY_OBSERVED",
    "complete_dag_edge_index_from_order",
    "empty_edge_index_like",
    "is_graph_agnostic_connectivity",
    "normalize_graph_connectivity",
    "parse_persisted_graph_agnostic_flag",
    "parse_persisted_graph_connectivity",
    "topological_order_from_edge_index",
]
