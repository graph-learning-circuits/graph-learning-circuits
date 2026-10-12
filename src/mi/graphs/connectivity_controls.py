"""Graph connectivity options for GCL and its connectivity controls ``no_edges`` and ``fully_connected``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any


GRAPH_CONNECTIVITY_OBSERVED = "observed_connectivity"
GRAPH_CONNECTIVITY_NO_EDGES = "no_edges"
GRAPH_CONNECTIVITY_FULLY_CONNECTED = "fully_connected"
GRAPH_CONNECTIVITY_CHOICES = (
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
)
GRAPH_AGNOSTIC_CONNECTIVITY_CHOICES = frozenset(
    {
        GRAPH_CONNECTIVITY_NO_EDGES,
        GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    }
)


def normalize_graph_connectivity(value: object | None) -> str:
    """Return a supported graph connectivity name.

    ``None``, an empty string, and ``"observed"`` map to ``observed_connectivity``.
    """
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


def parse_persisted_graph_connectivity(
    value: object, *, field_name: str = "graph_connectivity"
) -> str:
    """Validate graph connectivity metadata read from a saved file."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} metadata must be a string.")
    if value not in GRAPH_CONNECTIVITY_CHOICES:
        raise ValueError(
            f"{field_name} metadata must be one of {GRAPH_CONNECTIVITY_CHOICES}, "
            f"got {value!r}."
        )
    return value


def is_graph_agnostic_connectivity(value: object | None) -> bool:
    """Return whether a connectivity option ignores the observed graph edges."""
    return normalize_graph_connectivity(value) in GRAPH_AGNOSTIC_CONNECTIVITY_CHOICES


def parse_persisted_graph_agnostic_flag(
    value: object,
    *,
    graph_connectivity: str,
    field_name: str = "is_graph_agnostic_control",
) -> bool:
    """Validate a saved ``is_graph_agnostic_control`` flag against ``graph_connectivity``."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} metadata must be a boolean.")
    expected = is_graph_agnostic_connectivity(graph_connectivity)
    if value != expected:
        raise ValueError(
            f"{field_name} metadata is inconsistent with graph_connectivity."
        )
    return value


def empty_edge_index_like(edge_index: Tensor) -> Tensor:
    """Return an empty edge index with the dtype and device of ``edge_index``."""
    return edge_index.new_empty((2, 0))


def fully_connected_edge_index(
    num_nodes: int,
    *,
    include_self_loops: bool,
    device: object | str | None = None,
) -> Tensor:
    """Return the edge index of all ordered node pairs, with self loops if requested."""
    import torch

    resolved_num_nodes = int(num_nodes)
    if resolved_num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {resolved_num_nodes}.")
    if resolved_num_nodes == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    nodes = torch.arange(resolved_num_nodes, dtype=torch.long, device=device)
    sources = nodes.repeat_interleave(resolved_num_nodes)
    targets = nodes.repeat(resolved_num_nodes)
    if not include_self_loops:
        keep = sources != targets
        sources = sources[keep]
        targets = targets[keep]
    return torch.stack((sources, targets), dim=0)


def repeat_edge_index_for_disconnected_contexts(
    edge_index: Tensor,
    *,
    num_nodes_per_context: int,
    num_contexts: int,
    device: object,
) -> Tensor:
    """Repeat ``edge_index`` once per context, offsetting node indices by context."""
    import torch

    resolved_num_contexts = int(num_contexts)
    resolved_num_nodes = int(num_nodes_per_context)
    if resolved_num_contexts < 0:
        raise ValueError(
            f"num_contexts must be non-negative, got {resolved_num_contexts}."
        )
    if resolved_num_nodes <= 0:
        raise ValueError(
            f"num_nodes_per_context must be positive, got {resolved_num_nodes}."
        )
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}."
        )
    edge_index = edge_index.to(device=device, dtype=torch.long)
    if resolved_num_contexts == 0 or int(edge_index.shape[1]) == 0:
        return edge_index.new_empty((2, 0))
    offsets = (
        torch.arange(resolved_num_contexts, device=device, dtype=edge_index.dtype)
        * resolved_num_nodes
    ).view(resolved_num_contexts, 1, 1)
    repeated = edge_index.unsqueeze(0) + offsets
    return repeated.permute(1, 0, 2).reshape(
        2, resolved_num_contexts * edge_index.shape[1]
    )
