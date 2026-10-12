"""Convert an auto-circuit model graph to PyG data with operator sketch edge features.

``CircuitGraphBuilder`` sorts nodes and edges in a fixed order, which defines the edge index of every score.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import TypeAlias

import torch
from auto_circuit.types import DestNode, Edge, PruneScores, SrcNode
from auto_circuit.utils.patchable_model import PatchableModel
from torch_geometric.data import Data

from mi.graphs.feature_schema import get_dims
from mi.graphs.operator_features import (
    OPERATOR_FEATURE_DIM,
    build_read_edge_feature_from_projections,
    project_read_matrix_for_composed_sketch,
    project_write_matrix_for_composed_sketch,
    resolve_auto_read_matrix,
    resolve_auto_write_matrix,
)


class NodeType(IntEnum):
    """Auto-circuit graph node categories."""

    RESID_START = 0
    ATTN_HEAD = 1
    MLP = 2
    Q_INPUT = 3
    K_INPUT = 4
    V_INPUT = 5
    MLP_INPUT = 6
    RESID_END = 7
    UNKNOWN = 8


_OptionalIntOrderKey: TypeAlias = tuple[int, int]
_OptionalStrOrderKey: TypeAlias = tuple[int, str]
_NodeOrderKey: TypeAlias = tuple[
    str,
    str,
    int,
    _OptionalIntOrderKey,
    _OptionalIntOrderKey,
    _OptionalStrOrderKey,
    _OptionalIntOrderKey,
]
_SrcNodeOrderKey: TypeAlias = tuple[int, _NodeOrderKey]
_DestNodeOrderKey: TypeAlias = tuple[
    int,
    str,
    _OptionalIntOrderKey,
    int,
    _NodeOrderKey,
]
_EdgeOrderKey: TypeAlias = tuple[int, tuple[int, ...], int, int]


def _optional_int_order_key(value: int | None) -> _OptionalIntOrderKey:
    """Return a sort key that orders ``None`` before every integer."""
    return (0, 0) if value is None else (1, value)


def _optional_str_order_key(value: str | None) -> _OptionalStrOrderKey:
    """Return a sort key that orders ``None`` before every string."""
    return (0, "") if value is None else (1, value)


def _node_order_key(node: SrcNode | DestNode) -> _NodeOrderKey:
    """Return a sort key from all fields that auto-circuit uses to compare nodes."""
    return (
        node.name,
        node.module_name,
        node.layer,
        _optional_int_order_key(node.head_idx),
        _optional_int_order_key(node.head_dim),
        _optional_str_order_key(node.weight),
        _optional_int_order_key(node.weight_head_dim),
    )


def _src_node_order_key(node: SrcNode) -> _SrcNodeOrderKey:
    """Return a sort key that orders source nodes by their auto-circuit ``src_idx``."""
    return (node.src_idx, _node_order_key(node))


def _dest_node_order_key(node: DestNode) -> _DestNodeOrderKey:
    """Return a sort key that orders destination nodes by layer, module name, and head."""
    return (
        node.layer,
        node.module_name,
        _optional_int_order_key(node.head_idx),
        node.min_src_idx,
        _node_order_key(node),
    )


def _build_edge_order_key(
    src_nodes: Sequence[SrcNode],
    dest_nodes: Sequence[DestNode],
) -> Callable[[Edge], _EdgeOrderKey]:
    """Return a sort key that orders edges by destination module, patch index, and node ranks."""
    src_ranks = {node: rank for rank, node in enumerate(src_nodes)}
    dest_ranks = {node: rank for rank, node in enumerate(dest_nodes)}
    dest_module_ranks = {
        module_name: rank
        for rank, module_name in enumerate(
            sorted({node.module_name for node in dest_nodes})
        )
    }

    def edge_order_key(edge: Edge) -> _EdgeOrderKey:
        return (
            dest_module_ranks[edge.dest.module_name],
            edge.patch_idx,
            src_ranks[edge.src],
            dest_ranks[edge.dest],
        )

    return edge_order_key


def get_node_type(node: SrcNode | DestNode) -> NodeType:
    """Return the type of an auto-circuit node from its name and module name."""
    name = node.name.lower()
    module = node.module_name.lower()

    if "resid_start" in name or "resid start" in name.replace("_", " "):
        return NodeType.RESID_START
    if "hook_result" in module or ("attn" in name and node.head_idx is not None):
        return NodeType.ATTN_HEAD
    if "mlp_in" in module or "mlp_input" in name:
        return NodeType.MLP_INPUT
    if "mlp" in name and "input" not in name:
        return NodeType.MLP
    if "hook_q" in module or "_q_input" in name:
        return NodeType.Q_INPUT
    if "hook_k" in module or "_k_input" in name:
        return NodeType.K_INPUT
    if "hook_v" in module or "_v_input" in name:
        return NodeType.V_INPUT
    if "resid_end" in name or "resid_post" in module:
        return NodeType.RESID_END
    return NodeType.UNKNOWN


def format_auto_graph_node_name(node: SrcNode | DestNode) -> str:
    node_type = get_node_type(node)
    module_name = node.module_name
    parts = module_name.split(".")
    layer = parts[1] if len(parts) > 1 else "0"

    if node_type == NodeType.RESID_START:
        return "input"
    if node_type == NodeType.ATTN_HEAD:
        assert node.head_idx is not None
        return f"a{layer}.h{node.head_idx}"
    if node_type == NodeType.Q_INPUT:
        assert node.head_idx is not None
        return f"a{layer}.h{node.head_idx}.q"
    if node_type == NodeType.K_INPUT:
        assert node.head_idx is not None
        return f"a{layer}.h{node.head_idx}.k"
    if node_type == NodeType.V_INPUT:
        assert node.head_idx is not None
        return f"a{layer}.h{node.head_idx}.v"
    if node_type == NodeType.MLP:
        return f"m{layer}.out"
    if node_type == NodeType.MLP_INPUT:
        return f"m{layer}.in"
    if node_type == NodeType.RESID_END:
        return "resid_post"
    return module_name


@dataclass
class CircuitGraphData:
    """PyG data with the node and edge indices of an auto-circuit graph."""

    data: Data
    node_to_idx: dict[tuple[str, int | None], int]
    edge_to_idx: dict[Edge, int]
    idx_to_edge: dict[int, Edge]
    src_nodes: list[SrcNode]
    dest_nodes: list[DestNode]
    nodes: list[SrcNode | DestNode]

    @property
    def num_nodes(self) -> int:
        return self.data.num_nodes

    @property
    def num_edges(self) -> int:
        return self.data.edge_index.shape[1]

    @property
    def node_names(self) -> list[str]:
        return [format_auto_graph_node_name(node) for node in self.nodes]

    def get_ground_truth_mask(self) -> torch.Tensor | None:
        if hasattr(self.data, "y") and self.data.y is not None:
            return self.data.y
        return None


class CircuitGraphBuilder:
    """Build PyG graphs of auto-circuit models with operator sketch edge features."""

    def __init__(
        self,
        include_seq_edges: bool = True,
    ):
        self.include_seq_edges = include_seq_edges

    def build(
        self,
        model: PatchableModel,
        ground_truth_edges: set[Edge] | None = None,
    ) -> CircuitGraphData:
        """Build the graph of ``model``, with edge labels from ``ground_truth_edges`` if given."""

        src_nodes, dest_nodes, node_to_idx, all_nodes = self._index_nodes(model)
        edges = self._ordered_edges(model, src_nodes, dest_nodes)
        edge_index, edge_features, edge_to_idx, idx_to_edge = self._build_edges(
            model,
            node_to_idx,
            edges,
        )
        node_features = self._build_node_features(all_nodes)

        y = None
        if ground_truth_edges is not None:
            y = self._build_ground_truth_labels(edge_to_idx, ground_truth_edges)
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_features,
            y=y,
            num_nodes=len(all_nodes),
        )
        return CircuitGraphData(
            data=data,
            node_to_idx=node_to_idx,
            edge_to_idx=edge_to_idx,
            idx_to_edge=idx_to_edge,
            src_nodes=src_nodes,
            dest_nodes=dest_nodes,
            nodes=all_nodes,
        )

    @staticmethod
    def _index_nodes(
        model: PatchableModel,
    ) -> tuple[
        list[SrcNode],
        list[DestNode],
        dict[tuple[str, int | None], int],
        list[SrcNode | DestNode],
    ]:
        src_nodes = sorted(model.srcs, key=_src_node_order_key)
        dest_nodes = sorted(model.dests, key=_dest_node_order_key)

        node_to_idx: dict[tuple[str, int | None], int] = {}
        all_nodes: list[SrcNode | DestNode] = []
        for node in src_nodes:
            key = (node.module_name, node.head_idx)
            if key not in node_to_idx:
                node_to_idx[key] = len(all_nodes)
                all_nodes.append(node)
        for node in dest_nodes:
            key = (node.module_name, node.head_idx)
            if key not in node_to_idx:
                node_to_idx[key] = len(all_nodes)
                all_nodes.append(node)

        return src_nodes, dest_nodes, node_to_idx, all_nodes

    @staticmethod
    def _ordered_edges(
        model: PatchableModel,
        src_nodes: Sequence[SrcNode],
        dest_nodes: Sequence[DestNode],
    ) -> list[Edge]:
        edge_order_key = _build_edge_order_key(src_nodes, dest_nodes)
        return sorted(model.edges, key=edge_order_key)

    @staticmethod
    def _index_edges(
        edges: Sequence[Edge],
        node_to_idx: dict[tuple[str, int | None], int],
    ) -> tuple[torch.Tensor, dict[Edge, int], dict[int, Edge]]:
        edge_index = torch.zeros(2, len(edges), dtype=torch.long)
        edge_to_idx: dict[Edge, int] = {}
        idx_to_edge: dict[int, Edge] = {}
        for edge_idx, edge in enumerate(edges):
            src_key = (edge.src.module_name, edge.src.head_idx)
            dest_key = (edge.dest.module_name, edge.dest.head_idx)
            edge_index[0, edge_idx] = node_to_idx[src_key]
            edge_index[1, edge_idx] = node_to_idx[dest_key]
            edge_to_idx[edge] = edge_idx
            idx_to_edge[edge_idx] = edge
        return edge_index, edge_to_idx, idx_to_edge

    def _build_node_features(self, nodes: list[SrcNode | DestNode]) -> torch.Tensor:
        node_dim, _ = get_dims()
        return torch.zeros(len(nodes), node_dim)

    def _build_edges(
        self,
        model: PatchableModel,
        node_to_idx: dict[tuple[str, int | None], int],
        edges: Sequence[Edge],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[Edge, int], dict[int, Edge]]:
        num_edges = len(edges)
        _, edge_dim = get_dims()
        if edge_dim != OPERATOR_FEATURE_DIM:
            raise ValueError(
                f"Expected operator edge feature dimension {OPERATOR_FEATURE_DIM}, got {edge_dim}."
            )

        edge_index, edge_to_idx, idx_to_edge = self._index_edges(edges, node_to_idx)
        edge_features = torch.zeros(num_edges, edge_dim)
        write_cache: dict[tuple[str, int | None], torch.Tensor] = {}
        read_cache: dict[tuple[str, int | None], torch.Tensor] = {}
        unique_src_nodes: dict[tuple[str, int | None], SrcNode] = {}
        unique_dest_nodes: dict[tuple[str, int | None], DestNode] = {}
        for edge in edges:
            src_key = (edge.src.module_name, edge.src.head_idx)
            dest_key = (edge.dest.module_name, edge.dest.head_idx)
            unique_src_nodes.setdefault(src_key, edge.src)
            unique_dest_nodes.setdefault(dest_key, edge.dest)
        for src_key, src_node in unique_src_nodes.items():
            write_cache[src_key] = resolve_auto_write_matrix(model, src_node)
        for dest_key, dest_node in unique_dest_nodes.items():
            read_cache[dest_key] = resolve_auto_read_matrix(model, dest_node)
        for i, edge in enumerate(edges):
            src_key = (edge.src.module_name, edge.src.head_idx)
            dest_key = (edge.dest.module_name, edge.dest.head_idx)
        write_projection_cache = {
            src_key: project_write_matrix_for_composed_sketch(write_matrix)
            for src_key, write_matrix in write_cache.items()
        }
        read_projection_cache = {
            dest_key: project_read_matrix_for_composed_sketch(read_matrix)
            for dest_key, read_matrix in read_cache.items()
        }

        features_by_device: dict[
            torch.device,
            list[tuple[int, torch.Tensor]],
        ] = {}
        for i in range(num_edges):
            edge = edges[i]
            src_key = (edge.src.module_name, edge.src.head_idx)
            dest_key = (edge.dest.module_name, edge.dest.head_idx)
            feature = build_read_edge_feature_from_projections(
                write_projection_cache[src_key],
                read_projection_cache[dest_key],
            )
            features_by_device.setdefault(feature.device, []).append((i, feature))
        for indexed_features in features_by_device.values():
            feature_indices, device_features = zip(*indexed_features, strict=True)
            edge_features[torch.tensor(feature_indices, dtype=torch.long)] = (
                torch.stack(device_features, dim=0).to(
                    device=edge_features.device,
                    dtype=edge_features.dtype,
                )
            )

        return edge_index, edge_features, edge_to_idx, idx_to_edge

    @staticmethod
    def _build_ground_truth_labels(
        edge_to_idx: dict[Edge, int],
        ground_truth_edges: set[Edge],
    ) -> torch.Tensor:
        labels = torch.zeros(len(edge_to_idx))
        for edge, idx in edge_to_idx.items():
            if edge in ground_truth_edges:
                labels[idx] = 1.0
        return labels


def edge_labels_to_prune_scores(
    model: PatchableModel,
    graph_data: CircuitGraphData,
    edge_labels: torch.Tensor,
) -> PruneScores:
    """Convert a tensor with one value per edge into auto-circuit prune scores."""
    prune_scores: PruneScores = {}
    for dest in model.dests:
        module_name = dest.module_name
        if module_name not in prune_scores and module_name in model.patch_masks:
            shape = model.patch_masks[module_name].shape
            prune_scores[module_name] = torch.zeros(
                shape,
                device=edge_labels.device,
                dtype=edge_labels.dtype,
            )

    for edge, idx in graph_data.edge_to_idx.items():
        dest_module = edge.dest.module_name
        if dest_module in prune_scores:
            prune_scores[dest_module][edge.patch_idx] = edge_labels[idx]

    return prune_scores
