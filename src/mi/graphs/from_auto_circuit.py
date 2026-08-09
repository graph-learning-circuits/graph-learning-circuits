"""Converting an auto-circuit model graph into PyG data with operator features.

Node and edge orderings are made total and deterministic here, because every
flat score vector downstream indexes against them.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, TypeAlias

import torch
from torch_geometric.data import Data

from auto_circuit.types import DestNode, Edge, PruneScores, SrcNode
from auto_circuit.utils.patchable_model import PatchableModel

from mi.graphs.feature_schema import get_dims
from mi.graphs.operator_features import (
    OPERATOR_FEATURE_DIM,
    build_read_edge_feature_from_projections,
    project_read_matrix_for_composed_sketch,
    project_write_matrix_for_composed_sketch,
    resolve_auto_read_matrix,
    resolve_auto_write_matrix,
)
from mi.utils.memory_profile import memory_profile_enabled, profiled_stage, tensor_nbytes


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


def _optional_int_order_key(value: Optional[int]) -> _OptionalIntOrderKey:
    """Return a comparison-safe key that distinguishes ``None`` from every integer."""
    return (0, 0) if value is None else (1, value)


def _optional_str_order_key(value: Optional[str]) -> _OptionalStrOrderKey:
    """Return a comparison-safe key that distinguishes ``None`` from every string."""
    return (0, "") if value is None else (1, value)


def _node_order_key(node: SrcNode | DestNode) -> _NodeOrderKey:
    """Return all base-node dataclass equality fields in a total-order form."""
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
    """Return an injective source-node key led by the upstream global source index."""
    return (node.src_idx, _node_order_key(node))


def _dest_node_order_key(node: DestNode) -> _DestNodeOrderKey:
    """Return an injective destination-node key led by its structural address."""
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
    """Return a compact edge key using ranks from canonically ordered node lists."""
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
    """Determine the auto-circuit node type from its hook/module name."""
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
    """PyG-compatible data and metadata for auto-circuit graphs."""

    data: Data
    node_to_idx: dict[tuple[str, Optional[int]], int]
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

    def get_ground_truth_mask(self) -> Optional[torch.Tensor]:
        if hasattr(self.data, "y") and self.data.y is not None:
            return self.data.y
        return None


class CircuitGraphBuilder:
    """Build learned auto-circuit graphs with operator-backed edge features."""

    def __init__(
        self,
        include_seq_edges: bool = True,
        max_layers: int = 32,
        max_heads: int = 32,
    ):
        del max_layers, max_heads
        self.include_seq_edges = include_seq_edges

    def build(
        self,
        model: PatchableModel,
        ground_truth_edges: Optional[set[Edge]] = None,
    ) -> CircuitGraphData:
        src_nodes = sorted(model.srcs, key=_src_node_order_key)
        dest_nodes = sorted(model.dests, key=_dest_node_order_key)

        node_to_idx: dict[tuple[str, Optional[int]], int] = {}
        all_nodes: list[SrcNode | DestNode] = []
        with profiled_stage("circuit graph index_nodes", model):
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

        with profiled_stage(
            f"circuit graph build_edges nodes={len(all_nodes)}",
            model,
        ):
            edge_index, edge_features, edge_to_idx, idx_to_edge = self._build_edges(
                model,
                node_to_idx,
                src_nodes,
                dest_nodes,
            )
        with profiled_stage(
            f"circuit graph build_node_features nodes={len(all_nodes)}",
            model,
        ):
            node_features = self._build_node_features(all_nodes)

        y = None
        if ground_truth_edges is not None:
            y = self._build_ground_truth_labels(edge_to_idx, ground_truth_edges)

        with profiled_stage(
            f"circuit graph pack_data nodes={len(all_nodes)} edges={edge_index.shape[1]}",
            model,
        ):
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

    def _build_node_features(self, nodes: list[SrcNode | DestNode]) -> torch.Tensor:
        node_dim, _ = get_dims()
        return torch.zeros(len(nodes), node_dim)

    def _build_edges(
        self,
        model: PatchableModel,
        node_to_idx: dict[tuple[str, Optional[int]], int],
        src_nodes: Sequence[SrcNode],
        dest_nodes: Sequence[DestNode],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[Edge, int], dict[int, Edge]]:
        edge_order_key = _build_edge_order_key(src_nodes, dest_nodes)
        with profiled_stage(
            f"circuit graph sort_edges edges={len(model.edges)}",
            model,
        ):
            edges = sorted(model.edges, key=edge_order_key)
        num_edges = len(edges)
        _, edge_dim = get_dims()
        if edge_dim != OPERATOR_FEATURE_DIM:
            raise ValueError(
                f"Expected operator edge dim {OPERATOR_FEATURE_DIM}, got {edge_dim}"
            )

        edge_index = torch.zeros(2, num_edges, dtype=torch.long)
        edge_features = torch.zeros(num_edges, edge_dim)
        edge_to_idx: dict[Edge, int] = {}
        idx_to_edge: dict[int, Edge] = {}
        write_cache: dict[tuple[str, Optional[int]], torch.Tensor] = {}
        read_cache: dict[tuple[str, Optional[int]], torch.Tensor] = {}
        unique_src_nodes: dict[tuple[str, Optional[int]], SrcNode] = {}
        unique_dest_nodes: dict[tuple[str, Optional[int]], DestNode] = {}
        for edge in edges:
            src_key = (edge.src.module_name, edge.src.head_idx)
            dest_key = (edge.dest.module_name, edge.dest.head_idx)
            unique_src_nodes.setdefault(src_key, edge.src)
            unique_dest_nodes.setdefault(dest_key, edge.dest)

        with profiled_stage(
            f"circuit graph resolve_writers unique={len(unique_src_nodes)}",
            model,
        ):
            for src_key, src_node in unique_src_nodes.items():
                write_cache[src_key] = resolve_auto_write_matrix(model, src_node)
        _log_matrix_cache_summary("circuit graph writer cache", write_cache)

        with profiled_stage(
            f"circuit graph resolve_readers unique={len(unique_dest_nodes)}",
            model,
        ):
            for dest_key, dest_node in unique_dest_nodes.items():
                read_cache[dest_key] = resolve_auto_read_matrix(model, dest_node)
        _log_matrix_cache_summary("circuit graph reader cache", read_cache)

        edge_shape_counts: Counter[tuple[tuple[int, ...], tuple[int, ...]]] = Counter()
        with profiled_stage(
            f"circuit graph index_topology edges={num_edges}",
            model,
        ):
            for i, edge in enumerate(edges):
                src_key = (edge.src.module_name, edge.src.head_idx)
                dest_key = (edge.dest.module_name, edge.dest.head_idx)
                src_idx = node_to_idx[src_key]
                dest_idx = node_to_idx[dest_key]
                edge_index[0, i] = src_idx
                edge_index[1, i] = dest_idx
                edge_to_idx[edge] = i
                idx_to_edge[i] = edge
                if memory_profile_enabled():
                    edge_shape_counts[
                        (tuple(write_cache[src_key].shape), tuple(read_cache[dest_key].shape))
                    ] += 1
        _log_edge_shape_summary(edge_shape_counts, total_edges=num_edges)

        with profiled_stage(
            "circuit graph project_operator_sketches "
            f"writers={len(write_cache)} readers={len(read_cache)}",
            model,
        ):
            write_projection_cache = {
                src_key: project_write_matrix_for_composed_sketch(write_matrix)
                for src_key, write_matrix in write_cache.items()
            }
            read_projection_cache = {
                dest_key: project_read_matrix_for_composed_sketch(read_matrix)
                for dest_key, read_matrix in read_cache.items()
            }

        chunk_size = _edge_profile_chunk_size(num_edges)
        num_chunks = max((num_edges + chunk_size - 1) // chunk_size, 1)
        for chunk_idx, start in enumerate(range(0, num_edges, chunk_size), start=1):
            stop = min(start + chunk_size, num_edges)
            with profiled_stage(
                "circuit graph build_edge_features "
                f"chunk={chunk_idx}/{num_chunks} edges={start}:{stop}",
                model,
            ):
                features_by_device: dict[
                    torch.device,
                    list[tuple[int, torch.Tensor]],
                ] = {}
                for i in range(start, stop):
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
                    edge_features[
                        torch.tensor(feature_indices, dtype=torch.long)
                    ] = torch.stack(device_features, dim=0).to(
                        device=edge_features.device,
                        dtype=edge_features.dtype,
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


def prune_scores_to_edge_labels(
    graph_data: CircuitGraphData,
    prune_scores: PruneScores,
    threshold: float = 0.5,
    normalize: bool = True,
) -> torch.Tensor:
    """Convert auto-circuit prune scores to flat edge labels."""
    num_edges = graph_data.num_edges
    labels = torch.zeros(num_edges)

    if normalize and prune_scores:
        all_scores = torch.cat([scores.flatten() for scores in prune_scores.values()])
        min_score = all_scores.min()
        max_score = all_scores.max()
        score_range = max_score - min_score
        if score_range < 1e-8:
            score_range = 1.0

    for edge, idx in graph_data.edge_to_idx.items():
        dest_module = edge.dest.module_name
        if dest_module not in prune_scores:
            continue
        score = prune_scores[dest_module][edge.patch_idx].item()
        if normalize and prune_scores:
            score = (score - min_score) / score_range
        labels[idx] = 1.0 if score > threshold else 0.0

    return labels


def edge_labels_to_prune_scores(
    model: PatchableModel,
    graph_data: CircuitGraphData,
    edge_labels: torch.Tensor,
) -> PruneScores:
    """Convert flat edge labels back into auto-circuit prune-score tensors."""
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


def _edge_profile_chunk_size(num_edges: int) -> int:
    if num_edges <= 0:
        return 1
    if not memory_profile_enabled():
        return num_edges
    raw = os.getenv("MI_GRAPH_EDGE_PROFILE_CHUNK", "250000")
    try:
        chunk_size = max(int(raw), 1)
    except ValueError:
        chunk_size = 250000
    return min(chunk_size, num_edges)


def _format_bytes_as_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f}GiB"


def _log_matrix_cache_summary(
    tag: str,
    cache: dict[tuple[str, Optional[int]], torch.Tensor],
) -> None:
    """Log unique matrix-cache residency and top shapes when profiling is enabled."""
    if not memory_profile_enabled() or not cache:
        return
    total_bytes = sum(tensor_nbytes(tensor) for tensor in cache.values())
    shape_counts = Counter(tuple(tensor.shape) for tensor in cache.values())
    top_shapes = ", ".join(
        f"{shape}:{count}"
        for shape, count in shape_counts.most_common(6)
    )
    print(
        f"[graph-build] {tag}: entries={len(cache)} total={_format_bytes_as_gib(total_bytes)} "
        f"top_shapes={top_shapes}",
        flush=True,
    )


def _log_edge_shape_summary(
    edge_shape_counts: Counter[tuple[tuple[int, ...], tuple[int, ...]]],
    *,
    total_edges: int,
) -> None:
    """Log the dominant writer/read shape groups for edge features."""
    if not memory_profile_enabled() or not edge_shape_counts:
        return
    top_groups = ", ".join(
        f"{write_shape}->{read_shape}:{count}"
        for (write_shape, read_shape), count in edge_shape_counts.most_common(8)
    )
    print(
        f"[graph-build] circuit graph edge-shape-groups: total_edges={total_edges} "
        f"unique_groups={len(edge_shape_counts)} top_groups={top_groups}",
        flush=True,
    )
