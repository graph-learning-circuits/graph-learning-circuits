"""Building a raw graph artifact from an auto-circuit model graph."""

from __future__ import annotations

from torch import Tensor


def _to_cpu_tensor(value: Tensor) -> Tensor:
    return value.detach().to(device="cpu")


def build_autocircuit_raw_graph_payload(
    *,
    patch_model: object,
    graph_data: object,
) -> dict[str, object]:
    """Build a graph artifact with exact per-edge operator factors."""
    from mi.graphs.from_auto_circuit import format_auto_graph_node_name
    from mi.graphs.operator_features import (
        resolve_auto_read_matrix,
        resolve_auto_write_matrix,
    )

    edge_records: list[dict[str, object]] = []
    write_cache: dict[tuple[str, int | None], Tensor] = {}
    read_cache: dict[tuple[str, int | None], Tensor] = {}

    for edge_idx, edge in graph_data.idx_to_edge.items():
        src_key = (edge.src.module_name, edge.src.head_idx)
        dst_key = (edge.dest.module_name, edge.dest.head_idx)
        if src_key not in write_cache:
            write_cache[src_key] = _to_cpu_tensor(
                resolve_auto_write_matrix(patch_model, edge.src)
            )
        if dst_key not in read_cache:
            read_cache[dst_key] = _to_cpu_tensor(
                resolve_auto_read_matrix(patch_model, edge.dest)
            )

        src_state_kind = "dense"
        src_vocab_size = 0
        src_pos_size = 0
        if getattr(edge.src, "weight", None) == "embed.W_E":
            src_state_kind = "token_position_coefficients"
            wrapped_model = getattr(patch_model, "wrapped_model", patch_model)
            src_vocab_size = int(wrapped_model.cfg.d_vocab)
            src_pos_size = max(int(write_cache[src_key].shape[0]) - src_vocab_size, 0)

        edge_records.append(
            {
                "edge_idx": int(edge_idx),
                "src_idx": int(graph_data.node_to_idx[src_key]),
                "dst_idx": int(graph_data.node_to_idx[dst_key]),
                "src_name": format_auto_graph_node_name(edge.src),
                "dst_name": format_auto_graph_node_name(edge.dest),
                "src_module_name": str(edge.src.module_name),
                "dst_module_name": str(edge.dest.module_name),
                "src_head_idx": edge.src.head_idx,
                "dst_head_idx": edge.dest.head_idx,
                "seq_idx": edge.seq_idx,
                "src_state_kind": src_state_kind,
                "src_vocab_size": src_vocab_size,
                "src_pos_size": src_pos_size,
                "write_matrix": write_cache[src_key],
                "read_matrix": read_cache[dst_key],
            }
        )

    return {
        "edge_index": _to_cpu_tensor(graph_data.data.edge_index),
        "ground_truth_mask": None
        if graph_data.get_ground_truth_mask() is None
        else _to_cpu_tensor(graph_data.get_ground_truth_mask()),
        "node_names": list(graph_data.node_names),
        "edge_records": edge_records,
        "num_nodes": int(graph_data.num_nodes),
        "num_edges": int(graph_data.num_edges),
    }


__all__ = ["build_autocircuit_raw_graph_payload"]
