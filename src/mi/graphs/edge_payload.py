"""Storing per-edge activations densely by grouping edges of equal shape.

Edges differ in their operator dimensions, so a single stacked tensor over all
of them is impossible.
Grouping edges whose write and read factors share a shape makes each group
stackable, which is what lets activations and gradients be written and loaded
as dense tensors rather than per edge.

The input boundary is the exception: its source state is stored as sparse
token-position coefficients, since the dense form would be one-hot over the
vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor

from mi.graphs.component_space_features import ComponentEdgeFeatures, TokenPositionSourceState
from mi.graphs.raw_graph_artifact import (
    _DENSE_SOURCE_STATE_KIND,
    _TOKEN_POSITION_SOURCE_STATE_KIND,
    RawGraphArtifact,
    RawGraphEdgeRecord,
    canonicalize_raw_graph_source_state_kind,
    validate_raw_graph_artifact,
)
from mi.utils.memory_profile import (
    log_cuda_devices,
    profile_mark,
    profiled_stage,
    reset_cuda_peak_memory_stats,
)
from mi.utils.progress import progress_log, progress_stage

@dataclass(frozen=True)
class EdgeShapeGroup:
    """Edges that share compatible write/read operator shapes."""

    group_index: int
    edge_indices: tuple[int, ...]
    src_node_indices: tuple[int, ...]
    dst_node_indices: tuple[int, ...]
    source_dim: int
    shared_dim: int
    dest_dim: int
    src_state_kind: str
    src_vocab_size: int
    src_pos_size: int


@dataclass(frozen=True)
class EdgeShapeGroupPayload:
    """Tensor-only raw component-space payload for one edge-shape group."""

    group_index: int
    edge_indices: Tensor
    edge_source_state_indices: Tensor
    edge_dest_state_indices: Tensor
    source_clean: Tensor | None
    source_corrupt: Tensor | None
    dest_grad: Tensor
    position_mask: Tensor
    source_clean_token_ids: Tensor | None = None
    source_corrupt_token_ids: Tensor | None = None
    source_vocab_size: int | None = None
    source_pos_size: int | None = None
    source_grad: Tensor | None = None
    dest_clean: Tensor | None = None
    dest_corrupt: Tensor | None = None

    @property
    def uses_token_position_source(self) -> bool:
        return self.source_clean_token_ids is not None


def build_edge_shape_groups(raw_graph: RawGraphArtifact) -> tuple[EdgeShapeGroup, ...]:
    """Deterministically group edges by compatible operator shape."""
    validate_raw_graph_artifact(raw_graph)
    grouped: dict[tuple[int, int, int, str, int, int], list[RawGraphEdgeRecord]] = {}
    for record in raw_graph.edge_records:
        grouped.setdefault(record.operator_shape_key, []).append(record)

    groups: list[EdgeShapeGroup] = []
    for group_index, key in enumerate(sorted(grouped)):
        records = sorted(grouped[key], key=lambda item: item.edge_idx)
        groups.append(
            EdgeShapeGroup(
                group_index=group_index,
                edge_indices=tuple(record.edge_idx for record in records),
                src_node_indices=tuple(record.src_idx for record in records),
                dst_node_indices=tuple(record.dst_idx for record in records),
                source_dim=key[0],
                shared_dim=key[1],
                dest_dim=key[2],
                src_state_kind=key[3],
                src_vocab_size=key[4],
                src_pos_size=key[5],
            )
        )
    return tuple(groups)


def grouped_edge_payload_keys(group_index: int) -> dict[str, str]:
    """Return the tensor keys used for one edge-shape group."""
    suffix = f"group_{int(group_index)}"
    return {
        "edge_source_state_indices": f"edge_source_state_indices_{suffix}",
        "edge_dest_state_indices": f"edge_dest_state_indices_{suffix}",
        "source_clean": f"source_clean_{suffix}",
        "source_corrupt": f"source_corrupt_{suffix}",
        "dest_grad": f"dest_grad_{suffix}",
        "source_grad": f"source_grad_{suffix}",
        "dest_clean": f"dest_clean_{suffix}",
        "dest_corrupt": f"dest_corrupt_{suffix}",
        "source_clean_token_ids": f"source_clean_token_ids_{suffix}",
        "source_corrupt_token_ids": f"source_corrupt_token_ids_{suffix}",
        "source_vocab_size": f"source_vocab_size_{suffix}",
        "source_pos_size": f"source_pos_size_{suffix}",
    }


def grouped_edge_position_mask_key() -> str:
    """Return the payload key used for the shared explicit position mask."""
    return "position_mask"


def _shared_position_mask_from_payload(payload: Mapping[str, object]) -> Tensor:
    """Return the shared explicit position mask from one grouped payload mapping."""
    position_mask = payload.get(grouped_edge_position_mask_key())
    if position_mask is None:
        raise KeyError("Grouped edge payload is missing the shared position_mask tensor.")
    if not torch.is_tensor(position_mask):
        raise TypeError("Grouped edge payload position_mask must be a tensor when present.")
    if position_mask.ndim != 2:
        raise ValueError(
            "Grouped edge payload position_mask must have shape [B, P], "
            f"got {tuple(position_mask.shape)}."
        )
    resolved = position_mask.detach().to(dtype=torch.bool)
    if not bool(resolved.any().item()):
        raise ValueError(
            "Grouped edge payload position_mask must expose at least one valid support position."
        )
    return resolved


def _dense_component_values(
    state: object | None,
    *,
    group_index: int,
    role: str,
) -> Tensor:
    """Return dense component-state values from a wrapped state or raw tensor."""
    if state is None:
        raise ValueError(f"Edge-shape group {group_index} is missing dense {role} state.")
    if torch.is_tensor(state):
        return state
    values = getattr(state, "values", None)
    if torch.is_tensor(values):
        return values
    raise ValueError(
        f"Edge-shape group {group_index} expected dense {role} state values, "
        f"got {type(state).__name__}."
    )


def _stack_optional_dense_component_values(
    states: list[object | None],
    *,
    group_index: int,
    role: str,
) -> Tensor | None:
    """Stack an optional dense per-node role only when it is complete."""
    if any(state is None for state in states):
        return None
    return torch.stack(
        [
            _dense_component_values(
                state,
                group_index=group_index,
                role=role,
            ).to(device="cpu", dtype=torch.float32)
            for state in states
        ],
        dim=1,
    )


def _local_state_indices(node_indices: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return unique node indices and per-edge local indices preserving order."""
    local_by_node: dict[int, int] = {}
    unique_nodes: list[int] = []
    edge_local_indices: list[int] = []
    for node_idx in node_indices:
        local_idx = local_by_node.get(node_idx)
        if local_idx is None:
            local_idx = len(unique_nodes)
            local_by_node[node_idx] = local_idx
            unique_nodes.append(int(node_idx))
        edge_local_indices.append(local_idx)
    return tuple(unique_nodes), tuple(edge_local_indices)


def _default_group_local_state_indices(group: EdgeShapeGroup) -> tuple[Tensor, Tensor]:
    """Reconstruct a group's per-edge local endpoint indices from its grouping.

    Shards serialize these tensors, but they are fully determined by the raw
    graph, so a shard that omits both is still loadable.
    Omitting only one is not: the two must agree, and there is nothing to check
    a single supplied tensor against.
    """
    _source_nodes, edge_source_state_indices = _local_state_indices(group.src_node_indices)
    _dest_nodes, edge_dest_state_indices = _local_state_indices(group.dst_node_indices)
    return (
        torch.tensor(edge_source_state_indices, dtype=torch.long),
        torch.tensor(edge_dest_state_indices, dtype=torch.long),
    )


def _infer_group_batch_and_positions(inferred: Tensor, *, group_index: int) -> tuple[int, int]:
    """Infer ``[B, P]`` from one grouped source payload tensor."""
    if inferred.ndim == 2:
        return int(inferred.shape[0]), int(inferred.shape[1])
    if inferred.ndim == 3:
        return int(inferred.shape[0]), int(inferred.shape[1])
    if inferred.ndim == 4:
        return int(inferred.shape[0]), int(inferred.shape[2])
    raise ValueError(
        f"Grouped edge payload group {group_index} has unsupported source tensor rank {inferred.ndim}."
    )


def _resolve_group_position_mask(
    shared_position_mask: object | None,
    *,
    inferred: Tensor,
    group_index: int,
) -> Tensor:
    """Return the shared ``[B, P]`` position mask for one grouped payload."""
    batch_size, num_positions = _infer_group_batch_and_positions(
        inferred,
        group_index=group_index,
    )
    if shared_position_mask is None:
        raise KeyError(
            "Grouped edge payload is missing the shared position_mask tensor "
            f"for group {group_index}."
        )
    if not torch.is_tensor(shared_position_mask):
        raise TypeError("Grouped edge payload position_mask must be a tensor when present.")
    position_mask = shared_position_mask.detach().to(dtype=torch.bool)
    if inferred.ndim == 3:
        expected_batch = int(position_mask.shape[0])
        expected_positions = int(position_mask.shape[1])
        inferred_batch = int(inferred.shape[0])
        inferred_middle = int(inferred.shape[1])
        if inferred_batch != expected_batch or (
            inferred_middle != expected_positions and expected_positions != 1
        ):
            raise ValueError(
                "Grouped edge payload position_mask must match inferred [B, P], "
                f"got {tuple(position_mask.shape)} for group {group_index} with "
                f"inferred shape {(inferred_batch, inferred_middle)}."
            )
        if not bool(position_mask.any().item()):
            raise ValueError(
                "Grouped edge payload position_mask must expose at least one valid support position."
            )
        return position_mask
    if tuple(position_mask.shape) != (batch_size, num_positions):
        raise ValueError(
            "Grouped edge payload position_mask must match inferred [B, P], "
            f"got {tuple(position_mask.shape)} for group {group_index} with "
            f"inferred shape {(batch_size, num_positions)}."
        )
    if not bool(position_mask.any().item()):
        raise ValueError(
            "Grouped edge payload position_mask must expose at least one valid support position."
        )
    return position_mask


def _resolve_group_local_state_index_tensors(
    *,
    group: EdgeShapeGroup,
    edge_source_state_indices: object | None,
    edge_dest_state_indices: object | None,
) -> tuple[Tensor, Tensor]:
    """Return grouped local-state index tensors, preserving only the full omitted-index case."""
    source_key = grouped_edge_payload_keys(group.group_index)["edge_source_state_indices"]
    dest_key = grouped_edge_payload_keys(group.group_index)["edge_dest_state_indices"]
    if edge_source_state_indices is None and edge_dest_state_indices is None:
        return _default_group_local_state_indices(group)
    if edge_source_state_indices is None or edge_dest_state_indices is None:
        missing_key = source_key if edge_source_state_indices is None else dest_key
        present_key = dest_key if edge_source_state_indices is None else source_key
        raise KeyError(
            f"Grouped edge payload group {group.group_index} must provide both "
            f"{source_key} and {dest_key} together; missing {missing_key} while {present_key} is present."
        )
    if not torch.is_tensor(edge_source_state_indices) or not torch.is_tensor(edge_dest_state_indices):
        raise TypeError(
            f"Grouped edge payload group {group.group_index} local-state index tensors "
            f"{source_key} and {dest_key} must both be tensors when present."
        )
    return edge_source_state_indices, edge_dest_state_indices


def _resolve_group_source_payload_kind(
    *,
    group_index: int,
    source_clean: object | None,
    source_corrupt: object | None,
    source_clean_token_ids: object | None,
    source_corrupt_token_ids: object | None,
    source_vocab_size: object | None,
    source_pos_size: object | None,
) -> tuple[bool, bool]:
    """Validate whether one grouped payload uses dense or token-position source states."""
    dense_values = (source_clean, source_corrupt)
    token_values = (
        source_clean_token_ids,
        source_corrupt_token_ids,
        source_vocab_size,
        source_pos_size,
    )
    has_any_dense_value = any(value is not None for value in dense_values)
    has_any_token_value = any(value is not None for value in token_values)
    if has_any_dense_value and has_any_token_value:
        raise ValueError(
            f"Grouped edge payload group {group_index} mixes dense and token-position source payloads."
        )
    has_dense_source = all(torch.is_tensor(value) for value in dense_values)
    has_token_source = all(torch.is_tensor(value) for value in token_values)
    return has_dense_source, has_token_source


def _validate_group_local_state_indices(
    *,
    group: EdgeShapeGroup,
    edge_source_state_indices: Tensor,
    edge_dest_state_indices: Tensor,
    num_source_states: int,
    num_dest_states: int,
) -> None:
    """Validate per-edge local state indices against grouped payload bank sizes."""
    expected_len = len(group.edge_indices)
    if tuple(edge_source_state_indices.shape) != (expected_len,):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} source indices must have shape "
            f"({expected_len},), got {tuple(edge_source_state_indices.shape)}."
        )
    if tuple(edge_dest_state_indices.shape) != (expected_len,):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} destination indices must have shape "
            f"({expected_len},), got {tuple(edge_dest_state_indices.shape)}."
        )
    source_indices_cpu = edge_source_state_indices.detach().to(device="cpu")
    dest_indices_cpu = edge_dest_state_indices.detach().to(device="cpu")
    integer_dtypes = {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    if source_indices_cpu.dtype not in integer_dtypes or dest_indices_cpu.dtype not in integer_dtypes:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} local state indices must use integer tensor dtypes."
        )
    expected_source_state_indices, expected_dest_state_indices = _default_group_local_state_indices(group)
    source_indices_long = source_indices_cpu.to(dtype=torch.long)
    dest_indices_long = dest_indices_cpu.to(dtype=torch.long)
    if not torch.equal(source_indices_long, expected_source_state_indices):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} source indices must match "
            "the deterministic structural source ordering; "
            f"expected {expected_source_state_indices.tolist()}, got {source_indices_long.tolist()}."
        )
    if not torch.equal(dest_indices_long, expected_dest_state_indices):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} destination indices must match "
            "the deterministic structural destination ordering; "
            f"expected {expected_dest_state_indices.tolist()}, got {dest_indices_long.tolist()}."
        )
    if int(source_indices_long.numel()) > 0:
        min_source = int(source_indices_long.min().item())
        max_source = int(source_indices_long.max().item())
        if min_source < 0 or max_source >= int(num_source_states):
            raise ValueError(
                f"Grouped edge payload group {group.group_index} source indices must fall in "
                f"[0, {int(num_source_states)}), got min={min_source} max={max_source}."
            )
    if int(dest_indices_long.numel()) > 0:
        min_dest = int(dest_indices_long.min().item())
        max_dest = int(dest_indices_long.max().item())
        if min_dest < 0 or max_dest >= int(num_dest_states):
            raise ValueError(
                f"Grouped edge payload group {group.group_index} destination indices must fall in "
                f"[0, {int(num_dest_states)}), got min={min_dest} max={max_dest}."
            )


def _validate_group_token_source_metadata(
    *,
    group: EdgeShapeGroup,
    source_vocab_size: object,
    source_pos_size: object,
) -> tuple[int, int]:
    """Validate token-position payload metadata against the raw-graph grouping contract."""
    if not torch.is_tensor(source_vocab_size) or not torch.is_tensor(source_pos_size):
        raise KeyError(
            f"Grouped edge payload group {group.group_index} is missing token-position source metadata."
        )
    observed_vocab_size = int(source_vocab_size.detach().item())
    observed_pos_size = int(source_pos_size.detach().item())
    if observed_vocab_size != int(group.src_vocab_size):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} token vocab metadata must match the "
            f"raw-graph grouping contract; expected {int(group.src_vocab_size)}, got {observed_vocab_size}."
        )
    if observed_pos_size != int(group.src_pos_size):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} token position metadata must match the "
            f"raw-graph grouping contract; expected {int(group.src_pos_size)}, got {observed_pos_size}."
        )
    return observed_vocab_size, observed_pos_size


def _validate_group_state_bank_counts(
    *,
    group: EdgeShapeGroup,
    source_state_count: int,
    dest_state_count: int,
) -> None:
    expected_source_states = len(_local_state_indices(group.src_node_indices)[0])
    expected_dest_states = len(_local_state_indices(group.dst_node_indices)[0])
    if int(source_state_count) != expected_source_states:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} source state bank count "
            f"must match the structural unique source-node count {expected_source_states}; "
            f"got {int(source_state_count)}."
        )
    if int(dest_state_count) != expected_dest_states:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} destination state bank count "
            f"must match the structural unique destination-node count {expected_dest_states}; "
            f"got {int(dest_state_count)}."
        )


def _validate_token_position_source_pair(
    *,
    group_index: int,
    clean_state: TokenPositionSourceState,
    corrupt_state: TokenPositionSourceState,
    position_mask: Tensor,
) -> None:
    if clean_state.vocab_size != corrupt_state.vocab_size or clean_state.pos_size != corrupt_state.pos_size:
        raise ValueError(
            f"Edge-shape group {group_index} clean/corrupt token-position metadata must match."
        )
    expected_mask = position_mask.detach().to(dtype=torch.bool)
    clean_mask = clean_state.attention_mask.detach().to(dtype=torch.bool)
    corrupt_mask = corrupt_state.attention_mask.detach().to(dtype=torch.bool)
    if tuple(clean_mask.shape) != tuple(expected_mask.shape) or not torch.equal(
        clean_mask,
        expected_mask,
    ):
        raise ValueError(
            f"Edge-shape group {group_index} clean token-position attention_mask "
            "must match the shared position_mask."
        )
    if tuple(corrupt_mask.shape) != tuple(expected_mask.shape) or not torch.equal(
        corrupt_mask,
        expected_mask,
    ):
        raise ValueError(
            f"Edge-shape group {group_index} corrupt token-position attention_mask "
            "must match the shared position_mask."
        )


def _coerce_optional_group_values(
    value: object | None,
    *,
    group: EdgeShapeGroup,
    role: str,
    position_mask: Tensor,
    expected_states: int,
    expected_width: int,
    target_device: torch.device | None = None,
) -> Tensor | None:
    """Coerce an optional grouped dense role and validate its local bank shape."""
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(
            f"Grouped edge payload group {group.group_index} optional {role} "
            f"must be a tensor when present."
        )
    tensor = value.detach().to(dtype=torch.float32)
    if target_device is not None:
        tensor = tensor.to(device=target_device)
    if tensor.ndim == 3:
        expected_batch = int(position_mask.shape[0])
        expected_positions = int(position_mask.shape[1])
        if int(tensor.shape[0]) != expected_batch or int(tensor.shape[2]) != int(expected_width):
            raise ValueError(
                f"Grouped edge payload group {group.group_index} optional {role} "
                "must match [B, states, P, D] or [B, P, D] with "
                f"B={expected_batch}, P={expected_positions}, D={int(expected_width)}; "
                f"got {tuple(tensor.shape)}."
            )
        if int(tensor.shape[1]) == expected_positions:
            tensor = tensor.unsqueeze(1)
        elif expected_positions == 1:
            tensor = tensor.unsqueeze(2)
        else:
            raise ValueError(
                f"Grouped edge payload group {group.group_index} optional {role} "
                "must match [B, states, P, D] or [B, P, D] with "
                f"B={expected_batch}, P={expected_positions}, D={int(expected_width)}; "
                f"got {tuple(tensor.shape)}."
            )
    if tensor.ndim != 4:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} optional {role} "
            f"must have shape [B, states, P, D], got {tuple(tensor.shape)}."
        )
    expected_shape = (
        int(position_mask.shape[0]),
        int(expected_states),
        int(position_mask.shape[1]),
        int(expected_width),
    )
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} optional {role} "
            f"must have shape {expected_shape}, got {tuple(tensor.shape)}."
        )
    return tensor


def _coerce_required_group_values(
    value: object,
    *,
    group: EdgeShapeGroup,
    role: str,
    position_mask: Tensor,
    expected_width: int,
    target_device: torch.device | None = None,
) -> Tensor:
    """Coerce a required dense grouped role and validate its bank shape."""
    if not torch.is_tensor(value):
        raise TypeError(
            f"Grouped edge payload group {group.group_index} required {role} "
            "must be a tensor."
        )
    tensor = value.detach().to(dtype=torch.float32)
    if target_device is not None:
        tensor = tensor.to(device=target_device)
    if tensor.ndim == 3:
        expected_batch = int(position_mask.shape[0])
        expected_positions = int(position_mask.shape[1])
        if int(tensor.shape[0]) != expected_batch or int(tensor.shape[2]) != int(expected_width):
            raise ValueError(
                f"Grouped edge payload group {group.group_index} required {role} "
                "must match [B, states, P, D] or [B, P, D] with "
                f"B={expected_batch}, P={expected_positions}, D={int(expected_width)}; "
                f"got {tuple(tensor.shape)}."
            )
        if int(tensor.shape[1]) == expected_positions:
            tensor = tensor.unsqueeze(1)
        elif expected_positions == 1:
            tensor = tensor.unsqueeze(2)
        else:
            raise ValueError(
                f"Grouped edge payload group {group.group_index} required {role} "
                "must match [B, states, P, D] or [B, P, D] with "
                f"B={expected_batch}, P={expected_positions}, D={int(expected_width)}; "
                f"got {tuple(tensor.shape)}."
            )
    if tensor.ndim != 4:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} required {role} "
            f"must have shape [B, states, P, D], got {tuple(tensor.shape)}."
        )
    if int(tensor.shape[1]) <= 0:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} required {role} "
            "must expose at least one local state."
        )
    expected_batch = int(position_mask.shape[0])
    expected_positions = int(position_mask.shape[1])
    expected_shape_tail = (expected_positions, int(expected_width))
    if (
        int(tensor.shape[0]) != expected_batch
        or tuple(int(dim) for dim in tensor.shape[2:]) != expected_shape_tail
    ):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} required {role} "
            "must match [B, states, P, D] with "
            f"B={expected_batch}, P={expected_positions}, D={int(expected_width)}; "
            f"got {tuple(tensor.shape)}."
        )
    return tensor


def _coerce_group_token_ids(
    value: object,
    *,
    group: EdgeShapeGroup,
    role: str,
    position_mask: Tensor,
    target_device: torch.device | None = None,
) -> Tensor:
    """Coerce required token-position source ids and validate their ``[B, P]`` shape."""
    if not torch.is_tensor(value):
        raise TypeError(
            f"Grouped edge payload group {group.group_index} required {role} "
            "must be a tensor."
        )
    tensor = value.detach().to(dtype=torch.long)
    if target_device is not None:
        tensor = tensor.to(device=target_device)
    expected_shape = (int(position_mask.shape[0]), int(position_mask.shape[1]))
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Grouped edge payload group {group.group_index} required {role} "
            f"must have shape {expected_shape}, got {tuple(tensor.shape)}."
        )
    return tensor


def build_grouped_edge_dynamic_payload(
    raw_graph: RawGraphArtifact,
    component_features: ComponentEdgeFeatures,
) -> dict[str, Tensor]:
    """Convert per-node component features into tensor-only grouped edge payloads."""
    groups = build_edge_shape_groups(raw_graph)
    profile_mark(
        "grouped edge dynamic payload input",
        component_features.position_mask,
        num_groups=len(groups),
        num_nodes=int(raw_graph.num_nodes),
        num_edges=int(raw_graph.num_edges),
    )
    payload: dict[str, Tensor] = {
        grouped_edge_position_mask_key(): component_features.position_mask.to(
            device="cpu",
            dtype=torch.bool,
        )
    }
    for group in groups:
        keys = grouped_edge_payload_keys(group.group_index)
        source_node_indices, edge_source_state_indices = _local_state_indices(group.src_node_indices)
        dest_node_indices, edge_dest_state_indices = _local_state_indices(group.dst_node_indices)
        payload[keys["edge_source_state_indices"]] = torch.tensor(
            edge_source_state_indices,
            dtype=torch.long,
        )
        payload[keys["edge_dest_state_indices"]] = torch.tensor(
            edge_dest_state_indices,
            dtype=torch.long,
        )
        clean_states = [component_features.clean_by_node[idx] for idx in source_node_indices]
        corrupt_states = [component_features.corrupt_by_node[idx] for idx in source_node_indices]
        source_grad_states = [component_features.grad_by_node[idx] for idx in source_node_indices]
        dest_clean_states = [component_features.clean_by_node[idx] for idx in dest_node_indices]
        dest_corrupt_states = [component_features.corrupt_by_node[idx] for idx in dest_node_indices]
        dest_grad = torch.stack(
            [
                _dense_component_values(
                    component_features.grad_by_node[idx],
                    group_index=group.group_index,
                    role="destination gradient",
                ).to(
                    device="cpu",
                    dtype=torch.float32,
                )
                for idx in dest_node_indices
            ],
            dim=1,
        )

        uses_token_position_source = any(
            isinstance(state, TokenPositionSourceState) for state in clean_states
        )
        if uses_token_position_source:
            if not all(isinstance(state, TokenPositionSourceState) for state in clean_states):
                raise ValueError(
                    f"Edge-shape group {group.group_index} mixes token-position and dense sources."
                )
            if not all(isinstance(state, TokenPositionSourceState) for state in corrupt_states):
                raise ValueError(
                    f"Edge-shape group {group.group_index} mixes token-position and dense corrupt sources."
                )
            clean_state = clean_states[0]
            corrupt_state = corrupt_states[0]
            assert isinstance(clean_state, TokenPositionSourceState)
            assert isinstance(corrupt_state, TokenPositionSourceState)
            if len(source_node_indices) != 1:
                raise ValueError(
                    f"Edge-shape group {group.group_index} has multiple token-position source nodes."
                )
            if any(
                not torch.equal(clean_state.token_ids, other.token_ids)
                or not torch.equal(clean_state.attention_mask, other.attention_mask)
                or clean_state.vocab_size != other.vocab_size
                or clean_state.pos_size != other.pos_size
                for other in clean_states[1:]
            ):
                raise ValueError(
                    f"Edge-shape group {group.group_index} has non-uniform token-position clean states."
                )
            if any(
                not torch.equal(corrupt_state.token_ids, other.token_ids)
                or not torch.equal(corrupt_state.attention_mask, other.attention_mask)
                or corrupt_state.vocab_size != other.vocab_size
                or corrupt_state.pos_size != other.pos_size
                for other in corrupt_states[1:]
            ):
                raise ValueError(
                    f"Edge-shape group {group.group_index} has non-uniform token-position corrupt states."
                )
            _validate_token_position_source_pair(
                group_index=group.group_index,
                clean_state=clean_state,
                corrupt_state=corrupt_state,
                position_mask=component_features.position_mask,
            )
            payload[keys["source_clean_token_ids"]] = clean_state.token_ids.to(
                device="cpu",
                dtype=torch.long,
            )
            payload[keys["source_corrupt_token_ids"]] = corrupt_state.token_ids.to(
                device="cpu",
                dtype=torch.long,
            )
            payload[keys["source_vocab_size"]] = torch.tensor(
                clean_state.vocab_size,
                dtype=torch.long,
            )
            payload[keys["source_pos_size"]] = torch.tensor(
                clean_state.pos_size,
                dtype=torch.long,
            )
        else:
            payload[keys["source_clean"]] = torch.stack(
                [
                    _dense_component_values(
                        state,
                        group_index=group.group_index,
                        role="clean source",
                    ).to(device="cpu", dtype=torch.float32)
                    for state in clean_states
                ],
                dim=1,
            )
            payload[keys["source_corrupt"]] = torch.stack(
                [
                    _dense_component_values(
                        state,
                        group_index=group.group_index,
                        role="corrupt source",
                    ).to(device="cpu", dtype=torch.float32)
                    for state in corrupt_states
                ],
                dim=1,
            )
        payload[keys["dest_grad"]] = dest_grad
        source_grad = _stack_optional_dense_component_values(
            source_grad_states,
            group_index=group.group_index,
            role="source gradient",
        )
        if source_grad is not None:
            payload[keys["source_grad"]] = source_grad
        dest_clean = _stack_optional_dense_component_values(
            dest_clean_states,
            group_index=group.group_index,
            role="destination clean activation",
        )
        dest_corrupt = _stack_optional_dense_component_values(
            dest_corrupt_states,
            group_index=group.group_index,
            role="destination corrupt activation",
        )
        if (dest_clean is None) != (dest_corrupt is None):
            raise ValueError(
                f"Edge-shape group {group.group_index} has mismatched destination clean/corrupt banks."
            )
        if dest_clean is not None and dest_corrupt is not None:
            payload[keys["dest_clean"]] = dest_clean
            payload[keys["dest_corrupt"]] = dest_corrupt
    profile_mark(
        "grouped edge dynamic payload output",
        *payload.values(),
        num_groups=len(groups),
        payload_keys=len(payload),
        num_nodes=int(raw_graph.num_nodes),
        num_edges=int(raw_graph.num_edges),
    )
    return payload


def load_grouped_edge_dynamic_payload(
    raw_graph: RawGraphArtifact,
    payload: Mapping[str, object],
) -> tuple[EdgeShapeGroupPayload, ...]:
    """Load a grouped edge payload written by ``build_grouped_edge_dynamic_payload``."""
    validate_raw_graph_artifact(raw_graph)
    shared_position_mask = payload.get(grouped_edge_position_mask_key())
    groups: list[EdgeShapeGroupPayload] = []
    for group in build_edge_shape_groups(raw_graph):
        keys = grouped_edge_payload_keys(group.group_index)
        edge_source_state_indices = payload.get(keys["edge_source_state_indices"])
        edge_dest_state_indices = payload.get(keys["edge_dest_state_indices"])
        source_clean = payload.get(keys["source_clean"])
        source_corrupt = payload.get(keys["source_corrupt"])
        dest_grad = payload.get(keys["dest_grad"])
        source_grad = payload.get(keys["source_grad"])
        dest_clean = payload.get(keys["dest_clean"])
        dest_corrupt = payload.get(keys["dest_corrupt"])
        source_clean_token_ids = payload.get(keys["source_clean_token_ids"])
        source_corrupt_token_ids = payload.get(keys["source_corrupt_token_ids"])
        source_vocab_size = payload.get(keys["source_vocab_size"])
        source_pos_size = payload.get(keys["source_pos_size"])
        has_dense_source, has_token_source = _resolve_group_source_payload_kind(
            group_index=group.group_index,
            source_clean=source_clean,
            source_corrupt=source_corrupt,
            source_clean_token_ids=source_clean_token_ids,
            source_corrupt_token_ids=source_corrupt_token_ids,
            source_vocab_size=source_vocab_size,
            source_pos_size=source_pos_size,
        )
        (
            edge_source_state_indices,
            edge_dest_state_indices,
        ) = _resolve_group_local_state_index_tensors(
            group=group,
            edge_source_state_indices=edge_source_state_indices,
            edge_dest_state_indices=edge_dest_state_indices,
        )
        if (
            not torch.is_tensor(dest_grad)
            or not (has_dense_source or has_token_source)
        ):
            raise KeyError(f"Grouped edge payload is missing tensors for group {group.group_index}.")
        inferred = source_clean if has_dense_source else source_clean_token_ids
        assert torch.is_tensor(inferred)
        position_mask = _resolve_group_position_mask(
            shared_position_mask,
            inferred=inferred,
            group_index=group.group_index,
        )

        source_clean_tensor: Tensor | None
        source_corrupt_tensor: Tensor | None
        if has_dense_source:
            assert torch.is_tensor(source_clean)
            assert torch.is_tensor(source_corrupt)
            source_clean_tensor = _coerce_required_group_values(
                source_clean,
                group=group,
                role="source_clean",
                position_mask=position_mask,
                expected_width=group.source_dim,
            )
            source_corrupt_tensor = _coerce_required_group_values(
                source_corrupt,
                group=group,
                role="source_corrupt",
                position_mask=position_mask,
                expected_width=group.source_dim,
            )
            if tuple(source_corrupt_tensor.shape) != tuple(source_clean_tensor.shape):
                raise ValueError(
                    f"Grouped edge payload group {group.group_index} required source_corrupt "
                    f"must match source_clean shape {tuple(source_clean_tensor.shape)}, "
                    f"got {tuple(source_corrupt_tensor.shape)}."
                )
        else:
            source_clean_tensor = None
            source_corrupt_tensor = None
            source_clean_token_ids = _coerce_group_token_ids(
                source_clean_token_ids,
                group=group,
                role="source_clean_token_ids",
                position_mask=position_mask,
            )
            source_corrupt_token_ids = _coerce_group_token_ids(
                source_corrupt_token_ids,
                group=group,
                role="source_corrupt_token_ids",
                position_mask=position_mask,
            )
        resolved_source_vocab_size: int | None = None
        resolved_source_pos_size: int | None = None
        if has_token_source:
            resolved_source_vocab_size, resolved_source_pos_size = (
                _validate_group_token_source_metadata(
                    group=group,
                    source_vocab_size=source_vocab_size,
                    source_pos_size=source_pos_size,
                )
            )
        dest_grad_tensor = _coerce_required_group_values(
            dest_grad,
            group=group,
            role="dest_grad",
            position_mask=position_mask,
            expected_width=group.dest_dim,
        )
        source_state_count = (
            1
            if not has_dense_source
            else int(source_clean_tensor.shape[1])
        )
        dest_state_count = int(dest_grad_tensor.shape[1])
        _validate_group_state_bank_counts(
            group=group,
            source_state_count=source_state_count,
            dest_state_count=dest_state_count,
        )
        source_grad_tensor = _coerce_optional_group_values(
            source_grad,
            group=group,
            role="source_grad",
            position_mask=position_mask,
            expected_states=source_state_count,
            expected_width=group.source_dim,
        )
        dest_clean_tensor = _coerce_optional_group_values(
            dest_clean,
            group=group,
            role="dest_clean",
            position_mask=position_mask,
            expected_states=dest_state_count,
            expected_width=group.dest_dim,
        )
        dest_corrupt_tensor = _coerce_optional_group_values(
            dest_corrupt,
            group=group,
            role="dest_corrupt",
            position_mask=position_mask,
            expected_states=dest_state_count,
            expected_width=group.dest_dim,
        )
        if (dest_clean_tensor is None) != (dest_corrupt_tensor is None):
            raise ValueError(
                f"Grouped edge payload group {group.group_index} must provide "
                "dest_clean and dest_corrupt together."
            )
        _validate_group_local_state_indices(
            group=group,
            edge_source_state_indices=edge_source_state_indices,
            edge_dest_state_indices=edge_dest_state_indices,
            num_source_states=source_state_count,
            num_dest_states=dest_state_count,
        )
        groups.append(
            EdgeShapeGroupPayload(
                group_index=group.group_index,
                edge_indices=torch.tensor(group.edge_indices, dtype=torch.long),
                edge_source_state_indices=edge_source_state_indices.detach().to(dtype=torch.long),
                edge_dest_state_indices=edge_dest_state_indices.detach().to(dtype=torch.long),
                source_clean=source_clean_tensor,
                source_corrupt=source_corrupt_tensor,
                dest_grad=dest_grad_tensor,
                position_mask=position_mask,
                source_clean_token_ids=(
                    None
                    if not has_token_source
                    else source_clean_token_ids
                ),
                source_corrupt_token_ids=(
                    None
                    if not has_token_source
                    else source_corrupt_token_ids
                ),
                source_vocab_size=(
                    None
                    if not has_token_source
                    else resolved_source_vocab_size
                ),
                source_pos_size=(
                    None
                    if not has_token_source
                    else resolved_source_pos_size
                ),
                source_grad=source_grad_tensor,
                dest_clean=dest_clean_tensor,
                dest_corrupt=dest_corrupt_tensor,
            )
        )
    return tuple(groups)


def load_one_grouped_edge_payload(
    raw_graph: RawGraphArtifact,
    payload: Mapping[str, object],
    *,
    group: EdgeShapeGroup,
    device: str | torch.device | None = None,
) -> EdgeShapeGroupPayload:
    """Load one grouped edge payload, optionally moving it to ``device``."""
    validate_raw_graph_artifact(raw_graph)
    keys = grouped_edge_payload_keys(group.group_index)
    edge_source_state_indices = payload.get(keys["edge_source_state_indices"])
    edge_dest_state_indices = payload.get(keys["edge_dest_state_indices"])
    source_clean = payload.get(keys["source_clean"])
    source_corrupt = payload.get(keys["source_corrupt"])
    dest_grad = payload.get(keys["dest_grad"])
    source_grad = payload.get(keys["source_grad"])
    dest_clean = payload.get(keys["dest_clean"])
    dest_corrupt = payload.get(keys["dest_corrupt"])
    source_clean_token_ids = payload.get(keys["source_clean_token_ids"])
    source_corrupt_token_ids = payload.get(keys["source_corrupt_token_ids"])
    source_vocab_size = payload.get(keys["source_vocab_size"])
    source_pos_size = payload.get(keys["source_pos_size"])
    shared_position_mask = payload.get(grouped_edge_position_mask_key())
    has_dense_source, has_token_source = _resolve_group_source_payload_kind(
        group_index=group.group_index,
        source_clean=source_clean,
        source_corrupt=source_corrupt,
        source_clean_token_ids=source_clean_token_ids,
        source_corrupt_token_ids=source_corrupt_token_ids,
        source_vocab_size=source_vocab_size,
        source_pos_size=source_pos_size,
    )
    (
        edge_source_state_indices,
        edge_dest_state_indices,
    ) = _resolve_group_local_state_index_tensors(
        group=group,
        edge_source_state_indices=edge_source_state_indices,
        edge_dest_state_indices=edge_dest_state_indices,
    )
    if (
        not torch.is_tensor(dest_grad)
        or not (has_dense_source or has_token_source)
    ):
        raise KeyError(f"Grouped edge payload is missing tensors for group {group.group_index}.")
    target_device = None if device is None else torch.device(device)
    if target_device is not None and target_device.type == "cuda" and not torch.cuda.is_available():
        target_device = None

    def _coerce_long(value: Tensor) -> Tensor:
        tensor = value.detach().to(dtype=torch.long)
        if target_device is not None:
            tensor = tensor.to(device=target_device)
        return tensor

    inferred = source_clean if has_dense_source else source_clean_token_ids
    assert torch.is_tensor(inferred)
    position_mask = _resolve_group_position_mask(
        shared_position_mask,
        inferred=inferred,
        group_index=group.group_index,
    )
    if target_device is not None:
        position_mask = position_mask.to(device=target_device)

    source_clean_tensor: Tensor | None
    source_corrupt_tensor: Tensor | None
    if has_dense_source:
        assert torch.is_tensor(source_clean)
        assert torch.is_tensor(source_corrupt)
        source_clean_tensor = _coerce_required_group_values(
            source_clean,
            group=group,
            role="source_clean",
            position_mask=position_mask,
            expected_width=group.source_dim,
            target_device=target_device,
        )
        source_corrupt_tensor = _coerce_required_group_values(
            source_corrupt,
            group=group,
            role="source_corrupt",
            position_mask=position_mask,
            expected_width=group.source_dim,
            target_device=target_device,
        )
        if tuple(source_corrupt_tensor.shape) != tuple(source_clean_tensor.shape):
            raise ValueError(
                f"Grouped edge payload group {group.group_index} required source_corrupt "
                f"must match source_clean shape {tuple(source_clean_tensor.shape)}, "
                f"got {tuple(source_corrupt_tensor.shape)}."
            )
    else:
        source_clean_tensor = None
        source_corrupt_tensor = None
        source_clean_token_ids = _coerce_group_token_ids(
            source_clean_token_ids,
            group=group,
            role="source_clean_token_ids",
            position_mask=position_mask,
            target_device=target_device,
        )
        source_corrupt_token_ids = _coerce_group_token_ids(
            source_corrupt_token_ids,
            group=group,
            role="source_corrupt_token_ids",
            position_mask=position_mask,
            target_device=target_device,
        )
    resolved_source_vocab_size: int | None = None
    resolved_source_pos_size: int | None = None
    if has_token_source:
        resolved_source_vocab_size, resolved_source_pos_size = (
            _validate_group_token_source_metadata(
                group=group,
                source_vocab_size=source_vocab_size,
                source_pos_size=source_pos_size,
            )
        )
    dest_grad_tensor = _coerce_required_group_values(
        dest_grad,
        group=group,
        role="dest_grad",
        position_mask=position_mask,
        expected_width=group.dest_dim,
        target_device=target_device,
    )
    source_state_count = (
        1
        if not has_dense_source
        else int(source_clean_tensor.shape[1])
    )
    dest_state_count = int(dest_grad_tensor.shape[1])
    _validate_group_state_bank_counts(
        group=group,
        source_state_count=source_state_count,
        dest_state_count=dest_state_count,
    )
    source_grad_tensor = _coerce_optional_group_values(
        source_grad,
        group=group,
        role="source_grad",
        position_mask=position_mask,
        expected_states=source_state_count,
        expected_width=group.source_dim,
        target_device=target_device,
    )
    dest_clean_tensor = _coerce_optional_group_values(
        dest_clean,
        group=group,
        role="dest_clean",
        position_mask=position_mask,
        expected_states=dest_state_count,
        expected_width=group.dest_dim,
        target_device=target_device,
    )
    dest_corrupt_tensor = _coerce_optional_group_values(
        dest_corrupt,
        group=group,
        role="dest_corrupt",
        position_mask=position_mask,
        expected_states=dest_state_count,
        expected_width=group.dest_dim,
        target_device=target_device,
    )
    if (dest_clean_tensor is None) != (dest_corrupt_tensor is None):
        raise ValueError(
            f"Grouped edge payload group {group.group_index} must provide "
            "dest_clean and dest_corrupt together."
        )
    _validate_group_local_state_indices(
        group=group,
        edge_source_state_indices=edge_source_state_indices,
        edge_dest_state_indices=edge_dest_state_indices,
        num_source_states=source_state_count,
        num_dest_states=dest_state_count,
    )

    return EdgeShapeGroupPayload(
        group_index=group.group_index,
        edge_indices=torch.tensor(group.edge_indices, dtype=torch.long, device=target_device),
        edge_source_state_indices=_coerce_long(edge_source_state_indices),
        edge_dest_state_indices=_coerce_long(edge_dest_state_indices),
        source_clean=source_clean_tensor,
        source_corrupt=source_corrupt_tensor,
        dest_grad=dest_grad_tensor,
        position_mask=position_mask,
        source_clean_token_ids=(
            None if not has_token_source else source_clean_token_ids
        ),
        source_corrupt_token_ids=(
            None if not has_token_source else source_corrupt_token_ids
        ),
        source_vocab_size=(
            None if not has_token_source else resolved_source_vocab_size
        ),
        source_pos_size=(
            None if not has_token_source else resolved_source_pos_size
        ),
        source_grad=source_grad_tensor,
        dest_clean=dest_clean_tensor,
        dest_corrupt=dest_corrupt_tensor,
    )


def compose_edge_operator(write_matrix: Tensor, read_matrix: Tensor) -> Tensor:
    """Return the destination-by-source operator used by the SVD edge lift."""
    if write_matrix.ndim != 2 or read_matrix.ndim != 2:
        raise ValueError(
            "compose_edge_operator expects 2D write/read matrices, "
            f"got {tuple(write_matrix.shape)} and {tuple(read_matrix.shape)}"
        )
    if write_matrix.shape[1] != read_matrix.shape[0]:
        raise ValueError(
            "write/read dimensions do not align: "
            f"{tuple(write_matrix.shape)} vs {tuple(read_matrix.shape)}"
        )
    return read_matrix.transpose(0, 1) @ write_matrix.transpose(0, 1)


def build_token_position_source_coefficients(
    *,
    token_ids: Tensor,
    vocab_size: int,
    pos_size: int,
    target_width: int | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return exact token-position source coefficients as a dense ``[B, P, D]`` tensor."""
    if token_ids.ndim != 2:
        raise ValueError(
            "Token-position source coefficients require token_ids with shape [B, P], "
            f"got {tuple(token_ids.shape)}."
        )
    token_vocab = int(vocab_size)
    pos_basis_dim = int(pos_size)
    if token_vocab <= 0:
        raise ValueError(
            "Token-position source coefficients require positive vocab_size, "
            f"got {token_vocab}."
        )
    if pos_basis_dim < 0:
        raise ValueError(
            "Token-position source coefficients require non-negative pos_size, "
            f"got {pos_basis_dim}."
        )
    source_dim = token_vocab + pos_basis_dim
    resolved_width = source_dim if target_width is None else int(target_width)
    if resolved_width < source_dim:
        raise ValueError(
            "Token-position source coefficient width must cover the full source space; "
            f"got target_width={resolved_width} for source_dim={source_dim}."
        )
    target_device = token_ids.device if device is None else torch.device(device)
    batch_size, num_positions = token_ids.shape
    coefficients = torch.zeros(
        (batch_size, num_positions, resolved_width),
        dtype=dtype,
        device=target_device,
    )
    token_ids_long = token_ids.to(device=target_device, dtype=torch.long)
    if token_ids_long.numel():
        min_token = int(token_ids_long.min().item())
        max_token = int(token_ids_long.max().item())
        if min_token < 0 or max_token >= token_vocab:
            raise ValueError(
                "Token-position source coefficients token ids must fall in "
                f"[0, {token_vocab}), got min={min_token} max={max_token}."
            )
    if pos_basis_dim > 0 and num_positions > pos_basis_dim:
        raise ValueError(
            "Token-position source coefficients position metadata cannot represent all prompt positions exactly: "
            f"num_positions={num_positions} pos_size={pos_basis_dim}."
        )
    coefficients.scatter_(2, token_ids_long.unsqueeze(-1), 1.0)
    if pos_basis_dim > 0:
        position_coefficients = torch.zeros(
            (num_positions, pos_basis_dim),
            dtype=dtype,
            device=target_device,
        )
        clamped_positions = torch.arange(
            num_positions,
            dtype=torch.long,
            device=target_device,
        )
        position_coefficients.scatter_(1, clamped_positions.unsqueeze(-1), 1.0)
        coefficients[:, :, token_vocab:source_dim] += position_coefficients.unsqueeze(0)
    return coefficients


