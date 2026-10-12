"""Group edges by operator shape and stack the node states of each group.

Edges whose writer and reader matrices have the same shapes form one edge group.
The payload stores the input node state as token indices.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from mi.graphs.component_space_features import (
    ComponentEdgeFeatures,
    TokenPositionSourceState,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    validate_raw_graph_artifact,
)


@dataclass(frozen=True)
class EdgeShapeGroup:
    """Edges with the same writer and reader matrix shapes and source state fields."""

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
    """Stacked node states and edge state indices of one edge group."""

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
    """Group edges by ``operator_shape_key``, with groups sorted by key and edges by index."""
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
    """Return the payload keys of one edge group."""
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
    """Return the payload key of the position mask shared by all edge groups."""
    return "position_mask"


def _dense_component_values(
    state: object | None,
    *,
    group_index: int,
    role: str,
) -> Tensor:
    """Return the dense values of a node state or tensor."""
    if state is None:
        raise ValueError(f"Edge group {group_index} is missing the dense {role} state.")
    if torch.is_tensor(state):
        return state
    values = getattr(state, "values", None)
    if torch.is_tensor(values):
        return values
    raise ValueError(
        f"Edge group {group_index} expected dense {role} state values, "
        f"got {type(state).__name__}."
    )


def _stack_optional_dense_component_values(
    states: list[object | None],
    *,
    group_index: int,
    role: str,
) -> Tensor | None:
    """Stack dense node states, or return None if any state is missing."""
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


def _local_state_indices(
    node_indices: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the unique node indices in order of first use, and the position of each edge's node in that list."""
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
    """Return the expected source and destination state index of each edge in a group."""
    _source_nodes, edge_source_state_indices = _local_state_indices(
        group.src_node_indices
    )
    _dest_nodes, edge_dest_state_indices = _local_state_indices(group.dst_node_indices)
    return (
        torch.tensor(edge_source_state_indices, dtype=torch.long),
        torch.tensor(edge_dest_state_indices, dtype=torch.long),
    )


def _infer_group_batch_and_positions(
    inferred: Tensor, *, group_index: int
) -> tuple[int, int]:
    """Return the batch size and number of positions of a source tensor."""
    if inferred.ndim == 2:
        return int(inferred.shape[0]), int(inferred.shape[1])
    if inferred.ndim == 3:
        return int(inferred.shape[0]), int(inferred.shape[1])
    if inferred.ndim == 4:
        return int(inferred.shape[0]), int(inferred.shape[2])
    raise ValueError(
        f"Edge group {group_index} has a source tensor with unsupported rank {inferred.ndim}."
    )


def _resolve_group_position_mask(
    shared_position_mask: object | None,
    *,
    inferred: Tensor,
    group_index: int,
) -> Tensor:
    """Return the shared position mask after checking it against a source tensor."""
    batch_size, num_positions = _infer_group_batch_and_positions(
        inferred,
        group_index=group_index,
    )
    if shared_position_mask is None:
        raise KeyError(
            "Grouped edge payload is missing the position_mask tensor needed by "
            f"edge group {group_index}."
        )
    if not torch.is_tensor(shared_position_mask):
        raise TypeError("Grouped edge payload position_mask must be a tensor.")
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
                f"Grouped edge payload position_mask has shape {tuple(position_mask.shape)}, "
                f"which does not match shape {(inferred_batch, inferred_middle)} "
                f"of edge group {group_index}."
            )
        if not bool(position_mask.any().item()):
            raise ValueError(
                "Grouped edge payload position_mask must contain at least one valid position."
            )
        return position_mask
    if tuple(position_mask.shape) != (batch_size, num_positions):
        raise ValueError(
            f"Grouped edge payload position_mask has shape {tuple(position_mask.shape)}, "
            f"which does not match shape {(batch_size, num_positions)} "
            f"of edge group {group_index}."
        )
    if not bool(position_mask.any().item()):
        raise ValueError(
            "Grouped edge payload position_mask must contain at least one valid position."
        )
    return position_mask


def _resolve_group_local_state_index_tensors(
    *,
    group: EdgeShapeGroup,
    edge_source_state_indices: object | None,
    edge_dest_state_indices: object | None,
) -> tuple[Tensor, Tensor]:
    """Return the state index tensors of a group, or the expected indices if both are missing."""
    source_key = grouped_edge_payload_keys(group.group_index)[
        "edge_source_state_indices"
    ]
    dest_key = grouped_edge_payload_keys(group.group_index)["edge_dest_state_indices"]
    if edge_source_state_indices is None and edge_dest_state_indices is None:
        return _default_group_local_state_indices(group)
    if edge_source_state_indices is None or edge_dest_state_indices is None:
        missing_key = source_key if edge_source_state_indices is None else dest_key
        present_key = dest_key if edge_source_state_indices is None else source_key
        raise KeyError(
            f"Edge group {group.group_index} payload has {present_key} "
            f"but is missing {missing_key}."
        )
    if not torch.is_tensor(edge_source_state_indices) or not torch.is_tensor(
        edge_dest_state_indices
    ):
        raise TypeError(
            f"Edge group {group.group_index} payload entries {source_key} and "
            f"{dest_key} must be tensors."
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
    """Return whether a group payload has complete dense or token index source states."""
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
            f"Edge group {group_index} payload mixes dense and token index source states."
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
    """Check the state indices of each edge against the expected indices and state counts."""
    expected_len = len(group.edge_indices)
    if tuple(edge_source_state_indices.shape) != (expected_len,):
        raise ValueError(
            f"Expected source state indices of shape ({expected_len},) for edge group "
            f"{group.group_index}, got {tuple(edge_source_state_indices.shape)}."
        )
    if tuple(edge_dest_state_indices.shape) != (expected_len,):
        raise ValueError(
            f"Expected destination state indices of shape ({expected_len},) for edge group "
            f"{group.group_index}, got {tuple(edge_dest_state_indices.shape)}."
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
    if (
        source_indices_cpu.dtype not in integer_dtypes
        or dest_indices_cpu.dtype not in integer_dtypes
    ):
        raise ValueError(
            f"Edge group {group.group_index} state indices must have an integer dtype."
        )
    expected_source_state_indices, expected_dest_state_indices = (
        _default_group_local_state_indices(group)
    )
    source_indices_long = source_indices_cpu.to(dtype=torch.long)
    dest_indices_long = dest_indices_cpu.to(dtype=torch.long)
    if not torch.equal(source_indices_long, expected_source_state_indices):
        raise ValueError(
            f"Expected source state indices {expected_source_state_indices.tolist()} "
            f"for edge group {group.group_index}, got {source_indices_long.tolist()}."
        )
    if not torch.equal(dest_indices_long, expected_dest_state_indices):
        raise ValueError(
            f"Expected destination state indices {expected_dest_state_indices.tolist()} "
            f"for edge group {group.group_index}, got {dest_indices_long.tolist()}."
        )
    if int(source_indices_long.numel()) > 0:
        min_source = int(source_indices_long.min().item())
        max_source = int(source_indices_long.max().item())
        if min_source < 0 or max_source >= int(num_source_states):
            raise ValueError(
                f"Edge group {group.group_index} source state indices must be in "
                f"[0, {int(num_source_states)}), got min={min_source} max={max_source}."
            )
    if int(dest_indices_long.numel()) > 0:
        min_dest = int(dest_indices_long.min().item())
        max_dest = int(dest_indices_long.max().item())
        if min_dest < 0 or max_dest >= int(num_dest_states):
            raise ValueError(
                f"Edge group {group.group_index} destination state indices must be in "
                f"[0, {int(num_dest_states)}), got min={min_dest} max={max_dest}."
            )


def _validate_group_token_source_metadata(
    *,
    group: EdgeShapeGroup,
    source_vocab_size: object,
    source_pos_size: object,
) -> tuple[int, int]:
    """Check the saved vocabulary and position sizes against the edge group."""
    if not torch.is_tensor(source_vocab_size) or not torch.is_tensor(source_pos_size):
        raise KeyError(
            f"Edge group {group.group_index} payload is missing source_vocab_size or source_pos_size."
        )
    observed_vocab_size = int(source_vocab_size.detach().item())
    observed_pos_size = int(source_pos_size.detach().item())
    if observed_vocab_size != int(group.src_vocab_size):
        raise ValueError(
            f"Expected source_vocab_size {int(group.src_vocab_size)} for edge group "
            f"{group.group_index}, got {observed_vocab_size}."
        )
    if observed_pos_size != int(group.src_pos_size):
        raise ValueError(
            f"Expected source_pos_size {int(group.src_pos_size)} for edge group "
            f"{group.group_index}, got {observed_pos_size}."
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
            f"Expected {expected_source_states} source states for edge group "
            f"{group.group_index}, got {int(source_state_count)}."
        )
    if int(dest_state_count) != expected_dest_states:
        raise ValueError(
            f"Expected {expected_dest_states} destination states for edge group "
            f"{group.group_index}, got {int(dest_state_count)}."
        )


def _validate_token_position_source_pair(
    *,
    group_index: int,
    clean_state: TokenPositionSourceState,
    corrupt_state: TokenPositionSourceState,
    position_mask: Tensor,
) -> None:
    if (
        clean_state.vocab_size != corrupt_state.vocab_size
        or clean_state.pos_size != corrupt_state.pos_size
    ):
        raise ValueError(
            f"Edge group {group_index} clean and corrupted token index states have different sizes."
        )
    expected_mask = position_mask.detach().to(dtype=torch.bool)
    clean_mask = clean_state.attention_mask.detach().to(dtype=torch.bool)
    corrupt_mask = corrupt_state.attention_mask.detach().to(dtype=torch.bool)
    if tuple(clean_mask.shape) != tuple(expected_mask.shape) or not torch.equal(
        clean_mask,
        expected_mask,
    ):
        raise ValueError(
            f"Edge group {group_index} clean token index attention_mask "
            "must match position_mask."
        )
    if tuple(corrupt_mask.shape) != tuple(expected_mask.shape) or not torch.equal(
        corrupt_mask,
        expected_mask,
    ):
        raise ValueError(
            f"Edge group {group_index} corrupted token index attention_mask "
            "must match position_mask."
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
    """Return an optional dense state tensor as float32 with shape ``[B, states, P, D]``."""
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"Edge group {group.group_index} {role} must be a tensor.")
    tensor = value.detach().to(dtype=torch.float32)
    if target_device is not None:
        tensor = tensor.to(device=target_device)
    if tensor.ndim == 3:
        expected_batch = int(position_mask.shape[0])
        expected_positions = int(position_mask.shape[1])
        if int(tensor.shape[0]) != expected_batch or int(tensor.shape[2]) != int(
            expected_width
        ):
            raise ValueError(
                f"Edge group {group.group_index} {role} must have shape "
                f"[B, states, P, D] or [B, P, D] with B={expected_batch}, "
                f"P={expected_positions}, D={int(expected_width)}, got {tuple(tensor.shape)}."
            )
        if int(tensor.shape[1]) == expected_positions:
            tensor = tensor.unsqueeze(1)
        elif expected_positions == 1:
            tensor = tensor.unsqueeze(2)
        else:
            raise ValueError(
                f"Edge group {group.group_index} {role} must have shape "
                f"[B, states, P, D] or [B, P, D] with B={expected_batch}, "
                f"P={expected_positions}, D={int(expected_width)}, got {tuple(tensor.shape)}."
            )
    if tensor.ndim != 4:
        raise ValueError(
            f"Edge group {group.group_index} {role} must have shape "
            f"[B, states, P, D], got {tuple(tensor.shape)}."
        )
    expected_shape = (
        int(position_mask.shape[0]),
        int(expected_states),
        int(position_mask.shape[1]),
        int(expected_width),
    )
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Edge group {group.group_index} {role} must have shape "
            f"{expected_shape}, got {tuple(tensor.shape)}."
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
    """Return a dense state tensor as float32 with shape ``[B, states, P, D]``."""
    if not torch.is_tensor(value):
        raise TypeError(f"Edge group {group.group_index} {role} must be a tensor.")
    tensor = value.detach().to(dtype=torch.float32)
    if target_device is not None:
        tensor = tensor.to(device=target_device)
    if tensor.ndim == 3:
        expected_batch = int(position_mask.shape[0])
        expected_positions = int(position_mask.shape[1])
        if int(tensor.shape[0]) != expected_batch or int(tensor.shape[2]) != int(
            expected_width
        ):
            raise ValueError(
                f"Edge group {group.group_index} {role} must have shape "
                f"[B, states, P, D] or [B, P, D] with B={expected_batch}, "
                f"P={expected_positions}, D={int(expected_width)}, got {tuple(tensor.shape)}."
            )
        if int(tensor.shape[1]) == expected_positions:
            tensor = tensor.unsqueeze(1)
        elif expected_positions == 1:
            tensor = tensor.unsqueeze(2)
        else:
            raise ValueError(
                f"Edge group {group.group_index} {role} must have shape "
                f"[B, states, P, D] or [B, P, D] with B={expected_batch}, "
                f"P={expected_positions}, D={int(expected_width)}, got {tuple(tensor.shape)}."
            )
    if tensor.ndim != 4:
        raise ValueError(
            f"Edge group {group.group_index} {role} must have shape "
            f"[B, states, P, D], got {tuple(tensor.shape)}."
        )
    if int(tensor.shape[1]) <= 0:
        raise ValueError(
            f"Edge group {group.group_index} {role} must contain at least one state."
        )
    expected_batch = int(position_mask.shape[0])
    expected_positions = int(position_mask.shape[1])
    expected_shape_tail = (expected_positions, int(expected_width))
    if (
        int(tensor.shape[0]) != expected_batch
        or tuple(int(dim) for dim in tensor.shape[2:]) != expected_shape_tail
    ):
        raise ValueError(
            f"Edge group {group.group_index} {role} must have shape "
            f"[B, states, P, D] with B={expected_batch}, P={expected_positions}, "
            f"D={int(expected_width)}, got {tuple(tensor.shape)}."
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
    """Return token indices as int64 after checking their ``[B, P]`` shape."""
    if not torch.is_tensor(value):
        raise TypeError(f"Edge group {group.group_index} {role} must be a tensor.")
    tensor = value.detach().to(dtype=torch.long)
    if target_device is not None:
        tensor = tensor.to(device=target_device)
    expected_shape = (int(position_mask.shape[0]), int(position_mask.shape[1]))
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Edge group {group.group_index} {role} must have shape "
            f"{expected_shape}, got {tuple(tensor.shape)}."
        )
    return tensor


def build_grouped_edge_dynamic_payload(
    raw_graph: RawGraphArtifact,
    component_features: ComponentEdgeFeatures,
) -> dict[str, Tensor]:
    """Stack the node states of each edge group into a dictionary of CPU tensors."""
    groups = build_edge_shape_groups(raw_graph)
    payload: dict[str, Tensor] = {
        grouped_edge_position_mask_key(): component_features.position_mask.to(
            device="cpu",
            dtype=torch.bool,
        )
    }
    for group in groups:
        keys = grouped_edge_payload_keys(group.group_index)
        source_node_indices, edge_source_state_indices = _local_state_indices(
            group.src_node_indices
        )
        dest_node_indices, edge_dest_state_indices = _local_state_indices(
            group.dst_node_indices
        )
        payload[keys["edge_source_state_indices"]] = torch.tensor(
            edge_source_state_indices,
            dtype=torch.long,
        )
        payload[keys["edge_dest_state_indices"]] = torch.tensor(
            edge_dest_state_indices,
            dtype=torch.long,
        )
        clean_states = [
            component_features.clean_by_node[idx] for idx in source_node_indices
        ]
        corrupt_states = [
            component_features.corrupt_by_node[idx] for idx in source_node_indices
        ]
        source_grad_states = [
            component_features.grad_by_node[idx] for idx in source_node_indices
        ]
        dest_clean_states = [
            component_features.clean_by_node[idx] for idx in dest_node_indices
        ]
        dest_corrupt_states = [
            component_features.corrupt_by_node[idx] for idx in dest_node_indices
        ]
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
            if not all(
                isinstance(state, TokenPositionSourceState) for state in clean_states
            ):
                raise ValueError(
                    f"Edge group {group.group_index} mixes token index and dense source states."
                )
            if not all(
                isinstance(state, TokenPositionSourceState) for state in corrupt_states
            ):
                raise ValueError(
                    f"Edge group {group.group_index} mixes token index and dense corrupted source states."
                )
            clean_state = clean_states[0]
            corrupt_state = corrupt_states[0]
            assert isinstance(clean_state, TokenPositionSourceState)
            assert isinstance(corrupt_state, TokenPositionSourceState)
            if len(source_node_indices) != 1:
                raise ValueError(
                    f"Edge group {group.group_index} has more than one token index source node."
                )
            if any(
                not torch.equal(clean_state.token_ids, other.token_ids)
                or not torch.equal(clean_state.attention_mask, other.attention_mask)
                or clean_state.vocab_size != other.vocab_size
                or clean_state.pos_size != other.pos_size
                for other in clean_states[1:]
            ):
                raise ValueError(
                    f"Edge group {group.group_index} has different clean token index states."
                )
            if any(
                not torch.equal(corrupt_state.token_ids, other.token_ids)
                or not torch.equal(corrupt_state.attention_mask, other.attention_mask)
                or corrupt_state.vocab_size != other.vocab_size
                or corrupt_state.pos_size != other.pos_size
                for other in corrupt_states[1:]
            ):
                raise ValueError(
                    f"Edge group {group.group_index} has different corrupted token index states."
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
                        role="corrupted source",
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
            role="destination corrupted activation",
        )
        if (dest_clean is None) != (dest_corrupt is None):
            raise ValueError(
                f"Edge group {group.group_index} must have both or neither of the destination clean and corrupted states."
            )
        if dest_clean is not None and dest_corrupt is not None:
            payload[keys["dest_clean"]] = dest_clean
            payload[keys["dest_corrupt"]] = dest_corrupt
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
        if not torch.is_tensor(dest_grad) or not (has_dense_source or has_token_source):
            raise KeyError(
                f"Grouped edge payload is missing tensors for edge group {group.group_index}."
            )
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
                    f"Edge group {group.group_index} source_corrupt must have the "
                    f"source_clean shape {tuple(source_clean_tensor.shape)}, "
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
            1 if not has_dense_source else int(source_clean_tensor.shape[1])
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
                f"Edge group {group.group_index} payload must contain both or neither "
                "of dest_clean and dest_corrupt."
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
                edge_source_state_indices=edge_source_state_indices.detach().to(
                    dtype=torch.long
                ),
                edge_dest_state_indices=edge_dest_state_indices.detach().to(
                    dtype=torch.long
                ),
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
        )
    return tuple(groups)


def build_token_position_source_coefficients(
    *,
    token_ids: Tensor,
    vocab_size: int,
    pos_size: int,
    target_width: int | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return one-hot token and position coefficients as a dense ``[B, P, D]`` tensor."""
    if token_ids.ndim != 2:
        raise ValueError(
            f"Expected token_ids of shape [B, P], got {tuple(token_ids.shape)}."
        )
    token_vocab = int(vocab_size)
    pos_basis_dim = int(pos_size)
    if token_vocab <= 0:
        raise ValueError(f"Expected a positive vocab_size, got {token_vocab}.")
    if pos_basis_dim < 0:
        raise ValueError(f"Expected a non-negative pos_size, got {pos_basis_dim}.")
    source_dim = token_vocab + pos_basis_dim
    resolved_width = source_dim if target_width is None else int(target_width)
    if resolved_width < source_dim:
        raise ValueError(
            "Expected target_width of at least vocab_size + pos_size = "
            f"{source_dim}, got {resolved_width}."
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
                f"Expected token_ids in [0, {token_vocab}), "
                f"got min={min_token} max={max_token}."
            )
    if pos_basis_dim > 0 and num_positions > pos_basis_dim:
        raise ValueError(
            f"Expected at most pos_size={pos_basis_dim} positions, got {num_positions}."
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
