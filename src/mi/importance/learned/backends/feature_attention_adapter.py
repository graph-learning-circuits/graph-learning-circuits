"""Feature-attention adapters built on the official TabPFN transformer."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from weakref import ReferenceType, ref as weakref_ref

import torch
from torch import Tensor, nn

from mi.data.line_graph_feature_bank import DensePromptPool, RawPromptPool
from mi.graphs.component_graph import build_component_graph
from mi.graphs.edge_payload import EdgeShapeGroupPayload, build_token_position_source_coefficients
from mi.graphs.raw_graph_artifact import RawGraphArtifact
from mi.graphs.structural_heterograph import build_structural_heterograph
from mi.importance.learned.backends.tabpfn_adapter import (
    TabPFNFeatureAligner,
    TabPFNFeatureAlignerConfig,
    _TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET,
    _resolve_1d_feature_attention_item_batch_plan,
)
from mi.importance.modular_pipeline import FEATURE_CREATION_RAW
from mi.utils.memory_profile import profile_mark, profiled_stage

_ROLE_CLEAN = 0
_ROLE_CORRUPT = 1
_ROLE_GRAD = 2
_ROLE_W_CLEAN = 3
_ROLE_W_CORRUPT = 4
_ROLE_WT_GRAD = 5
_NUM_FEATURE_ROLES = 6
_RAW_FEATURE_ROLE_IDS = (
    _ROLE_CLEAN,
    _ROLE_CORRUPT,
    _ROLE_GRAD,
    _ROLE_W_CLEAN,
    _ROLE_W_CORRUPT,
    _ROLE_WT_GRAD,
)
_COMPONENT_NODE_FEATURE_ROLE_IDS = (
    _ROLE_CLEAN,
    _ROLE_CORRUPT,
    _ROLE_GRAD,
)
_RAW_FEATURE_ROLE_NAMES = {
    _ROLE_CLEAN: "clean",
    _ROLE_CORRUPT: "corrupt",
    _ROLE_GRAD: "grad",
    _ROLE_W_CLEAN: "w_clean",
    _ROLE_W_CORRUPT: "w_corrupt",
    _ROLE_WT_GRAD: "wt_grad",
}
_FEATURE_ROLE_NAMES = dict(_RAW_FEATURE_ROLE_NAMES)


@dataclass(frozen=True)
class FeatureAttentionConfig:
    """Configuration for the TabPFN-backed feature-attention adapter."""

    output_dim: int
    num_layers: int = 1
    num_heads: int | None = None
    features_per_group: int = 1
    feature_positional_embedding: str | None = "subspace"
    max_batch_size: int | None = 8
    max_feature_axis_attention_score_elements: int = (
        _TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET
    )
    train_upstream: bool = True

    def __post_init__(self) -> None:
        if int(self.output_dim) <= 0:
            raise ValueError("FeatureAttentionConfig.output_dim must be positive.")
        if int(self.num_layers) <= 0:
            raise ValueError("FeatureAttentionConfig.num_layers must be positive.")
        if int(self.features_per_group) <= 0:
            raise ValueError("FeatureAttentionConfig.features_per_group must be positive.")
        if int(self.features_per_group) != 1:
            raise ValueError(
                "FeatureAttentionConfig.features_per_group must be 1 for maintained "
                "feature attention so each scalar coordinate is one TabPFN feature token."
            )
        if self.max_batch_size is not None and int(self.max_batch_size) <= 0:
            raise ValueError("FeatureAttentionConfig.max_batch_size must be positive.")
        if int(self.max_feature_axis_attention_score_elements) <= 0:
            raise ValueError(
                "FeatureAttentionConfig.max_feature_axis_attention_score_elements "
                "must be positive."
            )
        if self.num_heads is not None:
            if int(self.num_heads) <= 0:
                raise ValueError("FeatureAttentionConfig.num_heads must be positive.")
            if int(self.output_dim) % int(self.num_heads) != 0:
                raise ValueError("FeatureAttentionConfig.output_dim must be divisible by num_heads.")
        if self.feature_positional_embedding is None:
            raise ValueError(
                "FeatureAttentionConfig.feature_positional_embedding must be enabled for "
                "maintained feature attention so graph-coordinate identities are preserved."
            )
        if self.feature_positional_embedding == "learned":
            raise ValueError(
                "FeatureAttentionConfig.feature_positional_embedding='learned' is not supported "
                "with graph-coordinate feature ids; use subspace, normal_rand_vec, or uni_rand_vec."
            )

    def to_tabpfn_config(self) -> TabPFNFeatureAlignerConfig:
        """Convert to the official TabPFN wrapper config."""
        return TabPFNFeatureAlignerConfig(
            input_dim=int(self.output_dim),
            num_layers=int(self.num_layers),
            num_heads=None if self.num_heads is None else int(self.num_heads),
            features_per_group=int(self.features_per_group),
            feature_positional_embedding=self.feature_positional_embedding,
            max_batch_size=self.max_batch_size,
            max_feature_axis_attention_score_elements=(
                int(self.max_feature_axis_attention_score_elements)
            ),
            recompute_layer=True,
            recompute_attn=False,
            train_upstream=bool(self.train_upstream),
            train_output_residual=False,
        )


@dataclass(frozen=True)
class _FeatureRoleSpec:
    name: str
    role_id: int
    values: Tensor
    coordinate_ids: Tensor


@dataclass(frozen=True)
class _FeatureAttentionWorkload:
    aligner: TabPFNFeatureAligner
    object_count: int
    feature_count: int


@dataclass(frozen=True)
class _AlignedRawGraphFeatures:
    node_features: Tensor
    edge_features: Tensor


@dataclass(frozen=True)
class _RawOperatorFactorBatch:
    """One ownership-checked device view of immutable raw operator factors."""

    cache_owner_ref: ReferenceType[RawPromptPool] | None
    raw_graph: RawGraphArtifact
    group_index: int
    edge_ids: tuple[int, ...]
    ownership_signature: tuple[object, ...] | None
    source_signature: tuple[tuple[object, ...], ...]
    source_device: torch.device
    source_dtypes: tuple[torch.dtype, ...]
    write: Tensor
    read: Tensor


def _role_slot_dim(role_dim: int, slot_role_ids: Sequence[int]) -> int:
    if int(role_dim) <= 0:
        raise ValueError("Feature-attention role_dim must be positive.")
    if not slot_role_ids:
        raise ValueError("Feature-attention role slots must not be empty.")
    return len(tuple(slot_role_ids)) * int(role_dim)


def _role_slot_slice(
    role_id: int,
    *,
    role_dim: int,
    slot_role_ids: Sequence[int],
) -> slice:
    role_slots = tuple(int(slot_role_id) for slot_role_id in slot_role_ids)
    try:
        slot_index = role_slots.index(int(role_id))
    except ValueError as exc:
        raise ValueError(
            f"Feature-attention role id {int(role_id)} is not in output slots {role_slots}."
        ) from exc
    start = int(slot_index) * int(role_dim)
    return slice(start, start + int(role_dim))


def _infer_role_slot_config(
    *,
    input_dim: int,
    aligner_config: FeatureAttentionConfig | None,
    slot_role_ids: Sequence[int],
) -> tuple[FeatureAttentionConfig, int]:
    """Resolve the per-role TabPFN width and validate the graph-facing width."""
    final_input_dim = int(input_dim)
    if final_input_dim <= 0:
        raise ValueError("Feature-attention graph input_dim must be positive.")
    slot_count = len(tuple(slot_role_ids))
    if slot_count <= 0:
        raise ValueError("Feature-attention role slots must not be empty.")
    if aligner_config is None:
        if final_input_dim % slot_count != 0:
            raise ValueError(
                "Feature-attention graph input_dim must be divisible by the number of "
                f"role slots when aligner_config is omitted: {final_input_dim} % "
                f"{slot_count} != 0."
            )
        config = FeatureAttentionConfig(output_dim=final_input_dim // slot_count)
    else:
        config = aligner_config
    derived_input_dim = _role_slot_dim(int(config.output_dim), slot_role_ids)
    if derived_input_dim != final_input_dim:
        raise ValueError(
            "Feature-attention graph input_dim must match role_dim * role-slot count, "
            f"got input_dim={final_input_dim}, role_dim={int(config.output_dim)}, "
            f"role_slots={slot_count}, derived={derived_input_dim}."
        )
    return config, derived_input_dim


def _line_graph_slot_role_ids(feature_creation: str) -> tuple[int, ...]:
    if feature_creation == FEATURE_CREATION_RAW:
        return _RAW_FEATURE_ROLE_IDS
    raise ValueError(f"Unsupported feature_creation {feature_creation!r}.")


def _heterograph_slot_role_ids(feature_creation: str) -> tuple[int, ...]:
    if feature_creation == FEATURE_CREATION_RAW:
        return _RAW_FEATURE_ROLE_IDS
    raise ValueError("Component-edge incidence feature attention requires raw features.")


def _component_graph_slot_role_ids(feature_creation: str) -> tuple[int, ...]:
    if feature_creation == FEATURE_CREATION_RAW:
        return _COMPONENT_NODE_FEATURE_ROLE_IDS
    raise ValueError(
        "Original component-graph feature attention requires raw node features."
    )


def _make_aligner(config: FeatureAttentionConfig) -> TabPFNFeatureAligner:
    return TabPFNFeatureAligner(config=config.to_tabpfn_config())


def _raw_graph_from_prompt_pool(prompt_pool: RawPromptPool) -> RawGraphArtifact:
    return prompt_pool.raw_graph


def _line_graph_from_prompt_pool(prompt_pool: RawPromptPool):
    return prompt_pool.line_graph


def _node_coordinate_widths(raw_graph: RawGraphArtifact) -> dict[int, int]:
    widths: dict[int, int] = {}
    for record in raw_graph.edge_records:
        for node_index, width, role in (
            (int(record.src_idx), int(record.source_dim), "source"),
            (int(record.dst_idx), int(record.dest_dim), "destination"),
        ):
            existing = widths.get(node_index)
            if existing is None:
                widths[node_index] = int(width)
                continue
            if int(existing) != int(width):
                raise ValueError(
                    "Feature attention requires one coordinate width per original graph node, "
                    f"but node {node_index} has widths {existing} and {width} through a {role} role."
                )
    return widths


def _node_coordinate_offsets(raw_graph: RawGraphArtifact) -> tuple[dict[int, int], dict[int, int]]:
    widths = _node_coordinate_widths(raw_graph)
    offsets: dict[int, int] = {}
    cursor = 0
    for node_idx in range(int(raw_graph.num_nodes)):
        width = int(widths.get(node_idx, 0))
        if width <= 0:
            continue
        offsets[node_idx] = cursor
        cursor += width
    return offsets, widths


def _coordinate_ids_for_node(
    offsets: dict[int, int],
    widths: dict[int, int],
    *,
    node_idx: int,
    device: torch.device,
) -> Tensor:
    width = int(widths.get(int(node_idx), 0))
    if width <= 0 or int(node_idx) not in offsets:
        raise ValueError(f"Original graph node {node_idx} has no coordinate width.")
    return torch.arange(width, dtype=torch.long, device=device) + int(offsets[int(node_idx)])


def _cpu_long_values(values: Tensor, *, name: str) -> tuple[int, ...]:
    """Read immutable integer metadata without an accelerator-to-host transfer."""
    if values.device.type != "cpu":
        raise ValueError(f"{name} must remain in CPU metadata storage.")
    if values.dtype != torch.long:
        raise ValueError(f"{name} must use torch.long dtype.")
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {tuple(values.shape)}.")
    return tuple(int(value) for value in values.tolist())


def _validate_group_payload_edge_cover(
    raw_graph: RawGraphArtifact,
    group_payloads: tuple[EdgeShapeGroupPayload, ...],
) -> None:
    edge_indices: list[int] = []
    for payload_group in group_payloads:
        edge_indices.extend(
            _cpu_long_values(
                payload_group.edge_indices,
                name="Grouped raw edge identifiers",
            )
        )
    num_edges = int(raw_graph.num_edges)
    counts = torch.zeros(num_edges, dtype=torch.long)
    invalid = sorted(edge_idx for edge_idx in edge_indices if edge_idx < 0 or edge_idx >= num_edges)
    for edge_idx in edge_indices:
        if 0 <= edge_idx < num_edges:
            counts[edge_idx] += 1
    missing = [edge_idx for edge_idx, count in enumerate(counts.tolist()) if int(count) == 0]
    duplicated = [edge_idx for edge_idx, count in enumerate(counts.tolist()) if int(count) > 1]
    if invalid or missing or duplicated:
        details: list[str] = []
        if invalid:
            details.append(f"invalid={invalid}")
        if missing:
            details.append(f"missing={missing}")
        if duplicated:
            details.append(f"duplicated={duplicated}")
        raise ValueError(
            "Raw feature-attention group payloads must cover every original edge exactly once; "
            + ", ".join(details)
            + "."
        )


def _validate_group_position_mask(
    prompt_position_mask: Tensor,
    payload_group: EdgeShapeGroupPayload,
) -> None:
    if (
        payload_group.position_mask is prompt_position_mask
        and prompt_position_mask.dtype == torch.bool
    ):
        return
    group_mask = payload_group.position_mask.to(
        device=prompt_position_mask.device,
        dtype=torch.bool,
    )
    expected_mask = prompt_position_mask.to(dtype=torch.bool)
    if tuple(group_mask.shape) != tuple(expected_mask.shape):
        raise ValueError(
            "Feature-attention payload group position_mask shape does not match "
            f"the prompt-pool mask: group={tuple(group_mask.shape)} pool={tuple(expected_mask.shape)}."
        )
    _checked_host_scalar_condition(
        torch.eq(group_mask, expected_mask).all(),
        message=(
            "Feature-attention payload group position_mask does not match "
            "the prompt-pool mask."
        ),
        boundary="raw payload position-mask validation",
    )


def _validate_group_position_masks(
    prompt_position_mask: Tensor,
    group_payloads: Sequence[EdgeShapeGroupPayload],
) -> None:
    for payload_group in group_payloads:
        _validate_group_position_mask(prompt_position_mask, payload_group)


def _validate_bounded_long_indices(
    indices: Tensor,
    *,
    upper_bound: int,
    boundary: str,
) -> None:
    """Reject malformed indices through one safe host-scalar predicate."""
    if indices.dtype != torch.long or indices.ndim != 1:
        raise ValueError(
            f"{boundary} indices must be one-dimensional torch.long tensors; "
            f"got shape={tuple(indices.shape)} dtype={indices.dtype}."
        )
    resolved_upper_bound = int(upper_bound)
    if resolved_upper_bound < 0:
        raise ValueError(f"{boundary} upper bound must be non-negative.")
    if not indices.numel():
        return
    _checked_host_scalar_condition(
        torch.logical_and(
            indices >= 0,
            indices < resolved_upper_bound,
        ).all(),
        message=(
            f"indices must fall in [0, {resolved_upper_bound}) before indexed "
            "device operations."
        ),
        boundary=boundary,
    )


@dataclass(frozen=True)
class _ValidatedContextSelection:
    """One bounds-checked flattened context selection."""

    batch_indices: Tensor
    position_indices: Tensor
    batch_size: int
    num_positions: int

    @property
    def context_count(self) -> int:
        return int(self.batch_indices.numel())


def _validated_context_selection(
    context_indices: Tensor,
    *,
    batch_size: int,
    num_positions: int,
    boundary: str,
) -> _ValidatedContextSelection:
    """Validate flattened context metadata before any indexed device kernel."""
    resolved_batch_size = int(batch_size)
    resolved_num_positions = int(num_positions)
    if resolved_batch_size < 0:
        raise ValueError(f"{boundary} batch_size must be non-negative.")
    if resolved_num_positions <= 0:
        raise ValueError(f"{boundary} num_positions must be positive.")
    _validate_bounded_long_indices(
        context_indices,
        upper_bound=resolved_batch_size * resolved_num_positions,
        boundary=boundary,
    )
    return _ValidatedContextSelection(
        batch_indices=torch.div(
            context_indices,
            resolved_num_positions,
            rounding_mode="floor",
        ),
        position_indices=context_indices.remainder(resolved_num_positions),
        batch_size=resolved_batch_size,
        num_positions=resolved_num_positions,
    )


def _select_validated_state_axis(
    values: Tensor,
    state_indices: Tensor,
    *,
    boundary: str,
) -> Tensor:
    """Select a state axis only after exact dtype and bounds validation."""
    if values.ndim < 2:
        raise ValueError(
            f"{boundary} values must expose a state axis at dimension 1; "
            f"got shape={tuple(values.shape)}."
        )
    _validate_bounded_long_indices(
        state_indices,
        upper_bound=int(values.shape[1]),
        boundary=boundary,
    )
    return values.index_select(1, state_indices.to(device=values.device))


def _scatter_encoded_objects(
    *,
    pieces: list[tuple[Tensor, Tensor]],
    base_shape: tuple[int, ...],
    object_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Assemble object-indexed feature pieces without severing gradients."""
    if not pieces:
        return torch.zeros(base_shape, dtype=dtype, device=device)
    values = [piece_values for _piece_indices, piece_values in pieces]
    target_device = values[0].device
    target_dtype = values[0].dtype
    with profiled_stage(
        "feature_attention scatter encoded objects",
        *values[:3],
        fields={
            "base_shape": tuple(int(dim) for dim in base_shape),
            "object_dim": int(object_dim),
            "num_pieces": len(pieces),
            "target_device": str(target_device),
        },
    ):
        output = torch.zeros(base_shape, dtype=target_dtype, device=target_device)
        for piece_indices, piece_values in pieces:
            _validate_bounded_long_indices(
                piece_indices,
                upper_bound=int(base_shape[int(object_dim)]),
                boundary="encoded feature object-index validation",
            )
            indices = piece_indices.to(device=target_device, dtype=torch.long)
            piece_values = piece_values.to(device=target_device, dtype=target_dtype)
            if int(piece_values.shape[int(object_dim)]) != int(indices.numel()):
                raise ValueError(
                    "Encoded feature piece shape does not match its object indices: "
                    f"values={tuple(piece_values.shape)} indices={tuple(indices.shape)} "
                    f"object_dim={int(object_dim)}."
                )
            output.index_copy_(int(object_dim), indices, piece_values)
        return output


def _dense_source_values(
    payload_group: EdgeShapeGroupPayload,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if payload_group.source_clean is None or payload_group.source_corrupt is None:
        if payload_group.source_clean_token_ids is None or payload_group.source_corrupt_token_ids is None:
            raise ValueError("Raw feature attention requires dense source tensors or token-position ids.")
        source_dim = int(payload_group.source_vocab_size or 0) + int(payload_group.source_pos_size or 0)
        clean = build_token_position_source_coefficients(
            token_ids=payload_group.source_clean_token_ids,
            vocab_size=int(payload_group.source_vocab_size or 0),
            pos_size=int(payload_group.source_pos_size or 0),
            target_width=source_dim,
            device=device,
            dtype=payload_group.dest_grad.dtype,
        )
        corrupt = build_token_position_source_coefficients(
            token_ids=payload_group.source_corrupt_token_ids,
            vocab_size=int(payload_group.source_vocab_size or 0),
            pos_size=int(payload_group.source_pos_size or 0),
            target_width=source_dim,
            device=device,
            dtype=payload_group.dest_grad.dtype,
        )
        num_edges = int(payload_group.edge_indices.numel())
        return (
            clean.unsqueeze(2).expand(-1, -1, num_edges, -1),
            corrupt.unsqueeze(2).expand(-1, -1, num_edges, -1),
        )
    clean_bank = _dense_payload_bank(
        payload_group.source_clean,
        payload_group=payload_group,
        role="source_clean",
        device=device,
    )
    corrupt_bank = _dense_payload_bank(
        payload_group.source_corrupt,
        payload_group=payload_group,
        role="source_corrupt",
        device=device,
    )
    source_indices = payload_group.edge_source_state_indices
    return (
        _select_validated_state_axis(
            clean_bank,
            source_indices,
            boundary="Grouped raw source-clean state-index validation",
        ).permute(0, 2, 1, 3),
        _select_validated_state_axis(
            corrupt_bank,
            source_indices,
            boundary="Grouped raw source-corrupt state-index validation",
        ).permute(0, 2, 1, 3),
    )


def _dense_payload_bank(
    values: Tensor,
    *,
    payload_group: EdgeShapeGroupPayload,
    role: str,
    device: torch.device,
) -> Tensor:
    bank = values.to(device=device)
    if bank.ndim == 3:
        batch_size = int(payload_group.position_mask.shape[0])
        num_positions = int(payload_group.position_mask.shape[1])
        if int(bank.shape[0]) != batch_size:
            raise ValueError(
                f"Feature-attention payload group {payload_group.group_index} {role} "
                f"batch axis must match position_mask batch {batch_size}; got {tuple(bank.shape)}."
            )
        if int(bank.shape[1]) == num_positions:
            bank = bank.unsqueeze(1)
        elif num_positions == 1:
            bank = bank.unsqueeze(2)
        else:
            raise ValueError(
                f"Feature-attention payload group {payload_group.group_index} {role} "
                "rank-3 tensor must have shape [B, P, D] or single-position [B, states, D]; "
                f"got {tuple(bank.shape)} with position_mask shape {tuple(payload_group.position_mask.shape)}."
            )
    if bank.ndim != 4:
        raise ValueError(
            f"Feature-attention payload group {payload_group.group_index} {role} "
            f"must have shape [B, states, P, D], got {tuple(bank.shape)}."
        )
    expected_batch = int(payload_group.position_mask.shape[0])
    expected_positions = int(payload_group.position_mask.shape[1])
    if int(bank.shape[0]) != expected_batch or int(bank.shape[2]) != expected_positions:
        raise ValueError(
            f"Feature-attention payload group {payload_group.group_index} {role} "
            "must match the prompt-pool [B, P] axes; "
            f"got {tuple(bank.shape)} with position_mask shape {tuple(payload_group.position_mask.shape)}."
        )
    return bank


def _dense_grad_values(payload_group: EdgeShapeGroupPayload, *, device: torch.device) -> Tensor:
    grad_bank = _dense_payload_bank(
        payload_group.dest_grad,
        payload_group=payload_group,
        role="dest_grad",
        device=device,
    )
    return _select_validated_state_axis(
        grad_bank,
        payload_group.edge_dest_state_indices,
        boundary="Grouped raw destination-gradient state-index validation",
    ).permute(0, 2, 1, 3)


def _dense_source_grad_values(
    payload_group: EdgeShapeGroupPayload,
    *,
    device: torch.device,
) -> Tensor | None:
    if payload_group.source_grad is None:
        return None
    grad_bank = _dense_payload_bank(
        payload_group.source_grad,
        payload_group=payload_group,
        role="source_grad",
        device=device,
    )
    return _select_validated_state_axis(
        grad_bank,
        payload_group.edge_source_state_indices,
        boundary="Grouped raw source-gradient state-index validation",
    ).permute(0, 2, 1, 3)


def _dense_dest_values(
    values: Tensor | None,
    payload_group: EdgeShapeGroupPayload,
    *,
    device: torch.device,
) -> Tensor | None:
    if values is None:
        return None
    bank = _dense_payload_bank(
        values,
        payload_group=payload_group,
        role="destination role",
        device=device,
    )
    return _select_validated_state_axis(
        bank,
        payload_group.edge_dest_state_indices,
        boundary="Grouped raw destination state-index validation",
    ).permute(0, 2, 1, 3)


def _tensor_storage_signature(values: Tensor) -> tuple[object, ...]:
    return (
        id(values),
        int(values.data_ptr()),
        int(values._version),
        tuple(values.shape),
        tuple(values.stride()),
        values.device.type,
        values.device.index,
        values.dtype,
        bool(values.requires_grad),
    )


def _raw_operator_source_factors(
    raw_graph: RawGraphArtifact,
    edge_ids: tuple[int, ...],
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    if not edge_ids:
        raise ValueError("Raw operator transport requires at least one component edge.")
    write_factors: list[Tensor] = []
    read_factors: list[Tensor] = []
    for edge_idx in edge_ids:
        if edge_idx < 0 or edge_idx >= int(raw_graph.num_edges):
            raise ValueError(
                "Grouped raw payload references an operator outside the raw graph: "
                f"edge_idx={edge_idx}, num_edges={int(raw_graph.num_edges)}."
            )
        record = raw_graph.edge_records[edge_idx]
        if int(record.edge_idx) != int(edge_idx):
            raise ValueError(
                "Raw operator ownership requires edge-record indices to match their "
                f"graph positions, got record.edge_idx={record.edge_idx} at {edge_idx}."
            )
        write_factors.append(record.write_matrix)
        read_factors.append(record.read_matrix)
    factors = (*write_factors, *read_factors)
    if any(factor.requires_grad for factor in factors):
        raise ValueError(
            "Raw graph operator factors must be immutable non-parameter tensors."
        )
    source_devices = {factor.device for factor in factors}
    if len(source_devices) != 1:
        raise ValueError(
            "One raw operator group must store every write/read factor on one device."
        )
    return tuple(write_factors), tuple(read_factors)


def _operator_factor_profile_fields(
    *,
    edge_count: int,
    source_device: torch.device,
    source_dtypes: tuple[torch.dtype, ...],
    target_device: torch.device,
    target_dtype: torch.dtype,
    source_bytes: int,
    factor_bytes: int,
    cache_hit: bool,
) -> dict[str, object]:
    return {
        "edge_count": int(edge_count),
        "source_device": str(source_device),
        "source_dtypes": tuple(str(dtype) for dtype in source_dtypes),
        "target_device": str(target_device),
        "target_dtype": str(target_dtype),
        "source_bytes": int(source_bytes),
        "factor_bytes": int(factor_bytes),
        "staged_bytes": 0 if cache_hit else int(factor_bytes),
        "transfer_bytes": (
            0
            if cache_hit or source_device == target_device
            else int(factor_bytes)
        ),
        "cache_hit": bool(cache_hit),
    }


def _operator_factor_profile_items(
    *tensors: Tensor,
    source_device: torch.device,
    target_device: torch.device,
) -> tuple[object, ...]:
    """Expose both sides of operator staging to multi-device profiling."""
    return (
        *tensors,
        torch.device(source_device),
        torch.device(target_device),
    )


def _stage_raw_operator_factors(
    raw_graph: RawGraphArtifact,
    payload_group: EdgeShapeGroupPayload,
    *,
    device: torch.device,
    dtype: torch.dtype,
    cache_owner: RawPromptPool | None = None,
    ownership_signature: tuple[object, ...] | None = None,
) -> _RawOperatorFactorBatch:
    """Stack and transfer one uncached immutable operator-factor batch."""
    edge_ids = _cpu_long_values(
        payload_group.edge_indices,
        name="Grouped raw edge identifiers",
    )
    write_factors, read_factors = _raw_operator_source_factors(raw_graph, edge_ids)
    source_factors = (*write_factors, *read_factors)
    source_device = source_factors[0].device
    source_dtypes = tuple(sorted({factor.dtype for factor in source_factors}, key=str))
    source_signature = tuple(
        _tensor_storage_signature(factor) for factor in source_factors
    )
    target_device = torch.device(device)
    target_element_size = int(torch.empty((), dtype=dtype).element_size())
    source_bytes = sum(
        int(factor.numel()) * int(factor.element_size())
        for factor in source_factors
    )
    factor_elements = sum(int(factor.numel()) for factor in source_factors)
    factor_bytes = factor_elements * target_element_size
    fields = _operator_factor_profile_fields(
        edge_count=len(edge_ids),
        source_device=source_device,
        source_dtypes=source_dtypes,
        target_device=target_device,
        target_dtype=dtype,
        source_bytes=source_bytes,
        factor_bytes=factor_bytes,
        cache_hit=False,
    )
    with profiled_stage(
        "feature_attention operator factor staging",
        *_operator_factor_profile_items(
            *source_factors,
            source_device=source_device,
            target_device=target_device,
        ),
        fields=fields,
    ):
        write = torch.stack(write_factors, dim=0).to(
            device=target_device,
            dtype=dtype,
        ).contiguous()
        read = torch.stack(read_factors, dim=0).to(
            device=target_device,
            dtype=dtype,
        ).contiguous()
    return _RawOperatorFactorBatch(
        cache_owner_ref=(
            None if cache_owner is None else weakref_ref(cache_owner)
        ),
        raw_graph=raw_graph,
        group_index=int(payload_group.group_index),
        edge_ids=edge_ids,
        ownership_signature=ownership_signature,
        source_signature=source_signature,
        source_device=source_device,
        source_dtypes=source_dtypes,
        write=write,
        read=read,
    )


def _profile_cached_raw_operator_factors(
    factors: _RawOperatorFactorBatch,
) -> None:
    source_bytes = sum(
        int(raw_tensor.numel()) * int(raw_tensor.element_size())
        for edge_idx in factors.edge_ids
        for raw_tensor in (
            factors.raw_graph.edge_records[edge_idx].write_matrix,
            factors.raw_graph.edge_records[edge_idx].read_matrix,
        )
    )
    factor_bytes = (
        int(factors.write.numel()) * int(factors.write.element_size())
        + int(factors.read.numel()) * int(factors.read.element_size())
    )
    with profiled_stage(
        "feature_attention operator factor staging",
        *_operator_factor_profile_items(
            factors.write,
            factors.read,
            source_device=factors.source_device,
            target_device=factors.write.device,
        ),
        fields=_operator_factor_profile_fields(
            edge_count=len(factors.edge_ids),
            source_device=factors.source_device,
            source_dtypes=factors.source_dtypes,
            target_device=factors.write.device,
            target_dtype=factors.write.dtype,
            source_bytes=source_bytes,
            factor_bytes=factor_bytes,
            cache_hit=True,
        ),
    ):
        pass


def _edge_operator_transports(
    raw_graph: RawGraphArtifact,
    payload_group: EdgeShapeGroupPayload,
    *,
    clean: Tensor,
    corrupt: Tensor,
    grad: Tensor,
    operator_factors: _RawOperatorFactorBatch | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    device = clean.device
    edge_ids = _cpu_long_values(
        payload_group.edge_indices,
        name="Grouped raw edge identifiers",
    )
    common_dtype = torch.promote_types(torch.promote_types(clean.dtype, corrupt.dtype), grad.dtype)
    clean = clean.to(device=device, dtype=common_dtype)
    corrupt = corrupt.to(device=device, dtype=common_dtype)
    grad = grad.to(device=device, dtype=common_dtype)
    factors = operator_factors
    if factors is None:
        factors = _stage_raw_operator_factors(
            raw_graph,
            payload_group,
            device=device,
            dtype=common_dtype,
        )
    if factors.raw_graph is not raw_graph:
        raise ValueError("Cached operator factors belong to a different raw graph.")
    if int(factors.group_index) != int(payload_group.group_index):
        raise ValueError("Cached operator factors belong to a different payload group.")
    if factors.edge_ids != edge_ids:
        raise ValueError(
            "Cached operator factors do not match the payload group's edge identifiers."
        )
    write = factors.write
    read = factors.read
    if write.device != device or read.device != device:
        raise ValueError(
            "Cached operator factors must share the feature compute device, got "
            f"write={write.device}, read={read.device}, features={device}."
        )
    if write.dtype != common_dtype or read.dtype != common_dtype:
        raise ValueError(
            "Cached operator factors must use the promoted feature dtype, got "
            f"write={write.dtype}, read={read.dtype}, features={common_dtype}."
        )
    common_fields = {
        "edge_count": len(edge_ids),
        "source_dim": int(clean.shape[-1]),
        "dest_dim": int(grad.shape[-1]),
        "compute_device": str(device),
        "payload_storage_device": str(payload_group.dest_grad.device),
        "factor_device": str(write.device),
        "factor_bytes": (
            int(write.numel()) * int(write.element_size())
            + int(read.numel()) * int(read.element_size())
        ),
    }
    batch_size, num_positions, num_edges = map(int, clean.shape[:3])
    context_count = batch_size * num_positions
    with profiled_stage(
        "feature_attention operator layout preparation",
        clean,
        corrupt,
        grad,
        write,
        read,
        device,
        fields={
            **common_fields,
            "context_count": int(context_count),
            "operation": "permute, reshape, contiguous input and transpose materialization",
        },
    ):
        clean_edges = clean.permute(2, 0, 1, 3).reshape(
            num_edges,
            context_count,
            int(clean.shape[-1]),
        ).contiguous()
        corrupt_edges = corrupt.permute(2, 0, 1, 3).reshape(
            num_edges,
            context_count,
            int(corrupt.shape[-1]),
        ).contiguous()
        grad_edges = grad.permute(2, 0, 1, 3).reshape(
            num_edges,
            context_count,
            int(grad.shape[-1]),
        ).contiguous()
        write = write.contiguous()
        read = read.contiguous()
        read_t = read.transpose(1, 2).contiguous()
        write_t = write.transpose(1, 2).contiguous()

    with profiled_stage(
        "feature_attention operator algebra",
        clean_edges,
        corrupt_edges,
        grad_edges,
        write,
        read,
        read_t,
        write_t,
        device,
        fields={
            **common_fields,
            "context_count": int(context_count),
            "operation": "batched matrix multiplication",
        },
    ):
        clean_shared = torch.bmm(clean_edges, write)
        corrupt_shared = torch.bmm(corrupt_edges, write)
        w_clean_edges = torch.bmm(clean_shared, read)
        w_corrupt_edges = torch.bmm(corrupt_shared, read)
        grad_shared = torch.bmm(grad_edges, read_t)
        wt_grad_edges = torch.bmm(grad_shared, write_t)

    with profiled_stage(
        "feature_attention operator output layout",
        w_clean_edges,
        w_corrupt_edges,
        wt_grad_edges,
        device,
        fields={
            **common_fields,
            "context_count": int(context_count),
            "operation": "reshape and permute graph-facing outputs",
        },
    ):
        w_clean = w_clean_edges.reshape(num_edges, batch_size, num_positions, -1).permute(1, 2, 0, 3)
        w_corrupt = w_corrupt_edges.reshape(num_edges, batch_size, num_positions, -1).permute(1, 2, 0, 3)
        wt_grad = wt_grad_edges.reshape(num_edges, batch_size, num_positions, -1).permute(1, 2, 0, 3)
    return w_clean, w_corrupt, wt_grad


def _promoted_payload_dtype(group_payloads: Sequence[EdgeShapeGroupPayload]) -> torch.dtype:
    dtype: torch.dtype | None = None
    for payload_group in group_payloads:
        for values in (
            payload_group.source_clean,
            payload_group.source_corrupt,
            payload_group.dest_grad,
            payload_group.source_grad,
            payload_group.dest_clean,
            payload_group.dest_corrupt,
        ):
            if values is None or not values.is_floating_point():
                continue
            dtype = values.dtype if dtype is None else torch.promote_types(dtype, values.dtype)
    return torch.float32 if dtype is None else dtype


def _component_node_observations_match(
    *,
    role_name: str,
    values: Tensor,
    reference: Tensor,
    position_mask: Tensor,
) -> Tensor:
    """Return one device scalar for bounded synchronized validation."""
    if tuple(reference.shape) != tuple(values.shape):
        raise ValueError(
            "Feature-attention component node observations disagree in shape "
            f"for {role_name}: {tuple(reference.shape)} != {tuple(values.shape)}."
        )
    valid_mask = position_mask.to(device=values.device, dtype=torch.bool)
    while valid_mask.ndim < values.ndim:
        valid_mask = valid_mask.unsqueeze(-1)
    valid_mask = valid_mask.expand_as(values)
    element_matches = torch.isclose(
        reference.to(device=values.device),
        values,
        rtol=1e-5,
        atol=1e-6,
    )
    return torch.logical_or(~valid_mask, element_matches).all()


def _checked_host_scalar_condition(
    condition: Tensor,
    *,
    message: str,
    boundary: str,
) -> None:
    """Fail closed after synchronously reading one boolean device scalar on the host."""
    if condition.dtype != torch.bool or condition.ndim != 0:
        raise ValueError(
            "Feature-attention validation conditions must be scalar boolean tensors; "
            f"got shape={tuple(condition.shape)} dtype={condition.dtype} at {boundary}."
        )
    device = condition.device
    try:
        passed = bool(condition.detach().to(device="cpu").item())
    except RuntimeError as exc:
        raise ValueError(
            "Feature-attention validation could not read its bounded host scalar at "
            f"{boundary} from {device}: {message}"
        ) from exc
    if not passed:
        raise ValueError(
            f"Feature-attention validation failed at {boundary} on {device}: {message}"
        )


def _assert_component_node_observations_close(
    *,
    role_name: str,
    values: Tensor,
    reference: Tensor,
    position_mask: Tensor,
    node_indices: Sequence[int] | Tensor | None = None,
) -> None:
    matches = _component_node_observations_match(
        role_name=role_name,
        values=values,
        reference=reference,
        position_mask=position_mask,
    )
    if matches.device.type == "cuda":
        _checked_host_scalar_condition(
            matches,
            message=(
                "Feature-attention component node observations disagree for "
                f"repeated {role_name} coordinates."
            ),
            boundary="component-node duplicate-observation validation",
        )
        return
    if bool(matches.item()):
        return
    valid_mask = position_mask.to(device=values.device, dtype=torch.bool)
    while valid_mask.ndim < values.ndim:
        valid_mask = valid_mask.unsqueeze(-1)
    valid_mask = valid_mask.expand_as(values)
    existing_valid = reference.to(device=values.device)[valid_mask]
    values_valid = values[valid_mask]
    max_abs_diff = (existing_valid - values_valid).abs().max().item()
    if node_indices is None:
        role_detail = role_name
    else:
        if isinstance(node_indices, Tensor):
            node_values = node_indices.detach().to(device="cpu", dtype=torch.long).tolist()
        else:
            node_values = [int(node_idx) for node_idx in node_indices]
        unique_nodes = sorted({int(node_idx) for node_idx in node_values})
        if len(unique_nodes) == 1:
            role_detail = f"node {unique_nodes[0]} {role_name}"
        else:
            role_detail = f"nodes {unique_nodes} {role_name}"
    raise ValueError(
        "Feature-attention component node observations disagree for "
        f"{role_detail} in valid support contexts "
        f"(max_abs_diff={max_abs_diff:.6g})."
    )


def _align_context_features(
    aligner: TabPFNFeatureAligner,
    features: Tensor,
    *,
    position_mask: Tensor,
    tag: str,
    feature_embeddings: Tensor | None = None,
    feature_embedding_chunker: Callable[
        [Tensor, int, int, torch.dtype, torch.device],
        Tensor,
    ] | None = None,
    feature_embedding_requires_grad: bool = False,
) -> Tensor:
    if features.ndim != 4:
        raise ValueError(
            f"{tag} expects feature values with shape [B, P, O, F], "
            f"got {tuple(features.shape)}."
        )
    if position_mask.ndim != 2 or tuple(position_mask.shape) != tuple(features.shape[:2]):
        raise ValueError(
            f"{tag} position_mask must match the [B, P] prefix of features, "
            f"got mask {tuple(position_mask.shape)} for features {tuple(features.shape)}."
        )
    valid_context_mask = position_mask.to(device=features.device, dtype=torch.bool)
    valid_context_indices = valid_context_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    valid_context_count = int(valid_context_indices.numel())
    if int(valid_context_indices.numel()) > 0:
        object_count = int(features.shape[2])
        max_batch_size = getattr(getattr(aligner, "config", None), "max_batch_size", None)
        item_limit = (
            int(valid_context_indices.numel()) * max(1, object_count)
            if max_batch_size is None
            else max(1, int(max_batch_size))
        )
        contexts_per_check = max(1, item_limit // max(1, object_count))
        flat_features = features.reshape(
            int(features.shape[0]) * int(features.shape[1]),
            object_count,
            int(features.shape[3]),
        )
        for start in range(0, int(valid_context_indices.numel()), contexts_per_check):
            stop = min(start + contexts_per_check, int(valid_context_indices.numel()))
            feature_chunk = flat_features.index_select(
                0,
                valid_context_indices[start:stop],
            )
            if feature_chunk.numel():
                _checked_host_scalar_condition(
                    torch.isfinite(feature_chunk).all(),
                    message=f"{tag} received non-finite raw feature values.",
                    boundary=f"{tag} finite raw-feature validation",
                )
    observation_enabled = getattr(
        aligner,
        "eval_feature_attention_observation_enabled",
        None,
    )
    aggregate_observation = (
        bool(observation_enabled()) if callable(observation_enabled) else False
    )
    if not aggregate_observation:
        profile_mark(
            tag,
            features,
            position_mask,
            context_count=valid_context_count,
            object_count=int(features.shape[2]),
            feature_count=int(features.shape[3]),
            independent_item_count=valid_context_count * int(features.shape[2]),
            context_axis_independent=True,
            has_custom_feature_embeddings=(
                feature_embeddings is not None or feature_embedding_chunker is not None
            ),
        )
    return aligner.align_context_feature_tensor(
        features,
        position_mask=position_mask,
        feature_embeddings=feature_embeddings,
        feature_embedding_chunker=feature_embedding_chunker,
        feature_embedding_requires_grad=feature_embedding_requires_grad,
    )


def _module_tensor_device(module: object, fallback: torch.device) -> torch.device:
    """Use registered module state, or the trusted fallback for non-modules."""
    fallback_device = torch.device(fallback)
    if not isinstance(module, nn.Module):
        return fallback_device
    for parameter in module.parameters(recurse=True):
        return parameter.device
    for buffer in module.buffers(recurse=True):
        return buffer.device
    return fallback_device


def _object_chunk_limit(aligner: TabPFNFeatureAligner, object_count: int) -> int:
    resolved_object_count = max(1, int(object_count))
    max_batch_size = getattr(getattr(aligner, "config", None), "max_batch_size", None)
    if max_batch_size is None:
        return resolved_object_count
    return max(1, min(resolved_object_count, int(max_batch_size)))


def _token_aware_object_chunk_limit(
    aligner: TabPFNFeatureAligner,
    object_count: int,
    *,
    feature_count: int,
    position_mask: Tensor,
) -> int:
    resolved_object_count = max(1, int(object_count))
    # The static capacity is a conservative memory bound and avoids synchronizing
    # a CUDA mask once for every node width and raw edge group.
    context_capacity = max(1, int(position_mask.numel()))
    item_plan = _resolve_1d_feature_attention_item_batch_plan(
        independent_item_count=context_capacity * resolved_object_count,
        feature_count=max(1, int(feature_count)),
        max_batch_size=getattr(getattr(aligner, "config", None), "max_batch_size", None),
        num_heads=_aligner_num_heads(aligner),
        attention_score_element_budget=_aligner_attention_score_element_budget(aligner),
    )
    token_limit = max(1, int(item_plan.item_batch_limit) // context_capacity)
    return max(
        1,
        min(
            resolved_object_count,
            _object_chunk_limit(aligner, resolved_object_count),
            token_limit,
        ),
    )


def _aligner_num_heads(aligner: TabPFNFeatureAligner) -> int:
    config = getattr(aligner, "config", None)
    resolved_num_heads = getattr(config, "resolved_num_heads", None)
    if resolved_num_heads is not None:
        return max(1, int(resolved_num_heads))
    num_heads = getattr(config, "num_heads", None)
    if num_heads is not None:
        return max(1, int(num_heads))
    return 1


def _aligner_attention_score_element_budget(aligner: TabPFNFeatureAligner) -> int:
    config = getattr(aligner, "config", None)
    return max(
        1,
        int(
            getattr(
                config,
                "max_feature_axis_attention_score_elements",
                _TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET,
            )
        ),
    )


def _contexts_per_feature_attention_chunk(
    workload: _FeatureAttentionWorkload,
    *,
    num_contexts: int,
) -> int:
    """Return the context cap after object chunks bound per-call item counts."""
    resolved_contexts = max(1, int(num_contexts))
    plan = _resolve_1d_feature_attention_item_batch_plan(
        independent_item_count=resolved_contexts,
        feature_count=max(1, int(workload.feature_count)),
        max_batch_size=getattr(getattr(workload.aligner, "config", None), "max_batch_size", None),
        num_heads=_aligner_num_heads(workload.aligner),
        attention_score_element_budget=_aligner_attention_score_element_budget(
            workload.aligner
        ),
    )
    return max(1, min(resolved_contexts, int(plan.item_batch_limit)))


def _graph_learner_must_preserve_full_context(graph_learner: nn.Module) -> bool:
    """Return the public graph-learner context-preservation contract."""
    must_preserve = getattr(graph_learner, "prompt_pool_must_preserve_full_context_batch", None)
    if must_preserve is None:
        return False
    return bool(must_preserve())


def _feature_attention_context_chunk_size(
    *,
    num_contexts: int,
    workloads: Sequence[_FeatureAttentionWorkload],
) -> int:
    """Return the context cap implied by TabPFN independent-item limits."""
    resolved_contexts = int(num_contexts)
    if resolved_contexts <= 0:
        return 1
    resolved_chunk_size = resolved_contexts
    for workload in workloads:
        context_limit = _contexts_per_feature_attention_chunk(
            workload,
            num_contexts=resolved_contexts,
        )
        resolved_chunk_size = min(resolved_chunk_size, int(context_limit))
    return max(1, resolved_chunk_size)


def _iter_feature_attention_runtime_context_chunk_sizes(
    valid_contexts: int,
    *,
    stream_context_chunk_size: int,
    feature_context_chunk_size: int,
) -> tuple[int, ...]:
    resolved_valid_contexts = int(valid_contexts)
    if resolved_valid_contexts <= 0:
        return (1,)
    resolved_stream_chunk_size = max(
        1,
        min(resolved_valid_contexts, int(stream_context_chunk_size)),
    )
    resolved_feature_chunk_size = max(1, int(feature_context_chunk_size))
    chunk_sizes: list[int] = []
    for stream_start in range(0, resolved_valid_contexts, resolved_stream_chunk_size):
        stream_stop = min(stream_start + resolved_stream_chunk_size, resolved_valid_contexts)
        stream_contexts = int(stream_stop - stream_start)
        for feature_start in range(0, stream_contexts, resolved_feature_chunk_size):
            feature_stop = min(feature_start + resolved_feature_chunk_size, stream_contexts)
            chunk_sizes.append(int(feature_stop - feature_start))
    return tuple(chunk_sizes) or (1,)


def _runtime_workload_object_chunk_count(
    workload: _FeatureAttentionWorkload,
    *,
    context_count: int,
) -> int:
    return _token_aware_object_chunk_limit(
        workload.aligner,
        max(1, int(workload.object_count)),
        feature_count=max(1, int(workload.feature_count)),
        position_mask=torch.ones(
            (max(1, int(context_count)), 1),
            dtype=torch.bool,
        ),
    )


def _feature_attention_workload_plan_fields(
    workloads: Sequence[_FeatureAttentionWorkload],
    *,
    runtime_context_chunk_sizes: Sequence[int] | None = None,
) -> dict[str, int]:
    if not workloads:
        return {
            "feature_attention_workload_count": 0,
            "feature_attention_max_object_count": 0,
            "feature_attention_max_feature_axis_tokens": 0,
            "feature_attention_min_attention_score_element_budget": 0,
        }
    if runtime_context_chunk_sizes is None:
        max_object_count = max(
            max(1, int(workload.object_count))
            for workload in workloads
        )
    else:
        resolved_context_chunk_sizes = tuple(
            max(1, int(context_count))
            for context_count in runtime_context_chunk_sizes
        ) or (1,)
        max_object_count = max(
            _runtime_workload_object_chunk_count(
                workload,
                context_count=context_count,
            )
            for workload in workloads
            for context_count in resolved_context_chunk_sizes
        )
    return {
        "feature_attention_workload_count": len(workloads),
        "feature_attention_max_object_count": max_object_count,
        "feature_attention_max_feature_axis_tokens": max(
            max(1, int(workload.feature_count)) + 1
            for workload in workloads
        ),
        "feature_attention_min_attention_score_element_budget": min(
            _aligner_attention_score_element_budget(workload.aligner)
            for workload in workloads
        ),
    }


def _payload_group_max_role_feature_count(
    raw_graph: RawGraphArtifact,
    payload_group: EdgeShapeGroupPayload,
) -> int:
    feature_count = 1
    for edge_idx in _cpu_long_values(
        payload_group.edge_indices,
        name="Grouped raw edge identifiers",
    ):
        record = raw_graph.edge_records[int(edge_idx)]
        feature_count = max(feature_count, int(record.source_dim), int(record.dest_dim))
    return feature_count


def _raw_payload_workloads(
    aligner: TabPFNFeatureAligner,
    raw_graph: RawGraphArtifact,
    group_payloads: Sequence[EdgeShapeGroupPayload],
) -> list[_FeatureAttentionWorkload]:
    return [
        _FeatureAttentionWorkload(
            aligner=aligner,
            object_count=_object_chunk_limit(aligner, int(payload_group.edge_indices.numel())),
            feature_count=_payload_group_max_role_feature_count(raw_graph, payload_group),
        )
        for payload_group in group_payloads
        if int(payload_group.edge_indices.numel()) > 0
    ]


def _component_node_workloads(
    aligner: TabPFNFeatureAligner,
    raw_graph: RawGraphArtifact,
) -> list[_FeatureAttentionWorkload]:
    width_counts: dict[int, int] = {}
    for width in _node_coordinate_widths(raw_graph).values():
        resolved_width = int(width)
        if resolved_width > 0:
            width_counts[resolved_width] = width_counts.get(resolved_width, 0) + 1
    return [
        _FeatureAttentionWorkload(
            aligner=aligner,
            object_count=_object_chunk_limit(aligner, int(node_count)),
            feature_count=int(width),
        )
        for width, node_count in sorted(width_counts.items())
        if int(node_count) > 0
    ]


def _iter_edge_object_chunks(
    payload_group: EdgeShapeGroupPayload,
    *,
    chunk_limit: int,
) -> tuple[EdgeShapeGroupPayload, ...]:
    edge_count = int(payload_group.edge_indices.numel())
    limit = max(1, int(chunk_limit))
    if edge_count <= limit:
        return (payload_group,)
    chunks: list[EdgeShapeGroupPayload] = []
    for start in range(0, edge_count, limit):
        stop = min(edge_count, start + limit)
        chunks.append(_slice_payload_group_edges(payload_group, start=start, stop=stop))
    return tuple(chunks)


def _tensor_has_state_axis(values: Tensor | None, payload_group: EdgeShapeGroupPayload) -> bool:
    if values is None:
        return False
    if values.ndim == 4:
        return True
    if values.ndim == 3:
        num_positions = int(payload_group.position_mask.shape[1])
        return int(values.shape[1]) != num_positions and num_positions == 1
    return False


def _select_state_axis(values: Tensor | None, state_indices: Tensor) -> Tensor | None:
    if values is None:
        return None
    return _select_validated_state_axis(
        values,
        state_indices,
        boundary="Grouped raw chunk state-index validation",
    )


def _slice_payload_group_edges(
    payload_group: EdgeShapeGroupPayload,
    *,
    start: int,
    stop: int,
) -> EdgeShapeGroupPayload:
    edge_source_state_indices = payload_group.edge_source_state_indices[start:stop]
    edge_dest_state_indices = payload_group.edge_dest_state_indices[start:stop]
    source_has_state_axis = any(
        _tensor_has_state_axis(values, payload_group)
        for values in (
            payload_group.source_clean,
            payload_group.source_corrupt,
            payload_group.source_grad,
        )
    )
    dest_has_state_axis = any(
        _tensor_has_state_axis(values, payload_group)
        for values in (
            payload_group.dest_grad,
            payload_group.dest_clean,
            payload_group.dest_corrupt,
        )
    )
    if source_has_state_axis:
        _cpu_long_values(
            edge_source_state_indices,
            name="Grouped raw source-state identifiers",
        )
        source_unique, source_inverse = torch.unique(
            edge_source_state_indices.detach(),
            sorted=True,
            return_inverse=True,
        )
        remapped_source_indices = source_inverse.to(device=edge_source_state_indices.device)
        source_clean = _select_state_axis(payload_group.source_clean, source_unique)
        source_corrupt = _select_state_axis(payload_group.source_corrupt, source_unique)
        source_grad = _select_state_axis(payload_group.source_grad, source_unique)
    else:
        remapped_source_indices = torch.zeros_like(edge_source_state_indices)
        source_clean = payload_group.source_clean
        source_corrupt = payload_group.source_corrupt
        source_grad = payload_group.source_grad
    if dest_has_state_axis:
        _cpu_long_values(
            edge_dest_state_indices,
            name="Grouped raw destination-state identifiers",
        )
        dest_unique, dest_inverse = torch.unique(
            edge_dest_state_indices.detach(),
            sorted=True,
            return_inverse=True,
        )
        remapped_dest_indices = dest_inverse.to(device=edge_dest_state_indices.device)
        dest_grad = _select_state_axis(payload_group.dest_grad, dest_unique)
        dest_clean = _select_state_axis(payload_group.dest_clean, dest_unique)
        dest_corrupt = _select_state_axis(payload_group.dest_corrupt, dest_unique)
    else:
        remapped_dest_indices = torch.zeros_like(edge_dest_state_indices)
        dest_grad = payload_group.dest_grad
        dest_clean = payload_group.dest_clean
        dest_corrupt = payload_group.dest_corrupt
    return replace(
        payload_group,
        edge_indices=payload_group.edge_indices[start:stop],
        edge_source_state_indices=remapped_source_indices,
        edge_dest_state_indices=remapped_dest_indices,
        source_clean=source_clean,
        source_corrupt=source_corrupt,
        source_grad=source_grad,
        dest_grad=dest_grad,
        dest_clean=dest_clean,
        dest_corrupt=dest_corrupt,
    )


def _select_context_tensor(
    values: Tensor | None,
    selection: _ValidatedContextSelection,
) -> Tensor | None:
    if values is None:
        return None
    if values.ndim not in {2, 3, 4}:
        raise ValueError(
            "Feature-attention context slicing expects rank-2, rank-3, or rank-4 tensors, "
            f"got {tuple(values.shape)}."
        )
    if int(values.shape[0]) != selection.batch_size:
        raise ValueError(
            "Feature-attention context tensor batch dimension disagrees with its "
            f"validated selection: {int(values.shape[0])} vs {selection.batch_size}."
        )
    if values.ndim == 4 and int(values.shape[2]) != selection.num_positions:
        raise ValueError(
            "Feature-attention rank-4 context tensor position dimension "
            "disagrees with its validated selection: "
            f"{int(values.shape[2])} vs {selection.num_positions}."
        )
    if values.ndim == 3 and (
        selection.num_positions > 1
        and int(values.shape[1]) != selection.num_positions
    ):
        raise ValueError(
            "Feature-attention rank-3 context tensor position dimension "
            "disagrees with its validated selection: "
            f"{int(values.shape[1])} vs {selection.num_positions}."
        )
    if values.ndim == 2 and int(values.shape[1]) != selection.num_positions:
        raise ValueError(
            "Feature-attention rank-2 context tensor position dimension "
            "disagrees with its validated selection: "
            f"{int(values.shape[1])} vs {selection.num_positions}."
        )
    batch_indices = selection.batch_indices.to(device=values.device)
    position_indices = selection.position_indices.to(device=values.device)
    if values.ndim == 4:
        return values[batch_indices, :, position_indices, :].unsqueeze(2)
    if values.ndim == 3:
        if int(values.shape[1]) == selection.num_positions:
            return values[batch_indices, position_indices, :].unsqueeze(1)
        return values.index_select(0, batch_indices)
    if values.ndim == 2:
        return values[batch_indices, position_indices].unsqueeze(1)
    raise AssertionError(f"Unhandled feature-attention context rank {values.ndim}.")


def _select_token_position_context_coefficients(
    token_ids: Tensor | None,
    selection: _ValidatedContextSelection,
    *,
    vocab_size: int,
    pos_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor | None:
    if token_ids is None:
        return None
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
    if pos_basis_dim > 0 and selection.num_positions > pos_basis_dim:
        raise ValueError(
            "Token-position source coefficients position metadata cannot represent all prompt positions exactly: "
            f"num_positions={selection.num_positions} pos_size={pos_basis_dim}."
        )
    if token_ids.ndim != 2:
        raise ValueError(
            "Token-position source coefficients require token_ids with shape [B, P], "
            f"got {tuple(token_ids.shape)}."
        )
    if (
        int(token_ids.shape[0]) != selection.batch_size
        or int(token_ids.shape[1]) != selection.num_positions
    ):
        raise ValueError(
            "Token-position source coefficients disagree with the validated "
            "context-selection shape."
        )
    if token_ids.numel():
        min_token = int(token_ids.min().item())
        max_token = int(token_ids.max().item())
        if min_token < 0 or max_token >= token_vocab:
            raise ValueError(
                "Token-position source coefficients token ids must fall in "
                f"[0, {token_vocab}), got min={min_token} max={max_token}."
            )
    target_device = torch.device(device)
    batch_indices = selection.batch_indices.to(device=token_ids.device)
    position_indices = selection.position_indices.to(device=token_ids.device)
    selected_tokens = token_ids[batch_indices, position_indices].to(
        device=target_device,
        dtype=torch.long,
    )
    selected_positions = position_indices.to(device=target_device, dtype=torch.long)
    context_count = int(selected_tokens.numel())
    source_dim = token_vocab + pos_basis_dim
    coefficients = torch.zeros(
        (context_count, 1, source_dim),
        dtype=dtype,
        device=target_device,
    )
    coefficients.scatter_(2, selected_tokens.reshape(context_count, 1, 1), 1.0)
    if pos_basis_dim > 0:
        coefficients[:, :, token_vocab:].scatter_(
            2,
            selected_positions.reshape(context_count, 1, 1),
            1.0,
        )
    return coefficients


def _select_payload_group_contexts(
    payload_group: EdgeShapeGroupPayload,
    context_indices: Tensor,
    *,
    num_positions: int,
    compute_device: torch.device | None = None,
) -> EdgeShapeGroupPayload:
    resolved_num_positions = int(num_positions)
    if resolved_num_positions <= 0:
        raise ValueError("Feature-attention context selection requires num_positions > 0.")
    if (
        payload_group.position_mask.ndim != 2
        or int(payload_group.position_mask.shape[1]) != resolved_num_positions
    ):
        raise ValueError(
            "Feature-attention context selection requires a [B, P] position mask "
            "whose width equals num_positions."
        )
    selection = _validated_context_selection(
        context_indices,
        batch_size=int(payload_group.position_mask.shape[0]),
        num_positions=resolved_num_positions,
        boundary="feature-attention context-index validation",
    )
    selected_dest_grad = _select_context_tensor(
        payload_group.dest_grad,
        selection,
    )
    if selected_dest_grad is None:
        raise RuntimeError("EdgeShapeGroupPayload.dest_grad unexpectedly sliced to None.")
    selected_position_mask = _select_context_tensor(
        payload_group.position_mask,
        selection,
    )
    if selected_position_mask is None:
        raise RuntimeError("EdgeShapeGroupPayload.position_mask unexpectedly sliced to None.")
    selected_compute_device = (
        selected_dest_grad.device
        if compute_device is None
        else torch.device(compute_device)
    )
    position_mask = selected_position_mask.to(
        device=selected_compute_device,
        dtype=torch.bool,
    )
    selected_source_clean = _select_context_tensor(
        payload_group.source_clean,
        selection,
    )
    selected_source_corrupt = _select_context_tensor(
        payload_group.source_corrupt,
        selection,
    )
    selected_clean_token_ids = _select_context_tensor(
        payload_group.source_clean_token_ids,
        selection,
    )
    selected_corrupt_token_ids = _select_context_tensor(
        payload_group.source_corrupt_token_ids,
        selection,
    )
    if selected_source_clean is None:
        selected_source_clean = _select_token_position_context_coefficients(
            payload_group.source_clean_token_ids,
            selection,
            vocab_size=int(payload_group.source_vocab_size or 0),
            pos_size=int(payload_group.source_pos_size or 0),
            device=selected_compute_device,
            dtype=selected_dest_grad.dtype,
        )
        if selected_source_clean is not None:
            selected_clean_token_ids = None
    if selected_source_corrupt is None:
        selected_source_corrupt = _select_token_position_context_coefficients(
            payload_group.source_corrupt_token_ids,
            selection,
            vocab_size=int(payload_group.source_vocab_size or 0),
            pos_size=int(payload_group.source_pos_size or 0),
            device=selected_compute_device,
            dtype=selected_dest_grad.dtype,
        )
        if selected_source_corrupt is not None:
            selected_corrupt_token_ids = None
    return replace(
        payload_group,
        source_clean=selected_source_clean,
        source_corrupt=selected_source_corrupt,
        dest_grad=selected_dest_grad,
        position_mask=position_mask,
        source_clean_token_ids=selected_clean_token_ids,
        source_corrupt_token_ids=selected_corrupt_token_ids,
        source_grad=_select_context_tensor(
            payload_group.source_grad,
            selection,
        ),
        dest_clean=_select_context_tensor(
            payload_group.dest_clean,
            selection,
        ),
        dest_corrupt=_select_context_tensor(
            payload_group.dest_corrupt,
            selection,
        ),
    )


class FeatureAttentionMixin:
    """Raw circuit-token construction before official TabPFN feature attention."""

    feature_creation: str
    aligner: TabPFNFeatureAligner

    def configure_eval_feature_attention_observation(
        self,
        *,
        enabled: bool,
    ) -> None:
        """Reset and optionally collect exact evaluation FeatureAttention work."""
        self.aligner.configure_eval_feature_attention_observation(enabled=enabled)

    def eval_feature_attention_observation(self) -> dict[str, int]:
        """Return exact completed FeatureAttention chunk, item, and input-byte counts."""
        return self.aligner.eval_feature_attention_observation()

    def configure_eval_raw_operator_factor_cache(
        self,
        *,
        enabled: bool,
    ) -> None:
        """Choose cached or no-retention operator factors during evaluation."""
        if not isinstance(enabled, bool):
            raise TypeError(
                "Evaluation raw operator-factor cache control must be boolean."
            )
        self.clear_raw_operator_factor_cache()
        setattr(self, "_cache_raw_operator_factors_in_eval", enabled)

    def clear_raw_operator_factor_cache(
        self,
        prompt_pool: RawPromptPool | None = None,
    ) -> None:
        """Release all cached operator views, or only views owned by one pool."""
        cache = getattr(self, "_raw_operator_factor_cache", None)
        if cache is None:
            return
        if prompt_pool is None:
            cache.clear()
            return
        stale_keys = [
            key
            for key, factors in cache.items()
            if factors.cache_owner_ref is not None
            and factors.cache_owner_ref() is prompt_pool
        ]
        for key in stale_keys:
            del cache[key]

    def _raw_operator_ownership_signature(
        self,
        prompt_pool: RawPromptPool,
        raw_graph: RawGraphArtifact,
        payload_group: EdgeShapeGroupPayload,
    ) -> tuple[tuple[object, ...], tuple[int, ...]]:
        if _raw_graph_from_prompt_pool(prompt_pool) is not raw_graph:
            raise ValueError(
                "Raw operator cache ownership does not match the prompt pool's raw graph."
            )
        edge_ids = _cpu_long_values(
            payload_group.edge_indices,
            name="Grouped raw edge identifiers",
        )
        if not edge_ids:
            raise ValueError("Raw operator transport requires at least one component edge.")
        payload_storage = int(payload_group.edge_indices.untyped_storage().data_ptr())
        ownership_matches: list[tuple[EdgeShapeGroupPayload, int, int]] = []
        for owner_group in prompt_pool.group_payloads or ():
            if int(owner_group.group_index) != int(payload_group.group_index):
                continue
            owner_storage = int(owner_group.edge_indices.untyped_storage().data_ptr())
            if owner_storage != payload_storage:
                continue
            owner_edge_ids = _cpu_long_values(
                owner_group.edge_indices,
                name="Prompt-pool raw edge identifiers",
            )
            ownership_matches.extend(
                (owner_group, int(start), int(owner_storage))
                for start in range(0, len(owner_edge_ids) - len(edge_ids) + 1)
                if owner_edge_ids[start:start + len(edge_ids)] == edge_ids
            )
        if len(ownership_matches) != 1:
            raise ValueError(
                "Raw operator cache payload metadata is not owned by the prompt-pool "
                "group as one unambiguous contiguous edge slice."
            )
        owner_group, owner_start, owner_storage = ownership_matches[0]
        ownership_signature: tuple[object, ...] = (
            id(prompt_pool),
            id(owner_group),
            int(owner_group.group_index),
            _tensor_storage_signature(owner_group.edge_indices),
            int(owner_storage),
            int(owner_start),
            len(edge_ids),
        )
        return ownership_signature, edge_ids

    def _raw_operator_factors(
        self,
        raw_graph: RawGraphArtifact,
        payload_group: EdgeShapeGroupPayload,
        *,
        device: torch.device,
        dtype: torch.dtype,
        prompt_pool: RawPromptPool | None,
    ) -> _RawOperatorFactorBatch:
        if prompt_pool is None:
            return _stage_raw_operator_factors(
                raw_graph,
                payload_group,
                device=device,
                dtype=dtype,
            )
        ownership_signature, edge_ids = self._raw_operator_ownership_signature(
            prompt_pool,
            raw_graph,
            payload_group,
        )
        target_device = torch.device(device)
        cache_in_eval = bool(
            getattr(self, "_cache_raw_operator_factors_in_eval", True)
        )
        if (
            isinstance(self, nn.Module)
            and not self.training
            and not cache_in_eval
        ):
            self.clear_raw_operator_factor_cache()
            return _stage_raw_operator_factors(
                raw_graph,
                payload_group,
                device=target_device,
                dtype=dtype,
                cache_owner=prompt_pool,
                ownership_signature=ownership_signature,
            )
        cache_key = (
            id(prompt_pool),
            int(payload_group.group_index),
            edge_ids,
            target_device.type,
            target_device.index,
            dtype,
        )
        cache = getattr(self, "_raw_operator_factor_cache", None)
        if cache is None:
            cache = {}
            setattr(self, "_raw_operator_factor_cache", cache)
        dead_keys = [
            key
            for key, factors in cache.items()
            if factors.cache_owner_ref is not None
            and factors.cache_owner_ref() is None
        ]
        for key in dead_keys:
            del cache[key]
        cached = cache.get(cache_key)
        write_factors, read_factors = _raw_operator_source_factors(raw_graph, edge_ids)
        source_signature = tuple(
            _tensor_storage_signature(factor)
            for factor in (*write_factors, *read_factors)
        )
        if cached is not None:
            if (
                cached.cache_owner_ref is None
                or cached.cache_owner_ref() is not prompt_pool
            ):
                raise RuntimeError("Raw operator cache owner identity collision.")
            if cached.raw_graph is not raw_graph:
                raise RuntimeError("Raw operator cache graph identity collision.")
            cache_is_current = (
                cached.ownership_signature == ownership_signature
                and cached.source_signature == source_signature
                and cached.write.device == target_device
                and cached.read.device == target_device
                and cached.write.dtype == dtype
                and cached.read.dtype == dtype
            )
            if cache_is_current:
                _profile_cached_raw_operator_factors(cached)
                return cached
            del cache[cache_key]
        factors = _stage_raw_operator_factors(
            raw_graph,
            payload_group,
            device=target_device,
            dtype=dtype,
            cache_owner=prompt_pool,
            ownership_signature=ownership_signature,
        )
        cache[cache_key] = factors
        return factors

    def _edge_operator_group_role_features(
        self,
        raw_graph: RawGraphArtifact,
        payload_group: EdgeShapeGroupPayload,
        *,
        position_mask: Tensor,
        device: torch.device,
        operator_cache_owner: RawPromptPool | None = None,
    ) -> tuple[_FeatureRoleSpec, ...]:
        _validate_group_position_mask(position_mask, payload_group)
        device = torch.device(device)
        clean, corrupt = _dense_source_values(payload_group, device=device)
        grad = _dense_grad_values(payload_group, device=device)
        operator_dtype = torch.promote_types(
            torch.promote_types(clean.dtype, corrupt.dtype),
            grad.dtype,
        )
        operator_factors = self._raw_operator_factors(
            raw_graph,
            payload_group,
            device=clean.device,
            dtype=operator_dtype,
            prompt_pool=operator_cache_owner,
        )
        w_clean, w_corrupt, wt_grad = _edge_operator_transports(
            raw_graph,
            payload_group,
            clean=clean,
            corrupt=corrupt,
            grad=grad,
            operator_factors=operator_factors,
        )
        source_coordinate_ids = self._edge_role_coordinate_ids(
            raw_graph,
            payload_group,
            node_role="source",
            device=clean.device,
        )
        dest_coordinate_ids = self._edge_role_coordinate_ids(
            raw_graph,
            payload_group,
            node_role="destination",
            device=clean.device,
        )
        return (
            _FeatureRoleSpec(
                name="w_clean",
                role_id=_ROLE_W_CLEAN,
                values=w_clean,
                coordinate_ids=dest_coordinate_ids,
            ),
            _FeatureRoleSpec(
                name="w_corrupt",
                role_id=_ROLE_W_CORRUPT,
                values=w_corrupt,
                coordinate_ids=dest_coordinate_ids,
            ),
            _FeatureRoleSpec(
                name="wt_grad",
                role_id=_ROLE_WT_GRAD,
                values=wt_grad,
                coordinate_ids=source_coordinate_ids,
            ),
        )

    def _feature_embedding_chunker_from_ids(
        self,
        aligner: TabPFNFeatureAligner,
        *,
        coordinate_ids: Tensor,
        role_ids: Tensor,
    ) -> Callable[[Tensor, int, int, torch.dtype, torch.device], Tensor]:
        if tuple(coordinate_ids.shape) != tuple(role_ids.shape):
            raise ValueError(
                "Feature coordinate ids and role ids must have the same shape, "
                f"got {tuple(coordinate_ids.shape)} and {tuple(role_ids.shape)}."
            )
        role_embeddings = getattr(self, "feature_role_embeddings", None)
        if role_embeddings is None:
            raise RuntimeError("Feature attention classifiers must define feature_role_embeddings.")
        with profiled_stage(
            "feature_attention feature embedding chunker from ids",
            coordinate_ids,
            role_ids,
            fields={
                "object_count": int(coordinate_ids.shape[0])
                if coordinate_ids.ndim >= 1
                else 0,
                "feature_count": int(coordinate_ids.shape[-1])
                if coordinate_ids.ndim >= 1
                else 0,
                "output_dim": int(aligner.config.input_dim),
                "embedding_kind": getattr(
                    getattr(aligner, "model", None),
                    "feature_positional_embedding",
                    None,
                ),
            },
        ):
            coordinate_ids = coordinate_ids.detach().to(dtype=torch.long)
            role_ids = role_ids.detach().to(dtype=torch.long)

        def _chunker(
            object_indices: Tensor,
            feature_start: int,
            feature_stop: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> Tensor:
            object_indices = object_indices.to(
                device=coordinate_ids.device,
                dtype=torch.long,
            )
            coordinate_chunk = coordinate_ids.index_select(0, object_indices)[
                :, feature_start:feature_stop
            ]
            role_chunk = role_ids.index_select(0, object_indices)[
                :, feature_start:feature_stop
            ]
            coordinate_embeddings = aligner.feature_positional_embeddings_for_ids(
                coordinate_chunk.to(device=device, dtype=torch.long),
                dtype=dtype,
            )
            role_embeddings_tensor = role_embeddings(
                role_chunk.to(device=coordinate_embeddings.device, dtype=torch.long)
            ).to(dtype=dtype)
            return coordinate_embeddings + role_embeddings_tensor

        return _chunker

    def _align_role_specs(
        self,
        aligner: TabPFNFeatureAligner,
        *,
        role_specs: Sequence[_FeatureRoleSpec],
        position_mask: Tensor,
        slot_role_ids: Sequence[int],
        tag: str,
    ) -> Tensor:
        if not role_specs:
            raise ValueError("Feature attention requires at least one role to align.")
        slot_role_ids = tuple(int(role_id) for role_id in slot_role_ids)
        if not slot_role_ids:
            raise ValueError("Feature attention requires at least one output role slot.")
        slot_index_by_role = {role_id: slot_idx for slot_idx, role_id in enumerate(slot_role_ids)}
        if len(slot_index_by_role) != len(slot_role_ids):
            raise ValueError(f"{tag} received duplicate output role slots {slot_role_ids}.")
        encoded_slots: Tensor | None = None
        encoded_prefix: tuple[int, ...] | None = None
        seen_role_ids: set[int] = set()
        for role_spec in role_specs:
            role_id = int(role_spec.role_id)
            if role_id not in slot_index_by_role:
                raise ValueError(
                    f"{tag} role {role_spec.name!r} has role id {role_id}, which is not "
                    f"one of the configured output slots {slot_role_ids}."
                )
            if role_id in seen_role_ids:
                raise ValueError(f"{tag} received duplicate role id {role_id}.")
            seen_role_ids.add(role_id)
            values = role_spec.values
            coordinate_ids = role_spec.coordinate_ids.to(device=values.device, dtype=torch.long)
            if values.ndim != 4:
                raise ValueError(
                    f"{tag} role {role_spec.name!r} expects values with shape [B, P, O, F], "
                    f"got {tuple(values.shape)}."
                )
            if tuple(coordinate_ids.shape) != tuple(values.shape[2:4]):
                raise ValueError(
                    f"{tag} role {role_spec.name!r} coordinate ids must have shape [O, F], "
                    f"got {tuple(coordinate_ids.shape)} for values {tuple(values.shape)}."
                )
            role_ids = torch.full_like(
                coordinate_ids,
                int(role_spec.role_id),
                dtype=torch.long,
                device=coordinate_ids.device,
            )
            feature_embedding_chunker = self._feature_embedding_chunker_from_ids(
                aligner,
                coordinate_ids=coordinate_ids,
                role_ids=role_ids,
            )
            encoded = _align_context_features(
                aligner,
                values,
                position_mask=position_mask,
                tag=f"{tag} role={role_spec.name}",
                feature_embedding_chunker=feature_embedding_chunker,
                feature_embedding_requires_grad=bool(
                    self.feature_role_embeddings.weight.requires_grad
                ),
            )
            if encoded_prefix is None:
                encoded_prefix = tuple(int(size) for size in encoded.shape[:-1])
                encoded_slots = encoded.new_zeros(
                    *encoded_prefix,
                    len(slot_role_ids),
                    int(encoded.shape[-1]),
                )
            elif tuple(int(size) for size in encoded.shape[:-1]) != encoded_prefix:
                raise ValueError(
                    f"{tag} role {role_spec.name!r} encoded prefix shape "
                    f"{tuple(encoded.shape[:-1])} does not match {encoded_prefix}."
                )
            if int(encoded.shape[-1]) != int(aligner.config.input_dim):
                raise ValueError(
                    f"{tag} role {role_spec.name!r} encoded width {int(encoded.shape[-1])} "
                    f"does not match aligner width {int(aligner.config.input_dim)}."
                )
            assert encoded_slots is not None
            promoted_dtype = torch.promote_types(encoded_slots.dtype, encoded.dtype)
            if promoted_dtype != encoded_slots.dtype:
                encoded_slots = encoded_slots.to(dtype=promoted_dtype)
            encoded_slots[..., slot_index_by_role[role_id], :] = encoded
        assert encoded_slots is not None
        with profiled_stage(
            "feature_attention role slots",
            encoded_slots,
            fields={
                "tag": tag,
                "role_count": len(role_specs),
                "role_names": tuple(role_spec.name for role_spec in role_specs),
                "slot_role_ids": slot_role_ids,
                "slot_role_names": tuple(
                    _FEATURE_ROLE_NAMES.get(role_id, str(role_id))
                    for role_id in slot_role_ids
                ),
                "object_count": int(encoded_slots.shape[-3]),
                "role_dim": int(encoded_slots.shape[-1]),
                "output_dim": int(encoded_slots.shape[-2] * encoded_slots.shape[-1]),
            },
        ):
            return encoded_slots.flatten(start_dim=-2)

    def _edge_role_coordinate_ids(
        self,
        raw_graph: RawGraphArtifact,
        payload_group: EdgeShapeGroupPayload,
        *,
        node_role: str,
        device: torch.device,
    ) -> Tensor:
        offsets, widths = _node_coordinate_offsets(raw_graph)
        rows: list[Tensor] = []
        for edge_idx in payload_group.edge_indices.tolist():
            record = raw_graph.edge_records[int(edge_idx)]
            if node_role == "source":
                node_idx = int(record.src_idx)
            elif node_role == "destination":
                node_idx = int(record.dst_idx)
            else:
                raise ValueError(f"Unknown feature-attention edge node_role={node_role!r}.")
            rows.append(
                _coordinate_ids_for_node(
                    offsets,
                    widths,
                    node_idx=node_idx,
                    device=device,
                )
            )
        return torch.stack(rows, dim=0)

    def _component_node_role_specs(
        self,
        raw_graph: RawGraphArtifact,
        node_indices: Tensor,
        values: Tensor,
        *,
        device: torch.device,
    ) -> tuple[_FeatureRoleSpec, ...]:
        if values.ndim != 4:
            raise ValueError(
                "Feature-attention component-node values must have shape [B, P, O, F], "
                f"got {tuple(values.shape)}."
            )
        if int(values.shape[-1]) % 3 != 0:
            raise ValueError(
                "Feature-attention component-node values must concatenate clean, corrupt, "
                f"and gradient roles, got width {int(values.shape[-1])}."
            )
        width = int(values.shape[-1]) // 3
        offsets, widths = _node_coordinate_offsets(raw_graph)
        node_index_values = _cpu_long_values(
            node_indices,
            name="Component-node identifiers",
        )
        coordinate_rows = [
            _coordinate_ids_for_node(
                offsets,
                widths,
                node_idx=int(node_idx),
                device=device,
            )
            for node_idx in node_index_values
        ]
        coordinate_ids = torch.stack(coordinate_rows, dim=0)
        if int(coordinate_ids.shape[-1]) != width:
            raise ValueError(
                "Feature-attention component-node coordinate width does not match "
                f"value width {width}."
            )
        clean, corrupt, gradient = values.split(width, dim=-1)
        return (
            _FeatureRoleSpec(
                name="clean",
                role_id=_ROLE_CLEAN,
                values=clean,
                coordinate_ids=coordinate_ids,
            ),
            _FeatureRoleSpec(
                name="corrupt",
                role_id=_ROLE_CORRUPT,
                values=corrupt,
                coordinate_ids=coordinate_ids,
            ),
            _FeatureRoleSpec(
                name="gradient",
                role_id=_ROLE_GRAD,
                values=gradient,
                coordinate_ids=coordinate_ids,
            ),
        )

    def _collect_component_node_groups(
        self,
        raw_graph: RawGraphArtifact,
        group_payloads: tuple[EdgeShapeGroupPayload, ...],
        *,
        aligner: TabPFNFeatureAligner,
        position_mask: Tensor,
    ) -> Iterator[tuple[Tensor, Tensor]]:
        # Grouped prompt payloads are host-resident streaming storage.
        # The active aligner, rather than storage residency, owns execution.
        target_device = _module_tensor_device(aligner, position_mask.device)
        target_dtype = _promoted_payload_dtype(group_payloads)
        batch_size, num_positions = map(int, position_mask.shape)
        width_by_node = _node_coordinate_widths(raw_graph)
        missing_width_nodes = [
            node_idx
            for node_idx in range(int(raw_graph.num_nodes))
            if int(width_by_node.get(node_idx, 0)) <= 0
        ]
        if missing_width_nodes:
            raise ValueError(
                "Feature-attention component nodes require a coordinate width "
                "for every original graph node. "
                f"Missing widths for nodes {missing_width_nodes}."
            )
        nodes_by_width: dict[int, list[int]] = {}
        for node_idx in range(int(raw_graph.num_nodes)):
            width = int(width_by_node.get(node_idx, 0))
            if width > 0:
                nodes_by_width.setdefault(width, []).append(node_idx)

        def _collect_node_chunk(
            *,
            width: int,
            node_indices: list[int],
        ) -> Tensor:
            if not node_indices:
                return torch.zeros(
                    batch_size,
                    num_positions,
                    0,
                    3 * int(width),
                    dtype=target_dtype,
                    device=target_device,
                )
            local_by_node = {
                int(node_idx): local_idx
                for local_idx, node_idx in enumerate(node_indices)
            }
            role_buffers: dict[str, Tensor] = {
                role_name: torch.zeros(
                    batch_size,
                    num_positions,
                    len(node_indices),
                    int(width),
                    dtype=target_dtype,
                    device=target_device,
                )
                for role_name in ("clean", "corrupt", "gradient")
            }
            # Membership is structural metadata, so keep it in Python rather than
            # round-tripping device flags through the host on every observation.
            role_filled: dict[str, set[int]] = {
                role_name: set()
                for role_name in ("clean", "corrupt", "gradient")
            }
            pending_comparison_flags: list[Tensor] = []
            pending_cpu_comparisons: list[
                tuple[str, Tensor, Tensor, list[int]]
            ] = []

            def _accumulate_role_values(
                *,
                role_name: str,
                observed_nodes: list[int],
                values: Tensor | None,
            ) -> None:
                if values is None:
                    return
                if values.ndim != 4:
                    raise ValueError(
                        "Feature-attention component node observations must have "
                        f"shape [B, P, O, D], got {tuple(values.shape)} for {role_name}."
                    )
                if len(observed_nodes) != int(values.shape[2]):
                    raise ValueError(
                        "Feature-attention component node observation count "
                        f"does not match node indices for {role_name}: "
                        f"{int(values.shape[2])} != {len(observed_nodes)}."
                    )
                occurrence_positions = [
                    occurrence_position
                    for occurrence_position, node_idx in enumerate(observed_nodes)
                    if int(node_idx) in local_by_node
                ]
                if not occurrence_positions:
                    return
                occurrence_tensor = torch.tensor(
                    occurrence_positions,
                    dtype=torch.long,
                    device=values.device,
                )
                selected_nodes = [
                    int(observed_nodes[occurrence_position])
                    for occurrence_position in occurrence_positions
                ]
                values = values.index_select(2, occurrence_tensor)
                if int(values.shape[-1]) != int(width):
                    raise ValueError(
                        "Feature-attention component node observation width "
                        f"does not match raw graph node widths for {role_name}; "
                        f"width={int(values.shape[-1])}, nodes={selected_nodes}."
                    )
                values = values.to(device=target_device, dtype=target_dtype)
                local_indices_list = [
                    local_by_node[int(node_idx)]
                    for node_idx in selected_nodes
                ]
                first_position_by_local: dict[int, int] = {}
                first_positions: list[int] = []
                first_local_indices: list[int] = []
                filled = role_filled[role_name]
                filled_before_call = set(filled)
                compare_positions: list[int] = []
                for occurrence_position, local_idx in enumerate(local_indices_list):
                    is_first = int(local_idx) not in first_position_by_local
                    if is_first:
                        first_position_by_local[int(local_idx)] = int(occurrence_position)
                        first_positions.append(int(occurrence_position))
                        first_local_indices.append(int(local_idx))
                    if int(local_idx) in filled_before_call or not is_first:
                        compare_positions.append(int(occurrence_position))

                missing_first_positions = [
                    position
                    for position, local_idx in zip(
                        first_positions,
                        first_local_indices,
                        strict=True,
                    )
                    if int(local_idx) not in filled_before_call
                ]
                missing_first_locals = [
                    local_idx
                    for local_idx in first_local_indices
                    if int(local_idx) not in filled_before_call
                ]
                if missing_first_positions:
                    missing_positions_tensor = torch.tensor(
                        missing_first_positions,
                        dtype=torch.long,
                        device=values.device,
                    )
                    missing_local_tensor = torch.tensor(
                        missing_first_locals,
                        dtype=torch.long,
                        device=target_device,
                    )
                    missing_values = values.index_select(2, missing_positions_tensor)
                    role_buffers[role_name].index_copy_(
                        2,
                        missing_local_tensor,
                        missing_values,
                    )
                    filled.update(int(local_idx) for local_idx in missing_first_locals)

                if compare_positions:
                    compare_positions_tensor = torch.tensor(
                        compare_positions,
                        dtype=torch.long,
                        device=values.device,
                    )
                    compare_local_tensor = torch.tensor(
                        [local_indices_list[position] for position in compare_positions],
                        dtype=torch.long,
                        device=target_device,
                    )
                    candidate = values.index_select(2, compare_positions_tensor)
                    reference = role_buffers[role_name].index_select(
                        2,
                        compare_local_tensor,
                    )
                    compared_nodes = [
                        selected_nodes[position]
                        for position in compare_positions
                    ]
                    comparison_flag = _component_node_observations_match(
                        role_name=role_name,
                        values=candidate,
                        reference=reference,
                        position_mask=position_mask,
                    )
                    pending_comparison_flags.append(comparison_flag)
                    if comparison_flag.device.type != "cuda":
                        pending_cpu_comparisons.append(
                            (role_name, candidate, reference, compared_nodes)
                        )

            for payload_group in group_payloads:
                chunk_limit = _token_aware_object_chunk_limit(
                    aligner,
                    int(payload_group.edge_indices.numel()),
                    feature_count=_payload_group_max_role_feature_count(raw_graph, payload_group),
                    position_mask=position_mask,
                )
                for payload_chunk in _iter_edge_object_chunks(
                    payload_group,
                    chunk_limit=chunk_limit,
                ):
                    _validate_group_position_mask(position_mask, payload_chunk)
                    clean, corrupt = _dense_source_values(payload_chunk, device=target_device)
                    grad = _dense_grad_values(payload_chunk, device=target_device)
                    source_grad = _dense_source_grad_values(payload_chunk, device=target_device)
                    dest_clean = _dense_dest_values(
                        payload_chunk.dest_clean,
                        payload_chunk,
                        device=target_device,
                    )
                    dest_corrupt = _dense_dest_values(
                        payload_chunk.dest_corrupt,
                        payload_chunk,
                        device=target_device,
                    )
                    edge_indices = _cpu_long_values(
                        payload_chunk.edge_indices,
                        name="Grouped raw edge identifiers",
                    )
                    source_nodes = [
                        int(raw_graph.edge_records[int(edge_idx)].src_idx)
                        for edge_idx in edge_indices
                    ]
                    dest_nodes = [
                        int(raw_graph.edge_records[int(edge_idx)].dst_idx)
                        for edge_idx in edge_indices
                    ]
                    _accumulate_role_values(
                        role_name="clean",
                        observed_nodes=source_nodes,
                        values=clean,
                    )
                    _accumulate_role_values(
                        role_name="corrupt",
                        observed_nodes=source_nodes,
                        values=corrupt,
                    )
                    _accumulate_role_values(
                        role_name="gradient",
                        observed_nodes=source_nodes,
                        values=source_grad,
                    )
                    _accumulate_role_values(
                        role_name="clean",
                        observed_nodes=dest_nodes,
                        values=dest_clean,
                    )
                    _accumulate_role_values(
                        role_name="corrupt",
                        observed_nodes=dest_nodes,
                        values=dest_corrupt,
                    )
                    _accumulate_role_values(
                        role_name="gradient",
                        observed_nodes=dest_nodes,
                        values=grad,
                    )

            if pending_comparison_flags:
                comparison_flags = torch.stack(pending_comparison_flags)
                if comparison_flags.device.type == "cuda":
                    _checked_host_scalar_condition(
                        comparison_flags.all(),
                        message=(
                            "Feature-attention component node observations disagree "
                            "for repeated component coordinates."
                        ),
                        boundary="component-node duplicate-observation validation",
                    )
                else:
                    for matches, comparison in zip(
                        comparison_flags.tolist(),
                        pending_cpu_comparisons,
                        strict=True,
                    ):
                        if bool(matches):
                            continue
                        role_name, candidate, reference, compared_nodes = comparison
                        _assert_component_node_observations_close(
                            role_name=role_name,
                            values=candidate,
                            reference=reference,
                            position_mask=position_mask,
                            node_indices=compared_nodes,
                        )

            for local_idx, node_idx in enumerate(node_indices):
                missing_roles = [
                    role_name
                    for role_name in ("clean", "corrupt", "gradient")
                    if int(local_idx) not in role_filled[role_name]
                ]
                if missing_roles:
                    raise ValueError(
                        "Feature-attention component nodes require clean, corrupt, "
                        "and gradient vectors for every original graph node. "
                        f"Node {node_idx} is missing {', '.join(missing_roles)}."
                    )
            return torch.cat(
                (
                    role_buffers["clean"],
                    role_buffers["corrupt"],
                    role_buffers["gradient"],
                ),
                dim=-1,
            )

        for width, node_indices in sorted(nodes_by_width.items()):
            chunk_limit = _token_aware_object_chunk_limit(
                aligner,
                len(node_indices),
                feature_count=width,
                position_mask=position_mask,
            )
            for start in range(0, len(node_indices), chunk_limit):
                chunk_node_indices = node_indices[start:start + chunk_limit]
                with profiled_stage(
                    "feature_attention collect component node chunk",
                    position_mask,
                    fields={
                        "raw_nodes": int(raw_graph.num_nodes),
                        "raw_edges": int(raw_graph.num_edges),
                        "num_groups": len(group_payloads),
                        "width": int(width),
                        "chunk_start": int(start),
                        "chunk_nodes": len(chunk_node_indices),
                    },
                ):
                    width_values = _collect_node_chunk(
                        width=width,
                        node_indices=chunk_node_indices,
                    )
                yield (
                    # Node identifiers are immutable graph metadata. Keep them on
                    # the host until the final scatter rather than reading them
                    # back from CUDA while constructing coordinate identities.
                    torch.as_tensor(chunk_node_indices, dtype=torch.long),
                    width_values,
                )

    def _encode_raw_node_role_features(
        self,
        raw_graph: RawGraphArtifact,
        group_payloads: tuple[EdgeShapeGroupPayload, ...],
        *,
        position_mask: Tensor,
        aligner: TabPFNFeatureAligner,
        slot_role_ids: Sequence[int],
        tag: str,
    ) -> Tensor:
        batch_size, num_positions = map(int, position_mask.shape)
        node_feature_pieces: list[tuple[Tensor, Tensor]] = []
        for node_indices, values in self._collect_component_node_groups(
            raw_graph,
            group_payloads,
            aligner=aligner,
            position_mask=position_mask,
        ):
            chunk_limit = _token_aware_object_chunk_limit(
                aligner,
                int(node_indices.numel()),
                feature_count=int(values.shape[-1]) // 3,
                position_mask=position_mask,
            )
            for start in range(0, int(node_indices.numel()), chunk_limit):
                stop = min(start + chunk_limit, int(node_indices.numel()))
                node_chunk_indices = node_indices[start:stop]
                value_chunk = values[:, :, start:stop, :]
                role_specs = self._component_node_role_specs(
                    raw_graph,
                    node_chunk_indices,
                    device=value_chunk.device,
                    values=value_chunk,
                )
                encoded = self._align_role_specs(
                    aligner,
                    role_specs=role_specs,
                    position_mask=position_mask,
                    slot_role_ids=slot_role_ids,
                    tag=tag,
                )
                node_feature_pieces.append(
                    (
                        node_chunk_indices.to(device=encoded.device, dtype=torch.long),
                        encoded,
                    )
                )
        target_device = _module_tensor_device(aligner, position_mask.device)
        node_features = _scatter_encoded_objects(
            pieces=node_feature_pieces,
            base_shape=(
                batch_size,
                num_positions,
                raw_graph.num_nodes,
                _role_slot_dim(int(aligner.config.input_dim), slot_role_ids),
            ),
            object_dim=2,
            dtype=torch.float32,
            device=target_device,
        )
        mask = position_mask.to(device=node_features.device, dtype=node_features.dtype)
        return node_features * mask.unsqueeze(-1).unsqueeze(-1)

    def _encode_raw_edge_operator_features(
        self,
        raw_graph: RawGraphArtifact,
        group_payloads: tuple[EdgeShapeGroupPayload, ...],
        *,
        position_mask: Tensor,
        aligner: TabPFNFeatureAligner,
        slot_role_ids: Sequence[int],
        tag: str,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
        operator_cache_owner: RawPromptPool | None = None,
    ) -> Tensor:
        batch_size, num_positions = map(int, position_mask.shape)
        fallback_device = position_mask.device if device is None else torch.device(device)
        target_device = _module_tensor_device(aligner, fallback_device)
        edge_encoded_pieces: list[tuple[Tensor, Tensor]] = []
        for payload_group in group_payloads:
            chunk_limit = _token_aware_object_chunk_limit(
                aligner,
                int(payload_group.edge_indices.numel()),
                feature_count=_payload_group_max_role_feature_count(raw_graph, payload_group),
                position_mask=position_mask,
            )
            for payload_chunk in _iter_edge_object_chunks(
                payload_group,
                chunk_limit=chunk_limit,
            ):
                role_specs = self._edge_operator_group_role_features(
                    raw_graph,
                    payload_chunk,
                    position_mask=position_mask,
                    device=target_device,
                    operator_cache_owner=operator_cache_owner,
                )
                encoded = self._align_role_specs(
                    aligner,
                    role_specs=role_specs,
                    position_mask=position_mask,
                    slot_role_ids=slot_role_ids,
                    tag=tag,
                )
                edge_indices = payload_chunk.edge_indices.to(device=encoded.device, dtype=torch.long)
                edge_encoded_pieces.append((edge_indices, encoded))
        edge_encoded = _scatter_encoded_objects(
            pieces=edge_encoded_pieces,
            base_shape=(
                batch_size,
                num_positions,
                raw_graph.num_edges,
                _role_slot_dim(int(aligner.config.input_dim), slot_role_ids),
            ),
            object_dim=2,
            dtype=dtype,
            device=target_device,
        )
        mask = position_mask.to(device=edge_encoded.device, dtype=edge_encoded.dtype)
        return edge_encoded * mask.unsqueeze(-1).unsqueeze(-1)

    def _encode_aligned_raw_graph_features(
        self,
        raw_graph: RawGraphArtifact,
        group_payloads: tuple[EdgeShapeGroupPayload, ...],
        *,
        position_mask: Tensor,
        aligner: TabPFNFeatureAligner,
        slot_role_ids: Sequence[int],
        node_tag: str,
        edge_tag: str,
        operator_cache_owner: RawPromptPool | None = None,
    ) -> _AlignedRawGraphFeatures:
        _validate_group_payload_edge_cover(raw_graph, tuple(group_payloads))
        node_features = self._encode_raw_node_role_features(
            raw_graph,
            group_payloads,
            position_mask=position_mask,
            aligner=aligner,
            slot_role_ids=slot_role_ids,
            tag=node_tag,
        )
        edge_features = self._encode_raw_edge_operator_features(
            raw_graph,
            group_payloads,
            position_mask=position_mask,
            aligner=aligner,
            slot_role_ids=slot_role_ids,
            tag=edge_tag,
            dtype=node_features.dtype,
            device=node_features.device,
            operator_cache_owner=operator_cache_owner,
        )
        if int(node_features.shape[-1]) != int(edge_features.shape[-1]):
            raise ValueError(
                "Canonical raw feature alignment produced incompatible node and edge widths: "
                f"node={int(node_features.shape[-1])}, edge={int(edge_features.shape[-1])}."
            )
        if node_features.device != edge_features.device:
            raise RuntimeError(
                "Canonical raw feature alignment must keep node and edge features on "
                "one execution device, got "
                f"nodes={node_features.device} edges={edge_features.device}."
            )
        return _AlignedRawGraphFeatures(
            node_features=node_features,
            edge_features=edge_features,
        )

    def _pack_line_raw_edge_features(
        self,
        raw_graph: RawGraphArtifact,
        aligned: _AlignedRawGraphFeatures,
        *,
        slot_role_ids: Sequence[int],
    ) -> Tensor:
        node_features = aligned.node_features
        edge_features = aligned.edge_features
        if node_features.ndim != 4 or edge_features.ndim != 4:
            raise ValueError(
                "Line raw-feature packing expects node and edge features with shape "
                f"[B, P, O, D], got nodes={tuple(node_features.shape)} "
                f"edges={tuple(edge_features.shape)}."
            )
        if tuple(node_features.shape[:2]) != tuple(edge_features.shape[:2]):
            raise ValueError(
                "Line raw-feature packing requires matching context axes, got "
                f"nodes={tuple(node_features.shape[:2])} edges={tuple(edge_features.shape[:2])}."
            )
        if int(node_features.shape[-1]) != int(edge_features.shape[-1]):
            raise ValueError(
                "Line raw-feature packing requires matching graph-facing widths, got "
                f"nodes={int(node_features.shape[-1])} edges={int(edge_features.shape[-1])}."
            )
        role_dim = int(self.role_dim)
        output = edge_features.new_zeros(
            *edge_features.shape[:2],
            int(raw_graph.num_edges),
            int(edge_features.shape[-1]),
        )
        if int(raw_graph.num_edges) <= 0:
            return output
        source_indices = torch.as_tensor(
            [int(record.src_idx) for record in raw_graph.edge_records],
            dtype=torch.long,
            device=node_features.device,
        )
        dest_indices = torch.as_tensor(
            [int(record.dst_idx) for record in raw_graph.edge_records],
            dtype=torch.long,
            device=node_features.device,
        )
        source_features = node_features.index_select(2, source_indices)
        dest_features = node_features.index_select(2, dest_indices)
        source_features = source_features.to(device=output.device, dtype=output.dtype)
        dest_features = dest_features.to(device=output.device, dtype=output.dtype)
        edge_features = edge_features.to(device=output.device, dtype=output.dtype)
        for role_id in (_ROLE_CLEAN, _ROLE_CORRUPT):
            role_slice = _role_slot_slice(
                role_id,
                role_dim=role_dim,
                slot_role_ids=slot_role_ids,
            )
            output[..., role_slice] = source_features[..., role_slice]
        grad_slice = _role_slot_slice(
            _ROLE_GRAD,
            role_dim=role_dim,
            slot_role_ids=slot_role_ids,
        )
        output[..., grad_slice] = dest_features[..., grad_slice]
        for role_id in (_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD):
            role_slice = _role_slot_slice(
                role_id,
                role_dim=role_dim,
                slot_role_ids=slot_role_ids,
            )
            output[..., role_slice] = edge_features[..., role_slice]
        return output


class _FeatureAttentionModule(nn.Module, FeatureAttentionMixin):
    """Module base that invalidates non-registered device caches on transforms."""

    def _apply(
        self,
        fn: Callable[[Tensor], Tensor],
        recurse: bool = True,
    ) -> _FeatureAttentionModule:
        self.clear_raw_operator_factor_cache()
        return super()._apply(fn, recurse=recurse)


class FeatureAttentionLineGraphClassifier(_FeatureAttentionModule):
    """Line-graph classifier using official TabPFN feature attention."""

    def __init__(
        self,
        *,
        input_dim: int,
        feature_creation: str,
        graph_learner: nn.Module,
        aligner_config: FeatureAttentionConfig | None = None,
    ) -> None:
        super().__init__()
        self.feature_creation = str(feature_creation)
        self.graph_slot_role_ids = _line_graph_slot_role_ids(self.feature_creation)
        config, graph_input_dim = _infer_role_slot_config(
            input_dim=int(input_dim),
            aligner_config=aligner_config,
            slot_role_ids=self.graph_slot_role_ids,
        )
        self.role_dim = int(config.output_dim)
        self.graph_input_dim = int(graph_input_dim)
        self.aligner = _make_aligner(config)
        self.feature_role_embeddings = nn.Embedding(_NUM_FEATURE_ROLES, self.role_dim)
        nn.init.normal_(self.feature_role_embeddings.weight, mean=0.0, std=0.02)
        if graph_learner is None:
            raise ValueError(
                "FeatureAttentionLineGraphClassifier requires an explicit graph_learner. "
                "Construct the DAGformer or DirGNN graph learner at the experiment boundary."
            )
        self.graph_learner = graph_learner

    def _encode_line_contexts(
        self,
        prompt_pool: RawPromptPool,
        context_indices: Tensor,
        *,
        feature_context_chunk_size: int | None = None,
    ) -> Tensor:
        if (
            feature_context_chunk_size is not None
            and int(feature_context_chunk_size) > 0
            and int(context_indices.numel()) > int(feature_context_chunk_size)
        ):
            encoded_chunks: list[Tensor] = []
            for start in range(0, int(context_indices.numel()), int(feature_context_chunk_size)):
                stop = min(start + int(feature_context_chunk_size), int(context_indices.numel()))
                encoded_chunks.append(
                    self._encode_line_contexts(
                        prompt_pool,
                        context_indices[start:stop],
                        feature_context_chunk_size=None,
                    )
                )
            with profiled_stage(
                "feature_attention line concatenate inner context chunks",
                fields={
                    "num_contexts": int(context_indices.numel()),
                    "feature_context_chunk_size": int(feature_context_chunk_size),
                    "num_chunks": len(encoded_chunks),
                },
            ):
                return torch.cat(encoded_chunks, dim=0)
        raw_graph = _raw_graph_from_prompt_pool(prompt_pool)
        group_payloads = prompt_pool.group_payloads or ()
        context_count = int(context_indices.numel())
        if self.feature_creation != FEATURE_CREATION_RAW:
            raise ValueError(f"Unsupported feature_creation {self.feature_creation!r}.")
        if not group_payloads:
            raise ValueError("Raw feature attention requires grouped raw prompt payloads.")
        _validate_group_position_masks(prompt_pool.position_mask, group_payloads)
        num_positions = int(prompt_pool.position_mask.shape[1])
        compute_device = _module_tensor_device(
            self.aligner,
            prompt_pool.position_mask.device,
        )
        context_group_payloads = tuple(
            _select_payload_group_contexts(
                payload_group,
                context_indices,
                num_positions=num_positions,
                compute_device=compute_device,
            )
            for payload_group in group_payloads
        )
        context_position_mask = context_group_payloads[0].position_mask
        aligned = self._encode_aligned_raw_graph_features(
            raw_graph,
            context_group_payloads,
            position_mask=context_position_mask,
            aligner=self.aligner,
            slot_role_ids=self.graph_slot_role_ids,
            node_tag="feature_attention tabpfn canonical raw nodes",
            edge_tag="feature_attention tabpfn canonical raw edges",
            operator_cache_owner=prompt_pool,
        )
        raw_encoded = self._pack_line_raw_edge_features(
            raw_graph,
            aligned,
            slot_role_ids=self.graph_slot_role_ids,
        )[:, 0]
        if int(raw_encoded.shape[0]) != context_count:
            raise ValueError(
                "Line raw-feature packing returned an unexpected context count, "
                f"got {int(raw_encoded.shape[0])} expected {context_count}."
            )
        return raw_encoded

    def _forward_prompt_pool_streamed(
        self,
        prompt_pool: RawPromptPool,
        *,
        reduce: str,
    ) -> tuple[Tensor, list[Tensor]]:
        line_graph = _line_graph_from_prompt_pool(prompt_pool)
        raw_graph = _raw_graph_from_prompt_pool(prompt_pool)
        valid_contexts = int(prompt_pool.position_mask.to(dtype=torch.bool).sum().item())
        graph_chunk_size = self.graph_learner.prompt_pool_context_chunk_size(
            num_contexts=valid_contexts,
            num_nodes=int(line_graph.num_nodes),
            edge_index=line_graph.edge_index,
        )
        group_payloads = prompt_pool.group_payloads or ()
        workloads = [
            *_component_node_workloads(self.aligner, raw_graph),
            *_raw_payload_workloads(self.aligner, raw_graph, group_payloads),
        ]
        feature_context_chunk_size = _feature_attention_context_chunk_size(
            num_contexts=valid_contexts,
            workloads=workloads,
        )
        preserve_full_graph_context = _graph_learner_must_preserve_full_context(
            self.graph_learner
        )
        topology_kwargs_factory = getattr(
            self.graph_learner,
            "prompt_pool_topology_kwargs",
            None,
        )
        topology_kwargs = (
            {}
            if topology_kwargs_factory is None
            else dict(topology_kwargs_factory(line_graph))
        )
        chunk_size = max(1, min(valid_contexts, int(graph_chunk_size)))
        record_graph_batch = getattr(
            self.graph_learner,
            "record_evaluation_context_batch_execution",
            None,
        )
        if record_graph_batch is not None:
            record_graph_batch(contexts_per_batch=chunk_size)
        graph_batch_diagnostics = getattr(
            self.graph_learner,
            "evaluation_context_batch_diagnostics",
            lambda: {},
        )()
        runtime_context_chunk_sizes = _iter_feature_attention_runtime_context_chunk_sizes(
            valid_contexts,
            stream_context_chunk_size=chunk_size,
            feature_context_chunk_size=feature_context_chunk_size,
        )

        def _encode_context_indices(context_indices: Tensor) -> tuple[Tensor, list[Tensor]]:
            dense_contexts = self._encode_line_contexts(
                prompt_pool,
                context_indices,
                feature_context_chunk_size=feature_context_chunk_size,
            )
            return self.graph_learner.encode_prompt_pool_context_batch(
                dense_contexts,
                line_graph.edge_index,
                **topology_kwargs,
            )

        pooled_hidden, aggregated_edge_losses = (
            self.graph_learner.prompt_pool_reducer().stream_context_indices(
                position_mask=prompt_pool.position_mask,
                encode_context_indices=_encode_context_indices,
                chunk_size=chunk_size,
                target_device=self.graph_learner.prompt_pool_device(),
                reduce=reduce,
                num_nodes=int(line_graph.num_nodes),
                stage_prefix="feature_attention line streamed",
                plan_fields={
                    "line_edges": int(line_graph.edge_index.shape[1]),
                    "feature_creation": self.feature_creation,
                    "end_to_end_feature_attention": True,
                    "training": bool(self.training and torch.is_grad_enabled()),
                    "graph_context_chunk_size": int(graph_chunk_size),
                    "stream_context_chunk_size": int(chunk_size),
                    "feature_attention_context_chunk_size": int(feature_context_chunk_size),
                    "feature_attention_inner_context_chunk_size": int(feature_context_chunk_size),
                    "preserve_full_graph_context": bool(preserve_full_graph_context),
                    **graph_batch_diagnostics,
                    **_feature_attention_workload_plan_fields(
                        workloads,
                        runtime_context_chunk_sizes=runtime_context_chunk_sizes,
                    ),
                },
            )
        )
        with profiled_stage(
            "feature_attention line streamed output head",
            pooled_hidden,
            fields={
                "num_nodes": int(pooled_hidden.shape[0]),
                "hidden_dim": int(pooled_hidden.shape[-1]),
            },
        ):
            logits = self.graph_learner.score_prompt_pool_hidden(pooled_hidden)
        return logits, aggregated_edge_losses

    def forward_prompt_pool(
        self,
        prompt_pool: RawPromptPool | DensePromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        if isinstance(prompt_pool, DensePromptPool):
            raise TypeError(
                "FeatureAttentionLineGraphClassifier requires raw grouped prompt support, "
                "not pre-densified DensePromptPool features."
            )
        return self._forward_prompt_pool_streamed(prompt_pool, reduce=reduce)


class FeatureAttentionComponentGraphClassifier(_FeatureAttentionModule):
    """Original component-graph classifier using raw component-node features."""

    def __init__(
        self,
        *,
        input_dim: int,
        feature_creation: str,
        graph_learner: nn.Module,
        aligner_config: FeatureAttentionConfig | None = None,
    ) -> None:
        super().__init__()
        self.feature_creation = str(feature_creation)
        self.graph_slot_role_ids = _component_graph_slot_role_ids(
            self.feature_creation
        )
        config, graph_input_dim = _infer_role_slot_config(
            input_dim=int(input_dim),
            aligner_config=aligner_config,
            slot_role_ids=self.graph_slot_role_ids,
        )
        self.role_dim = int(config.output_dim)
        self.graph_input_dim = int(graph_input_dim)
        self.aligner = _make_aligner(config)
        self.feature_role_embeddings = nn.Embedding(
            _NUM_FEATURE_ROLES,
            self.role_dim,
        )
        nn.init.normal_(self.feature_role_embeddings.weight, mean=0.0, std=0.02)
        if graph_learner is None:
            raise ValueError(
                "FeatureAttentionComponentGraphClassifier requires an explicit "
                "graph_learner."
            )
        self.graph_learner = graph_learner

    def _encode_component_node_contexts(
        self,
        prompt_pool: RawPromptPool,
        context_indices: Tensor,
        *,
        feature_context_chunk_size: int | None = None,
    ) -> Tensor:
        if (
            feature_context_chunk_size is not None
            and int(feature_context_chunk_size) > 0
            and int(context_indices.numel()) > int(feature_context_chunk_size)
        ):
            chunks = [
                self._encode_component_node_contexts(
                    prompt_pool,
                    context_indices[start : min(
                        start + int(feature_context_chunk_size),
                        int(context_indices.numel()),
                    )],
                    feature_context_chunk_size=None,
                )
                for start in range(
                    0,
                    int(context_indices.numel()),
                    int(feature_context_chunk_size),
                )
            ]
            with profiled_stage(
                "feature_attention component graph concatenate inner context chunks",
                fields={
                    "num_contexts": int(context_indices.numel()),
                    "feature_context_chunk_size": int(feature_context_chunk_size),
                    "num_chunks": len(chunks),
                },
            ):
                return torch.cat(chunks, dim=0)
        raw_graph = prompt_pool.raw_graph
        group_payloads = prompt_pool.group_payloads
        if not group_payloads:
            raise ValueError(
                "Original component-graph feature attention requires grouped raw "
                "prompt payloads."
            )
        _validate_group_position_masks(prompt_pool.position_mask, group_payloads)
        num_positions = int(prompt_pool.position_mask.shape[1])
        compute_device = _module_tensor_device(
            self.aligner,
            prompt_pool.position_mask.device,
        )
        context_group_payloads = tuple(
            _select_payload_group_contexts(
                payload_group,
                context_indices,
                num_positions=num_positions,
                compute_device=compute_device,
            )
            for payload_group in group_payloads
        )
        return self._encode_raw_node_role_features(
            raw_graph,
            context_group_payloads,
            position_mask=context_group_payloads[0].position_mask,
            aligner=self.aligner,
            slot_role_ids=self.graph_slot_role_ids,
            tag="feature_attention tabpfn original component nodes",
        )[:, 0]

    def _forward_prompt_pool_streamed(
        self,
        prompt_pool: RawPromptPool,
        *,
        reduce: str,
    ) -> tuple[Tensor, list[Tensor]]:
        component_graph = build_component_graph(
            prompt_pool.raw_graph,
            graph_connectivity=prompt_pool.line_graph.graph_connectivity,
        )
        raw_graph = component_graph.raw_graph
        message_edge_index = component_graph.message_edge_index
        component_edge_index = component_graph.component_edge_index
        valid_contexts = int(
            prompt_pool.position_mask.to(dtype=torch.bool).sum().item()
        )
        graph_chunk_size = self.graph_learner.prompt_pool_context_chunk_size(
            num_contexts=valid_contexts,
            num_nodes=int(raw_graph.num_nodes),
            edge_index=message_edge_index,
        )
        workloads = _component_node_workloads(self.aligner, raw_graph)
        feature_context_chunk_size = _feature_attention_context_chunk_size(
            num_contexts=valid_contexts,
            workloads=workloads,
        )
        chunk_size = max(1, min(valid_contexts, int(graph_chunk_size)))
        record_graph_batch = getattr(
            self.graph_learner,
            "record_evaluation_context_batch_execution",
            None,
        )
        if record_graph_batch is not None:
            record_graph_batch(contexts_per_batch=chunk_size)
        graph_batch_diagnostics = getattr(
            self.graph_learner,
            "evaluation_context_batch_diagnostics",
            lambda: {},
        )()
        runtime_context_chunk_sizes = (
            _iter_feature_attention_runtime_context_chunk_sizes(
                valid_contexts,
                stream_context_chunk_size=chunk_size,
                feature_context_chunk_size=feature_context_chunk_size,
            )
        )

        def _encode_context_indices(
            context_indices: Tensor,
        ) -> tuple[Tensor, list[Tensor]]:
            node_contexts = self._encode_component_node_contexts(
                prompt_pool,
                context_indices,
                feature_context_chunk_size=feature_context_chunk_size,
            )
            return self.graph_learner.encode_component_prompt_pool_context_batch(
                node_contexts,
                message_edge_index=message_edge_index,
                component_edge_index=component_edge_index,
            )

        pooled_hidden, auxiliary_outputs = (
            self.graph_learner.prompt_pool_reducer().stream_context_indices(
                position_mask=prompt_pool.position_mask,
                encode_context_indices=_encode_context_indices,
                chunk_size=chunk_size,
                target_device=self.graph_learner.prompt_pool_device(),
                reduce=reduce,
                num_nodes=int(raw_graph.num_edges),
                stage_prefix="feature_attention component graph streamed",
                plan_fields={
                    "component_nodes": int(raw_graph.num_nodes),
                    "component_edges": int(raw_graph.num_edges),
                    "message_edges": int(message_edge_index.shape[1]),
                    "feature_creation": self.feature_creation,
                    "end_to_end_feature_attention": True,
                    "training": bool(self.training and torch.is_grad_enabled()),
                    "graph_context_chunk_size": int(graph_chunk_size),
                    "stream_context_chunk_size": int(chunk_size),
                    "feature_attention_context_chunk_size": int(
                        feature_context_chunk_size
                    ),
                    "feature_attention_inner_context_chunk_size": int(
                        feature_context_chunk_size
                    ),
                    **graph_batch_diagnostics,
                    **_feature_attention_workload_plan_fields(
                        workloads,
                        runtime_context_chunk_sizes=runtime_context_chunk_sizes,
                    ),
                },
            )
        )
        with profiled_stage(
            "feature_attention component graph streamed output head",
            pooled_hidden,
            fields={
                "component_edges": int(pooled_hidden.shape[0]),
                "hidden_dim": int(pooled_hidden.shape[-1]),
            },
        ):
            logits = self.graph_learner.score_prompt_pool_hidden(pooled_hidden)
        return logits, list(auxiliary_outputs)

    def forward_prompt_pool(
        self,
        prompt_pool: RawPromptPool | DensePromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        if not isinstance(prompt_pool, RawPromptPool):
            raise TypeError(
                "Original component-graph feature attention requires RawPromptPool "
                "support."
            )
        if self.feature_creation != FEATURE_CREATION_RAW:
            raise ValueError(
                "Original component-graph feature attention requires raw features."
            )
        _validate_group_payload_edge_cover(
            prompt_pool.raw_graph,
            prompt_pool.group_payloads,
        )
        return self._forward_prompt_pool_streamed(prompt_pool, reduce=reduce)


class FeatureAttentionHeterographClassifier(_FeatureAttentionModule):
    """Component-edge incidence classifier using official TabPFN feature attention."""

    def __init__(
        self,
        *,
        input_dim: int,
        feature_creation: str,
        graph_learner: nn.Module,
        aligner_config: FeatureAttentionConfig | None = None,
    ) -> None:
        super().__init__()
        self.feature_creation = str(feature_creation)
        self.graph_slot_role_ids = _heterograph_slot_role_ids(self.feature_creation)
        config, graph_input_dim = _infer_role_slot_config(
            input_dim=int(input_dim),
            aligner_config=aligner_config,
            slot_role_ids=self.graph_slot_role_ids,
        )
        self.role_dim = int(config.output_dim)
        self.graph_input_dim = int(graph_input_dim)
        self.aligner = _make_aligner(config)
        self.feature_role_embeddings = nn.Embedding(_NUM_FEATURE_ROLES, self.role_dim)
        nn.init.normal_(self.feature_role_embeddings.weight, mean=0.0, std=0.02)
        if graph_learner is None:
            raise ValueError(
                "FeatureAttentionHeterographClassifier requires an explicit graph_learner. "
                "Construct the DAGformer or DirGNN graph learner at the experiment boundary."
            )
        self.graph_learner = graph_learner

    def _encode_heterograph_context_features(
        self,
        prompt_pool: RawPromptPool,
        context_indices: Tensor,
        *,
        feature_context_chunk_size: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        if (
            feature_context_chunk_size is not None
            and int(feature_context_chunk_size) > 0
            and int(context_indices.numel()) > int(feature_context_chunk_size)
        ):
            node_chunks: list[Tensor] = []
            edge_chunks: list[Tensor] = []
            for start in range(0, int(context_indices.numel()), int(feature_context_chunk_size)):
                stop = min(start + int(feature_context_chunk_size), int(context_indices.numel()))
                node_chunk, edge_chunk = self._encode_heterograph_context_features(
                    prompt_pool,
                    context_indices[start:stop],
                    feature_context_chunk_size=None,
                )
                node_chunks.append(node_chunk)
                edge_chunks.append(edge_chunk)
            with profiled_stage(
                "feature_attention component_edge_incidence concatenate inner context chunks",
                fields={
                    "num_contexts": int(context_indices.numel()),
                    "feature_context_chunk_size": int(feature_context_chunk_size),
                    "num_chunks": len(node_chunks),
                },
            ):
                return torch.cat(node_chunks, dim=0), torch.cat(edge_chunks, dim=0)
        raw_graph = _raw_graph_from_prompt_pool(prompt_pool)
        group_payloads = prompt_pool.group_payloads or ()
        if not group_payloads:
            raise ValueError("Component-edge incidence feature attention requires grouped raw prompt payloads.")
        _validate_group_position_masks(prompt_pool.position_mask, group_payloads)
        num_positions = int(prompt_pool.position_mask.shape[1])
        compute_device = _module_tensor_device(
            self.aligner,
            prompt_pool.position_mask.device,
        )
        context_group_payloads = tuple(
            _select_payload_group_contexts(
                payload_group,
                context_indices,
                num_positions=num_positions,
                compute_device=compute_device,
            )
            for payload_group in group_payloads
        )
        context_position_mask = context_group_payloads[0].position_mask
        aligned = self._encode_aligned_raw_graph_features(
            raw_graph,
            context_group_payloads,
            position_mask=context_position_mask,
            aligner=self.aligner,
            slot_role_ids=self.graph_slot_role_ids,
            node_tag="feature_attention tabpfn canonical raw nodes",
            edge_tag="feature_attention tabpfn canonical raw edges",
            operator_cache_owner=prompt_pool,
        )
        node_features = aligned.node_features[:, 0]
        edge_encoded = aligned.edge_features[:, 0]
        edge_features = edge_encoded
        return node_features, edge_features

    def _forward_prompt_pool_streamed(
        self,
        prompt_pool: RawPromptPool,
        *,
        reduce: str,
    ) -> tuple[Tensor, list[Tensor]]:
        raw_graph = _raw_graph_from_prompt_pool(prompt_pool)
        line_graph = _line_graph_from_prompt_pool(prompt_pool)
        structural_graph = build_structural_heterograph(
            raw_graph,
            line_graph=line_graph,
            graph_connectivity=line_graph.graph_connectivity,
            device=line_graph.edge_index.device,
        )
        valid_contexts = int(prompt_pool.position_mask.to(dtype=torch.bool).sum().item())
        graph_chunk_size = self.graph_learner.prompt_pool_context_chunk_size(
            num_contexts=valid_contexts,
            structural_graph=structural_graph,
        )
        group_payloads = prompt_pool.group_payloads or ()
        workloads = [
            *_component_node_workloads(self.aligner, raw_graph),
            *_raw_payload_workloads(self.aligner, raw_graph, group_payloads),
        ]
        feature_context_chunk_size = _feature_attention_context_chunk_size(
            num_contexts=valid_contexts,
            workloads=workloads,
        )
        preserve_full_graph_context = _graph_learner_must_preserve_full_context(
            self.graph_learner
        )
        chunk_size = max(1, min(valid_contexts, int(graph_chunk_size)))
        record_graph_batch = getattr(
            self.graph_learner,
            "record_evaluation_context_batch_execution",
            None,
        )
        if record_graph_batch is not None:
            record_graph_batch(contexts_per_batch=chunk_size)
        graph_batch_diagnostics = getattr(
            self.graph_learner,
            "evaluation_context_batch_diagnostics",
            lambda: {},
        )()
        runtime_context_chunk_sizes = _iter_feature_attention_runtime_context_chunk_sizes(
            valid_contexts,
            stream_context_chunk_size=chunk_size,
            feature_context_chunk_size=feature_context_chunk_size,
        )

        def _encode_context_indices(context_indices: Tensor) -> tuple[Tensor, list[Tensor]]:
            node_contexts, edge_contexts = self._encode_heterograph_context_features(
                prompt_pool,
                context_indices,
                feature_context_chunk_size=feature_context_chunk_size,
            )
            return self.graph_learner.encode_structural_prompt_pool_context_batch(
                structural_graph,
                node_contexts,
                edge_contexts,
            )

        pooled_hidden, aggregated_edge_losses = (
            self.graph_learner.prompt_pool_reducer().stream_context_indices(
                position_mask=prompt_pool.position_mask,
                encode_context_indices=_encode_context_indices,
                chunk_size=chunk_size,
                target_device=self.graph_learner.prompt_pool_device(),
                reduce=reduce,
                num_nodes=int(structural_graph.num_edge_nodes),
                stage_prefix="feature_attention component_edge_incidence streamed",
                plan_fields={
                    "raw_nodes": int(raw_graph.num_nodes),
                    "raw_edges": int(raw_graph.num_edges),
                    "structural_edges": int(structural_graph.edge_index.shape[1]),
                    "message_edges": int(
                        getattr(
                            structural_graph,
                            "message_passing_edge_index",
                            structural_graph.edge_index,
                        ).shape[1]
                    ),
                    "feature_creation": self.feature_creation,
                    "end_to_end_feature_attention": True,
                    "training": bool(self.training and torch.is_grad_enabled()),
                    "graph_context_chunk_size": int(graph_chunk_size),
                    "stream_context_chunk_size": int(chunk_size),
                    "feature_attention_context_chunk_size": int(feature_context_chunk_size),
                    "feature_attention_inner_context_chunk_size": int(feature_context_chunk_size),
                    "preserve_full_graph_context": bool(preserve_full_graph_context),
                    **graph_batch_diagnostics,
                    **_feature_attention_workload_plan_fields(
                        workloads,
                        runtime_context_chunk_sizes=runtime_context_chunk_sizes,
                    ),
                },
            )
        )
        with profiled_stage(
            "feature_attention component_edge_incidence streamed output head",
            pooled_hidden,
            fields={
                "num_edge_nodes": int(pooled_hidden.shape[0]),
                "hidden_dim": int(pooled_hidden.shape[-1]),
            },
        ):
            edge_logits = self.graph_learner.score_prompt_pool_hidden(pooled_hidden)
        return edge_logits, aggregated_edge_losses

    def forward_prompt_pool(
        self,
        prompt_pool: RawPromptPool | DensePromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        if isinstance(prompt_pool, DensePromptPool):
            raise TypeError("Component-edge incidence feature attention requires raw grouped prompt support.")
        raw_graph = _raw_graph_from_prompt_pool(prompt_pool)
        group_payloads = prompt_pool.group_payloads or ()
        if not group_payloads:
            raise ValueError("Component-edge incidence feature attention requires grouped raw prompt payloads.")
        _validate_group_position_masks(prompt_pool.position_mask, group_payloads)
        if self.feature_creation != FEATURE_CREATION_RAW:
            raise ValueError("Component-edge incidence feature attention requires raw features.")
        _validate_group_payload_edge_cover(raw_graph, group_payloads)
        return self._forward_prompt_pool_streamed(prompt_pool, reduce=reduce)


__all__ = [
    "FeatureAttentionConfig",
    "FeatureAttentionComponentGraphClassifier",
    "FeatureAttentionHeterographClassifier",
    "FeatureAttentionLineGraphClassifier",
]
