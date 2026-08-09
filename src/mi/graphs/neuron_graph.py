"""The neuron-level graph, where nodes are individual neurons rather than components."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    normalize_graph_connectivity,
)
from mi.graphs.edge_payload import build_edge_shape_groups
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    validate_raw_graph_artifact,
)
from mi.utils.memory_profile import profiled_stage


_NEURON_MESSAGE_TOPOLOGY_CHUNK_SIZE = 1_048_576
_NEURON_OPERATOR_COMPOSITION_CHUNK_BYTES = 256 * 1024 * 1024
_NEURON_OPERATOR_FACTOR_GROUP_CHUNK_BYTES = 256 * 1024 * 1024
_LONG_ELEMENT_BYTES = torch.iinfo(torch.long).bits // 8
_FLOAT32_ELEMENT_BYTES = torch.finfo(torch.float32).bits // 8

NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT = "explicit_cartesian_reference"
NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED = "factorized_writer_read"
NEURON_MESSAGE_IMPLEMENTATION_NONE = "none"
NEURON_MESSAGE_IMPLEMENTATION_CHOICES = (
    NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
    NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED,
    NEURON_MESSAGE_IMPLEMENTATION_NONE,
)


@dataclass(frozen=True)
class NeuronOperatorFactorGroup:
    """One shape- and dtype-compatible batch of exact writer/read factors."""

    edge_indices: Tensor
    write_factors: Tensor
    read_factors: Tensor


@dataclass(frozen=True)
class NeuronMessagePreflight:
    """Neuron-message cardinalities without Cartesian materialization."""

    num_component_edges: int
    num_neurons: int
    num_neuron_message_edges: int
    operator_factor_elements: int
    operator_factor_bytes: int
    endpoint_index_bytes: int
    explicit_graph_bytes: int
    explicit_hidden_message_bytes: int


@dataclass(frozen=True)
class NeuronGraphArtifact:
    """Neuron-node graph with ragged per-component-edge endpoint sets.

    The source and destination neuron sets are stored independently for each
    original component edge.
    Observed connectivity may use either the explicit Cartesian reference or
    exact writer/read factors.
    The factorized representation preserves the same signed linear operator
    without storing one graph edge per source/destination coordinate pair.
    The ``no_edges`` connectivity control preserves original component-edge
    score endpoints while disabling message passing in the graph learner.
    """

    component_edge_index: Tensor
    component_node_names: tuple[str, ...]
    component_neuron_ptr: Tensor
    neuron_component_index: Tensor
    neuron_coordinate_index: Tensor
    neuron_edge_index: Tensor
    neuron_edge_weight: Tensor
    neuron_edge_component_index: Tensor
    edge_source_neuron_ptr: Tensor
    edge_source_neuron_indices: Tensor
    edge_dest_neuron_ptr: Tensor
    edge_dest_neuron_indices: Tensor
    edge_labels: Tensor | None
    num_component_nodes: int
    num_component_edges: int
    num_neurons: int
    num_neuron_edges: int
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED
    operator_factor_groups: tuple[NeuronOperatorFactorGroup, ...] = ()
    message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT

    def source_neurons_for_edge(self, edge_index: int) -> Tensor:
        """Return the source-neuron ids for one original component edge."""
        start = int(self.edge_source_neuron_ptr[int(edge_index)].item())
        stop = int(self.edge_source_neuron_ptr[int(edge_index) + 1].item())
        return self.edge_source_neuron_indices[start:stop]

    def dest_neurons_for_edge(self, edge_index: int) -> Tensor:
        """Return the destination-neuron ids for one original component edge."""
        start = int(self.edge_dest_neuron_ptr[int(edge_index)].item())
        stop = int(self.edge_dest_neuron_ptr[int(edge_index) + 1].item())
        return self.edge_dest_neuron_indices[start:stop]


def _component_coordinate_widths(raw_graph: RawGraphArtifact) -> tuple[int, ...]:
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
                    "Neuron graph construction requires one coordinate width per "
                    f"component node, but node {node_index} has widths {existing} "
                    f"and {width} through a {role} role."
                )
    return tuple(int(widths.get(node_idx, 0)) for node_idx in range(int(raw_graph.num_nodes)))


def normalize_neuron_message_implementation(value: str) -> str:
    """Validate and return one neuron-message representation identity."""
    resolved = str(value)
    if resolved not in NEURON_MESSAGE_IMPLEMENTATION_CHOICES:
        raise ValueError(
            "Neuron message implementation must be one of "
            f"{list(NEURON_MESSAGE_IMPLEMENTATION_CHOICES)}, got {value!r}."
        )
    return resolved


def preflight_neuron_message_storage(
    raw_graph: RawGraphArtifact,
    *,
    hidden_channels: int,
    hidden_dtype: torch.dtype = torch.float32,
) -> NeuronMessagePreflight:
    """Count explicit messages and fixed factors without constructing either."""
    validate_raw_graph_artifact(raw_graph)
    resolved_hidden_channels = int(hidden_channels)
    if resolved_hidden_channels <= 0:
        raise ValueError("hidden_channels must be positive.")
    hidden_element_size = torch.empty((), dtype=hidden_dtype).element_size()
    widths = _component_coordinate_widths(raw_graph)
    num_message_edges = 0
    factor_elements = 0
    factor_bytes = 0
    endpoint_memberships = 0
    for record in raw_graph.edge_records:
        source_dim = int(record.source_dim)
        shared_dim = int(record.shared_dim)
        destination_dim = int(record.dest_dim)
        num_message_edges += source_dim * destination_dim
        write_elements = source_dim * shared_dim
        read_elements = shared_dim * destination_dim
        factor_elements += write_elements + read_elements
        factor_bytes += (
            write_elements * record.write_matrix.element_size()
            + read_elements * record.read_matrix.element_size()
        )
        endpoint_memberships += source_dim + destination_dim
    if num_message_edges > int(torch.iinfo(torch.long).max):
        raise OverflowError(
            "Neuron message cardinality exceeds the signed int64 index range: "
            f"{num_message_edges}."
        )
    return NeuronMessagePreflight(
        num_component_edges=int(raw_graph.num_edges),
        num_neurons=sum(int(width) for width in widths),
        num_neuron_message_edges=num_message_edges,
        operator_factor_elements=factor_elements,
        operator_factor_bytes=factor_bytes,
        endpoint_index_bytes=endpoint_memberships * _LONG_ELEMENT_BYTES,
        explicit_graph_bytes=num_message_edges
        * (3 * _LONG_ELEMENT_BYTES + _FLOAT32_ELEMENT_BYTES),
        explicit_hidden_message_bytes=(
            num_message_edges
            * resolved_hidden_channels
            * hidden_element_size
        ),
    )


def _ptr_from_lengths(lengths: list[int], *, device: torch.device) -> Tensor:
    length_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
    return torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=device),
            length_tensor.cumsum(dim=0),
        )
    )


def _materialize_edge_endpoint_memberships(
    *,
    component_neuron_ptr: Tensor,
    edge_component_indices: Tensor,
    lengths: list[int],
) -> tuple[Tensor, Tensor]:
    """Return ragged pointers and neuron ids for component-edge endpoints."""
    device = component_neuron_ptr.device
    ptr = _ptr_from_lengths(lengths, device=device)
    num_memberships = sum(int(length) for length in lengths)
    length_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
    membership_edge_indices = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.long, device=device),
        length_tensor,
        output_size=num_memberships,
    )
    local_indices = torch.arange(
        num_memberships,
        dtype=torch.long,
        device=device,
    ) - ptr.index_select(0, membership_edge_indices)
    component_starts = component_neuron_ptr.index_select(
        0,
        edge_component_indices.to(device=device, dtype=torch.long),
    )
    neuron_indices = component_starts.index_select(
        0,
        membership_edge_indices,
    ) + local_indices
    return ptr, neuron_indices


def _validate_single_device(neuron_graph: NeuronGraphArtifact) -> None:
    tensor_fields = {
        "component_edge_index": neuron_graph.component_edge_index,
        "component_neuron_ptr": neuron_graph.component_neuron_ptr,
        "neuron_component_index": neuron_graph.neuron_component_index,
        "neuron_coordinate_index": neuron_graph.neuron_coordinate_index,
        "neuron_edge_index": neuron_graph.neuron_edge_index,
        "neuron_edge_weight": neuron_graph.neuron_edge_weight,
        "neuron_edge_component_index": neuron_graph.neuron_edge_component_index,
        "edge_source_neuron_ptr": neuron_graph.edge_source_neuron_ptr,
        "edge_source_neuron_indices": neuron_graph.edge_source_neuron_indices,
        "edge_dest_neuron_ptr": neuron_graph.edge_dest_neuron_ptr,
        "edge_dest_neuron_indices": neuron_graph.edge_dest_neuron_indices,
    }
    if neuron_graph.edge_labels is not None:
        tensor_fields["edge_labels"] = neuron_graph.edge_labels
    for group_index, group in enumerate(neuron_graph.operator_factor_groups):
        tensor_fields[f"operator_factor_groups[{group_index}].edge_indices"] = (
            group.edge_indices
        )
        tensor_fields[f"operator_factor_groups[{group_index}].write_factors"] = (
            group.write_factors
        )
        tensor_fields[f"operator_factor_groups[{group_index}].read_factors"] = (
            group.read_factors
        )
    expected_device = neuron_graph.component_edge_index.device
    mismatches = {
        name: str(value.device)
        for name, value in tensor_fields.items()
        if value.device != expected_device
    }
    if mismatches:
        raise ValueError(
            "Neuron graph tensors must share one device; "
            f"expected {expected_device}, got {mismatches}."
        )


def _validate_ptr_and_indices(
    *,
    ptr: Tensor,
    indices: Tensor,
    expected_segments: int,
    num_neurons: int,
    name: str,
) -> None:
    if ptr.ndim != 1 or int(ptr.shape[0]) != int(expected_segments) + 1:
        raise ValueError(
            f"{name}_ptr must have shape [num_component_edges + 1], "
            f"got {tuple(ptr.shape)}."
        )
    if indices.ndim != 1:
        raise ValueError(f"{name}_indices must be one-dimensional, got {tuple(indices.shape)}.")
    if int(ptr[0].item()) != 0:
        raise ValueError(f"{name}_ptr must start at 0.")
    diffs = ptr[1:] - ptr[:-1]
    if bool((diffs < 0).any().item()):
        raise ValueError(f"{name}_ptr must be nondecreasing.")
    if int(ptr[-1].item()) != int(indices.numel()):
        raise ValueError(
            f"{name}_ptr final value must match {name}_indices length, "
            f"got {int(ptr[-1].item())} vs {int(indices.numel())}."
        )
    if int(indices.numel()) > 0:
        min_index = int(indices.min().item())
        max_index = int(indices.max().item())
        if min_index < 0 or max_index >= int(num_neurons):
            raise ValueError(
                f"{name}_indices references neuron ids outside [0, num_neurons), "
                f"got min={min_index} max={max_index} for num_neurons={num_neurons}."
            )


def _validate_message_edges_match_endpoint_cartesian_product(
    neuron_graph: NeuronGraphArtifact,
) -> None:
    device = neuron_graph.neuron_edge_index.device
    source_lengths = (
        neuron_graph.edge_source_neuron_ptr[1:]
        - neuron_graph.edge_source_neuron_ptr[:-1]
    )
    dest_lengths = (
        neuron_graph.edge_dest_neuron_ptr[1:]
        - neuron_graph.edge_dest_neuron_ptr[:-1]
    )
    expected_edge_counts = source_lengths * dest_lengths
    expected_message_ptr = torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=device),
            expected_edge_counts.cumsum(dim=0),
        )
    )
    actual_components = neuron_graph.neuron_edge_component_index
    component_counts = torch.bincount(
        actual_components,
        minlength=int(neuron_graph.num_component_edges),
    )
    components_are_grouped = (
        torch.ones((), dtype=torch.bool, device=device)
        if int(actual_components.numel()) < 2
        else (actual_components[1:] >= actual_components[:-1]).all()
    )
    component_layout_matches = (
        (component_counts == expected_edge_counts).all()
        & components_are_grouped
        & (expected_message_ptr[-1] == int(neuron_graph.num_neuron_edges))
    )
    if not bool(component_layout_matches.item()):
        raise ValueError(
            "Neuron graph neuron_edge_component_index must identify the component "
            "edge that induced each Cartesian neuron message edge."
        )

    endpoints_match = torch.ones((), dtype=torch.bool, device=device)
    for start in range(
        0,
        int(neuron_graph.num_neuron_edges),
        _NEURON_MESSAGE_TOPOLOGY_CHUNK_SIZE,
    ):
        stop = min(
            start + _NEURON_MESSAGE_TOPOLOGY_CHUNK_SIZE,
            int(neuron_graph.num_neuron_edges),
        )
        component_indices = actual_components[start:stop]
        message_indices = torch.arange(
            start,
            stop,
            dtype=torch.long,
            device=device,
        )
        local_indices = message_indices - expected_message_ptr.index_select(
            0,
            component_indices,
        )
        local_dest_lengths = dest_lengths.index_select(0, component_indices)
        source_membership_indices = (
            neuron_graph.edge_source_neuron_ptr.index_select(0, component_indices)
            + torch.div(
                local_indices,
                local_dest_lengths,
                rounding_mode="floor",
            )
        )
        dest_membership_indices = (
            neuron_graph.edge_dest_neuron_ptr.index_select(0, component_indices)
            + local_indices.remainder(local_dest_lengths)
        )
        expected_sources = neuron_graph.edge_source_neuron_indices.index_select(
            0,
            source_membership_indices,
        )
        expected_dests = neuron_graph.edge_dest_neuron_indices.index_select(
            0,
            dest_membership_indices,
        )
        endpoints_match = endpoints_match & (
            (neuron_graph.neuron_edge_index[0, start:stop] == expected_sources).all()
            & (neuron_graph.neuron_edge_index[1, start:stop] == expected_dests).all()
        )
    if not bool(endpoints_match.item()):
        raise ValueError(
            "Neuron graph observed_connectivity message edges must match the "
            "source-neuron by destination-neuron Cartesian product for each "
            "component edge."
        )


def _materialize_neuron_message_topology(
    *,
    edge_source_neuron_ptr: Tensor,
    edge_source_neuron_indices: Tensor,
    edge_dest_neuron_ptr: Tensor,
    edge_dest_neuron_indices: Tensor,
    message_ptr: Tensor,
) -> tuple[Tensor, Tensor]:
    """Materialize Cartesian neuron-message topology in bounded chunks."""
    device = message_ptr.device
    num_component_edges = int(message_ptr.numel()) - 1
    num_neuron_edges = int(message_ptr[-1].item())
    neuron_edge_index = torch.empty(
        (2, num_neuron_edges),
        dtype=torch.long,
        device=device,
    )
    source_lengths = edge_source_neuron_ptr[1:] - edge_source_neuron_ptr[:-1]
    dest_lengths = edge_dest_neuron_ptr[1:] - edge_dest_neuron_ptr[:-1]
    edge_counts = source_lengths * dest_lengths
    neuron_edge_component_index = torch.repeat_interleave(
        torch.arange(num_component_edges, dtype=torch.long, device=device),
        edge_counts,
        output_size=num_neuron_edges,
    )
    with profiled_stage(
        "neuron graph observed topology materialization",
        device,
        fields={
            "component_edges": num_component_edges,
            "neuron_message_edges": num_neuron_edges,
            "topology_chunk_size": _NEURON_MESSAGE_TOPOLOGY_CHUNK_SIZE,
            "target_device": str(device),
        },
    ):
        for start in range(
            0,
            num_neuron_edges,
            _NEURON_MESSAGE_TOPOLOGY_CHUNK_SIZE,
        ):
            stop = min(
                start + _NEURON_MESSAGE_TOPOLOGY_CHUNK_SIZE,
                num_neuron_edges,
            )
            message_indices = torch.arange(
                start,
                stop,
                dtype=torch.long,
                device=device,
            )
            component_indices = neuron_edge_component_index[start:stop]
            local_indices = message_indices - message_ptr.index_select(
                0,
                component_indices,
            )
            local_dest_lengths = dest_lengths.index_select(0, component_indices)
            source_membership_indices = (
                edge_source_neuron_ptr.index_select(0, component_indices)
                + torch.div(
                    local_indices,
                    local_dest_lengths,
                    rounding_mode="floor",
                )
            )
            dest_membership_indices = (
                edge_dest_neuron_ptr.index_select(0, component_indices)
                + local_indices.remainder(local_dest_lengths)
            )
            neuron_edge_index[0, start:stop] = (
                edge_source_neuron_indices.index_select(
                    0,
                    source_membership_indices,
                )
            )
            neuron_edge_index[1, start:stop] = (
                edge_dest_neuron_indices.index_select(
                    0,
                    dest_membership_indices,
                )
            )
    return neuron_edge_index, neuron_edge_component_index


def _operator_composition_chunk_size(record: RawGraphEdgeRecord) -> int:
    input_elements = (
        int(record.source_dim) * int(record.shared_dim)
        + int(record.shared_dim) * int(record.dest_dim)
    )
    output_elements = int(record.source_dim) * int(record.dest_dim)
    operator_element_bytes = record.write_matrix.element_size()
    bytes_per_edge = max(
        1,
        (
            2 * input_elements * operator_element_bytes
            + output_elements * operator_element_bytes
            + output_elements * _LONG_ELEMENT_BYTES
            + (
                0
                if record.write_matrix.dtype == torch.float32
                else output_elements * _FLOAT32_ELEMENT_BYTES
            )
        ),
    )
    return max(1, _NEURON_OPERATOR_COMPOSITION_CHUNK_BYTES // bytes_per_edge)


def _compose_neuron_edge_weights(
    raw_graph: RawGraphArtifact,
    *,
    message_ptr: Tensor,
) -> Tensor:
    """Compose writer/read factors with bounded shape-grouped batches."""
    device = message_ptr.device
    num_neuron_edges = int(message_ptr[-1].item())
    neuron_edge_weight = torch.empty(
        num_neuron_edges,
        dtype=torch.float32,
        device=device,
    )
    shape_groups = build_edge_shape_groups(raw_graph)
    max_chunk_size = 1
    for group in shape_groups:
        if group.edge_indices:
            candidate_chunk_size = _operator_composition_chunk_size(
                raw_graph.edge_records[int(group.edge_indices[0])]
            )
            max_chunk_size = max(
                max_chunk_size,
                min(len(group.edge_indices), candidate_chunk_size),
            )
    with profiled_stage(
        "neuron graph observed operator composition",
        device,
        fields={
            "component_edges": int(raw_graph.num_edges),
            "neuron_message_edges": num_neuron_edges,
            "shape_groups": len(shape_groups),
            "max_operator_batch_size": max_chunk_size,
            "operator_batch_byte_cap": _NEURON_OPERATOR_COMPOSITION_CHUNK_BYTES,
            "target_device": str(device),
        },
    ):
        for group in shape_groups:
            records_by_dtype: dict[torch.dtype, list[RawGraphEdgeRecord]] = {}
            for edge_index in group.edge_indices:
                record = raw_graph.edge_records[int(edge_index)]
                if record.write_matrix.dtype != record.read_matrix.dtype:
                    raise TypeError(
                        "Neuron operator composition requires matching writer/read "
                        f"dtypes for component edge {int(record.edge_idx)}, got "
                        f"{record.write_matrix.dtype} and {record.read_matrix.dtype}."
                    )
                records_by_dtype.setdefault(record.write_matrix.dtype, []).append(record)
            for records in records_by_dtype.values():
                chunk_size = _operator_composition_chunk_size(records[0])
                edge_width = int(records[0].source_dim) * int(records[0].dest_dim)
                within_edge_offsets = torch.arange(
                    edge_width,
                    dtype=torch.long,
                    device=device,
                )
                for start in range(0, len(records), chunk_size):
                    chunk_records = records[start : start + chunk_size]
                    write = torch.stack(
                        [
                            record.write_matrix.detach().to(device=device)
                            for record in chunk_records
                        ],
                        dim=0,
                    )
                    read = torch.stack(
                        [
                            record.read_matrix.detach().to(device=device)
                            for record in chunk_records
                        ],
                        dim=0,
                    )
                    composed = torch.bmm(write, read)
                    edge_indices = torch.tensor(
                        [int(record.edge_idx) for record in chunk_records],
                        dtype=torch.long,
                        device=device,
                    )
                    write_positions = (
                        message_ptr.index_select(0, edge_indices).unsqueeze(1)
                        + within_edge_offsets.unsqueeze(0)
                    ).reshape(-1)
                    neuron_edge_weight.index_copy_(
                        0,
                        write_positions,
                        composed.reshape(-1).to(dtype=torch.float32),
                    )
    return neuron_edge_weight


def _operator_factor_group_chunk_size(record: RawGraphEdgeRecord) -> int:
    factor_elements = (
        int(record.source_dim) * int(record.shared_dim)
        + int(record.shared_dim) * int(record.dest_dim)
    )
    bytes_per_edge = max(
        1,
        factor_elements * record.write_matrix.element_size()
        + _LONG_ELEMENT_BYTES,
    )
    return max(
        1,
        _NEURON_OPERATOR_FACTOR_GROUP_CHUNK_BYTES // bytes_per_edge,
    )


def _build_operator_factor_groups(
    raw_graph: RawGraphArtifact,
    *,
    device: torch.device,
) -> tuple[NeuronOperatorFactorGroup, ...]:
    """Copy detached writer/read factors in bounded compatible batches."""
    groups: list[NeuronOperatorFactorGroup] = []
    for shape_group in build_edge_shape_groups(raw_graph):
        records_by_dtype: dict[torch.dtype, list[RawGraphEdgeRecord]] = {}
        for edge_index in shape_group.edge_indices:
            record = raw_graph.edge_records[int(edge_index)]
            if record.write_matrix.dtype != record.read_matrix.dtype:
                raise TypeError(
                    "Factorized neuron messages require matching writer/read "
                    f"dtypes for component edge {int(record.edge_idx)}, got "
                    f"{record.write_matrix.dtype} and {record.read_matrix.dtype}."
                )
            records_by_dtype.setdefault(record.write_matrix.dtype, []).append(
                record
            )
        for records in records_by_dtype.values():
            chunk_size = _operator_factor_group_chunk_size(records[0])
            for start in range(0, len(records), chunk_size):
                chunk = records[start : start + chunk_size]
                groups.append(
                    NeuronOperatorFactorGroup(
                        edge_indices=torch.tensor(
                            [int(record.edge_idx) for record in chunk],
                            dtype=torch.long,
                            device=device,
                        ),
                        write_factors=torch.stack(
                            [
                                record.write_matrix.detach().to(device=device)
                                for record in chunk
                            ],
                            dim=0,
                        ),
                        read_factors=torch.stack(
                            [
                                record.read_matrix.detach().to(device=device)
                                for record in chunk
                            ],
                            dim=0,
                        ),
                    )
                )
    return tuple(groups)


def _validate_operator_factor_groups(
    neuron_graph: NeuronGraphArtifact,
) -> None:
    """Validate exact factor coverage without expanding Cartesian messages."""
    component_widths = (
        neuron_graph.component_neuron_ptr[1:]
        - neuron_graph.component_neuron_ptr[:-1]
    )
    source_widths = component_widths.index_select(
        0,
        neuron_graph.component_edge_index[0],
    )
    destination_widths = component_widths.index_select(
        0,
        neuron_graph.component_edge_index[1],
    )
    expected_num_neuron_edges = int(
        (source_widths * destination_widths).sum().item()
    )
    if int(neuron_graph.num_neuron_edges) != expected_num_neuron_edges:
        raise ValueError(
            "Factorized neuron graph num_neuron_edges must equal the exact "
            "Cartesian message count implied by its component widths and edges: "
            f"expected {expected_num_neuron_edges}, got "
            f"{int(neuron_graph.num_neuron_edges)}."
        )
    if not neuron_graph.operator_factor_groups:
        if int(neuron_graph.num_component_edges) != 0:
            raise ValueError(
                "Factorized observed neuron graphs require one factor pair per "
                "component edge."
            )
        return
    covered_edges: list[Tensor] = []
    for group in neuron_graph.operator_factor_groups:
        if group.edge_indices.ndim != 1:
            raise ValueError("Factor-group edge_indices must be one-dimensional.")
        if group.edge_indices.dtype != torch.long:
            raise TypeError("Factor-group edge_indices must use torch.long.")
        if group.write_factors.ndim != 3 or group.read_factors.ndim != 3:
            raise ValueError(
                "Factor-group writer/read tensors must have shapes [B, S, K] "
                "and [B, K, D]."
            )
        batch_size = int(group.edge_indices.numel())
        if int(group.write_factors.shape[0]) != batch_size or int(
            group.read_factors.shape[0]
        ) != batch_size:
            raise ValueError(
                "Factor-group batch dimensions must match edge_indices."
            )
        if int(group.write_factors.shape[2]) != int(group.read_factors.shape[1]):
            raise ValueError("Factor-group shared writer/read widths must match.")
        if group.write_factors.dtype != group.read_factors.dtype:
            raise TypeError("Factor-group writer/read dtypes must match.")
        if group.write_factors.requires_grad or group.read_factors.requires_grad:
            raise ValueError(
                "Factor-group writer/read tensors are fixed graph features and "
                "must not require gradients."
            )
        if not bool(
            torch.isfinite(group.write_factors).all().item()
            and torch.isfinite(group.read_factors).all().item()
        ):
            raise ValueError("Factor-group writer/read values must be finite.")
        if batch_size == 0:
            raise ValueError("Factor groups must not be empty.")
        edge_indices = group.edge_indices
        if int(edge_indices.min().item()) < 0 or int(edge_indices.max().item()) >= int(
            neuron_graph.num_component_edges
        ):
            raise ValueError("Factor-group edge_indices are outside component edges.")
        source_components = neuron_graph.component_edge_index[0].index_select(
            0,
            edge_indices,
        )
        destination_components = neuron_graph.component_edge_index[1].index_select(
            0,
            edge_indices,
        )
        source_widths = (
            neuron_graph.component_neuron_ptr.index_select(
                0,
                source_components + 1,
            )
            - neuron_graph.component_neuron_ptr.index_select(
                0,
                source_components,
            )
        )
        destination_widths = (
            neuron_graph.component_neuron_ptr.index_select(
                0,
                destination_components + 1,
            )
            - neuron_graph.component_neuron_ptr.index_select(
                0,
                destination_components,
            )
        )
        if not bool(
            (source_widths == int(group.write_factors.shape[1])).all().item()
        ):
            raise ValueError(
                "Factor-group writer width does not match source component width."
            )
        if not bool(
            (
                destination_widths
                == int(group.read_factors.shape[2])
            ).all().item()
        ):
            raise ValueError(
                "Factor-group reader width does not match destination component width."
            )
        covered_edges.append(edge_indices)
    covered = torch.cat(covered_edges).sort().values
    expected = torch.arange(
        int(neuron_graph.num_component_edges),
        dtype=torch.long,
        device=covered.device,
    )
    if not torch.equal(covered, expected):
        raise ValueError(
            "Factor groups must cover every component edge exactly once."
        )


def validate_neuron_graph_artifact(neuron_graph: NeuronGraphArtifact) -> None:
    """Validate the neuron graph contract without consulting component payloads."""
    _validate_single_device(neuron_graph)
    graph_connectivity = normalize_graph_connectivity(neuron_graph.graph_connectivity)
    message_implementation = normalize_neuron_message_implementation(
        neuron_graph.message_implementation
    )
    if graph_connectivity not in {GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES}:
        raise ValueError(
            "Neuron graph connectivity must be observed_connectivity or no_edges, "
            f"got {neuron_graph.graph_connectivity!r}."
        )
    expected_implementations = (
        {NEURON_MESSAGE_IMPLEMENTATION_NONE}
        if graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
        else {
            NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
            NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED,
        }
    )
    if message_implementation not in expected_implementations:
        raise ValueError(
            f"Neuron graph connectivity {graph_connectivity!r} is incompatible "
            f"with message implementation {message_implementation!r}."
        )
    if neuron_graph.component_edge_index.ndim != 2 or int(neuron_graph.component_edge_index.shape[0]) != 2:
        raise ValueError(
            "Neuron graph component_edge_index must have shape [2, E], "
            f"got {tuple(neuron_graph.component_edge_index.shape)}."
        )
    if int(neuron_graph.component_edge_index.shape[1]) != int(neuron_graph.num_component_edges):
        raise ValueError(
            "Neuron graph component_edge_index column count must match num_component_edges."
        )
    if len(neuron_graph.component_node_names) != int(neuron_graph.num_component_nodes):
        raise ValueError("Neuron graph component_node_names length must match num_component_nodes.")
    if neuron_graph.component_neuron_ptr.ndim != 1 or int(neuron_graph.component_neuron_ptr.shape[0]) != int(neuron_graph.num_component_nodes) + 1:
        raise ValueError(
            "Neuron graph component_neuron_ptr must have shape [num_component_nodes + 1]."
        )
    if int(neuron_graph.component_neuron_ptr[0].item()) != 0:
        raise ValueError("Neuron graph component_neuron_ptr must start at 0.")
    if bool(((neuron_graph.component_neuron_ptr[1:] - neuron_graph.component_neuron_ptr[:-1]) < 0).any().item()):
        raise ValueError("Neuron graph component_neuron_ptr must be nondecreasing.")
    if int(neuron_graph.component_neuron_ptr[-1].item()) != int(neuron_graph.num_neurons):
        raise ValueError("Neuron graph component_neuron_ptr final value must match num_neurons.")
    if tuple(neuron_graph.neuron_component_index.shape) != (int(neuron_graph.num_neurons),):
        raise ValueError("Neuron graph neuron_component_index must have shape [num_neurons].")
    if tuple(neuron_graph.neuron_coordinate_index.shape) != (int(neuron_graph.num_neurons),):
        raise ValueError("Neuron graph neuron_coordinate_index must have shape [num_neurons].")
    if neuron_graph.neuron_edge_index.ndim != 2 or int(neuron_graph.neuron_edge_index.shape[0]) != 2:
        raise ValueError(
            "Neuron graph neuron_edge_index must have shape [2, num_neuron_edges], "
            f"got {tuple(neuron_graph.neuron_edge_index.shape)}."
        )
    explicit_edge_count = (
        int(neuron_graph.num_neuron_edges)
        if message_implementation == NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT
        else 0
    )
    if int(neuron_graph.neuron_edge_index.shape[1]) != explicit_edge_count:
        raise ValueError(
            "Neuron graph explicit edge-index column count does not match its "
            f"message implementation: expected {explicit_edge_count}."
        )
    if tuple(neuron_graph.neuron_edge_weight.shape) != (explicit_edge_count,):
        raise ValueError(
            "Neuron graph neuron_edge_weight must match the explicit edge count, "
            f"got {tuple(neuron_graph.neuron_edge_weight.shape)}."
        )
    if tuple(neuron_graph.neuron_edge_component_index.shape) != (
        explicit_edge_count,
    ):
        raise ValueError(
            "Neuron graph neuron_edge_component_index must match the explicit edge count, "
            f"got {tuple(neuron_graph.neuron_edge_component_index.shape)}."
        )
    if explicit_edge_count > 0:
        min_neuron = int(neuron_graph.neuron_edge_index.min().item())
        max_neuron = int(neuron_graph.neuron_edge_index.max().item())
        if min_neuron < 0 or max_neuron >= int(neuron_graph.num_neurons):
            raise ValueError(
                "Neuron graph neuron_edge_index references neuron ids outside "
                f"[0, num_neurons), got min={min_neuron} max={max_neuron} "
                f"for num_neurons={int(neuron_graph.num_neurons)}."
            )
        min_component = int(neuron_graph.neuron_edge_component_index.min().item())
        max_component = int(neuron_graph.neuron_edge_component_index.max().item())
        if min_component < 0 or max_component >= int(neuron_graph.num_component_edges):
            raise ValueError(
                "Neuron graph neuron_edge_component_index references component-edge ids "
                f"outside [0, num_component_edges), got min={min_component} "
                f"max={max_component} for num_component_edges={int(neuron_graph.num_component_edges)}."
            )
        if not bool(torch.isfinite(neuron_graph.neuron_edge_weight).all().item()):
            raise ValueError("Neuron graph neuron_edge_weight must be finite.")
    if graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES and int(neuron_graph.num_neuron_edges) != 0:
        raise ValueError("Neuron graph no_edges connectivity must have no neuron message edges.")
    _validate_ptr_and_indices(
        ptr=neuron_graph.edge_source_neuron_ptr,
        indices=neuron_graph.edge_source_neuron_indices,
        expected_segments=int(neuron_graph.num_component_edges),
        num_neurons=int(neuron_graph.num_neurons),
        name="edge_source_neuron",
    )
    _validate_ptr_and_indices(
        ptr=neuron_graph.edge_dest_neuron_ptr,
        indices=neuron_graph.edge_dest_neuron_indices,
        expected_segments=int(neuron_graph.num_component_edges),
        num_neurons=int(neuron_graph.num_neurons),
        name="edge_dest_neuron",
    )
    if message_implementation == NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT:
        if neuron_graph.operator_factor_groups:
            raise ValueError(
                "Explicit reference neuron graphs must not also carry operator "
                "factors."
            )
        with profiled_stage(
            "neuron graph observed topology validation",
            neuron_graph.neuron_edge_index.device,
            fields={
                "component_edges": int(neuron_graph.num_component_edges),
                "neuron_message_edges": int(neuron_graph.num_neuron_edges),
                "validation_chunk_size": _NEURON_MESSAGE_TOPOLOGY_CHUNK_SIZE,
                "target_device": str(neuron_graph.neuron_edge_index.device),
            },
        ):
            _validate_message_edges_match_endpoint_cartesian_product(neuron_graph)
    elif message_implementation == NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED:
        _validate_operator_factor_groups(neuron_graph)
    elif neuron_graph.operator_factor_groups:
        raise ValueError("The no_edges neuron control must not carry operator factors.")
    if neuron_graph.edge_labels is not None and tuple(neuron_graph.edge_labels.shape) != (
        int(neuron_graph.num_component_edges),
    ):
        raise ValueError(
            "Neuron graph edge_labels must have shape [num_component_edges], "
            f"got {tuple(neuron_graph.edge_labels.shape)}."
        )


def build_neuron_graph_artifact(
    raw_graph: RawGraphArtifact,
    *,
    graph_connectivity: str | None = None,
    device: str | torch.device | None = None,
    message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
) -> NeuronGraphArtifact:
    """Build a neuron-node graph on the requested numerical-compute device.

    When ``device`` is omitted, the raw graph topology device is used.
    Observed connectivity uses the requested explicit reference or exact
    writer/read factor representation.
    """
    validate_raw_graph_artifact(raw_graph)
    target_device = (
        raw_graph.edge_index.device
        if device is None
        else torch.device(device)
    )
    resolved_connectivity = normalize_graph_connectivity(
        GRAPH_CONNECTIVITY_OBSERVED if graph_connectivity is None else graph_connectivity
    )
    if resolved_connectivity not in {GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES}:
        raise ValueError(
            "Neuron graph construction supports only observed_connectivity and no_edges, "
            f"got {graph_connectivity!r}."
        )
    resolved_message_implementation = (
        NEURON_MESSAGE_IMPLEMENTATION_NONE
        if resolved_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
        else normalize_neuron_message_implementation(message_implementation)
    )
    if resolved_message_implementation == NEURON_MESSAGE_IMPLEMENTATION_NONE:
        if resolved_connectivity == GRAPH_CONNECTIVITY_OBSERVED:
            raise ValueError(
                "Observed neuron connectivity requires a message implementation."
            )
    preflight = preflight_neuron_message_storage(
        raw_graph,
        hidden_channels=1,
    )
    widths = _component_coordinate_widths(raw_graph)
    component_offsets = [0]
    for width in widths:
        component_offsets.append(component_offsets[-1] + int(width))
    component_widths = torch.tensor(
        widths,
        dtype=torch.long,
        device=target_device,
    )
    component_neuron_ptr = torch.tensor(
        component_offsets,
        dtype=torch.long,
        device=target_device,
    )
    num_neurons = int(component_offsets[-1])
    neuron_component_index = torch.repeat_interleave(
        torch.arange(len(widths), dtype=torch.long, device=target_device),
        component_widths,
        output_size=num_neurons,
    )
    neuron_coordinate_index = torch.arange(
        num_neurons,
        dtype=torch.long,
        device=target_device,
    ) - torch.repeat_interleave(
        component_neuron_ptr[:-1],
        component_widths,
        output_size=num_neurons,
    )
    source_lengths: list[int] = []
    dest_lengths: list[int] = []
    for record in raw_graph.edge_records:
        source_width = int(record.source_dim)
        dest_width = int(record.dest_dim)
        source_lengths.append(source_width)
        dest_lengths.append(dest_width)
    edge_source_neuron_ptr, edge_source_neuron_indices = (
        _materialize_edge_endpoint_memberships(
            component_neuron_ptr=component_neuron_ptr,
            edge_component_indices=raw_graph.edge_index[0],
            lengths=source_lengths,
        )
    )
    edge_dest_neuron_ptr, edge_dest_neuron_indices = (
        _materialize_edge_endpoint_memberships(
            component_neuron_ptr=component_neuron_ptr,
            edge_component_indices=raw_graph.edge_index[1],
            lengths=dest_lengths,
        )
    )
    if (
        resolved_message_implementation
        == NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT
    ):
        message_ptr = _ptr_from_lengths(
            [
                int(source_width) * int(dest_width)
                for source_width, dest_width in zip(
                    source_lengths,
                    dest_lengths,
                    strict=True,
                )
            ],
            device=target_device,
        )
        neuron_edge_index, neuron_edge_component_index = (
            _materialize_neuron_message_topology(
                edge_source_neuron_ptr=edge_source_neuron_ptr,
                edge_source_neuron_indices=edge_source_neuron_indices,
                edge_dest_neuron_ptr=edge_dest_neuron_ptr,
                edge_dest_neuron_indices=edge_dest_neuron_indices,
                message_ptr=message_ptr,
            )
        )
        neuron_edge_weight = _compose_neuron_edge_weights(
            raw_graph,
            message_ptr=message_ptr,
        )
        operator_factor_groups: tuple[NeuronOperatorFactorGroup, ...] = ()
        num_neuron_edges = int(neuron_edge_weight.numel())
    elif (
        resolved_message_implementation
        == NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED
    ):
        neuron_edge_index = torch.empty(
            (2, 0),
            dtype=torch.long,
            device=target_device,
        )
        neuron_edge_weight = torch.empty(
            (0,),
            dtype=torch.float32,
            device=target_device,
        )
        neuron_edge_component_index = torch.empty(
            (0,),
            dtype=torch.long,
            device=target_device,
        )
        operator_factor_groups = _build_operator_factor_groups(
            raw_graph,
            device=target_device,
        )
        num_neuron_edges = int(preflight.num_neuron_message_edges)
    else:
        neuron_edge_index = torch.empty(
            (2, 0),
            dtype=torch.long,
            device=target_device,
        )
        neuron_edge_weight = torch.empty(
            (0,),
            dtype=torch.float32,
            device=target_device,
        )
        neuron_edge_component_index = torch.empty(
            (0,),
            dtype=torch.long,
            device=target_device,
        )
        operator_factor_groups = ()
        num_neuron_edges = 0
    neuron_graph = NeuronGraphArtifact(
        component_edge_index=raw_graph.edge_index.detach().to(
            device=target_device,
            dtype=torch.long,
        ),
        component_node_names=raw_graph.node_names,
        component_neuron_ptr=component_neuron_ptr,
        neuron_component_index=neuron_component_index,
        neuron_coordinate_index=neuron_coordinate_index,
        neuron_edge_index=neuron_edge_index,
        neuron_edge_weight=neuron_edge_weight,
        neuron_edge_component_index=neuron_edge_component_index,
        edge_source_neuron_ptr=edge_source_neuron_ptr,
        edge_source_neuron_indices=edge_source_neuron_indices,
        edge_dest_neuron_ptr=edge_dest_neuron_ptr,
        edge_dest_neuron_indices=edge_dest_neuron_indices,
        edge_labels=(
            None
            if raw_graph.ground_truth_mask is None
            else raw_graph.ground_truth_mask.detach().to(
                device=target_device,
                dtype=torch.float32,
            )
        ),
        num_component_nodes=int(raw_graph.num_nodes),
        num_component_edges=int(raw_graph.num_edges),
        num_neurons=num_neurons,
        num_neuron_edges=num_neuron_edges,
        graph_connectivity=resolved_connectivity,
        operator_factor_groups=operator_factor_groups,
        message_implementation=resolved_message_implementation,
    )
    validate_neuron_graph_artifact(neuron_graph)
    return neuron_graph


__all__ = [
    "NEURON_MESSAGE_IMPLEMENTATION_CHOICES",
    "NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT",
    "NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED",
    "NEURON_MESSAGE_IMPLEMENTATION_NONE",
    "NeuronGraphArtifact",
    "NeuronMessagePreflight",
    "NeuronOperatorFactorGroup",
    "build_neuron_graph_artifact",
    "normalize_neuron_message_implementation",
    "preflight_neuron_message_storage",
    "validate_neuron_graph_artifact",
]
