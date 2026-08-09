"""Neuron-level graph backend for raw Circuit Learning payloads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import index as _integer_index

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mi.data.line_graph_feature_bank import (
    DensePromptPool,
    NeuronPromptPool,
    RawPromptPool,
)
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    normalize_graph_connectivity,
)
from mi.graphs.neuron_graph import (
    NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
    NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED,
    NEURON_MESSAGE_IMPLEMENTATION_NONE,
    NeuronGraphArtifact,
    normalize_neuron_message_implementation,
    validate_neuron_graph_artifact,
)
from mi.graphs.edge_payload import EdgeShapeGroupPayload
from mi.importance.learned.backends.directed_graph_adapter import (
    DEFAULT_RESIDUAL_SCALE_INIT,
    DirectedGraphConvCore,
    WeightedDirGNNConv,
)
from mi.importance.learned.backends.feature_attention_adapter import (
    _dense_dest_values,
    _dense_grad_values,
    _dense_source_grad_values,
    _dense_source_values,
    _select_payload_group_contexts,
    _validate_group_payload_edge_cover,
    _validate_group_position_masks,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    ENDPOINT_COMBINE_ORDERED_MLP,
    ENDPOINT_COMBINER_CHOICES,
    ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS,
    ENDPOINT_POOLING_CHOICES,
    NeuronEndpointReadout,
)
from mi.importance.learned.prompt_pooling import PromptPoolDeepSetsReducer
from mi.utils.memory_profile import profiled_stage


DEFAULT_FACTORIZED_NEURON_MESSAGE_CHUNK_SIZE = 8


def _coerce_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not a boolean.")
    try:
        resolved = _integer_index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer.") from exc
    if resolved <= 0:
        raise ValueError(f"{name} must be positive, got {resolved}.")
    return resolved


@dataclass(frozen=True)
class NeuronDirectedGraphConfig:
    """Hyperparameters for the neuron-level directed graph backend."""

    hidden_channels: int = 64
    out_channels: int = 1
    num_layers: int = 2
    max_contexts_per_batch: int = 1
    dropout: float = 0.1
    residual_scale_init: float = DEFAULT_RESIDUAL_SCALE_INIT
    endpoint_pooling: str = ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS
    endpoint_combiner: str = ENDPOINT_COMBINE_ORDERED_MLP
    message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT
    factorized_message_chunk_size: int = (
        DEFAULT_FACTORIZED_NEURON_MESSAGE_CHUNK_SIZE
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "hidden_channels",
            _coerce_positive_int("hidden_channels", self.hidden_channels),
        )
        object.__setattr__(
            self,
            "out_channels",
            _coerce_positive_int("out_channels", self.out_channels),
        )
        object.__setattr__(
            self,
            "num_layers",
            _coerce_positive_int("num_layers", self.num_layers),
        )
        object.__setattr__(
            self,
            "max_contexts_per_batch",
            _coerce_positive_int(
                "max_contexts_per_batch",
                self.max_contexts_per_batch,
            ),
        )
        if float(self.dropout) < 0.0:
            raise ValueError("dropout must be non-negative.")
        if float(self.dropout) > 1.0:
            raise ValueError("dropout must be at most 1.")
        object.__setattr__(self, "dropout", float(self.dropout))
        resolved_residual_scale_init = float(self.residual_scale_init)
        if not math.isfinite(resolved_residual_scale_init):
            raise ValueError("residual_scale_init must be a finite float.")
        object.__setattr__(self, "residual_scale_init", resolved_residual_scale_init)
        resolved_endpoint_pooling = str(self.endpoint_pooling)
        if resolved_endpoint_pooling not in ENDPOINT_POOLING_CHOICES:
            raise ValueError(
                f"endpoint_pooling must be one of {ENDPOINT_POOLING_CHOICES}, "
                f"got {resolved_endpoint_pooling!r}."
            )
        object.__setattr__(self, "endpoint_pooling", resolved_endpoint_pooling)
        resolved_endpoint_combiner = str(self.endpoint_combiner)
        if resolved_endpoint_combiner not in ENDPOINT_COMBINER_CHOICES:
            raise ValueError(
                f"endpoint_combiner must be one of {ENDPOINT_COMBINER_CHOICES}, "
                f"got {resolved_endpoint_combiner!r}."
            )
        object.__setattr__(self, "endpoint_combiner", resolved_endpoint_combiner)
        resolved_message_implementation = normalize_neuron_message_implementation(
            self.message_implementation
        )
        if resolved_message_implementation == NEURON_MESSAGE_IMPLEMENTATION_NONE:
            raise ValueError(
                "NeuronDirectedGraphConfig requires an observed-connectivity "
                "message implementation; no_edges is a graph control."
            )
        object.__setattr__(
            self,
            "message_implementation",
            resolved_message_implementation,
        )
        if isinstance(self.factorized_message_chunk_size, bool):
            raise TypeError(
                "factorized_message_chunk_size must be an integer, not a boolean."
            )
        resolved_chunk_size = int(self.factorized_message_chunk_size)
        if resolved_chunk_size < 0:
            raise ValueError("factorized_message_chunk_size must be non-negative.")
        object.__setattr__(
            self,
            "factorized_message_chunk_size",
            resolved_chunk_size,
        )


def _validate_neuron_prompt_pool(prompt_pool: NeuronPromptPool) -> None:
    validate_neuron_graph_artifact(prompt_pool.neuron_graph)
    source_lengths = (
        prompt_pool.neuron_graph.edge_source_neuron_ptr[1:]
        - prompt_pool.neuron_graph.edge_source_neuron_ptr[:-1]
    )
    destination_lengths = (
        prompt_pool.neuron_graph.edge_dest_neuron_ptr[1:]
        - prompt_pool.neuron_graph.edge_dest_neuron_ptr[:-1]
    )
    if bool(((source_lengths <= 0).any() | (destination_lengths <= 0).any()).item()):
        raise ValueError("Cannot pool an empty neuron endpoint set.")
    if prompt_pool.neuron_graph.num_component_edges != prompt_pool.raw_graph.num_edges:
        raise ValueError(
            "Neuron prompt pool component-edge count must match the raw graph edge count."
        )
    if prompt_pool.neuron_graph.num_component_nodes != prompt_pool.raw_graph.num_nodes:
        raise ValueError(
            "Neuron prompt pool component-node count must match the raw graph node count."
        )
    if not prompt_pool.group_payloads:
        raise ValueError("Neuron graph backend requires grouped raw prompt payloads.")
    _validate_group_position_masks(prompt_pool.position_mask, prompt_pool.group_payloads)
    _validate_group_payload_edge_cover(prompt_pool.raw_graph, prompt_pool.group_payloads)
    if prompt_pool.edge_labels is not None and tuple(prompt_pool.edge_labels.shape) != (
        int(prompt_pool.raw_graph.num_edges),
    ):
        raise ValueError("Neuron prompt-pool edge_labels must match raw graph edges.")


def _edge_endpoint_neuron_matrix(
    neuron_graph: NeuronGraphArtifact,
    *,
    edge_indices: Tensor,
    endpoint_width: int,
    source: bool,
    device: torch.device,
) -> Tensor:
    """Return one equal-width endpoint-neuron row per component edge."""
    selected_edges = edge_indices.to(device=device, dtype=torch.long)
    ptr = (
        neuron_graph.edge_source_neuron_ptr
        if source
        else neuron_graph.edge_dest_neuron_ptr
    ).to(device=device, dtype=torch.long)
    indices = (
        neuron_graph.edge_source_neuron_indices
        if source
        else neuron_graph.edge_dest_neuron_indices
    ).to(device=device, dtype=torch.long)
    starts = ptr.index_select(0, selected_edges)
    stops = ptr.index_select(0, selected_edges + 1)
    if not bool(((stops - starts) == int(endpoint_width)).all().item()):
        endpoint_name = "source" if source else "destination"
        raise ValueError(
            f"Neuron graph {endpoint_name} endpoint widths do not match the "
            f"grouped payload width {int(endpoint_width)}."
        )
    positions = starts.unsqueeze(1) + torch.arange(
        int(endpoint_width),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    return indices.index_select(0, positions.reshape(-1)).reshape(
        int(selected_edges.numel()),
        int(endpoint_width),
    )


def _append_neuron_role_observations(
    observations: list[tuple[Tensor, Tensor]],
    *,
    neuron_indices: Tensor,
    values: Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    role_name: str,
) -> None:
    if values is None:
        return
    if values.ndim != 3:
        raise ValueError(
            "Neuron role values must have shape [contexts, edges, coordinates], "
            f"got {tuple(values.shape)} for {role_name}."
        )
    if tuple(values.shape[1:]) != tuple(neuron_indices.shape):
        raise ValueError(
            f"Neuron role {role_name} edge-coordinate shape {tuple(values.shape[1:])} "
            f"does not match endpoint shape {tuple(neuron_indices.shape)}."
        )
    observations.append(
        (
            neuron_indices.to(device=device, dtype=torch.long).reshape(-1),
            values.to(device=device, dtype=dtype).reshape(
                int(values.shape[0]),
                -1,
            ),
        )
    )


def _coalesce_neuron_role_observations(
    features: Tensor,
    observations: list[tuple[Tensor, Tensor]],
    *,
    role_index: int,
    role_name: str,
) -> Tensor:
    """Validate repeated neuron observations and write one canonical value."""
    if not observations:
        return torch.zeros(
            int(features.shape[1]),
            dtype=torch.bool,
            device=features.device,
        )
    neuron_indices = torch.cat([item[0] for item in observations])
    candidates = torch.cat([item[1] for item in observations], dim=1)
    order = torch.argsort(neuron_indices, stable=True)
    sorted_indices = neuron_indices.index_select(0, order)
    sorted_candidates = candidates.index_select(1, order)
    unique_indices, counts = torch.unique_consecutive(
        sorted_indices,
        return_counts=True,
    )
    first_positions = counts.cumsum(dim=0) - counts
    reference_values = sorted_candidates.index_select(1, first_positions)
    repeated_reference = reference_values.repeat_interleave(
        counts,
        dim=1,
        output_size=int(sorted_indices.numel()),
    )
    tolerance = 1e-6 + 1e-5 * sorted_candidates.abs()
    if not bool(
        ((sorted_candidates - repeated_reference).abs() <= tolerance).all().item()
    ):
        raise ValueError(
            "Neuron graph raw role observations disagree for "
            f"role {role_name} on repeated component coordinates."
        )
    features[:, unique_indices, int(role_index)] = reference_values
    filled = torch.zeros(
        int(features.shape[1]),
        dtype=torch.bool,
        device=features.device,
    )
    filled[unique_indices] = True
    return filled


def _collect_neuron_context_features(
    neuron_graph: NeuronGraphArtifact,
    group_payloads: tuple[EdgeShapeGroupPayload, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    first_mask = group_payloads[0].position_mask
    context_count = int(first_mask.shape[0])
    if int(first_mask.shape[1]) != 1:
        raise ValueError(
            "Neuron context feature collection expects selected single-position "
            f"context payloads, got position_mask shape {tuple(first_mask.shape)}."
        )
    features = torch.zeros(
        context_count,
        int(neuron_graph.num_neurons),
        3,
        dtype=dtype,
        device=device,
    )
    observations: tuple[
        list[tuple[Tensor, Tensor]],
        list[tuple[Tensor, Tensor]],
        list[tuple[Tensor, Tensor]],
    ] = ([], [], [])
    for payload_group in group_payloads:
        clean, corrupt = _dense_source_values(payload_group, device=device)
        dest_grad = _dense_grad_values(payload_group, device=device)
        source_grad = _dense_source_grad_values(payload_group, device=device)
        dest_clean = _dense_dest_values(
            payload_group.dest_clean,
            payload_group,
            device=device,
        )
        dest_corrupt = _dense_dest_values(
            payload_group.dest_corrupt,
            payload_group,
            device=device,
        )
        clean = clean[:, 0].to(dtype=dtype)
        corrupt = corrupt[:, 0].to(dtype=dtype)
        dest_grad = dest_grad[:, 0].to(dtype=dtype)
        source_grad = None if source_grad is None else source_grad[:, 0].to(dtype=dtype)
        dest_clean = None if dest_clean is None else dest_clean[:, 0].to(dtype=dtype)
        dest_corrupt = None if dest_corrupt is None else dest_corrupt[:, 0].to(dtype=dtype)
        source_ids = _edge_endpoint_neuron_matrix(
            neuron_graph,
            edge_indices=payload_group.edge_indices,
            endpoint_width=int(clean.shape[-1]),
            source=True,
            device=device,
        )
        dest_ids = _edge_endpoint_neuron_matrix(
            neuron_graph,
            edge_indices=payload_group.edge_indices,
            endpoint_width=int(dest_grad.shape[-1]),
            source=False,
            device=device,
        )
        for role_observations, role_values, role_name in (
            (observations[0], clean, "source clean"),
            (observations[1], corrupt, "source corrupt"),
            (observations[2], source_grad, "source gradient"),
        ):
            _append_neuron_role_observations(
                role_observations,
                neuron_indices=source_ids,
                values=role_values,
                device=device,
                dtype=dtype,
                role_name=role_name,
            )
        for role_observations, role_values, role_name in (
            (observations[0], dest_clean, "destination clean"),
            (observations[1], dest_corrupt, "destination corrupt"),
            (observations[2], dest_grad, "destination gradient"),
        ):
            _append_neuron_role_observations(
                role_observations,
                neuron_indices=dest_ids,
                values=role_values,
                device=device,
                dtype=dtype,
                role_name=role_name,
            )
    filled = torch.stack(
        (
            _coalesce_neuron_role_observations(
                features,
                observations[0],
                role_index=0,
                role_name="clean",
            ),
            _coalesce_neuron_role_observations(
                features,
                observations[1],
                role_index=1,
                role_name="corrupt",
            ),
            _coalesce_neuron_role_observations(
                features,
                observations[2],
                role_index=2,
                role_name="gradient",
            ),
        ),
        dim=1,
    )
    if not bool(filled.all().item()):
        missing = torch.nonzero(~filled, as_tuple=False)
        details = ", ".join(
            f"neuron {int(row[0].item())} role {int(row[1].item())}"
            for row in missing[:8]
        )
        raise ValueError(
            "Neuron graph backend requires clean, corrupt, and gradient values for "
            f"every neuron coordinate; missing {details}."
        )
    return features


def _neuron_message_edges(
    neuron_graph: NeuronGraphArtifact,
    hidden: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return the canonical signed neuron edges on the model device."""

    connectivity = normalize_graph_connectivity(neuron_graph.graph_connectivity)
    if connectivity not in {
        GRAPH_CONNECTIVITY_OBSERVED,
        GRAPH_CONNECTIVITY_NO_EDGES,
    }:
        raise ValueError(
            "Neuron DirGNN backend supports only observed_connectivity and "
            f"no_edges, got {connectivity!r}."
        )
    edge_index = neuron_graph.neuron_edge_index.to(
        device=hidden.device,
        dtype=torch.long,
    )
    edge_weight = neuron_graph.neuron_edge_weight.to(
        device=hidden.device,
        dtype=hidden.dtype,
    )
    if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
        raise ValueError(
            "Neuron DirGNN expects neuron_edge_index with shape [2, E], "
            f"got {tuple(edge_index.shape)}."
        )
    if edge_weight.ndim != 1 or int(edge_weight.shape[0]) != int(edge_index.shape[1]):
        raise ValueError(
            "Neuron DirGNN expects neuron_edge_weight with shape [E], "
            f"got {tuple(edge_weight.shape)} for edge_index {tuple(edge_index.shape)}."
        )
    if connectivity == GRAPH_CONNECTIVITY_NO_EDGES and int(edge_index.shape[1]) != 0:
        raise ValueError("The no_edges neuron control must have an empty edge_index.")
    if (
        connectivity == GRAPH_CONNECTIVITY_OBSERVED
        and neuron_graph.message_implementation
        != NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT
    ):
        raise ValueError(
            "The explicit neuron DirGNN path requires the explicit Cartesian "
            "reference artifact."
        )
    return edge_index, edge_weight


def _factorized_endpoint_indices(
    neuron_graph: NeuronGraphArtifact,
    *,
    edge_indices: Tensor,
    endpoint_width: int,
    source: bool,
    device: torch.device,
) -> Tensor:
    """Return contiguous neuron ids for one compatible component-edge batch."""
    component_row = 0 if source else 1
    target_edges = edge_indices.to(device=device, dtype=torch.long)
    component_indices = neuron_graph.component_edge_index.to(
        device=device,
        dtype=torch.long,
    )[component_row].index_select(0, target_edges)
    component_ptr = neuron_graph.component_neuron_ptr.to(
        device=device,
        dtype=torch.long,
    )
    starts = component_ptr.index_select(0, component_indices)
    widths = (
        component_ptr.index_select(0, component_indices + 1)
        - starts
    )
    if not bool((widths == int(endpoint_width)).all().item()):
        endpoint_name = "source" if source else "destination"
        raise ValueError(
            f"Factorized neuron {endpoint_name} width does not match its "
            f"operator factor width {int(endpoint_width)}."
        )
    return starts.unsqueeze(1) + torch.arange(
        int(endpoint_width),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)


def factorized_neuron_neighbor_aggregates(
    hidden: Tensor,
    neuron_graph: NeuronGraphArtifact,
    *,
    max_edges_per_chunk: int = 0,
) -> tuple[Tensor, Tensor]:
    """Apply exact writer/read operators without Cartesian edge materialization.

    The first result is the aggregate arriving at each destination neuron.
    The second is the aggregate arriving at each source neuron after reversing
    every component edge, matching the two branches of ``WeightedDirGNNConv``.
    """
    if hidden.ndim != 2:
        raise ValueError(
            "Factorized neuron messages require hidden with shape [M, H], "
            f"got {tuple(hidden.shape)}."
        )
    if int(hidden.shape[0]) != int(neuron_graph.num_neurons):
        raise ValueError(
            "Factorized neuron hidden node count must match the graph artifact."
        )
    if isinstance(max_edges_per_chunk, bool):
        raise TypeError("max_edges_per_chunk must be an integer, not a boolean.")
    resolved_chunk_size = int(max_edges_per_chunk)
    if resolved_chunk_size < 0:
        raise ValueError("max_edges_per_chunk must be non-negative.")
    connectivity = normalize_graph_connectivity(neuron_graph.graph_connectivity)
    message_implementation = normalize_neuron_message_implementation(
        neuron_graph.message_implementation
    )
    if connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        if message_implementation != NEURON_MESSAGE_IMPLEMENTATION_NONE:
            raise ValueError(
                "The no_edges neuron control must use the none message "
                "implementation."
            )
        return torch.zeros_like(hidden), torch.zeros_like(hidden)
    if connectivity != GRAPH_CONNECTIVITY_OBSERVED:
        raise ValueError(
            "Factorized neuron messages support only observed_connectivity and "
            f"no_edges, got {connectivity!r}."
        )
    if message_implementation != NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED:
        raise ValueError(
            "Factorized neuron messages require a factorized writer/read graph "
            "artifact."
        )
    incoming = torch.zeros_like(hidden)
    outgoing = torch.zeros_like(hidden)
    for group in neuron_graph.operator_factor_groups:
        group_size = int(group.edge_indices.numel())
        chunk_size = (
            group_size
            if resolved_chunk_size == 0
            else min(group_size, resolved_chunk_size)
        )
        for start in range(0, group_size, max(1, chunk_size)):
            stop = min(group_size, start + max(1, chunk_size))
            edge_indices = group.edge_indices[start:stop].to(
                device=hidden.device,
                dtype=torch.long,
            )
            write = group.write_factors[start:stop].to(
                device=hidden.device,
                dtype=hidden.dtype,
            )
            read = group.read_factors[start:stop].to(
                device=hidden.device,
                dtype=hidden.dtype,
            )
            source_indices = _factorized_endpoint_indices(
                neuron_graph,
                edge_indices=edge_indices,
                endpoint_width=int(write.shape[1]),
                source=True,
                device=hidden.device,
            )
            destination_indices = _factorized_endpoint_indices(
                neuron_graph,
                edge_indices=edge_indices,
                endpoint_width=int(read.shape[2]),
                source=False,
                device=hidden.device,
            )
            source_hidden = hidden.index_select(
                0,
                source_indices.reshape(-1),
            ).reshape(
                int(edge_indices.numel()),
                int(write.shape[1]),
                int(hidden.shape[1]),
            )
            destination_hidden = hidden.index_select(
                0,
                destination_indices.reshape(-1),
            ).reshape(
                int(edge_indices.numel()),
                int(read.shape[2]),
                int(hidden.shape[1]),
            )
            destination_messages = torch.bmm(
                read.transpose(1, 2),
                torch.bmm(write.transpose(1, 2), source_hidden),
            )
            source_messages = torch.bmm(
                write,
                torch.bmm(read, destination_hidden),
            )
            incoming.index_add_(
                0,
                destination_indices.reshape(-1),
                destination_messages.reshape(-1, int(hidden.shape[1])),
            )
            outgoing.index_add_(
                0,
                source_indices.reshape(-1),
                source_messages.reshape(-1, int(hidden.shape[1])),
            )
    return incoming, outgoing


class FactorizedNeuronDirGNNConv(WeightedDirGNNConv):
    """The weighted DirGNN, evaluated through writer/read factors rather than edges.

    Composing the factors gives the same result as materializing every
    neuron-to-neuron edge, without ever holding that Cartesian product.
    """

    def __init__(
        self,
        hidden_channels: int,
        *,
        max_edges_per_chunk: int = DEFAULT_FACTORIZED_NEURON_MESSAGE_CHUNK_SIZE,
    ) -> None:
        super().__init__(hidden_channels)
        self.max_edges_per_chunk = int(max_edges_per_chunk)

    def forward(
        self,
        hidden: Tensor,
        neuron_graph: NeuronGraphArtifact,
    ) -> Tensor:
        incoming, outgoing = factorized_neuron_neighbor_aggregates(
            hidden,
            neuron_graph,
            max_edges_per_chunk=self.max_edges_per_chunk,
        )
        incoming_update = self.conv_in.lin_rel(incoming)
        outgoing_update = self.conv_out.lin_rel(outgoing)
        update = (
            self.alpha * outgoing_update
            + (1.0 - self.alpha) * incoming_update
        )
        if self.root_weight:
            update = update + self.lin(hidden)
        return update


class NeuronDirectedGraphLayer(nn.Module):
    """One SMPNN block around weighted PyG ``DirGNNConv(GraphConv)``."""

    def __init__(
        self,
        *,
        hidden_channels: int,
        dropout: float,
        residual_scale_init: float = DEFAULT_RESIDUAL_SCALE_INIT,
        message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
        factorized_message_chunk_size: int = (
            DEFAULT_FACTORIZED_NEURON_MESSAGE_CHUNK_SIZE
        ),
    ) -> None:
        super().__init__()
        self.message_implementation = normalize_neuron_message_implementation(
            message_implementation
        )
        if self.message_implementation == NEURON_MESSAGE_IMPLEMENTATION_NONE:
            raise ValueError(
                "NeuronDirectedGraphLayer requires an observed-connectivity "
                "message implementation."
            )
        message_passing: nn.Module
        if (
            self.message_implementation
            == NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED
        ):
            message_passing = FactorizedNeuronDirGNNConv(
                hidden_channels,
                max_edges_per_chunk=factorized_message_chunk_size,
            )
        else:
            message_passing = WeightedDirGNNConv(hidden_channels)
        self.core = DirectedGraphConvCore(
            hidden_channels=hidden_channels,
            message_passing=message_passing,
            dropout=dropout,
            residual_scale_init=residual_scale_init,
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        neuron_graph: NeuronGraphArtifact,
    ) -> Tensor:
        target_parameter = next(self.parameters())
        hidden = hidden.to(device=target_parameter.device, dtype=target_parameter.dtype)
        connectivity = normalize_graph_connectivity(
            neuron_graph.graph_connectivity
        )
        if (
            connectivity == GRAPH_CONNECTIVITY_OBSERVED
            and neuron_graph.message_implementation != self.message_implementation
        ):
            raise ValueError(
                "Neuron graph artifact message implementation does not match "
                f"the layer: graph={neuron_graph.message_implementation!r} "
                f"layer={self.message_implementation!r}."
            )
        if (
            self.message_implementation
            == NEURON_MESSAGE_IMPLEMENTATION_FACTORIZED
        ):
            return self.core(hidden, neuron_graph)
        edge_index, edge_weight = _neuron_message_edges(neuron_graph, hidden)
        return self.core(hidden, edge_index, edge_weight)


class NeuronDirectedGraphClassifier(nn.Module):
    """Predict component-edge logits through the canonical modular boundary."""

    _profile_backend_name = "dirgnn"
    _backend_display_name = "Neuron DirGNN"

    def __init__(self, config: NeuronDirectedGraphConfig | None = None) -> None:
        super().__init__()
        self.config = config or NeuronDirectedGraphConfig()
        self.input_projection = nn.Linear(3, self.config.hidden_channels)
        self.layers = nn.ModuleList(
            NeuronDirectedGraphLayer(
                hidden_channels=self.config.hidden_channels,
                dropout=self.config.dropout,
                residual_scale_init=self.config.residual_scale_init,
                message_implementation=self.config.message_implementation,
                factorized_message_chunk_size=(
                    self.config.factorized_message_chunk_size
                ),
            )
            for _ in range(self.config.num_layers)
        )
        # Final normalization of the Pre-LN residual stream before pooling.
        self.final_norm = nn.LayerNorm(self.config.hidden_channels)
        self.endpoint_readout = NeuronEndpointReadout(
            hidden_channels=self.config.hidden_channels,
            dropout=self.config.dropout,
            endpoint_pooling=self.config.endpoint_pooling,
            endpoint_combiner=self.config.endpoint_combiner,
        )
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=self.config.hidden_channels,
            out_channels=self.config.out_channels,
        )

    def _encode_context(
        self,
        neuron_graph: NeuronGraphArtifact,
        neuron_features: Tensor,
    ) -> Tensor:
        target_parameter = next(self.input_projection.parameters())
        neuron_features = neuron_features.to(
            device=target_parameter.device,
            dtype=target_parameter.dtype,
        )
        hidden = F.silu(self.input_projection(neuron_features))
        for layer in self.layers:
            hidden = layer(
                hidden,
                neuron_graph=neuron_graph,
            )
        return self.final_norm(hidden)

    def _encode_context_indices(
        self,
        prompt_pool: NeuronPromptPool,
        context_indices: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        target_parameter = next(self.parameters())
        num_positions = int(prompt_pool.position_mask.shape[1])
        selected_groups = tuple(
            _select_payload_group_contexts(
                payload_group,
                context_indices,
                num_positions=num_positions,
                compute_device=target_parameter.device,
            )
            for payload_group in prompt_pool.group_payloads
        )
        with profiled_stage(
            f"{self._profile_backend_name} neuron context feature materialization",
            target_parameter,
            fields={
                "contexts": int(context_indices.numel()),
                "component_edges": int(prompt_pool.neuron_graph.num_component_edges),
                "neuron_nodes": int(prompt_pool.neuron_graph.num_neurons),
                "target_device": str(target_parameter.device),
            },
        ):
            context_features = _collect_neuron_context_features(
                prompt_pool.neuron_graph,
                selected_groups,
                device=target_parameter.device,
                dtype=target_parameter.dtype,
            )
        encoded = [
            self._encode_context(
                prompt_pool.neuron_graph,
                context_features[context_idx],
            )
            for context_idx in range(int(context_features.shape[0]))
        ]
        if not encoded:
            empty = target_parameter.new_zeros(
                (
                    0,
                    int(prompt_pool.neuron_graph.num_component_edges),
                    self.config.hidden_channels,
                )
            )
            return empty, []
        return self._readout_component_edges(
            prompt_pool.neuron_graph,
            torch.stack(encoded, dim=0),
            validate_metadata=False,
        ), []

    def _readout_component_edges(
        self,
        neuron_graph: NeuronGraphArtifact,
        hidden: Tensor,
        *,
        validate_metadata: bool = True,
    ) -> Tensor:
        if int(neuron_graph.num_component_edges) == 0:
            return hidden.new_zeros((*hidden.shape[:-2], 0, self.config.hidden_channels))
        with profiled_stage(
            f"{self._profile_backend_name} neuron component-edge readout",
            hidden,
            fields={
                "component_edges": int(neuron_graph.num_component_edges),
                "neuron_nodes": int(neuron_graph.num_neurons),
                "target_device": str(hidden.device),
            },
        ):
            return self.endpoint_readout(
                hidden,
                source_ptr=neuron_graph.edge_source_neuron_ptr,
                source_indices=neuron_graph.edge_source_neuron_indices,
                destination_ptr=neuron_graph.edge_dest_neuron_ptr,
                destination_indices=neuron_graph.edge_dest_neuron_indices,
                validate_metadata=validate_metadata,
            )

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self.component_edge_pipeline.prompt_pool_reducer()

    def score_prompt_pool_hidden(self, pooled_hidden: Tensor) -> Tensor:
        return self.component_edge_pipeline.score(pooled_hidden)

    def forward_prompt_pool(
        self,
        prompt_pool: RawPromptPool | DensePromptPool | NeuronPromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        if isinstance(prompt_pool, DensePromptPool):
            raise TypeError(
                f"{self._backend_display_name} backend requires "
                "NeuronPromptPool support."
            )
        if isinstance(prompt_pool, RawPromptPool):
            raise TypeError(
                f"{self._backend_display_name} backend requires "
                "NeuronPromptPool support."
            )
        _validate_neuron_prompt_pool(prompt_pool)
        target_parameter = next(self.parameters())
        valid_contexts = int(prompt_pool.position_mask.to(dtype=torch.bool).sum().item())
        chunk_size = max(1, min(valid_contexts, int(self.config.max_contexts_per_batch)))
        with profiled_stage(
            f"{self._profile_backend_name} neuron prompt-pool encode",
            prompt_pool.position_mask,
            fields={
                "component_nodes": int(prompt_pool.raw_graph.num_nodes),
                "component_edges": int(prompt_pool.raw_graph.num_edges),
                "neuron_nodes": int(prompt_pool.neuron_graph.num_neurons),
                "neuron_edges": int(prompt_pool.neuron_graph.num_neuron_edges),
                "valid_contexts": int(valid_contexts),
                "context_chunk_size": int(chunk_size),
                "graph_connectivity": prompt_pool.neuron_graph.graph_connectivity,
            },
        ):
            pooled_hidden, auxiliary_outputs = self.prompt_pool_reducer().stream_context_indices(
                position_mask=prompt_pool.position_mask,
                encode_context_indices=(
                    lambda indices: self._encode_context_indices(
                        prompt_pool,
                        indices,
                    )
                ),
                chunk_size=chunk_size,
                target_device=target_parameter.device,
                reduce=reduce,
                num_nodes=int(prompt_pool.neuron_graph.num_component_edges),
                stage_prefix=f"{self._profile_backend_name} neuron prompt-pool",
                plan_fields={
                    "graph_connectivity": prompt_pool.neuron_graph.graph_connectivity,
                },
            )
        return self.score_prompt_pool_hidden(pooled_hidden), list(auxiliary_outputs)


__all__ = [
    "DEFAULT_FACTORIZED_NEURON_MESSAGE_CHUNK_SIZE",
    "FactorizedNeuronDirGNNConv",
    "NeuronDirectedGraphClassifier",
    "NeuronDirectedGraphConfig",
    "NeuronDirectedGraphLayer",
    "factorized_neuron_neighbor_aggregates",
]
