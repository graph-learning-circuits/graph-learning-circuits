"""Turning graph states into one score per component edge.

Every backend ends here, so the readout and pooling are the same whatever
graph representation produced the states.
"""

from __future__ import annotations

from operator import index as _integer_index

import torch
from torch import Tensor, nn

from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer


ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS = (
    "role_conditioned_deepsets_mean_log_count"
)
ENDPOINT_POOL_FIXED_MEAN = "fixed_mean"
ENDPOINT_POOLING_CHOICES = (
    ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS,
    ENDPOINT_POOL_FIXED_MEAN,
)

ENDPOINT_COMBINE_ORDERED_MLP = "ordered_source_destination_mlp"
ENDPOINT_COMBINE_LEGACY_INTERACTIONS = (
    "source_destination_product_absdiff_mlp"
)
ENDPOINT_COMBINER_CHOICES = (
    ENDPOINT_COMBINE_ORDERED_MLP,
    ENDPOINT_COMBINE_LEGACY_INTERACTIONS,
)

SOURCE_ENDPOINT_ROLE = 0
DESTINATION_ENDPOINT_ROLE = 1


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not a boolean.")
    try:
        resolved = _integer_index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer.") from exc
    if resolved <= 0:
        raise ValueError(f"{name} must be positive, got {resolved}.")
    return resolved


class ComponentEdgePromptClassifier(nn.Module):
    """Pools over positions and support examples, then scores each component edge.

    States must already be per component edge, shaped
    ``[..., component_edges, hidden_channels]``, whatever graph the backend
    encoded.
    Each trained configuration owns its own instance, so nothing is shared
    between configurations.
    """

    def __init__(self, *, hidden_channels: int, out_channels: int) -> None:
        super().__init__()
        self.hidden_channels = _positive_integer("hidden_channels", hidden_channels)
        self.out_channels = _positive_integer("out_channels", out_channels)
        self.position_pool = DeepSetsPool(self.hidden_channels)
        self.support_pool = DeepSetsPool(self.hidden_channels)
        self.classifier = nn.Linear(self.hidden_channels, self.out_channels)

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        """Return the reducer backed by this module's registered poolers."""
        return PromptPoolDeepSetsReducer(
            position_pool=self.position_pool,
            support_pool=self.support_pool,
        )

    def pool_singleton_prompt(self, component_edge_states: Tensor) -> Tensor:
        """Apply both prompt-pooling stages to one support-position context."""
        if component_edge_states.ndim != 2:
            raise ValueError(
                "Singleton component-edge states must have shape "
                "[component_edges, hidden_channels], got "
                f"{tuple(component_edge_states.shape)}."
            )
        if int(component_edge_states.shape[-1]) != self.hidden_channels:
            raise ValueError(
                "Component-edge hidden width does not match the shared prompt pool: "
                f"expected {self.hidden_channels}, got "
                f"{int(component_edge_states.shape[-1])}."
            )
        singleton_states = component_edge_states.unsqueeze(0).unsqueeze(0)
        position_mask = torch.ones(
            (1, 1),
            dtype=torch.bool,
            device=component_edge_states.device,
        )
        return self.prompt_pool_reducer().pool_graph_slice_states(
            singleton_states,
            position_mask=position_mask,
            reduce="mean",
        )

    def score_singleton_prompt(self, component_edge_states: Tensor) -> Tensor:
        """Pool and classify one support-position component-edge context."""
        return self.score(self.pool_singleton_prompt(component_edge_states))

    def score(self, pooled_component_edges: Tensor) -> Tensor:
        """Classify pooled component-edge representations."""
        if pooled_component_edges.ndim != 2:
            raise ValueError(
                "ComponentEdgePromptClassifier expects pooled states with shape "
                f"[component_edges, hidden_channels], got {tuple(pooled_component_edges.shape)}."
            )
        if int(pooled_component_edges.shape[-1]) != self.hidden_channels:
            raise ValueError(
                "Component-edge hidden width does not match the shared classifier: "
                f"expected {self.hidden_channels}, got {int(pooled_component_edges.shape[-1])}."
            )
        return self.classifier(pooled_component_edges)


class IdentityComponentEdgeReadout(nn.Module):
    """Identity readout for graph objects that already represent component edges."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = _positive_integer("hidden_channels", hidden_channels)

    def forward(self, graph_hidden: Tensor) -> Tensor:
        if graph_hidden.ndim < 2 or int(graph_hidden.shape[-1]) != self.hidden_channels:
            raise ValueError(
                "IdentityComponentEdgeReadout expects graph states with shape "
                f"[..., component_edges, {self.hidden_channels}], got {tuple(graph_hidden.shape)}."
            )
        return graph_hidden


class IndexedComponentEdgeReadout(nn.Module):
    """Select component-edge objects from a heterogeneous graph state tensor."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = _positive_integer("hidden_channels", hidden_channels)

    def forward(self, graph_hidden: Tensor, *, component_edge_indices: Tensor) -> Tensor:
        if graph_hidden.ndim < 2 or int(graph_hidden.shape[-1]) != self.hidden_channels:
            raise ValueError(
                "IndexedComponentEdgeReadout expects graph states with shape "
                f"[..., graph_objects, {self.hidden_channels}], got {tuple(graph_hidden.shape)}."
            )
        if component_edge_indices.ndim != 1:
            raise ValueError(
                "component_edge_indices must be one-dimensional, got "
                f"{tuple(component_edge_indices.shape)}."
            )
        return graph_hidden.index_select(
            -2,
            component_edge_indices.to(device=graph_hidden.device, dtype=torch.long),
        )


def _validate_ragged_endpoint_metadata(
    hidden: Tensor,
    *,
    ptr: Tensor,
    indices: Tensor,
    endpoint_name: str,
) -> None:
    """Validate one ragged endpoint index on the host-facing API boundary."""
    if hidden.ndim < 2:
        raise ValueError(
            "Neuron endpoint hidden states must have shape [..., neurons, hidden_channels], "
            f"got {tuple(hidden.shape)}."
        )
    if ptr.ndim != 1:
        raise ValueError(
            f"{endpoint_name} endpoint ptr must be one-dimensional, got {tuple(ptr.shape)}."
        )
    if indices.ndim != 1:
        raise ValueError(
            f"{endpoint_name} endpoint indices must be one-dimensional, got {tuple(indices.shape)}."
        )
    integer_dtypes = {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }
    if ptr.dtype not in integer_dtypes or indices.dtype not in integer_dtypes:
        raise TypeError(f"{endpoint_name} endpoint ptr and indices must use integer dtypes.")
    host_ptr = ptr.detach().to(device="cpu", dtype=torch.long)
    host_indices = indices.detach().to(device="cpu", dtype=torch.long)
    if int(host_ptr.numel()) == 0 or int(host_ptr[0].item()) != 0:
        raise ValueError(f"{endpoint_name} endpoint ptr must start at zero.")
    if int(host_ptr[-1].item()) != int(host_indices.numel()):
        raise ValueError(
            f"{endpoint_name} endpoint ptr must end at the index count "
            f"{int(host_indices.numel())}."
        )
    lengths = host_ptr[1:] - host_ptr[:-1]
    if bool((lengths < 0).any().item()):
        raise ValueError(f"{endpoint_name} endpoint ptr must be nondecreasing.")
    if bool((lengths == 0).any().item()):
        raise ValueError(f"{endpoint_name} endpoint sets must be nonempty.")
    if int(host_indices.numel()) > 0:
        num_neurons = int(hidden.shape[-2])
        if bool(((host_indices < 0) | (host_indices >= num_neurons)).any().item()):
            raise IndexError(
                f"{endpoint_name} endpoint indices must lie in [0, {num_neurons})."
            )


def _ragged_segment_ids(
    ptr: Tensor,
    *,
    device: torch.device,
    num_indices: int,
) -> tuple[Tensor, Tensor]:
    target_ptr = ptr.to(device=device, dtype=torch.long)
    lengths = target_ptr[1:] - target_ptr[:-1]
    segment_ids = torch.repeat_interleave(
        torch.arange(int(lengths.numel()), device=device, dtype=torch.long),
        lengths,
        output_size=int(num_indices),
    )
    return segment_ids, lengths


def _ragged_mean(
    values: Tensor,
    *,
    ptr: Tensor,
    indices: Tensor,
) -> tuple[Tensor, Tensor]:
    """Mean-pool a ragged neuron axis while preserving leading batch axes."""
    target_indices = indices.to(device=values.device, dtype=torch.long)
    segment_ids, lengths = _ragged_segment_ids(
        ptr,
        device=values.device,
        num_indices=int(indices.numel()),
    )
    selected = values.index_select(-2, target_indices)
    num_segments = int(lengths.numel())
    output_shape = (*values.shape[:-2], num_segments, int(values.shape[-1]))
    pooled = values.new_zeros(output_shape)
    scatter_index_shape = (1,) * len(values.shape[:-2]) + (
        int(segment_ids.numel()),
        1,
    )
    scatter_index = segment_ids.reshape(scatter_index_shape).expand_as(selected)
    pooled.scatter_add_(-2, scatter_index, selected)
    denom_shape = (1,) * len(values.shape[:-2]) + (num_segments, 1)
    pooled = pooled / lengths.to(dtype=values.dtype).reshape(denom_shape)
    return pooled, lengths


class RoleConditionedEndpointDeepSets(nn.Module):
    """Shared role-conditioned Deep Sets pooler for source/destination neurons."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = _positive_integer("hidden_channels", hidden_channels)
        self.role_embedding = nn.Embedding(2, self.hidden_channels)
        self.phi = nn.Sequential(
            nn.LayerNorm(2 * self.hidden_channels),
            nn.Linear(2 * self.hidden_channels, self.hidden_channels),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels),
        )
        self.rho = nn.Sequential(
            nn.Linear(2 * self.hidden_channels + 1, self.hidden_channels),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels),
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        ptr: Tensor,
        indices: Tensor,
        role: int,
    ) -> Tensor:
        if role not in {SOURCE_ENDPOINT_ROLE, DESTINATION_ENDPOINT_ROLE}:
            raise ValueError(f"Unsupported neuron endpoint role {role!r}.")
        target_indices = indices.to(device=hidden.device, dtype=torch.long)
        selected = hidden.index_select(-2, target_indices)
        role_vector = self.role_embedding.weight[int(role)].to(dtype=hidden.dtype)
        selected_role = role_vector.reshape(
            (1,) * (selected.ndim - 1) + (self.hidden_channels,)
        ).expand_as(selected)
        transformed = self.phi(torch.cat((selected, selected_role), dim=-1))
        pooled, lengths = _ragged_mean(transformed, ptr=ptr, indices=torch.arange(
            int(transformed.shape[-2]), device=hidden.device, dtype=torch.long
        ))
        num_segments = int(lengths.numel())
        role_shape = (1,) * len(hidden.shape[:-2]) + (1, self.hidden_channels)
        pooled_role = role_vector.reshape(role_shape).expand(
            *hidden.shape[:-2], num_segments, self.hidden_channels
        )
        count_shape = (1,) * len(hidden.shape[:-2]) + (num_segments, 1)
        log_count = torch.log1p(lengths.to(dtype=hidden.dtype)).reshape(count_shape)
        log_count = log_count.expand(*hidden.shape[:-2], num_segments, 1)
        return self.rho(torch.cat((pooled, pooled_role, log_count), dim=-1))


class FixedMeanEndpointPool(nn.Module):
    """Ablation pooling endpoints by arithmetic mean, with nothing learned."""

    def forward(
        self,
        hidden: Tensor,
        *,
        ptr: Tensor,
        indices: Tensor,
        role: int,
    ) -> Tensor:
        del role
        pooled, _lengths = _ragged_mean(hidden, ptr=ptr, indices=indices)
        return pooled


class OrderedEndpointMLP(nn.Module):
    """Reads an edge from its two endpoints in order, source then destination."""

    def __init__(self, hidden_channels: int, *, dropout: float) -> None:
        super().__init__()
        hidden_channels = _positive_integer("hidden_channels", hidden_channels)
        self.mlp = nn.Sequential(
            nn.LayerNorm(2 * hidden_channels),
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_channels, hidden_channels),
        )

    def forward(self, source: Tensor, destination: Tensor) -> Tensor:
        return self.mlp(torch.cat((source, destination), dim=-1))


class LegacyInteractionEndpointMLP(nn.Module):
    """Ablation adding elementwise product and absolute difference to the readout."""

    def __init__(self, hidden_channels: int, *, dropout: float) -> None:
        super().__init__()
        hidden_channels = _positive_integer("hidden_channels", hidden_channels)
        self.mlp = nn.Sequential(
            nn.LayerNorm(4 * hidden_channels),
            nn.Linear(4 * hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_channels, hidden_channels),
        )

    def forward(self, source: Tensor, destination: Tensor) -> Tensor:
        return self.mlp(
            torch.cat(
                (
                    source,
                    destination,
                    source * destination,
                    (source - destination).abs(),
                ),
                dim=-1,
            )
        )


class NeuronEndpointReadout(nn.Module):
    """Map post-graph-learning neuron states to component-edge states."""

    def __init__(
        self,
        *,
        hidden_channels: int,
        dropout: float,
        endpoint_pooling: str = ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS,
        endpoint_combiner: str = ENDPOINT_COMBINE_ORDERED_MLP,
    ) -> None:
        super().__init__()
        self.hidden_channels = _positive_integer("hidden_channels", hidden_channels)
        self.endpoint_pooling = str(endpoint_pooling)
        self.endpoint_combiner = str(endpoint_combiner)
        if self.endpoint_pooling == ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS:
            self.pooler: nn.Module = RoleConditionedEndpointDeepSets(
                self.hidden_channels
            )
        elif self.endpoint_pooling == ENDPOINT_POOL_FIXED_MEAN:
            self.pooler = FixedMeanEndpointPool()
        else:
            raise ValueError(
                f"endpoint_pooling must be one of {ENDPOINT_POOLING_CHOICES}, "
                f"got {self.endpoint_pooling!r}."
            )
        if self.endpoint_combiner == ENDPOINT_COMBINE_ORDERED_MLP:
            self.combiner: nn.Module = OrderedEndpointMLP(
                self.hidden_channels,
                dropout=dropout,
            )
        elif self.endpoint_combiner == ENDPOINT_COMBINE_LEGACY_INTERACTIONS:
            self.combiner = LegacyInteractionEndpointMLP(
                self.hidden_channels,
                dropout=dropout,
            )
        else:
            raise ValueError(
                f"endpoint_combiner must be one of {ENDPOINT_COMBINER_CHOICES}, "
                f"got {self.endpoint_combiner!r}."
            )

    def forward(
        self,
        hidden: Tensor,
        *,
        source_ptr: Tensor,
        source_indices: Tensor,
        destination_ptr: Tensor,
        destination_indices: Tensor,
        validate_metadata: bool = True,
    ) -> Tensor:
        if hidden.ndim < 2 or int(hidden.shape[-1]) != self.hidden_channels:
            raise ValueError(
                "NeuronEndpointReadout expects hidden states with shape "
                f"[..., neurons, {self.hidden_channels}], got {tuple(hidden.shape)}."
            )
        if int(source_ptr.numel()) != int(destination_ptr.numel()):
            raise ValueError(
                "Source and destination endpoint metadata must describe the same "
                "number of component edges."
            )
        if validate_metadata:
            _validate_ragged_endpoint_metadata(
                hidden,
                ptr=source_ptr,
                indices=source_indices,
                endpoint_name="source",
            )
            _validate_ragged_endpoint_metadata(
                hidden,
                ptr=destination_ptr,
                indices=destination_indices,
                endpoint_name="destination",
            )
        source = self.pooler(
            hidden,
            ptr=source_ptr,
            indices=source_indices,
            role=SOURCE_ENDPOINT_ROLE,
        )
        destination = self.pooler(
            hidden,
            ptr=destination_ptr,
            indices=destination_indices,
            role=DESTINATION_ENDPOINT_ROLE,
        )
        return self.combiner(source, destination)


__all__ = [
    "ComponentEdgePromptClassifier",
    "DESTINATION_ENDPOINT_ROLE",
    "ENDPOINT_COMBINE_LEGACY_INTERACTIONS",
    "ENDPOINT_COMBINE_ORDERED_MLP",
    "ENDPOINT_COMBINER_CHOICES",
    "ENDPOINT_POOL_FIXED_MEAN",
    "ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS",
    "ENDPOINT_POOLING_CHOICES",
    "FixedMeanEndpointPool",
    "IdentityComponentEdgeReadout",
    "IndexedComponentEdgeReadout",
    "LegacyInteractionEndpointMLP",
    "NeuronEndpointReadout",
    "OrderedEndpointMLP",
    "RoleConditionedEndpointDeepSets",
    "SOURCE_ENDPOINT_ROLE",
]
