"""Pool graph states and predict one score per component edge."""

from __future__ import annotations

from operator import index as _integer_index

import torch
from torch import Tensor, nn

from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer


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
    """Pool component edge states over positions and support examples, then score each edge.

    Inputs have shape ``[..., component_edges, hidden_channels]``.
    """

    def __init__(
        self,
        *,
        hidden_channels: int,
        out_channels: int,
        edge_skip_channels: int = 0,
    ) -> None:
        super().__init__()
        self.state_channels = _positive_integer("hidden_channels", hidden_channels)
        if isinstance(edge_skip_channels, bool) or int(edge_skip_channels) < 0:
            raise ValueError("edge_skip_channels must be a non-negative integer.")
        self.edge_skip_channels = int(edge_skip_channels)
        self.hidden_channels = self.state_channels + self.edge_skip_channels
        self.out_channels = _positive_integer("out_channels", out_channels)
        self.position_pool = DeepSetsPool(self.hidden_channels)
        self.support_pool = DeepSetsPool(self.hidden_channels)
        self.classifier = nn.Linear(self.hidden_channels, self.out_channels)

    def combine_edge_skip(
        self,
        component_edge_states: Tensor,
        edge_skip: Tensor | None,
    ) -> Tensor:
        """Concatenate the edge skip features to the component edge states."""
        if int(component_edge_states.shape[-1]) != self.state_channels:
            raise ValueError(
                f"Component edge state width {int(component_edge_states.shape[-1])} "
                f"does not match hidden_channels {self.state_channels}."
            )
        if self.edge_skip_channels == 0:
            if edge_skip is not None:
                raise ValueError("edge_skip must be None when edge_skip_channels is 0.")
            return component_edge_states
        if edge_skip is None:
            raise ValueError(
                "edge_skip is required when edge_skip_channels is positive."
            )
        if tuple(edge_skip.shape[:-1]) != tuple(component_edge_states.shape[:-1]):
            raise ValueError(
                "Component edge states and edge_skip must have the same leading dimensions."
            )
        if int(edge_skip.shape[-1]) != self.edge_skip_channels:
            raise ValueError(
                f"Expected edge_skip width {self.edge_skip_channels}, "
                f"got {int(edge_skip.shape[-1])}."
            )
        return torch.cat(
            (
                component_edge_states,
                edge_skip.to(
                    device=component_edge_states.device,
                    dtype=component_edge_states.dtype,
                ),
            ),
            dim=-1,
        )

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        """Return a reducer that uses the position pool and support example pool of this module."""
        return PromptPoolDeepSetsReducer(
            position_pool=self.position_pool,
            support_pool=self.support_pool,
        )

    def pool_singleton_prompt(self, component_edge_states: Tensor) -> Tensor:
        """Pool the component edge states of one context."""
        if component_edge_states.ndim != 2:
            raise ValueError(
                "Expected component edge states of shape "
                "[component_edges, hidden_channels], got "
                f"{tuple(component_edge_states.shape)}."
            )
        if int(component_edge_states.shape[-1]) != self.hidden_channels:
            raise ValueError(
                f"Expected component edge states of width {self.hidden_channels}, "
                f"got {int(component_edge_states.shape[-1])}."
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
        """Pool and score the component edge states of one context."""
        return self.score(self.pool_singleton_prompt(component_edge_states))

    def score(self, pooled_component_edges: Tensor) -> Tensor:
        """Score pooled component edge states."""
        if pooled_component_edges.ndim != 2:
            raise ValueError(
                "ComponentEdgePromptClassifier expects pooled states with shape "
                f"[component_edges, hidden_channels], got {tuple(pooled_component_edges.shape)}."
            )
        if int(pooled_component_edges.shape[-1]) != self.hidden_channels:
            raise ValueError(
                f"Expected pooled states of width {self.hidden_channels}, "
                f"got {int(pooled_component_edges.shape[-1])}."
            )
        return self.classifier(pooled_component_edges)


class IdentityComponentEdgeReadout(nn.Module):
    """Return graph states unchanged when the graph nodes are component edges."""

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


class OrderedEndpointMLP(nn.Module):
    """MLP that maps the concatenated source and destination states of an edge to one state."""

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


def ordered_endpoint_states(
    hidden: Tensor,
    component_edge_index: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return the source and destination node states of each component edge.

    ``hidden`` has shape ``[..., component_nodes, hidden_channels]``, and
    ``component_edge_index`` has shape ``[2, component_edges]``.
    Both results have shape ``[..., component_edges, hidden_channels]``.
    """
    if hidden.ndim < 2:
        raise ValueError(
            "Component graph hidden states must have shape "
            "[..., component_nodes, hidden_channels]."
        )
    if component_edge_index.ndim != 2 or int(component_edge_index.shape[0]) != 2:
        raise ValueError(
            "component_edge_index must have shape [2, component_edges], got "
            f"{tuple(component_edge_index.shape)}."
        )
    indices = component_edge_index.to(device=hidden.device, dtype=torch.long)
    return (
        hidden.index_select(-2, indices[0]),
        hidden.index_select(-2, indices[1]),
    )


class ComponentGraphEdgeReadout:
    """Mixin that maps component graph node states to component edge scores."""

    component_edge_readout: OrderedEndpointMLP
    component_edge_pipeline: ComponentEdgePromptClassifier

    def encode_component_node_states(
        self,
        context_features: Tensor,
        *,
        message_edge_index: Tensor,
        graph_connectivity: str | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Return node states of shape ``[C, N, H]`` for a batch of contexts, and auxiliary outputs."""
        raise NotImplementedError

    def read_component_edges(
        self,
        hidden: Tensor,
        component_edge_index: Tensor,
    ) -> Tensor:
        """Compute one state per component edge from its source and destination node states."""
        source, destination = ordered_endpoint_states(hidden, component_edge_index)
        return self.component_edge_readout(source, destination)

    def forward(
        self,
        node_features: Tensor,
        message_edge_index: Tensor,
        component_edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden, auxiliary_outputs = self._encode_graph_slice(
            node_features,
            message_edge_index,
        )
        component_edge_hidden = self.read_component_edges(hidden, component_edge_index)
        return (
            self.component_edge_pipeline.score_singleton_prompt(component_edge_hidden),
            auxiliary_outputs,
        )

    def encode_component_prompt_pool_context_batch(
        self,
        context_features: Tensor,
        *,
        message_edge_index: Tensor,
        component_edge_index: Tensor,
        graph_connectivity: str | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden, auxiliary_outputs = self.encode_component_node_states(
            context_features,
            message_edge_index=message_edge_index,
            graph_connectivity=graph_connectivity,
        )
        return self.read_component_edges(
            hidden, component_edge_index
        ), auxiliary_outputs

    def forward_prompt_pool(
        self,
        prompt_pool: object,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        del prompt_pool, reduce
        raise TypeError(
            f"{type(self).__name__} does not support forward_prompt_pool. "
            "Use FeatureAttentionComponentGraphClassifier."
        )
