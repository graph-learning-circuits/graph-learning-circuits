"""DirGNN graph learners built from PyG convolutions.

Each ``DirGNNConv`` combines a convolution over incoming neighbors with a convolution over outgoing neighbors.
The convolutions have no root weight and add no self loops.
``DirGNNConv`` adds one root weight that both directions share.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import DirGNNConv, GATConv, GCNConv, GraphConv, SAGEConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import degree

from mi.graphs.connectivity_controls import repeat_edge_index_for_disconnected_contexts
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    ComponentGraphEdgeReadout,
    IdentityComponentEdgeReadout,
    OrderedEndpointMLP,
    _positive_integer,
)
from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer

DIRGNN_OPERATOR_ID = "pyg_dirgnn_graphconv"
DIRGNN_GCN_OPERATOR_ID = "pyg_dirgnn_gcnconv"
DIRGNN_SAGE_OPERATOR_ID = "pyg_dirgnn_sageconv"
DIRGNN_GAT_OPERATOR_ID = "pyg_dirgnn_gatconv"
DIRGNN_CONVOLUTION_GRAPHCONV = "graphconv"
DIRGNN_CONVOLUTION_GCN = "gcn"
DIRGNN_CONVOLUTION_SAGE = "sage"
DIRGNN_CONVOLUTION_GAT = "gat"
DIRGNN_CONVOLUTION_CHOICES = (
    DIRGNN_CONVOLUTION_GRAPHCONV,
    DIRGNN_CONVOLUTION_GCN,
    DIRGNN_CONVOLUTION_SAGE,
    DIRGNN_CONVOLUTION_GAT,
)
DIRGNN_DIRECTION_ALPHA = 0.5
DIRGNN_AGGREGATION = "add"
DIRGNN_NEIGHBOR_BIAS = False
DIRGNN_ROOT_BIAS = True
DIRGNN_ROOT_POLICY = "one_shared_root"
DIRGNN_RELATION_POLICY = "canonical_one_way_reverse_once_sum"
DIRGNN_EDGE_WEIGHT_POLICY = "raw_signed_same_for_reverse"
DIRGNN_GCN_NORMALIZATION = (
    "source_outdegree_target_indegree_symmetric_per_directed_branch"
)
DIRGNN_GCN_ADD_SELF_LOOPS = False
DIRGNN_GCN_CACHED = False
DIRGNN_GCN_IMPROVED = False
DIRGNN_GCN_FLOW = "source_to_target"
DIRGNN_SAGE_AGGREGATION = "mean"
DIRGNN_SAGE_ROOT_WEIGHT = False
DIRGNN_SAGE_PROJECT = False
DIRGNN_SAGE_NORMALIZE = False
DIRGNN_GAT_HEADS = 4
DIRGNN_GAT_CONCAT = True
DIRGNN_GAT_ADD_SELF_LOOPS = False
DIRGNN_GAT_ATTENTION_DROPOUT = 0.0
DIRGNN_GAT_EDGE_DIM = None
DIRGNN_GAT_RESIDUAL = False
DIRGNN_GAT_NEGATIVE_SLOPE = 0.2

# SMPNN starts the residual scales at 1e-6.
# The larger value keeps the message passing updates from vanishing in short training runs.
DEFAULT_RESIDUAL_SCALE_INIT = 0.1


def normalize_dirgnn_convolution(value: object) -> str:
    """Return the lowercase convolution name, or raise if it is not supported."""
    if type(value) is not str:
        raise TypeError(
            f"DirGNN convolution must be a str, got {type(value).__name__}."
        )
    resolved = value.strip().lower()
    if resolved not in DIRGNN_CONVOLUTION_CHOICES:
        raise ValueError(
            f"Unsupported DirGNN convolution {value!r}. "
            f"Expected one of {list(DIRGNN_CONVOLUTION_CHOICES)}."
        )
    return resolved


def _context_chunk_size(
    num_contexts: int,
    *,
    edge_counts: Sequence[int],
    max_context_edges_per_batch: int,
) -> int:
    resolved_contexts = int(num_contexts)
    if resolved_contexts <= 0:
        return 1
    edge_budget = int(max_context_edges_per_batch)
    if edge_budget <= 0:
        return resolved_contexts
    per_context_edges = max((int(count) for count in edge_counts), default=0)
    if per_context_edges <= 0:
        return resolved_contexts
    return max(1, min(resolved_contexts, edge_budget // per_context_edges))


class _ComponentEvaluationContextEdgeBudget:
    """Optional limit on the edges per context batch during evaluation, which checkpoints do not store."""

    _evaluation_max_context_edges_per_batch: int | None

    def _initialize_evaluation_context_edge_budget(self) -> None:
        self._evaluation_max_context_edges_per_batch = None

    def configure_evaluation_context_edge_budget(
        self,
        max_context_edges_per_batch: int,
    ) -> None:
        """Set the maximum number of edges per context batch in evaluation mode without gradients."""
        self._evaluation_max_context_edges_per_batch = _positive_integer(
            "evaluation max_context_edges_per_batch",
            max_context_edges_per_batch,
        )

    def _evaluation_context_edge_budget_is_active(self) -> bool:
        return (
            self._evaluation_max_context_edges_per_batch is not None
            and not self.training
            and not torch.is_grad_enabled()
        )

    def _context_edge_budget_for_encoding(self) -> int:
        if self._evaluation_context_edge_budget_is_active():
            assert self._evaluation_max_context_edges_per_batch is not None
            return int(self._evaluation_max_context_edges_per_batch)
        return int(self.config.max_context_edges_per_batch)


@dataclass(frozen=True)
class DirGNNConfig:
    """Settings for the DirGNN graph learner."""

    hidden_channels: int = 64
    out_channels: int = 1
    num_layers: int = 2
    max_context_edges_per_batch: int = 0
    dropout: float = 0.1
    residual_scale_init: float = DEFAULT_RESIDUAL_SCALE_INIT
    convolution: str = DIRGNN_CONVOLUTION_GRAPHCONV

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "hidden_channels",
            _positive_integer("hidden_channels", self.hidden_channels),
        )
        object.__setattr__(
            self,
            "out_channels",
            _positive_integer("out_channels", self.out_channels),
        )
        object.__setattr__(
            self,
            "num_layers",
            _positive_integer("num_layers", self.num_layers),
        )
        if isinstance(self.max_context_edges_per_batch, bool):
            raise TypeError(
                "max_context_edges_per_batch must be an integer, not a boolean."
            )
        object.__setattr__(
            self,
            "max_context_edges_per_batch",
            int(self.max_context_edges_per_batch),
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
        object.__setattr__(
            self,
            "convolution",
            normalize_dirgnn_convolution(self.convolution),
        )


class _RootlessGraphConv(GraphConv):
    """``GraphConv`` without its root weight.

    Passing ``(x, None)`` as a bipartite input skips the root term.
    The enclosing ``DirGNNConv`` adds one shared root weight.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        aggr: str,
        bias: bool,
    ) -> None:
        if bool(bias):
            raise ValueError("DirGNN neighbor GraphConv branches must be bias-free.")
        super().__init__(
            in_channels,
            out_channels,
            aggr=aggr,
            bias=bias,
        )
        self.lin_root = None

    def reset_parameters(self) -> None:
        """Reset the neighbor weights without creating a root weight."""
        MessagePassing.reset_parameters(self)
        self.lin_rel.reset_parameters()
        root_linear = getattr(self, "lin_root", None)
        if root_linear is not None:
            root_linear.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
        size: tuple[int, int] | None = None,
    ) -> Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"DirGNN GraphConv expects x with shape [N, D], got {tuple(x.shape)}."
            )
        if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
            raise ValueError(
                "DirGNN GraphConv expects edge_index with shape [2, E], "
                f"got {tuple(edge_index.shape)}."
            )
        resolved_edge_index = edge_index.to(device=x.device, dtype=torch.long)
        resolved_edge_weight = None
        if edge_weight is not None:
            if edge_weight.ndim != 1 or int(edge_weight.shape[0]) != int(
                resolved_edge_index.shape[1]
            ):
                raise ValueError(
                    "DirGNN GraphConv expects edge_weight with shape [E], "
                    f"got {tuple(edge_weight.shape)} for edge_index "
                    f"{tuple(resolved_edge_index.shape)}."
                )
            resolved_edge_weight = edge_weight.to(device=x.device, dtype=x.dtype)
        num_nodes = int(x.shape[0])
        resolved_size = (num_nodes, num_nodes) if size is None else size
        return super().forward(
            (x, None),
            resolved_edge_index,
            edge_weight=resolved_edge_weight,
            size=resolved_size,
        )


def _build_graphconv_dirgnn(
    hidden_channels: int,
    *,
    root_weight: bool,
) -> DirGNNConv:
    resolved_hidden_channels = _positive_integer(
        "hidden_channels",
        hidden_channels,
    )
    return DirGNNConv(
        _RootlessGraphConv(
            resolved_hidden_channels,
            resolved_hidden_channels,
            aggr=DIRGNN_AGGREGATION,
            bias=DIRGNN_NEIGHBOR_BIAS,
        ),
        alpha=DIRGNN_DIRECTION_ALPHA,
        root_weight=bool(root_weight),
    )


def _one_way_degree_normalization(
    edge_index: Tensor,
    *,
    num_nodes: int,
    dtype: torch.dtype,
    flow: str,
    edge_weight: Tensor | None,
) -> Tensor:
    """Return GCN edge coefficients ``1 / sqrt(deg_out(source) * deg_in(target))``.

    Degrees count edges and ignore edge weights.
    If ``edge_weight`` is given, the coefficients are multiplied by it.
    PyG's ``gcn_norm`` normalizes both endpoints by the weighted in-degree, so a source without incoming edges would send no messages.
    For unit weights, the coefficients equal those of ``gcn_norm`` without self loops when each node's in-degree equals its out-degree.
    """
    if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
        raise ValueError(
            "DirGNN GCN normalization expects edge_index with shape [2, E], "
            f"got {tuple(edge_index.shape)}."
        )
    if flow == "source_to_target":
        source_index, target_index = edge_index[0], edge_index[1]
    elif flow == "target_to_source":
        source_index, target_index = edge_index[1], edge_index[0]
    else:
        raise ValueError(f"Unsupported message passing flow {flow!r}.")
    out_degree = degree(source_index, num_nodes=num_nodes, dtype=dtype)
    in_degree = degree(target_index, num_nodes=num_nodes, dtype=dtype)
    # Every entry that is read belongs to a node with degree at least one.
    # The clamp only keeps the unread entries finite.
    out_inverse_sqrt = out_degree.clamp(min=1.0).pow(-0.5)
    in_inverse_sqrt = in_degree.clamp(min=1.0).pow(-0.5)
    normalization = out_inverse_sqrt[source_index] * in_inverse_sqrt[target_index]
    if edge_weight is None:
        return normalization
    return normalization * edge_weight.to(dtype=dtype)


class _OneWayNormalizedGCNConv(GCNConv):
    """``GCNConv`` with the normalization of ``_one_way_degree_normalization``.

    The parent class runs with ``normalize=False`` and receives the coefficients as edge weights.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bias: bool,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            improved=DIRGNN_GCN_IMPROVED,
            cached=DIRGNN_GCN_CACHED,
            add_self_loops=DIRGNN_GCN_ADD_SELF_LOOPS,
            normalize=False,
            bias=bias,
            flow=DIRGNN_GCN_FLOW,
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"DirGNN GCN expects x with shape [N, D], got {tuple(x.shape)}."
            )
        normalization = _one_way_degree_normalization(
            edge_index,
            num_nodes=int(x.shape[0]),
            dtype=x.dtype,
            flow=self.flow,
            edge_weight=edge_weight,
        )
        return super().forward(
            x,
            edge_index.to(device=x.device, dtype=torch.long),
            edge_weight=normalization,
        )


def _build_gcn_dirgnn(
    hidden_channels: int,
    *,
    root_weight: bool,
) -> DirGNNConv:
    """Build a ``DirGNNConv`` around the GCN convolution."""
    resolved_hidden_channels = _positive_integer(
        "hidden_channels",
        hidden_channels,
    )
    return DirGNNConv(
        _OneWayNormalizedGCNConv(
            resolved_hidden_channels,
            resolved_hidden_channels,
            bias=DIRGNN_NEIGHBOR_BIAS,
        ),
        alpha=DIRGNN_DIRECTION_ALPHA,
        root_weight=bool(root_weight),
    )


def _build_sage_dirgnn(
    hidden_channels: int,
    *,
    root_weight: bool,
) -> DirGNNConv:
    """Build a ``DirGNNConv`` around ``SAGEConv``."""
    resolved_hidden_channels = _positive_integer(
        "hidden_channels",
        hidden_channels,
    )
    return DirGNNConv(
        SAGEConv(
            resolved_hidden_channels,
            resolved_hidden_channels,
            aggr=DIRGNN_SAGE_AGGREGATION,
            normalize=DIRGNN_SAGE_NORMALIZE,
            root_weight=DIRGNN_SAGE_ROOT_WEIGHT,
            project=DIRGNN_SAGE_PROJECT,
            bias=DIRGNN_NEIGHBOR_BIAS,
        ),
        alpha=DIRGNN_DIRECTION_ALPHA,
        root_weight=bool(root_weight),
    )


class _ConcatenatedGATDirGNNConv(DirGNNConv):
    """``DirGNNConv`` around ``GATConv`` with concatenated heads and a root weight of full hidden width."""

    def __init__(
        self,
        hidden_channels: int,
        *,
        root_weight: bool,
    ) -> None:
        resolved_hidden_channels = _positive_integer(
            "hidden_channels",
            hidden_channels,
        )
        if resolved_hidden_channels % DIRGNN_GAT_HEADS != 0:
            raise ValueError(
                "DirGNN GAT hidden_channels must be divisible by "
                f"{DIRGNN_GAT_HEADS}, got {resolved_hidden_channels}."
            )
        per_head_channels = resolved_hidden_channels // DIRGNN_GAT_HEADS
        super().__init__(
            GATConv(
                resolved_hidden_channels,
                per_head_channels,
                heads=DIRGNN_GAT_HEADS,
                concat=DIRGNN_GAT_CONCAT,
                negative_slope=DIRGNN_GAT_NEGATIVE_SLOPE,
                dropout=DIRGNN_GAT_ATTENTION_DROPOUT,
                add_self_loops=DIRGNN_GAT_ADD_SELF_LOOPS,
                edge_dim=DIRGNN_GAT_EDGE_DIM,
                bias=DIRGNN_NEIGHBOR_BIAS,
                residual=DIRGNN_GAT_RESIDUAL,
            ),
            alpha=DIRGNN_DIRECTION_ALPHA,
            root_weight=False,
        )
        self.root_weight = bool(root_weight)
        self.lin = (
            nn.Linear(
                resolved_hidden_channels,
                resolved_hidden_channels,
                bias=DIRGNN_ROOT_BIAS,
            )
            if self.root_weight
            else None
        )


def _build_gat_dirgnn(
    hidden_channels: int,
    *,
    root_weight: bool,
) -> DirGNNConv:
    """Build a ``DirGNNConv`` around ``GATConv`` with four concatenated heads."""
    return _ConcatenatedGATDirGNNConv(
        hidden_channels,
        root_weight=root_weight,
    )


def _build_component_dirgnn(
    hidden_channels: int,
    *,
    root_weight: bool,
    convolution: str,
) -> DirGNNConv:
    resolved_convolution = normalize_dirgnn_convolution(convolution)
    if resolved_convolution == DIRGNN_CONVOLUTION_GRAPHCONV:
        return _build_graphconv_dirgnn(
            hidden_channels,
            root_weight=root_weight,
        )
    if resolved_convolution == DIRGNN_CONVOLUTION_GCN:
        return _build_gcn_dirgnn(
            hidden_channels,
            root_weight=root_weight,
        )
    if resolved_convolution == DIRGNN_CONVOLUTION_SAGE:
        return _build_sage_dirgnn(
            hidden_channels,
            root_weight=root_weight,
        )
    return _build_gat_dirgnn(
        hidden_channels,
        root_weight=root_weight,
    )


class DirectedGraphConvCore(nn.Module):
    """Apply one block of message passing and a feed-forward layer.

    The block follows SMPNN (arXiv:2411.00835, Section 3.1).
    Each sublayer applies layer normalization before its operation, and SiLU and dropout after it.
    A learned scalar scales the sublayer output before the residual addition.
    The scalars start at ``residual_scale_init``.
    """

    def __init__(
        self,
        *,
        hidden_channels: int,
        message_passing: nn.Module,
        dropout: float,
        residual_scale_init: float = DEFAULT_RESIDUAL_SCALE_INIT,
    ) -> None:
        super().__init__()
        self.hidden_channels = _positive_integer("hidden_channels", hidden_channels)
        if not isinstance(message_passing, nn.Module):
            raise TypeError("message_passing must be a torch.nn.Module.")
        self.message_passing = message_passing
        self.norm1 = nn.LayerNorm(self.hidden_channels)
        self.norm2 = nn.LayerNorm(self.hidden_channels)
        self.ffn = nn.Linear(self.hidden_channels, self.hidden_channels)
        resolved_residual_scale_init = float(residual_scale_init)
        if not math.isfinite(resolved_residual_scale_init):
            raise ValueError("residual_scale_init must be a finite float.")
        self.alpha1 = nn.Parameter(torch.tensor(resolved_residual_scale_init))
        self.alpha2 = nn.Parameter(torch.tensor(resolved_residual_scale_init))
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        hidden: Tensor,
        *message_args: object,
    ) -> Tensor:
        if hidden.ndim != 2:
            raise ValueError(
                "DirectedGraphConvCore expects hidden with shape [N, D], "
                f"got {tuple(hidden.shape)}."
            )
        if int(hidden.shape[-1]) != self.hidden_channels:
            raise ValueError(
                "DirectedGraphConvCore hidden width mismatch: "
                f"expected {self.hidden_channels}, got {int(hidden.shape[-1])}."
            )
        normalized = self.norm1(hidden)
        update = self.message_passing(normalized, *message_args)
        if tuple(update.shape) != tuple(hidden.shape):
            raise ValueError(
                "DirectedGraphConvCore update shape mismatch: "
                f"expected {tuple(hidden.shape)}, got {tuple(update.shape)}."
            )
        message_passing = hidden + self.alpha1 * self.dropout(F.silu(update))
        feed_forward_input = self.norm2(message_passing)
        return message_passing + self.alpha2 * self.dropout(
            F.silu(self.ffn(feed_forward_input))
        )


class DirGNNLineGraphClassifier(_ComponentEvaluationContextEdgeBudget, nn.Module):
    """Score circuit edges with DirGNN on the line graph."""

    def __init__(
        self,
        input_dim: int,
        config: DirGNNConfig | None = None,
    ) -> None:
        super().__init__()
        self._initialize_evaluation_context_edge_budget()
        self.input_dim = _positive_integer("input_dim", input_dim)
        self.config = config or DirGNNConfig()
        self.input_projection = nn.Linear(self.input_dim, self.config.hidden_channels)
        self.layers = nn.ModuleList(
            [
                DirectedGraphConvCore(
                    hidden_channels=self.config.hidden_channels,
                    message_passing=_build_component_dirgnn(
                        self.config.hidden_channels,
                        root_weight=True,
                        convolution=self.config.convolution,
                    ),
                    dropout=self.config.dropout,
                    residual_scale_init=self.config.residual_scale_init,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.config.hidden_channels)
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=self.config.hidden_channels,
            out_channels=self.config.out_channels,
        )
        self.component_edge_readout = IdentityComponentEdgeReadout(
            self.config.hidden_channels
        )

    @property
    def position_pool(self) -> DeepSetsPool:
        return self.component_edge_pipeline.position_pool

    @property
    def support_pool(self) -> DeepSetsPool:
        return self.component_edge_pipeline.support_pool

    def _encode_graph_slice(
        self,
        node_features: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        model_device = self.prompt_pool_device()
        node_features = node_features.to(device=model_device)
        edge_index = edge_index.to(device=model_device)
        hidden = F.silu(self.input_projection(node_features))
        for layer in self.layers:
            hidden = layer(hidden, edge_index)
        hidden = self.final_norm(hidden)
        return hidden, []

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden_states, edge_losses = self._encode_graph_slice(node_features, edge_index)
        component_edge_hidden = self.component_edge_readout(hidden_states)
        logits = self.component_edge_pipeline.score_singleton_prompt(
            component_edge_hidden
        )
        return logits, edge_losses

    def _encode_graph_context_batch(
        self,
        context_features: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        if context_features.ndim != 3:
            raise ValueError(
                "Expected context_features with shape [C, N, F], "
                f"got {tuple(context_features.shape)}."
            )
        num_contexts, num_nodes, input_dim = map(int, context_features.shape)
        model_device = self.prompt_pool_device()
        if num_contexts == 0:
            return (
                context_features.new_zeros(
                    (0, num_nodes, int(self.config.hidden_channels)),
                    device=model_device,
                ),
                [],
            )
        context_features = context_features.to(device=model_device)
        base_edge_count = int(edge_index.shape[1])
        chunk_size = _context_chunk_size(
            num_contexts,
            edge_counts=(base_edge_count,),
            max_context_edges_per_batch=self._context_edge_budget_for_encoding(),
        )
        hidden_chunks: list[Tensor] = []
        for start in range(0, num_contexts, chunk_size):
            end = min(start + chunk_size, num_contexts)
            chunk_contexts = int(end - start)
            flat_features = context_features[start:end].reshape(
                chunk_contexts * num_nodes,
                input_dim,
            )
            batched_edge_index = repeat_edge_index_for_disconnected_contexts(
                edge_index,
                num_nodes_per_context=num_nodes,
                num_contexts=chunk_contexts,
                device=model_device,
            )
            hidden, _ = self._encode_graph_slice(flat_features, batched_edge_index)
            hidden_chunks.append(
                hidden.reshape(chunk_contexts, num_nodes, int(hidden.shape[-1]))
            )
        return torch.cat(hidden_chunks, dim=0), []

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self.component_edge_pipeline.prompt_pool_reducer()

    def prompt_pool_device(self) -> torch.device:
        return next(self.parameters()).device

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: Tensor,
        graph_connectivity: str | None = None,
    ) -> int:
        del graph_connectivity
        resolved_contexts = int(num_contexts)
        if resolved_contexts <= 0:
            return 1
        if self._evaluation_context_edge_budget_is_active():
            assert self._evaluation_max_context_edges_per_batch is not None
            message_edges = int(edge_index.shape[1])
            chunk_size = _context_chunk_size(
                resolved_contexts,
                edge_counts=(message_edges,),
                max_context_edges_per_batch=(
                    self._evaluation_max_context_edges_per_batch
                ),
            )
            return chunk_size
        del num_nodes
        # A limit of zero keeps all contexts in one batch during training and evaluation.
        return _context_chunk_size(
            resolved_contexts,
            edge_counts=(int(edge_index.shape[1]),),
            max_context_edges_per_batch=int(self.config.max_context_edges_per_batch),
        )

    def encode_prompt_pool_context_batch(
        self,
        context_features: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden, auxiliary_outputs = self._encode_graph_context_batch(
            context_features,
            edge_index,
        )
        return self.component_edge_readout(hidden), auxiliary_outputs

    def score_prompt_pool_hidden(self, pooled_hidden: Tensor) -> Tensor:
        return self.component_edge_pipeline.score(pooled_hidden)


class ComponentGraphDirGNNClassifier(
    ComponentGraphEdgeReadout, DirGNNLineGraphClassifier
):
    """Score circuit edges with DirGNN on the component graph.

    An MLP on the concatenated source and target node states gives the state of each edge.
    """

    def __init__(
        self,
        input_dim: int,
        config: DirGNNConfig | None = None,
        *,
        edge_skip_channels: int = 0,
    ) -> None:
        super().__init__(input_dim, config)
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=self.config.hidden_channels,
            out_channels=self.config.out_channels,
            edge_skip_channels=edge_skip_channels,
        )
        self.component_edge_readout = OrderedEndpointMLP(
            self.config.hidden_channels,
            dropout=self.config.dropout,
        )

    def encode_component_node_states(
        self,
        context_features: Tensor,
        *,
        message_edge_index: Tensor,
        graph_connectivity: str | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        del graph_connectivity
        return self._encode_graph_context_batch(context_features, message_edge_index)
