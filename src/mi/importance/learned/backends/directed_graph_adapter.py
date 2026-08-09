"""Directed message passing over PyG convolutions, with one shared root update.

Every arm wraps a ``DirGNNConv`` over a stock PyG convolution, which
aggregates each node's in-neighbours and out-neighbours separately.
The branches run with their own root and self-loop terms suppressed so that
one root update applies per block rather than one per branch.

The GCN arm needs its normalization replaced; see
:func:`_one_way_degree_normalization`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index as _integer_index

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import DirGNNConv, GATConv, GCNConv, GraphConv, SAGEConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import degree

from mi.data.line_graph_feature_bank import DensePromptPool
from mi.graphs.structural_heterograph import (
    NUM_STRUCTURAL_HETEROGRAPH_NODE_TYPES,
    StructuralHeterograph,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    IdentityComponentEdgeReadout,
    IndexedComponentEdgeReadout,
    OrderedEndpointMLP,
)
from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer
from mi.utils.memory_profile import profile_mark, profiled_stage


_DEFAULT_EVAL_CONTEXT_EDGES_PER_BATCH = 1_000_000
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
DIRGNN_GCN_NORMALIZATION = "source_outdegree_target_indegree_symmetric_per_directed_branch"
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

# Initialization of the SMPNN learnable residual scalars ``alpha1``/``alpha2``
# (arXiv:2411.00835 Section 3.1). The paper uses 1e-6, which starts a very deep
# stack near the identity. The stacks here are 2 to 6 layers over small circuit
# graphs, where 1e-6 would leave message passing all but inactive for the whole
# of a short training run, so this follows LayerScale's larger initialization.
DEFAULT_RESIDUAL_SCALE_INIT = 0.1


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


def normalize_dirgnn_convolution(value: object) -> str:
    """Return a supported convolution name, rejecting anything but a plain string."""
    if type(value) is not str:
        raise TypeError("DirGNN convolution must be a literal string.")
    resolved = value.strip().lower()
    if resolved not in DIRGNN_CONVOLUTION_CHOICES:
        raise ValueError(
            f"Unsupported DirGNN convolution {value!r}; "
            f"expected one of {list(DIRGNN_CONVOLUTION_CHOICES)}."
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


def _repeat_edge_index_for_disconnected_contexts(
    edge_index: Tensor,
    *,
    num_nodes_per_context: int,
    num_contexts: int,
    device: torch.device,
) -> Tensor:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            "Expected edge_index with shape [2, E], "
            f"got {tuple(edge_index.shape)}."
        )
    base_edges = int(edge_index.shape[1])
    if base_edges == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    resolved_nodes = int(num_nodes_per_context)
    if resolved_nodes <= 0:
        raise ValueError("num_nodes_per_context must be positive when edges are present.")
    resolved_contexts = int(num_contexts)
    offsets = (
        torch.arange(resolved_contexts, device=device, dtype=torch.long)
        .repeat_interleave(base_edges)
        .mul_(resolved_nodes)
    )
    repeated = edge_index.to(device=device, dtype=torch.long).repeat(1, resolved_contexts)
    return repeated + offsets.unsqueeze(0)


class _ComponentEvaluationContextEdgeBudget:
    """Non-serialized evaluation batching control shared by component DirGNNs."""

    _evaluation_max_context_edges_per_batch: int | None
    _last_evaluation_context_batch_diagnostics: dict[str, int] | None

    def _initialize_evaluation_context_edge_budget(self) -> None:
        self._evaluation_max_context_edges_per_batch = None
        self._last_evaluation_context_batch_diagnostics = None

    def configure_evaluation_context_edge_budget(
        self,
        max_context_edges_per_batch: int,
    ) -> None:
        """Set a positive runtime-only budget for eval-mode no-grad execution."""
        self._evaluation_max_context_edges_per_batch = _coerce_positive_int(
            "evaluation max_context_edges_per_batch",
            max_context_edges_per_batch,
        )
        self._last_evaluation_context_batch_diagnostics = None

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

    def _record_evaluation_context_batch_plan(
        self,
        *,
        num_contexts: int,
        budgeted_edges_per_context: int,
        contexts_per_batch: int,
    ) -> None:
        if not self._evaluation_context_edge_budget_is_active():
            self._last_evaluation_context_batch_diagnostics = None
            return
        assert self._evaluation_max_context_edges_per_batch is not None
        resolved_contexts = max(0, int(num_contexts))
        resolved_edges = max(0, int(budgeted_edges_per_context))
        resolved_batch = max(1, min(max(resolved_contexts, 1), int(contexts_per_batch)))
        self._last_evaluation_context_batch_diagnostics = {
            "evaluation_max_context_edges_per_batch_requested": int(
                self._evaluation_max_context_edges_per_batch
            ),
            "evaluation_max_context_edges_per_batch_effective": int(
                self._evaluation_max_context_edges_per_batch
            ),
            "evaluation_context_count": resolved_contexts,
            "evaluation_budgeted_edges_per_context": resolved_edges,
            "evaluation_contexts_per_graph_batch": resolved_batch,
            "evaluation_graph_batch_count": (
                math.ceil(resolved_contexts / resolved_batch)
                if resolved_contexts > 0
                else 0
            ),
            "evaluation_budgeted_edges_per_full_graph_batch": (
                resolved_edges * resolved_batch
            ),
        }

    def record_evaluation_context_batch_execution(
        self,
        *,
        contexts_per_batch: int,
    ) -> None:
        """Record the realized outer stream batch after all execution limits."""
        diagnostics = self._last_evaluation_context_batch_diagnostics
        if diagnostics is None or not self._evaluation_context_edge_budget_is_active():
            return
        resolved_contexts = int(diagnostics["evaluation_context_count"])
        resolved_edges = int(diagnostics["evaluation_budgeted_edges_per_context"])
        resolved_batch = max(1, min(max(resolved_contexts, 1), int(contexts_per_batch)))
        diagnostics["evaluation_contexts_per_graph_batch"] = resolved_batch
        diagnostics["evaluation_graph_batch_count"] = (
            math.ceil(resolved_contexts / resolved_batch)
            if resolved_contexts > 0
            else 0
        )
        diagnostics["evaluation_budgeted_edges_per_full_graph_batch"] = (
            resolved_edges * resolved_batch
        )

    def evaluation_context_batch_diagnostics(self) -> dict[str, int]:
        """Return the latest active evaluation batching plan, if any."""
        if self._last_evaluation_context_batch_diagnostics is None:
            return {}
        return dict(self._last_evaluation_context_batch_diagnostics)


@dataclass(frozen=True)
class DirGNNConfig:
    """Hyperparameters for the shared directed component graph learner."""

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
    """PyG ``GraphConv`` with its own root update suppressed.

    The surrounding DirGNN operator applies one shared root update, so a second
    one inside each branch would double-count.
    ``GraphConv`` already skips its root update on a bipartite input whose
    target-side features are ``None``, which is the form used here; neighbour
    aggregation and projection stay upstream's.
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
        """Reset active neighbor parameters without recreating a root path."""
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
                "DirGNN GraphConv expects x with shape [N, D], "
                f"got {tuple(x.shape)}."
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
    resolved_hidden_channels = _coerce_positive_int(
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
    """Return per-edge GCN coefficients that survive a one-way relation.

    PyG's ``gcn_norm`` reads both endpoint degrees from a single scatter over
    the aggregation index.
    That recovers the symmetric coefficient only on an undirected graph, where
    a node's in-degree and out-degree agree.
    The component-edge incidence relations run one way between disjoint node
    sets: original nodes write to edge nodes, edge nodes read from original
    nodes.
    Every source node therefore has aggregation-side degree zero, PyG maps the
    resulting infinity to zero, and every neighbour message comes out exactly
    zero.

    Taking each degree from the side it is used on -- the source's out-degree
    and the target's in-degree over the same relation -- is well defined on
    one-way and bipartite relations, and collapses to the standard coefficient
    when the two degrees agree.

    Degrees count incident edges rather than summing ``edge_weight``: a signed
    weighted degree can be zero or negative, which has no real inverse square
    root.
    ``edge_weight`` multiplies the coefficient afterwards, so the return value
    is a normalization only when no weights are supplied.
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
        raise ValueError(f"Unsupported message-passing flow {flow!r}.")
    out_degree = degree(source_index, num_nodes=num_nodes, dtype=dtype)
    in_degree = degree(target_index, num_nodes=num_nodes, dtype=dtype)
    # A node only indexes the factor for the side it appears on, so every entry
    # read already has degree at least one. The clamp keeps the unread
    # entries finite rather than changing any coefficient.
    out_inverse_sqrt = out_degree.clamp(min=1.0).pow(-0.5)
    in_inverse_sqrt = in_degree.clamp(min=1.0).pow(-0.5)
    normalization = out_inverse_sqrt[source_index] * in_inverse_sqrt[target_index]
    if edge_weight is None:
        return normalization
    return normalization * edge_weight.to(dtype=dtype)


class _OneWayNormalizedGCNConv(GCNConv):
    """PyG ``GCNConv`` with :func:`_one_way_degree_normalization` substituted in.

    The parent runs with ``normalize=False`` and receives the coefficient as an
    edge weight, so the linear map, message construction, and aggregation stay
    upstream's; only the coefficient changes.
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
                "DirGNN GCN expects x with shape [N, D], "
                f"got {tuple(x.shape)}."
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
    """Build directed PyG GCN branches with one external shared root."""
    resolved_hidden_channels = _coerce_positive_int(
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
    """Build directed PyG GraphSAGE branches with one shared outer root."""
    resolved_hidden_channels = _coerce_positive_int(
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
    """DirGNN over official concatenated GAT heads with one full-width root."""

    def __init__(
        self,
        hidden_channels: int,
        *,
        root_weight: bool,
    ) -> None:
        resolved_hidden_channels = _coerce_positive_int(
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
    """Build directed PyG GAT branches with fixed concatenated heads."""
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


class WeightedDirGNNConv(DirGNNConv):
    """PyG ``DirGNNConv(GraphConv)`` extended only with scalar edge weights."""

    def __init__(self, hidden_channels: int) -> None:
        resolved_hidden_channels = _coerce_positive_int(
            "hidden_channels",
            hidden_channels,
        )
        super().__init__(
            _RootlessGraphConv(
                resolved_hidden_channels,
                resolved_hidden_channels,
                aggr=DIRGNN_AGGREGATION,
                bias=DIRGNN_NEIGHBOR_BIAS,
            ),
            alpha=DIRGNN_DIRECTION_ALPHA,
            root_weight=True,
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
    ) -> Tensor:
        if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
            raise ValueError(
                "Weighted DirGNN expects edge_index with shape [2, E], "
                f"got {tuple(edge_index.shape)}."
            )
        if edge_weight.ndim != 1 or int(edge_weight.shape[0]) != int(
            edge_index.shape[1]
        ):
            raise ValueError(
                "Weighted DirGNN expects edge_weight with shape [E], "
                f"got {tuple(edge_weight.shape)} for edge_index "
                f"{tuple(edge_index.shape)}."
            )
        resolved_edge_index = edge_index.to(device=x.device, dtype=torch.long)
        resolved_edge_weight = edge_weight.to(device=x.device, dtype=x.dtype)
        incoming = self.conv_in(
            x,
            resolved_edge_index,
            edge_weight=resolved_edge_weight,
        )
        outgoing = self.conv_out(
            x,
            resolved_edge_index.flip([0]),
            edge_weight=resolved_edge_weight,
        )
        out = self.alpha * outgoing + (1.0 - self.alpha) * incoming
        if self.root_weight:
            out = out + self.lin(x)
        return out


class RelationAwareDirGNNConv(nn.Module):
    """Sum relation-specific PyG DirGNN neighbors with one shared root."""

    def __init__(
        self,
        hidden_channels: int,
        *,
        num_relations: int,
        convolution: str = DIRGNN_CONVOLUTION_GRAPHCONV,
    ) -> None:
        super().__init__()
        self.hidden_channels = _coerce_positive_int(
            "hidden_channels",
            hidden_channels,
        )
        self.num_relations = _coerce_positive_int("num_relations", num_relations)
        self.convolution = normalize_dirgnn_convolution(convolution)
        self.relation_convs = nn.ModuleList(
            _build_component_dirgnn(
                self.hidden_channels,
                root_weight=False,
                convolution=self.convolution,
            )
            for _ in range(self.num_relations)
        )
        self.root_linear = nn.Linear(
            self.hidden_channels,
            self.hidden_channels,
            bias=DIRGNN_ROOT_BIAS,
        )

    def forward(
        self,
        hidden: Tensor,
        relation_edge_indices: Sequence[Tensor],
    ) -> Tensor:
        if len(relation_edge_indices) != self.num_relations:
            raise ValueError(
                "Relation-aware DirGNN received the wrong relation count: "
                f"expected {self.num_relations}, got {len(relation_edge_indices)}."
            )
        update = self.root_linear(hidden)
        for relation_conv, edge_index in zip(
            self.relation_convs,
            relation_edge_indices,
            strict=True,
        ):
            if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
                raise ValueError(
                    "Relation-aware DirGNN expects each edge index to have shape "
                    f"[2, E], got {tuple(edge_index.shape)}."
                )
            update = update + relation_conv(hidden, edge_index)
        return update


class DirectedGraphConvCore(nn.Module):
    """Pre-LN dual-residual SMPNN block around an official DirGNN operator.

    The block scaffolding follows the Scalable Message Passing Neural Network
    of arXiv:2411.00835 Section 3.1: two Pre-LayerNorm sublayers (message
    passing then a square feed-forward), each with a SiLU activation, a
    learnable per-sublayer residual scalar (``alpha1``/``alpha2``), and a
    residual connection that carries the sublayer input un-normalized.

    The message-passing sublayer is a PyG ``DirGNNConv`` over the convolution
    ``DirGNNConfig`` selects: GraphConv aggregates additively, GCN symmetrically
    normalizes, GraphSAGE averages, and GAT concatenates four fixed attention
    heads.
    Each neighbour branch suppresses its own root or self-loop contribution,
    leaving the adapter's single shared root as the only one.
    Each sublayer normalizes its input and leaves the residual path
    un-normalized, so aggregation sees ``norm1(hidden)`` while the residual
    carries ``hidden``.

    Two details depart from the paper.
    The residual scalars start at 0.1 rather than 1e-6, for the reason given at
    ``DEFAULT_RESIDUAL_SCALE_INIT``.
    Each sublayer also applies dropout after its SiLU, which the paper's block
    has none of; it is kept as a hyperparameter search axis.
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
        self.hidden_channels = _coerce_positive_int("hidden_channels", hidden_channels)
        if not isinstance(message_passing, nn.Module):
            raise TypeError("message_passing must be a torch.nn.Module.")
        self.message_passing = message_passing
        # SMPNN scaffolding: pre-norms, a single square feed-forward, and the
        # learnable per-sublayer residual scalars.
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
        # Message-passing sublayer: apply the directed operator to pre-normalized
        # features, then SiLU, residual scaling, and the residual connection.
        normalized = self.norm1(hidden)
        update = self.message_passing(normalized, *message_args)
        if tuple(update.shape) != tuple(hidden.shape):
            raise ValueError(
                "DirectedGraphConvCore update shape mismatch: "
                f"expected {tuple(hidden.shape)}, got {tuple(update.shape)}."
            )
        message_passing = hidden + self.alpha1 * self.dropout(F.silu(update))
        # Feed-forward sublayer: pre-norm, square feed-forward, SiLU, residual.
        feed_forward_input = self.norm2(message_passing)
        return message_passing + self.alpha2 * self.dropout(
            F.silu(self.ffn(feed_forward_input))
        )


class DirGNNLineGraphClassifier(_ComponentEvaluationContextEdgeBudget, nn.Module):
    """Directed component graph learner for directed line-digraph nodes."""

    def __init__(
        self,
        input_dim: int,
        config: DirGNNConfig | None = None,
    ) -> None:
        super().__init__()
        self._initialize_evaluation_context_edge_budget()
        self.input_dim = _coerce_positive_int("input_dim", input_dim)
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
        # Final normalization of the Pre-LN residual stream before pooling and
        # readout, so the heads never consume un-normalized activations.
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

    @property
    def output_head(self) -> nn.Linear:
        return self.component_edge_pipeline.classifier

    def _encode_graph_slice(
        self,
        node_features: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        model_device = self.prompt_pool_device()
        node_features = node_features.to(device=model_device)
        edge_index = edge_index.to(device=model_device)
        profile_mark(
            "dirgnn line graph slice input",
            node_features,
            edge_index,
            num_nodes=int(node_features.shape[0]),
            num_edges=int(edge_index.shape[1]),
            input_dim=int(node_features.shape[-1]),
        )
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
            batched_edge_index = _repeat_edge_index_for_disconnected_contexts(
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

    def prompt_pool_must_preserve_full_context_batch(self) -> bool:
        return False

    def _eval_context_chunk_size(
        self,
        *,
        num_contexts: int,
        edge_index: Tensor,
    ) -> int:
        edge_budget = int(self.config.max_context_edges_per_batch)
        if edge_budget <= 0:
            edge_budget = _DEFAULT_EVAL_CONTEXT_EDGES_PER_BATCH
        return _context_chunk_size(
            int(num_contexts),
            edge_counts=(int(edge_index.shape[1]),),
            max_context_edges_per_batch=edge_budget,
        )

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: Tensor,
    ) -> int:
        resolved_contexts = int(num_contexts)
        if resolved_contexts <= 0:
            self._last_evaluation_context_batch_diagnostics = None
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
            self._record_evaluation_context_batch_plan(
                num_contexts=resolved_contexts,
                budgeted_edges_per_context=message_edges,
                contexts_per_batch=chunk_size,
            )
            return chunk_size
        self._last_evaluation_context_batch_diagnostics = None
        if self.training and torch.is_grad_enabled():
            return _context_chunk_size(
                resolved_contexts,
                edge_counts=(int(edge_index.shape[1]),),
                max_context_edges_per_batch=self.config.max_context_edges_per_batch,
            )
        del num_nodes
        return max(
            1,
            self._eval_context_chunk_size(
                num_contexts=resolved_contexts,
                edge_index=edge_index,
            ),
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

    def _forward_prompt_pool_4d_streamed(
        self,
        *,
        dense: Tensor,
        edge_index: Tensor,
        position_mask: Tensor,
        reduce: str,
    ) -> tuple[Tensor, list[Tensor]]:
        batch_size, num_positions, num_nodes, _ = map(int, dense.shape)
        valid_contexts = int(position_mask.to(dtype=torch.bool).sum().item())
        chunk_size = self.prompt_pool_context_chunk_size(
            num_contexts=valid_contexts,
            num_nodes=num_nodes,
            edge_index=edge_index,
        )
        self.record_evaluation_context_batch_execution(
            contexts_per_batch=chunk_size,
        )
        return self.prompt_pool_reducer().stream_4d_contexts(
            dense,
            position_mask=position_mask,
            encode_contexts=lambda chunk: self.encode_prompt_pool_context_batch(
                chunk,
                edge_index,
            ),
            chunk_size=chunk_size,
            target_device=self.prompt_pool_device(),
            reduce=reduce,
            stage_prefix="dirgnn prompt_pool streamed",
            plan_fields={
                "line_edges": int(edge_index.shape[1]),
                "batch_size": batch_size,
                "num_positions": num_positions,
                "training": bool(self.training and torch.is_grad_enabled()),
                **self.evaluation_context_batch_diagnostics(),
            },
        )

    def forward_prompt_pool(
        self,
        prompt_pool: DensePromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        dense = prompt_pool.dense_features
        edge_index = prompt_pool.line_graph.edge_index
        aggregated_edge_losses: list[Tensor] = []
        if dense.ndim == 3:
            chunk_size = self.prompt_pool_context_chunk_size(
                num_contexts=int(dense.shape[0]),
                num_nodes=int(dense.shape[1]),
                edge_index=edge_index,
            )
            self.record_evaluation_context_batch_execution(
                contexts_per_batch=chunk_size,
            )
            hidden_states, aggregated_edge_losses = self.encode_prompt_pool_context_batch(
                dense,
                edge_index,
            )
            pooled_hidden = self.prompt_pool_reducer().pool_graph_slice_states(
                hidden_states,
                position_mask=None,
                reduce=reduce,
            )
        elif dense.ndim == 4:
            pooled_hidden, aggregated_edge_losses = self._forward_prompt_pool_4d_streamed(
                dense=dense,
                edge_index=edge_index,
                position_mask=prompt_pool.position_mask,
                reduce=reduce,
            )
        else:
            raise ValueError(
                "Expected DensePromptPool.dense_features with shape [B, N, F] or [B, P, N, F], "
                f"got {tuple(dense.shape)}."
            )
        with profiled_stage(
            "dirgnn prompt_pool output head",
            pooled_hidden,
            fields={
                "num_nodes": int(pooled_hidden.shape[0]),
                "hidden_dim": int(pooled_hidden.shape[-1]),
            },
        ):
            logits = self.component_edge_pipeline.score(pooled_hidden)
        return logits, aggregated_edge_losses


class ComponentGraphDirGNNClassifier(DirGNNLineGraphClassifier):
    """DirGNN over original component nodes with late ordered edge readout."""

    def __init__(
        self,
        input_dim: int,
        config: DirGNNConfig | None = None,
    ) -> None:
        super().__init__(input_dim, config)
        self.component_edge_readout = OrderedEndpointMLP(
            self.config.hidden_channels,
            dropout=self.config.dropout,
        )

    @staticmethod
    def _ordered_endpoint_states(
        hidden: Tensor,
        component_edge_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if hidden.ndim < 2:
            raise ValueError(
                "Component-graph hidden states must have shape "
                "[..., component_nodes, hidden_channels]."
            )
        if (
            component_edge_index.ndim != 2
            or int(component_edge_index.shape[0]) != 2
        ):
            raise ValueError(
                "component_edge_index must have shape [2, component_edges], got "
                f"{tuple(component_edge_index.shape)}."
            )
        indices = component_edge_index.to(
            device=hidden.device,
            dtype=torch.long,
        )
        return (
            hidden.index_select(-2, indices[0]),
            hidden.index_select(-2, indices[1]),
        )

    def _read_component_edges(
        self,
        hidden: Tensor,
        component_edge_index: Tensor,
    ) -> Tensor:
        source, destination = self._ordered_endpoint_states(
            hidden,
            component_edge_index,
        )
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
        component_edge_hidden = self._read_component_edges(
            hidden,
            component_edge_index,
        )
        return (
            self.component_edge_pipeline.score_singleton_prompt(
                component_edge_hidden
            ),
            auxiliary_outputs,
        )

    def encode_component_prompt_pool_context_batch(
        self,
        context_features: Tensor,
        *,
        message_edge_index: Tensor,
        component_edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden, auxiliary_outputs = self._encode_graph_context_batch(
            context_features,
            message_edge_index,
        )
        return (
            self._read_component_edges(hidden, component_edge_index),
            auxiliary_outputs,
        )

    def forward_prompt_pool(
        self,
        prompt_pool: DensePromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        del prompt_pool, reduce
        raise TypeError(
            "ComponentGraphDirGNNClassifier consumes aligned component-node "
            "contexts through FeatureAttentionComponentGraphClassifier."
        )


class StructuralHeterographDirGNNClassifier(
    _ComponentEvaluationContextEdgeBudget,
    nn.Module,
):
    """Relation-aware DirGNN learner for component-edge incidence graphs."""

    def __init__(
        self,
        input_dim: int,
        config: DirGNNConfig | None = None,
        *,
        num_relations: int = 3,
        use_node_type_embedding: bool = False,
    ) -> None:
        super().__init__()
        self._initialize_evaluation_context_edge_budget()
        self.input_dim = _coerce_positive_int("input_dim", input_dim)
        self.config = config or DirGNNConfig()
        self.num_relations = _coerce_positive_int("num_relations", num_relations)
        self.use_node_type_embedding = bool(use_node_type_embedding)
        self.node_type_embedding = (
            nn.Embedding(NUM_STRUCTURAL_HETEROGRAPH_NODE_TYPES, self.input_dim)
            if self.use_node_type_embedding
            else None
        )
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.input_projection = nn.Linear(self.input_dim, self.config.hidden_channels)
        self.layers = nn.ModuleList(
            [
                DirectedGraphConvCore(
                    hidden_channels=self.config.hidden_channels,
                    message_passing=RelationAwareDirGNNConv(
                        self.config.hidden_channels,
                        num_relations=self.num_relations,
                        convolution=self.config.convolution,
                    ),
                    dropout=self.config.dropout,
                    residual_scale_init=self.config.residual_scale_init,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        # Final normalization of the Pre-LN residual stream, shared across the
        # single-slice and context-batch encode paths, applied before readout.
        self.final_norm = nn.LayerNorm(self.config.hidden_channels)
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=self.config.hidden_channels,
            out_channels=self.config.out_channels,
        )
        self.component_edge_readout = IndexedComponentEdgeReadout(
            self.config.hidden_channels
        )

    @property
    def position_pool(self) -> DeepSetsPool:
        return self.component_edge_pipeline.position_pool

    @property
    def support_pool(self) -> DeepSetsPool:
        return self.component_edge_pipeline.support_pool

    @property
    def output_head(self) -> nn.Linear:
        return self.component_edge_pipeline.classifier

    def _relation_edge_indices(
        self,
        structural_graph: StructuralHeterograph,
        *,
        device: torch.device,
    ) -> tuple[Tensor, ...]:
        relation_edge_indices = structural_graph.relation_edge_indices
        if len(relation_edge_indices) != self.num_relations:
            raise ValueError(
                "Structural DirGNN received the wrong canonical relation count: "
                f"expected {self.num_relations}, got {len(relation_edge_indices)}."
            )
        return tuple(
            edge_index.to(device=device)
            for edge_index in relation_edge_indices
        )

    def _initialize_graph_slice(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        total_nodes = int(structural_graph.num_nodes)
        initialized = torch.zeros(
            (total_nodes, self.input_dim),
            dtype=node_features.dtype,
            device=node_features.device,
        )
        initialized[structural_graph.original_node_indices.to(device=node_features.device)] = (
            node_features
        )
        initialized[structural_graph.edge_node_indices.to(device=node_features.device)] = (
            edge_features
        )
        if self.node_type_embedding is not None:
            type_ids = structural_graph.node_type_ids.to(device=node_features.device)
            initialized = initialized + self.node_type_embedding(type_ids)
        return self.input_norm(initialized)

    def _initialize_graph_context_batch(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        if node_features.ndim != 3 or edge_features.ndim != 3:
            raise ValueError(
                "Expected component-edge incidence context features with shapes [C, N_original, D] "
                f"and [C, N_edge, D], got {tuple(node_features.shape)} and "
                f"{tuple(edge_features.shape)}."
            )
        if int(node_features.shape[0]) != int(edge_features.shape[0]):
            raise ValueError(
                "Component-edge incidence node and edge context batches must share context count, "
                f"got {tuple(node_features.shape)} and {tuple(edge_features.shape)}."
            )
        num_contexts = int(node_features.shape[0])
        total_nodes = int(structural_graph.num_nodes)
        initialized = torch.zeros(
            (num_contexts, total_nodes, self.input_dim),
            dtype=node_features.dtype,
            device=node_features.device,
        )
        original_indices = structural_graph.original_node_indices.to(device=node_features.device)
        edge_indices = structural_graph.edge_node_indices.to(device=node_features.device)
        initialized[:, original_indices] = node_features
        initialized[:, edge_indices] = edge_features
        if self.node_type_embedding is not None:
            type_ids = structural_graph.node_type_ids.to(device=node_features.device)
            initialized = initialized + self.node_type_embedding(type_ids).unsqueeze(0)
        return self.input_norm(initialized)

    def _encode_structural_graph_slice(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        model_device = self.prompt_pool_device()
        node_features = node_features.to(device=model_device)
        edge_features = edge_features.to(device=model_device)
        graph_slice = self._initialize_graph_slice(
            structural_graph,
            node_features,
            edge_features,
        )
        relation_edge_indices = self._relation_edge_indices(
            structural_graph,
            device=graph_slice.device,
        )
        hidden = F.silu(self.input_projection(graph_slice))
        for layer in self.layers:
            hidden = layer(hidden, relation_edge_indices)
        hidden = self.final_norm(hidden)
        return hidden, []

    def _encode_structural_graph_context_batch(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        model_device = self.prompt_pool_device()
        node_features = node_features.to(device=model_device)
        edge_features = edge_features.to(device=model_device)
        if node_features.ndim != 3 or edge_features.ndim != 3:
            raise ValueError(
                "Expected component-edge incidence context features with shapes [C, N_original, D] "
                f"and [C, N_edge, D], got {tuple(node_features.shape)} and "
                f"{tuple(edge_features.shape)}."
            )
        num_contexts = int(node_features.shape[0])
        total_nodes = int(structural_graph.num_nodes)
        if num_contexts == 0:
            return (
                node_features.new_zeros(
                    (0, total_nodes, int(self.config.hidden_channels)),
                    device=model_device,
                ),
                [],
            )
        relation_edge_indices_base = self._relation_edge_indices(
            structural_graph,
            device=model_device,
        )
        effective_message_edge_count = 2 * sum(
            int(edge_index.shape[1]) for edge_index in relation_edge_indices_base
        )
        chunk_size = _context_chunk_size(
            num_contexts,
            edge_counts=(effective_message_edge_count,),
            max_context_edges_per_batch=self._context_edge_budget_for_encoding(),
        )
        hidden_chunks: list[Tensor] = []
        for start in range(0, num_contexts, chunk_size):
            end = min(start + chunk_size, num_contexts)
            chunk_contexts = int(end - start)
            graph_contexts = self._initialize_graph_context_batch(
                structural_graph,
                node_features[start:end],
                edge_features[start:end],
            )
            flat_graph = graph_contexts.reshape(chunk_contexts * total_nodes, self.input_dim)
            relation_edge_indices = tuple(
                _repeat_edge_index_for_disconnected_contexts(
                    relation_edge_index,
                    num_nodes_per_context=total_nodes,
                    num_contexts=chunk_contexts,
                    device=model_device,
                )
                for relation_edge_index in relation_edge_indices_base
            )
            hidden = F.silu(self.input_projection(flat_graph))
            for layer in self.layers:
                hidden = layer(hidden, relation_edge_indices)
            hidden = self.final_norm(hidden)
            hidden_chunks.append(
                hidden.reshape(chunk_contexts, total_nodes, int(hidden.shape[-1]))
            )
        return torch.cat(hidden_chunks, dim=0), []

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self.component_edge_pipeline.prompt_pool_reducer()

    def prompt_pool_device(self) -> torch.device:
        return next(self.parameters()).device

    def prompt_pool_must_preserve_full_context_batch(self) -> bool:
        return False

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        structural_graph: StructuralHeterograph,
    ) -> int:
        resolved_contexts = int(num_contexts)
        if resolved_contexts <= 0:
            self._last_evaluation_context_batch_diagnostics = None
            return 1
        effective_message_edge_count = 2 * int(structural_graph.edge_index.shape[1])
        if self._evaluation_context_edge_budget_is_active():
            assert self._evaluation_max_context_edges_per_batch is not None
            chunk_size = _context_chunk_size(
                resolved_contexts,
                edge_counts=(effective_message_edge_count,),
                max_context_edges_per_batch=(
                    self._evaluation_max_context_edges_per_batch
                ),
            )
            self._record_evaluation_context_batch_plan(
                num_contexts=resolved_contexts,
                budgeted_edges_per_context=effective_message_edge_count,
                contexts_per_batch=chunk_size,
            )
            return chunk_size
        self._last_evaluation_context_batch_diagnostics = None
        edge_budget = (
            int(self.config.max_context_edges_per_batch)
            if self.training and torch.is_grad_enabled()
            else (
                int(self.config.max_context_edges_per_batch)
                if int(self.config.max_context_edges_per_batch) > 0
                else _DEFAULT_EVAL_CONTEXT_EDGES_PER_BATCH
            )
        )
        return _context_chunk_size(
            resolved_contexts,
            edge_counts=(effective_message_edge_count,),
            max_context_edges_per_batch=edge_budget,
        )

    def encode_structural_prompt_pool_context_batch(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden, auxiliary_outputs = self._encode_structural_graph_context_batch(
            structural_graph,
            node_features,
            edge_features,
        )
        return self.component_edge_readout(
            hidden,
            component_edge_indices=structural_graph.edge_node_indices,
        ), auxiliary_outputs

    def score_prompt_pool_hidden(
        self,
        pooled_hidden: Tensor,
    ) -> Tensor:
        return self.component_edge_pipeline.score(pooled_hidden)

    def forward_structural_heterograph_prompt_features(
        self,
        *,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
        position_mask: Tensor,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        if node_features.ndim != 4 or edge_features.ndim != 4:
            raise ValueError(
                "StructuralHeterographDirGNNClassifier expects node and edge features with shape [B, P, N, D]."
            )
        batch_size, num_positions = map(int, node_features.shape[:2])
        flat_node_features = node_features.reshape(
            batch_size * num_positions,
            node_features.shape[2],
            node_features.shape[3],
        )
        flat_edge_features = edge_features.reshape(
            batch_size * num_positions,
            edge_features.shape[2],
            edge_features.shape[3],
        )
        feature_index_device = flat_node_features.device
        valid_contexts = int(position_mask.to(dtype=torch.bool).sum().item())
        chunk_size = self.prompt_pool_context_chunk_size(
            num_contexts=valid_contexts,
            structural_graph=structural_graph,
        )
        self.record_evaluation_context_batch_execution(
            contexts_per_batch=chunk_size,
        )

        def _encode_context_indices(context_indices: Tensor) -> tuple[Tensor, list[Tensor]]:
            resolved_indices = context_indices.to(
                device=feature_index_device,
                dtype=torch.long,
            )
            return self.encode_structural_prompt_pool_context_batch(
                structural_graph,
                flat_node_features.index_select(0, resolved_indices),
                flat_edge_features.index_select(0, resolved_indices),
            )

        pooled_hidden, auxiliary_outputs = self.prompt_pool_reducer().stream_context_indices(
            position_mask=position_mask,
            encode_context_indices=_encode_context_indices,
            chunk_size=chunk_size,
            target_device=self.prompt_pool_device(),
            reduce=reduce,
            num_nodes=int(structural_graph.num_edge_nodes),
            stage_prefix="dirgnn structural prompt streamed",
            plan_fields={
                "num_original_nodes": int(structural_graph.num_original_nodes),
                "num_edge_nodes": int(structural_graph.num_edge_nodes),
                "message_edges": 2 * int(structural_graph.edge_index.shape[1]),
                "batch_size": batch_size,
                "num_positions": num_positions,
                "training": bool(self.training and torch.is_grad_enabled()),
                **self.evaluation_context_batch_diagnostics(),
            },
        )
        return (
            self.score_prompt_pool_hidden(pooled_hidden),
            list(auxiliary_outputs),
        )


__all__ = [
    "ComponentGraphDirGNNClassifier",
    "DEFAULT_RESIDUAL_SCALE_INIT",
    "DIRGNN_AGGREGATION",
    "DIRGNN_DIRECTION_ALPHA",
    "DIRGNN_EDGE_WEIGHT_POLICY",
    "DIRGNN_CONVOLUTION_CHOICES",
    "DIRGNN_CONVOLUTION_GAT",
    "DIRGNN_CONVOLUTION_GCN",
    "DIRGNN_CONVOLUTION_GRAPHCONV",
    "DIRGNN_CONVOLUTION_SAGE",
    "DIRGNN_GAT_ADD_SELF_LOOPS",
    "DIRGNN_GAT_ATTENTION_DROPOUT",
    "DIRGNN_GAT_CONCAT",
    "DIRGNN_GAT_EDGE_DIM",
    "DIRGNN_GAT_HEADS",
    "DIRGNN_GAT_NEGATIVE_SLOPE",
    "DIRGNN_GAT_OPERATOR_ID",
    "DIRGNN_GAT_RESIDUAL",
    "DIRGNN_GCN_ADD_SELF_LOOPS",
    "DIRGNN_GCN_CACHED",
    "DIRGNN_GCN_FLOW",
    "DIRGNN_GCN_IMPROVED",
    "DIRGNN_GCN_NORMALIZATION",
    "DIRGNN_GCN_OPERATOR_ID",
    "DIRGNN_NEIGHBOR_BIAS",
    "DIRGNN_OPERATOR_ID",
    "DIRGNN_RELATION_POLICY",
    "DIRGNN_ROOT_BIAS",
    "DIRGNN_ROOT_POLICY",
    "DIRGNN_SAGE_AGGREGATION",
    "DIRGNN_SAGE_NORMALIZE",
    "DIRGNN_SAGE_OPERATOR_ID",
    "DIRGNN_SAGE_PROJECT",
    "DIRGNN_SAGE_ROOT_WEIGHT",
    "DirGNNConfig",
    "DirGNNLineGraphClassifier",
    "DirectedGraphConvCore",
    "RelationAwareDirGNNConv",
    "StructuralHeterographDirGNNClassifier",
    "WeightedDirGNNConv",
    "normalize_dirgnn_convolution",
]
