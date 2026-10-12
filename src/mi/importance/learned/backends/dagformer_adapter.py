"""Use the DAGformer graph transformer as the graph learner of GCL.

The DAGformer package uses absolute imports.
Its modules are added to ``sys.modules`` only while the package is imported or a model is constructed.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path
from types import ModuleType, SimpleNamespace

import networkx as nx
import torch
from torch import Tensor, nn
from torch_geometric.utils import remove_self_loops, to_undirected

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    fully_connected_edge_index,
    normalize_graph_connectivity,
    repeat_edge_index_for_disconnected_contexts,
)
from mi.graphs.line_graph import DirectedLineGraph
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    ComponentGraphEdgeReadout,
    IdentityComponentEdgeReadout,
    OrderedEndpointMLP,
)
from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer
from mi.utils.paths import get_repo_root

_ISOLATED_DAGFORMER_MODULES: dict[str, ModuleType] = {}

# Commit of the DAGformer submodule.
DAGFORMER_UPSTREAM_COMMIT = "a8be0672eb09f5cfc31677d644b584474011ff7e"


def _module_resolves_under(module: ModuleType, directory: Path) -> bool:
    """Return whether a module or namespace package is defined under a directory."""
    candidates: list[Path] = []
    module_file = getattr(module, "__file__", None)
    if module_file is not None:
        candidates.append(Path(module_file))
    spec = getattr(module, "__spec__", None)
    for location in getattr(spec, "submodule_search_locations", None) or ():
        candidates.append(Path(location))
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        if resolved == directory or directory in resolved.parents:
            return True
    return False


@contextmanager
def _dagformer_import_isolation(module_dir: Path) -> Iterator[None]:
    """Import DAGformer without leaving its directory in ``sys.path`` or its modules in ``sys.modules``.

    Modules with the same names as DAGformer modules are restored after the import.
    The imported DAGformer modules are kept in a private registry for model construction.
    """
    module_dir_str = str(module_dir)
    resolved_dir = module_dir.resolve()
    importable_roots = {
        child.stem if child.is_file() else child.name
        for child in resolved_dir.iterdir()
        if (
            child.name != "__pycache__"
            and child.name != "__init__.py"
            and (
                (child.is_dir() and child.name.isidentifier())
                or (
                    child.is_file()
                    and child.suffix == ".py"
                    and child.stem.isidentifier()
                )
            )
        )
    }
    displaced = {
        name: module
        for name, module in tuple(sys.modules.items())
        if any(name == root or name.startswith(f"{root}.") for root in importable_roots)
    }
    for name in displaced:
        sys.modules.pop(name, None)
    modules_before = frozenset(sys.modules)
    inserted = module_dir_str not in sys.path
    if inserted:
        sys.path.insert(0, module_dir_str)
    try:
        yield
    finally:
        if inserted:
            try:
                sys.path.remove(module_dir_str)
            except ValueError:
                pass
        for name in frozenset(sys.modules) - modules_before:
            module = sys.modules.get(name)
            belongs_to_import_namespace = any(
                name == root or name.startswith(f"{root}.") for root in importable_roots
            )
            resolves_under_tree = module is not None and _module_resolves_under(
                module, resolved_dir
            )
            if belongs_to_import_namespace or resolves_under_tree:
                removed = sys.modules.pop(name, None)
                if removed is not None and resolves_under_tree:
                    _ISOLATED_DAGFORMER_MODULES[name] = removed
        sys.modules.update(displaced)


@contextmanager
def _dagformer_modules_registered() -> Iterator[None]:
    """Add the DAGformer modules to ``sys.modules`` inside the context.

    The PyG ``Inspector`` looks up each ``MessagePassing`` class through ``sys.modules``.
    Modules that the context replaces are restored on exit.
    """
    displaced: dict[str, ModuleType] = {}
    added: dict[str, ModuleType] = {}
    for name, module in _ISOLATED_DAGFORMER_MODULES.items():
        current = sys.modules.get(name)
        if current is module:
            continue
        if current is not None:
            displaced[name] = current
        sys.modules[name] = module
        added[name] = module
    try:
        yield
    finally:
        for name, module in added.items():
            if sys.modules.get(name) is module:
                del sys.modules[name]
        sys.modules.update(displaced)


@lru_cache(maxsize=1)
def _load_dagformer_class():
    """Load and cache the DAGformer ``GraphTransformer`` class.

    Construct instances inside ``_dagformer_modules_registered`` so that PyG can find their modules.
    """
    module_dir = get_repo_root() / "submodules" / "dagformer" / "self-citation"
    with _dagformer_import_isolation(module_dir):
        # Reusing modules from an earlier import avoids registering PyG layers twice.
        with _dagformer_modules_registered():
            from dag_transformer.models import GraphTransformer  # type: ignore

            defining_module = sys.modules.get(GraphTransformer.__module__)
            if defining_module is None or not _module_resolves_under(
                defining_module, module_dir.resolve()
            ):
                raise ImportError(
                    "DAGformer GraphTransformer was not loaded from the "
                    f"submodule directory {module_dir.resolve()}."
                )

            layers_module = sys.modules.get("dag_transformer.layers")
            attention_class = getattr(layers_module, "Attention", None)
            if not isinstance(attention_class, type):
                raise ImportError(
                    "DAGformer Attention was not loaded from the submodule."
                )
            declared_batch_first = attention_class.__dict__.get("batch_first")
            if declared_batch_first not in {None, False}:
                raise ImportError(
                    "Expected DAGformer Attention.batch_first to be unset or False, "
                    f"got {declared_batch_first!r}."
                )
            # PyTorch 2.5 reads batch_first when constructing TransformerEncoder.
            # False disables its nested tensor fast path for DAGformer's two-dimensional node matrix.
            attention_class.batch_first = False

    return GraphTransformer


@dataclass(frozen=True)
class DAGformerConfig:
    """Settings for the DAGformer graph learner."""

    hidden_channels: int = 64
    out_channels: int = 1
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    use_bn: bool = True
    max_context_edges_per_batch: int = 0
    fully_connected_eval_contexts_per_batch: int = 0

    def __post_init__(self) -> None:
        integer_values = {
            "hidden_channels": self.hidden_channels,
            "out_channels": self.out_channels,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "max_context_edges_per_batch": self.max_context_edges_per_batch,
            "fully_connected_eval_contexts_per_batch": (
                self.fully_connected_eval_contexts_per_batch
            ),
        }
        malformed_integers = [
            name
            for name, value in integer_values.items()
            if isinstance(value, bool) or not isinstance(value, Integral)
        ]
        boolean_values = {
            "use_bn": self.use_bn,
        }
        malformed_booleans = [
            name
            for name, value in boolean_values.items()
            if not isinstance(value, bool)
        ]
        if malformed_integers or malformed_booleans:
            raise ValueError(
                "DAGformer configuration has fields of the wrong type: "
                f"integer_fields={malformed_integers} "
                f"boolean_fields={malformed_booleans}."
            )
        for name in ("hidden_channels", "out_channels", "num_layers", "num_heads"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"DAGformer {name} must be positive.")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, Real):
            raise ValueError("DAGformer dropout must be a finite real scalar.")
        dropout = float(self.dropout)
        if not math.isfinite(dropout) or not 0.0 <= dropout <= 1.0:
            raise ValueError("DAGformer dropout must lie in [0, 1].")
        if int(self.max_context_edges_per_batch) < 0:
            raise ValueError(
                "DAGformer max_context_edges_per_batch must be non-negative."
            )
        if int(self.fully_connected_eval_contexts_per_batch) < 0:
            raise ValueError(
                "DAGformer fully_connected_eval_contexts_per_batch must be non-negative."
            )


@lru_cache(maxsize=256)
def _official_observed_dagformer_preprocessing(
    num_nodes: int,
    edges: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Return the DAGformer node depths and the edges of the transitive closure.

    The depth of a node is its topological generation in the input graph.
    As in the DAGformer code, a graph without edges gets the depths ``0, ..., num_nodes - 1`` in node order.
    """
    resolved_num_nodes = int(num_nodes)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(resolved_num_nodes))
    graph.add_edges_from(edges)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError(
            "DAGformer transitive closure expects an acyclic graph, "
            "got a graph with a cycle."
        )
    if not edges:
        depths = tuple(range(resolved_num_nodes))
    else:
        mutable_depths = [-1] * resolved_num_nodes
        for depth, generation in enumerate(nx.topological_generations(graph)):
            for node in generation:
                mutable_depths[int(node)] = int(depth)
        if any(depth < 0 for depth in mutable_depths):
            raise RuntimeError("DAGformer depth computation missed a node.")
        depths = tuple(mutable_depths)
    closure = nx.transitive_closure_dag(graph)
    closure_edges = tuple(
        sorted((int(source), int(target)) for source, target in closure.edges())
    )
    return depths, closure_edges


def _canonical_dagformer_edges(
    edge_index: Tensor,
    *,
    num_nodes: int,
) -> tuple[tuple[int, int], ...]:
    """Return the sorted unique edges of ``edge_index`` without self loops."""
    if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
        raise ValueError(
            "DAGformer edge_index must have shape [2, E], "
            f"got {tuple(edge_index.shape)}."
        )
    if edge_index.dtype != torch.long:
        raise ValueError(
            f"DAGformer edge_index must use torch.long, got {edge_index.dtype}."
        )
    cleaned, _ = remove_self_loops(edge_index)
    _validate_long_index_bounds(
        cleaned.reshape(-1),
        upper_bound=int(num_nodes),
        boundary="DAGformer topology",
    )
    return tuple(
        sorted(
            {
                (int(source), int(target))
                for source, target in zip(
                    cleaned[0].detach().cpu().tolist(),
                    cleaned[1].detach().cpu().tolist(),
                    strict=True,
                )
            }
        )
    )


@lru_cache(maxsize=256)
def _observed_dagformer_transitive_closure_pairs(
    num_nodes: int,
    edges: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Return the cached edges of the transitive closure of a DAG."""
    return _official_observed_dagformer_preprocessing(num_nodes, edges)[1]


def _official_observed_dagformer_attention_edges(
    edge_index: Tensor,
    *,
    num_nodes: int,
) -> Tensor:
    """Return the DAGformer attention edges, which form the undirected transitive closure."""
    resolved_num_nodes = int(num_nodes)
    base_edges = _canonical_dagformer_edges(
        edge_index,
        num_nodes=resolved_num_nodes,
    )
    closure_edges = _observed_dagformer_transitive_closure_pairs(
        resolved_num_nodes,
        base_edges,
    )
    if closure_edges:
        closure_edge_index = torch.tensor(
            closure_edges,
            dtype=torch.long,
            device=edge_index.device,
        ).transpose(0, 1)
    else:
        closure_edge_index = edge_index.new_empty((2, 0))
    return to_undirected(closure_edge_index, num_nodes=resolved_num_nodes)


def build_dagformer_dagpe(
    edge_index: Tensor,
    *,
    num_nodes: int,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
) -> Tensor | None:
    """Return the DAGformer node depths for the observed graph.

    Return ``None`` for the ``no_edges`` and ``fully_connected`` controls, which use no positional encoding.
    """
    connectivity = normalize_graph_connectivity(graph_connectivity)
    if connectivity != GRAPH_CONNECTIVITY_OBSERVED:
        return None
    base_edges = _canonical_dagformer_edges(edge_index, num_nodes=int(num_nodes))
    depths, _ = _official_observed_dagformer_preprocessing(
        int(num_nodes),
        base_edges,
    )
    return torch.tensor(depths, dtype=torch.long, device=edge_index.device)


def _validate_long_index_bounds(
    indices: Tensor,
    *,
    upper_bound: int,
    boundary: str,
) -> None:
    """Raise ValueError if any index lies outside ``[0, upper_bound)``.

    The result is read on the host before any indexing kernel runs.
    """
    if indices.dtype != torch.long or indices.ndim != 1:
        raise ValueError(
            f"{boundary} indices must be a one-dimensional torch.long tensor, "
            f"got shape={tuple(indices.shape)} dtype={indices.dtype}."
        )
    resolved_upper_bound = int(upper_bound)
    if resolved_upper_bound < 0:
        raise ValueError(f"{boundary} upper bound must be non-negative.")
    if not indices.numel():
        return
    condition = torch.logical_and(
        indices >= 0,
        indices < resolved_upper_bound,
    ).all()
    try:
        is_valid = bool(condition.detach().to(device="cpu").item())
    except RuntimeError as exc:
        raise ValueError(
            f"{boundary} could not copy the result of its index check to the CPU."
        ) from exc
    if not is_valid:
        raise ValueError(f"{boundary} indices must lie in [0, {resolved_upper_bound}).")


def build_dagformer_adjs(
    edge_index: Tensor,
    *,
    num_nodes: int,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
) -> list[Tensor]:
    """Return the DAGformer ``edge_index`` and attention edges.

    DAGformer passes ``edge_index`` to its structure extractor, which this module disables.
    For ``observed_connectivity``, attention uses the undirected transitive closure.
    For ``no_edges``, attention uses no edges, and for ``fully_connected`` it uses every ordered pair of nodes.
    """
    connectivity = normalize_graph_connectivity(graph_connectivity)
    cleaned, _ = remove_self_loops(edge_index)
    if connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        if int(cleaned.shape[1]) != 0:
            raise ValueError(
                "DAGformer no_edges connectivity must have no edges between distinct nodes."
            )
        model_edges = edge_index.new_empty((2, 0))
        attention_edges = model_edges
    elif connectivity == GRAPH_CONNECTIVITY_FULLY_CONNECTED:
        model_edges = edge_index.new_empty((2, 0))
        attention_edges = fully_connected_edge_index(
            int(num_nodes),
            include_self_loops=True,
            device=edge_index.device,
        )
    elif connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        model_edges = cleaned
        attention_edges = _official_observed_dagformer_attention_edges(
            cleaned,
            num_nodes=int(num_nodes),
        )
    else:
        raise AssertionError(f"Unhandled graph_connectivity {connectivity!r}.")
    return [model_edges, attention_edges]


def _context_chunk_size(
    num_contexts: int,
    *,
    edge_counts: Sequence[int],
    max_context_edges_per_batch: int,
) -> int:
    """Return the largest number of contexts per batch that stays within the edge limit.

    The result is at least one, even if one context exceeds the limit.
    A limit of zero or less means no limit.
    """
    resolved_num_contexts = int(num_contexts)
    if resolved_num_contexts <= 0:
        return 0
    edge_budget = int(max_context_edges_per_batch)
    if edge_budget <= 0:
        return resolved_num_contexts
    per_context_edges = max((int(edge_count) for edge_count in edge_counts), default=0)
    if per_context_edges <= 0:
        return resolved_num_contexts
    return max(1, min(resolved_num_contexts, edge_budget // per_context_edges))


def _apply_fully_connected_eval_context_cap(
    chunk_size: int,
    *,
    config: DAGformerConfig,
    graph_connectivity: str,
    training_with_gradients: bool,
) -> int:
    """Cap the number of fully connected contexts per batch outside gradient training.

    The cap does not change the outputs.
    """
    resolved_chunk_size = int(chunk_size)
    if training_with_gradients:
        return resolved_chunk_size
    if graph_connectivity != GRAPH_CONNECTIVITY_FULLY_CONNECTED:
        return resolved_chunk_size
    context_cap = int(config.fully_connected_eval_contexts_per_batch)
    if context_cap <= 0:
        return resolved_chunk_size
    return max(1, min(resolved_chunk_size, context_cap))


def _requires_full_context_batch(config: DAGformerConfig) -> bool:
    """Return whether training requires all contexts in one batch."""
    return float(config.dropout) != 0.0 or bool(config.use_bn)


def _validate_context_chunking_contract(
    config: DAGformerConfig,
    *,
    num_contexts: int,
    chunk_size: int,
    training: bool,
) -> None:
    """Raise ValueError if splitting the contexts into batches would change training outputs."""
    if int(chunk_size) >= int(num_contexts):
        return
    if not bool(training):
        return
    if not _requires_full_context_batch(config):
        return
    raise ValueError(
        "Splitting DAGformer contexts into batches would change the training outputs, "
        "because dropout and batch normalization depend on the batch. "
        "Set max_context_edges_per_batch=0 to encode all contexts in one batch, "
        "or disable both dropout and batch normalization."
    )


def _run_official_graph_transformer(
    model: nn.Module,
    node_features: Tensor,
    adjs: Sequence[Tensor],
    *,
    dagpe_depths: Tensor | None,
) -> Tensor:
    """Run the DAGformer ``GraphTransformer`` on one graph and return its node states."""
    if len(adjs) != 2:
        raise ValueError(f"DAGformer expects two adjacency tensors, got {len(adjs)}.")
    num_nodes = int(node_features.shape[0])
    if dagpe_depths is not None:
        if dagpe_depths.dtype != torch.long or dagpe_depths.ndim != 1:
            raise ValueError(
                "DAGformer positional depths must be one-dimensional torch.long."
            )
        if int(dagpe_depths.numel()) != num_nodes:
            raise ValueError(
                f"Expected {num_nodes} DAGformer positional depths, one per node, "
                f"got {int(dagpe_depths.numel())}."
            )
        if int(dagpe_depths.numel()) > 0:
            maximum_depth = int(dagpe_depths.max().detach().cpu().item())
            if maximum_depth >= int(model.poe.shape[0]):
                raise ValueError(
                    "DAGformer positional depths must be less than "
                    f"{int(model.poe.shape[0])}, got maximum depth {maximum_depth}."
                )
    data = SimpleNamespace(
        x=node_features,
        edge_index=adjs[0],
        edge_attr=None,
        batch=torch.zeros(num_nodes, dtype=torch.long, device=node_features.device),
        ptr=torch.tensor([0, num_nodes], dtype=torch.long, device=node_features.device),
        dag_rr_edge_index=adjs[1],
    )
    if dagpe_depths is not None:
        data.abs_pe = dagpe_depths.to(device=node_features.device)
    previous_abs_pe = model.abs_pe
    model.abs_pe = "dagpe" if dagpe_depths is not None else "none"
    try:
        output = model(data)
    finally:
        model.abs_pe = previous_abs_pe
    if not isinstance(output, Tensor) or output.ndim != 2:
        raise RuntimeError(
            "DAGformer must return a two-dimensional tensor of node states, "
            f"got {type(output).__name__}."
        )
    return output


class DAGformerLineGraphClassifier(nn.Module):
    """Score circuit edges with DAGformer on the line graph.

    DAGformer encodes the graph of each support example and position separately.
    Deep Sets pooling over positions and support examples follows the encoder.
    """

    def __init__(
        self,
        input_dim: int,
        config: DAGformerConfig | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.config = config or DAGformerConfig()
        if self.input_dim <= 0:
            raise ValueError("DAGformer input_dim must be positive.")
        if int(self.config.hidden_channels) % int(self.config.num_heads) != 0:
            raise ValueError(
                "DAGformer hidden_channels must be divisible by num_heads."
            )
        if int(self.config.hidden_channels) % 2 != 0:
            raise ValueError(
                "DAGformer hidden_channels must be even for the sinusoidal "
                "positional encoding."
            )
        graph_transformer = _load_dagformer_class()
        with _dagformer_modules_registered():
            self.model = graph_transformer(
                in_size=self.input_dim,
                num_class=self.config.hidden_channels,
                d_model=self.config.hidden_channels,
                gps=0,
                num_heads=self.config.num_heads,
                dim_feedforward=4 * self.config.hidden_channels,
                dropout=self.config.dropout,
                num_layers=self.config.num_layers,
                batch_norm=self.config.use_bn,
                abs_pe="none",
                use_edge_attr=False,
                in_embed=False,
                edge_embed=False,
                use_global_pool=False,
                SAT=False,
            )
        # The circuit edge readout below replaces the DAGformer classifier head.
        self.model.classifier = nn.Identity()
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

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run DAGformer on one line graph."""
        hidden_states, edge_losses = self._encode_graph_slice(node_features, edge_index)
        node_features = node_features.to(device=hidden_states.device)
        component_edge_hidden = self.component_edge_readout(hidden_states)
        logits = self.component_edge_pipeline.score_singleton_prompt(
            component_edge_hidden
        )
        return logits, edge_losses

    def _encode_graph_slice(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        *,
        prepared_adjs: list[Tensor] | None = None,
        prepared_dagpe: Tensor | None = None,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode one graph with DAGformer and return its node states."""
        device = next(self.model.parameters()).device
        node_features = node_features.to(device=device)
        edge_index = edge_index.to(device=device)
        num_nodes = int(node_features.shape[0])
        connectivity = normalize_graph_connectivity(graph_connectivity)
        if prepared_adjs is None:
            adjs = build_dagformer_adjs(
                edge_index,
                num_nodes=num_nodes,
                graph_connectivity=connectivity,
            )
        else:
            if len(prepared_adjs) != 2:
                raise ValueError(
                    "Expected two prepared DAGformer adjacency tensors, "
                    f"got {len(prepared_adjs)}."
                )
            adjs = [adjacency.to(device=device) for adjacency in prepared_adjs]
        if prepared_dagpe is not None and connectivity != GRAPH_CONNECTIVITY_OBSERVED:
            raise ValueError(
                "DAGformer prepared_dagpe must be None for the no_edges and "
                "fully_connected controls."
            )
        dagpe_depths = (
            prepared_dagpe.to(device=device)
            if prepared_dagpe is not None
            else build_dagformer_dagpe(
                edge_index,
                num_nodes=num_nodes,
                graph_connectivity=connectivity,
            )
        )
        output = _run_official_graph_transformer(
            self.model,
            node_features,
            adjs,
            dagpe_depths=dagpe_depths,
        )
        return output, []

    def _encode_graph_slice_for_prompt_pool(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        *,
        prepared_adjs: list[Tensor] | None = None,
        prepared_dagpe: Tensor | None = None,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode one batch of contexts for Deep Sets pooling."""
        options: dict[str, object] = {}
        if prepared_adjs is not None:
            options["prepared_adjs"] = prepared_adjs
        if prepared_dagpe is not None:
            options["prepared_dagpe"] = prepared_dagpe
        options["graph_connectivity"] = graph_connectivity
        return self._encode_graph_slice(node_features, edge_index, **options)

    def _encode_graph_context_batch(
        self,
        context_features: Tensor,
        edge_index: Tensor,
        *,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode the contexts in batches, each batch as one graph with a disconnected copy per context."""
        if context_features.ndim != 3:
            raise ValueError(
                "Expected context_features with shape [C, N, F], "
                f"got {tuple(context_features.shape)}."
            )
        num_contexts, num_nodes, input_dim = map(int, context_features.shape)
        model_device = next(self.model.parameters()).device
        if num_contexts == 0:
            return (
                context_features.new_zeros(
                    (0, num_nodes, int(self.config.hidden_channels)),
                    device=model_device,
                ),
                [],
            )
        context_features = context_features.to(device=model_device)
        base_edge_index = edge_index.to(device=model_device)
        base_adjs = build_dagformer_adjs(
            base_edge_index,
            num_nodes=num_nodes,
            graph_connectivity=graph_connectivity,
        )
        base_dagpe = build_dagformer_dagpe(
            base_edge_index,
            num_nodes=num_nodes,
            graph_connectivity=graph_connectivity,
        )
        edge_counts = tuple(int(adjacency.shape[1]) for adjacency in base_adjs)
        chunk_size = _context_chunk_size(
            num_contexts,
            edge_counts=edge_counts,
            max_context_edges_per_batch=self.config.max_context_edges_per_batch,
        )
        chunk_size = _apply_fully_connected_eval_context_cap(
            chunk_size,
            config=self.config,
            graph_connectivity=graph_connectivity,
            training_with_gradients=bool(self.training and torch.is_grad_enabled()),
        )
        _validate_context_chunking_contract(
            self.config,
            num_contexts=num_contexts,
            chunk_size=chunk_size,
            training=self.training,
        )
        hidden_chunks: list[Tensor] = []
        aggregated_edge_losses: list[Tensor] = []
        for start in range(0, num_contexts, chunk_size):
            end = min(start + chunk_size, num_contexts)
            chunk_contexts = int(end - start)
            flat_features = context_features[start:end].reshape(
                chunk_contexts * num_nodes,
                input_dim,
            )
            batched_edge_index = repeat_edge_index_for_disconnected_contexts(
                base_edge_index,
                num_nodes_per_context=num_nodes,
                num_contexts=chunk_contexts,
                device=model_device,
            )
            prepared_adjs = [
                repeat_edge_index_for_disconnected_contexts(
                    adjacency,
                    num_nodes_per_context=num_nodes,
                    num_contexts=chunk_contexts,
                    device=model_device,
                )
                for adjacency in base_adjs
            ]
            prepared_dagpe = (
                base_dagpe.repeat(chunk_contexts) if base_dagpe is not None else None
            )
            slice_options: dict[str, object] = {}
            slice_options["prepared_adjs"] = prepared_adjs
            if prepared_dagpe is not None:
                slice_options["prepared_dagpe"] = prepared_dagpe
            slice_options["graph_connectivity"] = graph_connectivity
            hidden, edge_losses = self._encode_graph_slice_for_prompt_pool(
                flat_features,
                batched_edge_index,
                **slice_options,
            )
            hidden_chunks.append(
                hidden.reshape(chunk_contexts, num_nodes, int(hidden.shape[-1]))
            )
            aggregated_edge_losses.extend(edge_losses)
        return torch.cat(hidden_chunks, dim=0), aggregated_edge_losses

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        """Return the Deep Sets reducer over positions and support examples."""
        return self.component_edge_pipeline.prompt_pool_reducer()

    def prompt_pool_device(self) -> torch.device:
        """Return the device on which contexts are encoded."""
        return next(self.model.parameters()).device

    def _eval_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: Tensor,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> int:
        """Return the number of contexts per batch during evaluation."""
        edge_budget = int(self.config.max_context_edges_per_batch)
        edge_chunk_size = _context_chunk_size(
            int(num_contexts),
            edge_counts=(int(edge_index.shape[1]) + int(num_nodes),),
            max_context_edges_per_batch=edge_budget,
        )
        return _apply_fully_connected_eval_context_cap(
            edge_chunk_size,
            config=self.config,
            graph_connectivity=graph_connectivity,
            training_with_gradients=False,
        )

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: Tensor,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> int:
        """Return the number of contexts per batch that leaves training outputs unchanged."""
        resolved_contexts = int(num_contexts)
        if resolved_contexts <= 0:
            return 1
        if self.training and torch.is_grad_enabled():
            if _requires_full_context_batch(self.config):
                return resolved_contexts
            edge_budget = int(self.config.max_context_edges_per_batch)
            if edge_budget <= 0:
                return resolved_contexts
            return _context_chunk_size(
                resolved_contexts,
                edge_counts=(int(edge_index.shape[1]) + int(num_nodes),),
                max_context_edges_per_batch=edge_budget,
            )
        return max(
            1,
            self._eval_context_chunk_size(
                num_contexts=resolved_contexts,
                num_nodes=num_nodes,
                edge_index=edge_index,
                graph_connectivity=graph_connectivity,
            ),
        )

    def encode_prompt_pool_context_batch(
        self,
        context_features: Tensor,
        edge_index: Tensor,
        *,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden, auxiliary_outputs = self._encode_graph_context_batch(
            context_features,
            edge_index,
            graph_connectivity=graph_connectivity,
        )
        return self.component_edge_readout(hidden), auxiliary_outputs

    def prompt_pool_topology_kwargs(
        self,
        line_graph: DirectedLineGraph,
    ) -> dict[str, object]:
        """Return the graph connectivity keyword argument for the encoder."""
        return {"graph_connectivity": line_graph.graph_connectivity}

    def score_prompt_pool_hidden(self, pooled_hidden: Tensor) -> Tensor:
        """Return circuit edge logits for pooled hidden states."""
        return self.component_edge_pipeline.score(pooled_hidden)


class ComponentGraphDAGformerClassifier(
    ComponentGraphEdgeReadout,
    DAGformerLineGraphClassifier,
):
    """Score circuit edges with DAGformer on the component graph.

    An MLP on the concatenated source and target node states gives the state of each edge.
    """

    def __init__(
        self,
        input_dim: int,
        config: DAGformerConfig | None = None,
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
        options: dict[str, object] = {}
        return self._encode_graph_context_batch(
            context_features,
            message_edge_index,
            graph_connectivity=(
                GRAPH_CONNECTIVITY_OBSERVED
                if graph_connectivity is None
                else graph_connectivity
            ),
            **options,
        )
