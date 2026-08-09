"""Adapters around the DAGformer implementation in ``submodules/dagformer``.

The upstream tree cannot be imported directly: it resolves siblings through
top-level absolute imports and ships generically named modules that would
shadow unrelated ones.
This module contains that import and presents the backbone as an ordinary
module over line-graph episodes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Integral
from pathlib import Path
import sys
from types import MethodType, ModuleType
from typing import Sequence

import torch
from torch import Tensor, nn
from torch_geometric.utils import add_self_loops, remove_self_loops

from mi.data.line_graph_feature_bank import DensePromptPool
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.structural_heterograph import (
    NUM_STRUCTURAL_HETEROGRAPH_NODE_TYPES,
    RELATION_NEXT_EDGE,
    StructuralHeterograph,
)
from mi.graphs.line_graph import DirectedLineGraph
from mi.importance.learned.backends.factorized_attention import (
    DAGFORMER_ATTENTION_FACTORIZED,
    DAGFORMER_ATTENTION_QUADRATIC,
    FactorizedAttentionPlan,
    factorized_graph_attention,
    normalize_dagformer_attention_backend,
    require_resolved_dagformer_tau,
    repeat_factorized_attention_plan,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    IdentityComponentEdgeReadout,
    IndexedComponentEdgeReadout,
)
from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer
from mi.utils.memory_profile import (
    log_cuda_devices,
    log_tensor,
    profile_mark,
    profiled_stage,
)
from mi.utils.paths import get_repo_root


# Strong references to the DAGformer-tree modules removed from ``sys.modules``
# after the scoped import below. Retaining them keeps the cached class's module
# globals alive and inspectable, and lets ``_dagformer_modules_registered``
# re-register them whenever upstream classes are constructed.
_ISOLATED_DAGFORMER_MODULES: dict[str, ModuleType] = {}


def _module_resolves_under(module: ModuleType, directory: Path) -> bool:
    """Return whether ``module``'s code resolves under ``directory``.

    Checks ``__file__`` for regular modules and the spec's submodule search
    locations for namespace packages (which have no ``__file__``), so every
    module the DAGformer tree can contribute is attributed to it.
    """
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
    """Expose the DAGformer directory for its imports without leaking it process-wide.

    The upstream ``dag_nodeformer`` module reaches a sibling through a top-level
    absolute import (``from gnn_layers import ...``), so its directory has to be
    on ``sys.path`` while it executes.
    That directory also ships modules named ``utils.py``, ``gnn_layers.py``, and
    ``dataset.py``, so leaving it on ``sys.path`` -- or leaving what it imported
    in ``sys.modules`` -- would shadow unrelated top-level imports process-wide.

    On exit ``sys.path`` is restored and every ``sys.modules`` entry this import
    added is removed, file-backed modules and namespace packages alike.
    Only entries this import added are removed, so a same-named module cached by
    other code survives.

    The imported class keeps working because it and its helpers reference their
    module globals directly.
    Those module objects are kept alive in :data:`_ISOLATED_DAGFORMER_MODULES`,
    both so nothing is collected out from under the cached class and so
    :func:`_dagformer_modules_registered` can put them back while upstream
    classes are constructed.
    """
    module_dir_str = str(module_dir)
    resolved_dir = module_dir.resolve()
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
            if module is not None and _module_resolves_under(module, resolved_dir):
                _ISOLATED_DAGFORMER_MODULES[name] = sys.modules.pop(name)


@contextmanager
def _dagformer_modules_registered() -> Iterator[None]:
    """Temporarily re-register the isolated DAGformer modules in ``sys.modules``.

    PyTorch Geometric's ``Inspector`` reaches a ``MessagePassing`` subclass's
    globals through an unguarded ``sys.modules[cls.__module__]`` lookup during
    construction, so an upstream DAGformer class can only be instantiated while
    its defining module is registered.
    This window puts back the modules :func:`_dagformer_import_isolation`
    retained, then removes exactly what it added and restores anything it
    displaced, so no DAGformer module lingers between constructions.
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
    """Load the official ``dag_nodeformer`` class from the DAGformer submodule.

    The import is scoped by :func:`_dagformer_import_isolation`, so neither the
    submodule directory nor its generically named modules persist on
    ``sys.path`` or in ``sys.modules``.
    ``lru_cache`` holds the returned class, so that scoped import runs once.

    Instances must be constructed inside
    :func:`_dagformer_modules_registered`: PyTorch Geometric resolves the
    class's defining module through ``sys.modules`` as it builds one.
    """
    module_dir = (
        get_repo_root()
        / "submodules"
        / "dagformer"
        / "Node_classification_citation"
    )
    with _dagformer_import_isolation(module_dir):
        from dag_nodeformer import dag_nodeformer  # type: ignore

    return dag_nodeformer


@dataclass(frozen=True)
class DAGformerConfig:
    """Configuration for the official DAGformer node-classification backbone."""

    hidden_channels: int = 64
    out_channels: int = 1
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    nb_random_features: int = 30
    use_bn: bool = True
    use_gumbel: bool = True
    use_residual: bool = True
    use_act: bool = False
    use_jk: bool = False
    nb_gumbel_sample: int = 10
    rb_order: int = 1
    rb_trans: str = "sigmoid"
    use_edge_loss: bool = False
    tau: float = 1.0
    sat: int = 0
    max_context_edges_per_batch: int = 0
    complete_dag_eval_contexts_per_batch: int = 0
    attention_backend: str = DAGFORMER_ATTENTION_QUADRATIC
    factorized_projection_seed: int = 0
    factorized_numerical_stabilizer: float = 1e-6

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "attention_backend",
            normalize_dagformer_attention_backend(self.attention_backend),
        )
        integer_values = {
            "nb_random_features": self.nb_random_features,
            "factorized_projection_seed": self.factorized_projection_seed,
            "rb_order": self.rb_order,
            "sat": self.sat,
            "max_context_edges_per_batch": self.max_context_edges_per_batch,
            "complete_dag_eval_contexts_per_batch": (
                self.complete_dag_eval_contexts_per_batch
            ),
        }
        malformed_integers = [
            name
            for name, value in integer_values.items()
            if isinstance(value, bool) or not isinstance(value, Integral)
        ]
        boolean_values = {
            "use_gumbel": self.use_gumbel,
            "use_edge_loss": self.use_edge_loss,
            "use_bn": self.use_bn,
        }
        malformed_booleans = [
            name
            for name, value in boolean_values.items()
            if not isinstance(value, bool)
        ]
        if malformed_integers or malformed_booleans:
            raise ValueError(
                "DAGformer configuration must use exact scalar types: "
                f"integer_fields={malformed_integers} "
                f"boolean_fields={malformed_booleans}."
            )
        if int(self.nb_random_features) <= 0:
            raise ValueError("DAGformer nb_random_features must be positive.")
        if int(self.factorized_projection_seed) < 0:
            raise ValueError("DAGformer factorized_projection_seed must be non-negative.")
        if int(self.max_context_edges_per_batch) < 0:
            raise ValueError("DAGformer max_context_edges_per_batch must be non-negative.")
        if int(self.complete_dag_eval_contexts_per_batch) < 0:
            raise ValueError(
                "DAGformer complete_dag_eval_contexts_per_batch must be non-negative."
            )
        stabilizer = float(self.factorized_numerical_stabilizer)
        if not math.isfinite(stabilizer) or stabilizer < 0.0:
            raise ValueError(
                "DAGformer factorized_numerical_stabilizer must be finite and non-negative."
            )
        tau = require_resolved_dagformer_tau(self.tau)
        object.__setattr__(self, "tau", tau)
        if (
            self.attention_backend == DAGFORMER_ATTENTION_FACTORIZED
            and self.use_edge_loss
        ):
            raise ValueError(
                "Factorized DAGformer attention does not support the upstream auxiliary edge loss."
            )
        if self.attention_backend == DAGFORMER_ATTENTION_FACTORIZED and int(self.sat) != 0:
            raise ValueError(
                "Factorized DAGformer attention requires sat=0 because the upstream "
                "structure extractor consumes a materialized adjacency."
            )


_DEFAULT_EVAL_CONTEXT_EDGES_PER_BATCH = 1_000_000


def _validate_long_index_bounds(
    indices: Tensor,
    *,
    upper_bound: int,
    boundary: str,
) -> None:
    """Synchronously reject unsafe index metadata before indexed device kernels."""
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
    condition = torch.logical_and(
        indices >= 0,
        indices < resolved_upper_bound,
    ).all()
    try:
        is_valid = bool(condition.detach().to(device="cpu").item())
    except RuntimeError as exc:
        raise ValueError(
            f"{boundary} could not read its bounded host validation scalar."
        ) from exc
    if not is_valid:
        raise ValueError(
            f"{boundary} indices must fall in [0, {resolved_upper_bound}) before "
            "indexed device operations."
        )


def _accumulate_relation_projection_messages(
    source_messages: Tensor,
    target_messages: Tensor,
    *,
    accumulation_dtype: torch.dtype,
) -> Tensor:
    """Add relation projections only after promotion to the accumulation dtype."""
    if source_messages.shape != target_messages.shape:
        raise ValueError("Relation source and target message shapes must match.")
    return source_messages.to(dtype=accumulation_dtype) + target_messages.to(
        dtype=accumulation_dtype
    )


class HeterographRelationMessagePassingLayer(nn.Module):
    """One relation-aware message-passing block for component-edge incidence slices."""

    def __init__(self, hidden_dim: int, *, num_relations: int = 3) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.source_projections = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(num_relations)]
        )
        self.target_projections = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(num_relations)]
        )
        self.self_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.message_norm = nn.LayerNorm(self.hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.feedforward_norm = nn.LayerNorm(self.hidden_dim)

    def forward(
        self,
        hidden_states: Tensor,
        edge_index: Tensor,
        relation_type: Tensor,
        *,
        topological_order: Tensor | None = None,
        graph_ptr: Tensor | None = None,
    ) -> Tensor:
        """Propagate relation-typed messages over one heterograph slice."""
        if hidden_states.ndim != 2:
            raise ValueError(
                "HeterographRelationMessagePassingLayer expects hidden states with shape [N, D], "
                f"got {tuple(hidden_states.shape)}."
            )
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                "HeterographRelationMessagePassingLayer expects edge_index with shape [2, E], "
                f"got {tuple(edge_index.shape)}."
            )
        if relation_type.ndim != 1 or relation_type.shape[0] != edge_index.shape[1]:
            raise ValueError(
                "HeterographRelationMessagePassingLayer expects relation_type with shape [E], "
                f"got {tuple(relation_type.shape)} for edge_index {tuple(edge_index.shape)}."
            )
        if edge_index.dtype != torch.long or relation_type.dtype != torch.long:
            raise ValueError(
                "Heterograph relation topology must use torch.long edge and relation indices."
            )

        device = hidden_states.device
        dtype = hidden_states.dtype
        accumulation_dtype = (
            torch.float32
            if dtype in {torch.float16, torch.bfloat16}
            else dtype
        )
        if (topological_order is None) != (graph_ptr is None):
            raise ValueError(
                "Complete-DAG relation propagation requires both topological_order and graph_ptr."
            )
        if topological_order is not None:
            if int(edge_index.shape[1]) != 0 or int(relation_type.numel()) != 0:
                raise ValueError(
                    "Complete-DAG prefix relation propagation must not receive materialized edges."
                )
            if topological_order.dtype != torch.long or graph_ptr.dtype != torch.long:
                raise ValueError(
                    "Complete-DAG relation order and graph_ptr must use torch.long."
                )
            order = topological_order.to(device=device)
            ptr = graph_ptr.to(device=device)
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_COMPLETE_DAG,
                torch.empty((2, 0), device=device, dtype=torch.long),
                topological_order=order,
                graph_ptr=ptr,
            ).validate(num_nodes=int(hidden_states.shape[0]))
            if int(ptr.numel()) == 1:
                updated = self.message_norm(
                    hidden_states + self.self_projection(hidden_states)
                )
                return self.feedforward_norm(updated + self.feedforward(updated))
            source_projection = self.source_projections[RELATION_NEXT_EDGE]
            target_projection = self.target_projections[RELATION_NEXT_EDGE]
            ordered_hidden = hidden_states.index_select(0, order)
            ordered_sources = source_projection(ordered_hidden)
            ordered_targets = target_projection(ordered_hidden)
            accumulation_sources = ordered_sources.to(dtype=accumulation_dtype)
            accumulation_targets = ordered_targets.to(dtype=accumulation_dtype)
            normalized_messages = torch.zeros_like(
                hidden_states,
                dtype=accumulation_dtype,
            )
            segment_lengths = ptr[1:] - ptr[:-1]
            uniform_segment_length = int(segment_lengths[0].item())
            if bool((segment_lengths == uniform_segment_length).all().item()):
                num_graphs = int(segment_lengths.numel())
                batched_sources = accumulation_sources.reshape(
                    num_graphs,
                    uniform_segment_length,
                    self.hidden_dim,
                )
                batched_targets = accumulation_targets.reshape_as(batched_sources)
                prefix_source_sum = (
                    batched_sources.cumsum(dim=1) - batched_sources
                )
                predecessor_count = torch.arange(
                    uniform_segment_length,
                    device=device,
                    dtype=accumulation_dtype,
                ).view(1, uniform_segment_length, 1)
                batched_messages = torch.where(
                    predecessor_count > 0,
                    prefix_source_sum / predecessor_count.clamp_min(1.0)
                    + batched_targets,
                    torch.zeros_like(prefix_source_sum),
                )
                normalized_messages.index_copy_(
                    0,
                    order,
                    batched_messages.reshape_as(accumulation_sources),
                )
            else:
                for start_tensor, end_tensor in zip(ptr[:-1], ptr[1:], strict=True):
                    start = int(start_tensor.item())
                    end = int(end_tensor.item())
                    if end - start <= 1:
                        continue
                    segment_sources = accumulation_sources[start:end]
                    prefix_source_sum = segment_sources.cumsum(dim=0) - segment_sources
                    predecessor_count = torch.arange(
                        end - start,
                        device=device,
                        dtype=accumulation_dtype,
                    ).unsqueeze(-1)
                    segment_messages = torch.where(
                        predecessor_count > 0,
                        prefix_source_sum / predecessor_count.clamp_min(1.0)
                        + accumulation_targets[start:end],
                        torch.zeros_like(prefix_source_sum),
                    )
                    normalized_messages.index_copy_(
                        0,
                        order[start:end],
                        segment_messages,
                    )
            updated = self.message_norm(
                hidden_states
                + self.self_projection(hidden_states)
                + normalized_messages.to(dtype=dtype)
            )
            return self.feedforward_norm(updated + self.feedforward(updated))
        src_indices = edge_index[0].to(device=device)
        dst_indices = edge_index[1].to(device=device)
        relation_type = relation_type.to(device=device)
        _validate_long_index_bounds(
            torch.cat((src_indices, dst_indices)),
            upper_bound=int(hidden_states.shape[0]),
            boundary="heterograph relation edge-index validation",
        )
        _validate_long_index_bounds(
            relation_type,
            upper_bound=len(self.source_projections),
            boundary="heterograph relation-type validation",
        )
        incoming_messages = torch.zeros_like(
            hidden_states,
            dtype=accumulation_dtype,
        )
        incoming_degrees = torch.zeros(
            (hidden_states.shape[0], 1),
            device=device,
            dtype=accumulation_dtype,
        )

        for relation_id, (source_projection, target_projection) in enumerate(
            zip(self.source_projections, self.target_projections, strict=True)
        ):
            relation_mask = relation_type == relation_id
            if not bool(relation_mask.any().item()):
                continue
            relation_src = src_indices[relation_mask]
            relation_dst = dst_indices[relation_mask]
            source_messages = source_projection(
                hidden_states.index_select(0, relation_src)
            )
            target_messages = target_projection(
                hidden_states.index_select(0, relation_dst)
            )
            relation_messages = _accumulate_relation_projection_messages(
                source_messages,
                target_messages,
                accumulation_dtype=accumulation_dtype,
            )
            incoming_messages.index_add_(
                0,
                relation_dst,
                relation_messages,
            )
            incoming_degrees.index_add_(
                0,
                relation_dst,
                torch.ones(
                    (relation_dst.shape[0], 1),
                    device=device,
                    dtype=accumulation_dtype,
                ),
            )

        normalized_messages = incoming_messages / incoming_degrees.clamp_min_(1.0)
        updated = self.message_norm(
            hidden_states
            + self.self_projection(hidden_states)
            + normalized_messages.to(dtype=dtype)
        )
        return self.feedforward_norm(updated + self.feedforward(updated))


def build_dagformer_adjs(
    edge_index: Tensor,
    *,
    num_nodes: int,
) -> list[Tensor]:
    """Build the two-slot adjacency list DAGformer expects.

    Upstream reads slot zero as a self-looped adjacency for its auxiliary edge
    loss and slot one as the DAG adjacency for directed message passing.
    Both slots get the same directed adjacency here, self-looped only in slot
    zero.
    """
    cleaned, _ = remove_self_loops(edge_index)
    edge_with_self_loops, _ = add_self_loops(cleaned, num_nodes=num_nodes)
    return [edge_with_self_loops, cleaned]


def _repeat_edge_index_for_disconnected_contexts(
    edge_index: Tensor,
    *,
    num_nodes_per_context: int,
    num_contexts: int,
    device: torch.device,
) -> Tensor:
    """Repeat one graph topology as a disconnected PyG-style union."""
    resolved_num_contexts = int(num_contexts)
    resolved_num_nodes = int(num_nodes_per_context)
    if resolved_num_contexts < 0:
        raise ValueError(f"num_contexts must be non-negative, got {resolved_num_contexts}.")
    if resolved_num_nodes <= 0:
        raise ValueError(f"num_nodes_per_context must be positive, got {resolved_num_nodes}.")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            "edge_index must have shape [2, E], "
            f"got {tuple(edge_index.shape)}."
        )
    edge_index = edge_index.to(device=device, dtype=torch.long)
    if resolved_num_contexts == 0 or int(edge_index.shape[1]) == 0:
        return edge_index.new_empty((2, 0))
    offsets = (
        torch.arange(resolved_num_contexts, device=device, dtype=edge_index.dtype)
        * resolved_num_nodes
    ).view(resolved_num_contexts, 1, 1)
    repeated = edge_index.unsqueeze(0) + offsets
    return repeated.permute(1, 0, 2).reshape(2, resolved_num_contexts * edge_index.shape[1])


def _context_chunk_size(
    num_contexts: int,
    *,
    edge_counts: Sequence[int],
    max_context_edges_per_batch: int,
) -> int:
    """Return a context microbatch size that bounds materialized PyG edges."""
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


def _apply_complete_dag_eval_context_cap(
    chunk_size: int,
    *,
    config: DAGformerConfig,
    graph_connectivity: str,
    training_with_gradients: bool,
) -> int:
    """Apply the authenticated complete-DAG context cap only during evaluation."""
    resolved_chunk_size = int(chunk_size)
    if training_with_gradients:
        return resolved_chunk_size
    if config.attention_backend != DAGFORMER_ATTENTION_FACTORIZED:
        return resolved_chunk_size
    if graph_connectivity != GRAPH_CONNECTIVITY_COMPLETE_DAG:
        return resolved_chunk_size
    context_cap = int(config.complete_dag_eval_contexts_per_batch)
    if context_cap <= 0:
        return resolved_chunk_size
    return max(1, min(resolved_chunk_size, context_cap))


def _requires_full_context_batch(config: DAGformerConfig) -> bool:
    """Return whether context microbatching would silently change training math."""
    return float(config.dropout) != 0.0


def _validate_context_chunking_contract(
    config: DAGformerConfig,
    *,
    num_contexts: int,
    chunk_size: int,
    training: bool,
) -> None:
    """Reject hidden context microbatching when it is not mathematically exact."""
    if int(chunk_size) >= int(num_contexts):
        return
    if not bool(training):
        return
    if not _requires_full_context_batch(config):
        return
    raise ValueError(
        "DAGformer context microbatching would change the training computation for "
        "the current config because dropout changes the RNG sequence across context "
        "microbatches. "
        "Use max_context_edges_per_batch=0 for one full disconnected-union batch, "
        "or disable dropout before enabling context microbatching."
    )


def _dagformer_no_edge_loss_forward(self, z, adjs, tau, sat=0):
    """Run the official DAGformer convolution without unused edge-loss diagnostics."""
    del tau
    if z.ndim != 3:
        raise ValueError(
            "Patched DAGformer convolution expects input with shape [B, N, D], "
            f"got {tuple(z.shape)}."
        )
    if int(z.shape[0]) != 1:
        raise ValueError(
            "The local DAGformer adapter batches contexts as a disconnected node union, "
            f"so the official batch axis must remain 1, got {int(z.shape[0])}."
        )
    num_nodes = int(z.shape[1])
    profile_mark(
        "dagformer conv no_edge_loss input",
        z,
        num_nodes=num_nodes,
        graph_edges=int(adjs[1].shape[1]) if len(adjs) > 1 else 0,
        self_loop_edges=int(adjs[0].shape[1]) if adjs else 0,
        num_heads=int(self.num_heads),
        out_channels=int(self.out_channels),
    )
    if sat == 1:
        with profiled_stage(
            "dagformer conv structure_extractor",
            z,
            fields={
                "num_nodes": num_nodes,
                "self_loop_edges": int(adjs[0].shape[1]) if adjs else 0,
            },
        ):
            z = self.structure_extractor(z.squeeze(0), adjs[0]).unsqueeze(0)
    with profiled_stage(
        "dagformer conv qkv",
        z,
        fields={
            "num_nodes": num_nodes,
            "num_heads": int(self.num_heads),
            "out_channels": int(self.out_channels),
        },
    ):
        v = self.to_v(z).squeeze(0)
        qk = self.to_qk(z).squeeze(0).chunk(2, dim=-1)
    with profiled_stage(
        "dagformer conv propagate",
        v,
        qk[0],
        qk[1],
        fields={
            "num_nodes": num_nodes,
            "graph_edges": int(adjs[1].shape[1]) if len(adjs) > 1 else 0,
            "num_heads": int(self.num_heads),
            "out_channels": int(self.out_channels),
        },
    ):
        out = self.propagate(
            adjs[1],
            v=v,
            qk=qk,
            edge_attr=None,
            size=None,
            return_attn=False,
        )
    with profiled_stage(
        "dagformer conv output_projection",
        out,
        fields={
            "num_nodes": num_nodes,
            "num_heads": int(self.num_heads),
            "out_channels": int(self.out_channels),
        },
    ):
        hidden = out.reshape(num_nodes, self.num_heads * self.out_channels)
        hidden = hidden.reshape(1, num_nodes, self.num_heads, self.out_channels)
        return self.Wo(hidden.flatten(-2, -1))


def _patch_dagformer_no_edge_loss_convs(model: nn.Module) -> None:
    """Skip upstream edge-attention diagnostics when auxiliary edge loss is disabled."""
    for conv in getattr(model, "convs", ()):
        if bool(getattr(conv, "use_edge_loss", True)):
            continue
        if bool(getattr(conv, "_mi_skips_unused_edge_attention", False)):
            continue
        conv.forward = MethodType(_dagformer_no_edge_loss_forward, conv)
        conv._mi_skips_unused_edge_attention = True


def _dagformer_factorized_forward(self, z, adjs, tau, sat=0):
    """Run one official DAGformer convolution with mask-aware factorized attention."""
    if sat != 0:
        raise ValueError(
            "Factorized DAGformer attention requires sat=0; got "
            f"sat={sat!r}."
        )
    if z.ndim != 3 or int(z.shape[0]) != 1:
        raise ValueError(
            "Factorized DAGformer convolution expects input with shape [1, N, D], "
            f"got {tuple(z.shape)}."
        )
    if len(adjs) < 3 or not isinstance(adjs[2], FactorizedAttentionPlan):
        raise ValueError(
            "Factorized DAGformer convolution requires a FactorizedAttentionPlan in adjs[2]."
        )
    num_nodes = int(z.shape[1])
    value = self.to_v(z).squeeze(0).reshape(
        num_nodes,
        int(self.num_heads),
        int(self.out_channels),
    )
    query_key = self.to_qk(z).squeeze(0).chunk(2, dim=-1)
    query = query_key[0].reshape(
        num_nodes,
        int(self.num_heads),
        int(self.out_channels),
    )
    key = query_key[1].reshape_as(query)
    with profiled_stage(
        "dagformer conv factorized reduction",
        query,
        key,
        value,
        fields={
            "num_nodes": num_nodes,
            "num_heads": int(self.num_heads),
            "out_channels": int(self.out_channels),
            "random_feature_rank": int(self.nb_random_features),
            "graph_connectivity": adjs[2].graph_connectivity,
        },
    ):
        out = factorized_graph_attention(
            query,
            key,
            value,
            plan=adjs[2],
            projection_matrix=self._mi_factorized_projection,
            query_feature_map=self.kernel_transformation,
            tau=float(tau),
            numerical_stabilizer=float(self._mi_factorized_numerical_stabilizer),
        )
    hidden = out.reshape(1, num_nodes, int(self.num_heads) * int(self.out_channels))
    return self.Wo(hidden)


def _patch_dagformer_factorized_convs(
    model: nn.Module,
    *,
    projection_seed: int,
    numerical_stabilizer: float,
) -> None:
    """Install the shared factorized execution path on official convolution modules."""
    for layer_index, conv in enumerate(getattr(model, "convs", ())):
        if bool(getattr(conv, "use_edge_loss", False)):
            raise ValueError(
                "Factorized DAGformer attention cannot be combined with use_edge_loss=True."
            )
        original_forward = conv.forward
        forward_function = getattr(original_forward, "__func__", original_forward)
        create_projection_matrix = forward_function.__globals__.get(
            "create_projection_matrix"
        )
        if create_projection_matrix is None:
            raise RuntimeError(
                "Pinned DAGformer convolution does not expose create_projection_matrix."
            )
        cuda_devices = (
            list(range(torch.cuda.device_count()))
            if torch.cuda.is_available()
            else []
        )
        with torch.random.fork_rng(devices=cuda_devices):
            projection = create_projection_matrix(
                int(conv.nb_random_features),
                int(conv.out_channels),
                seed=int(projection_seed) + layer_index,
            )
        conv.register_buffer(
            "_mi_factorized_projection",
            projection,
            persistent=True,
        )
        conv._mi_factorized_numerical_stabilizer = float(numerical_stabilizer)
        conv._mi_factorized_layer_index = int(layer_index)
        conv._mi_factorized_projection_seed = int(projection_seed) + layer_index
        conv._mi_factorized_projection_base_seed = int(projection_seed)
        conv._mi_factorized_head_dimension = int(conv.out_channels)
        conv._mi_factorized_random_feature_rank = int(conv.nb_random_features)
        conv.forward = MethodType(_dagformer_factorized_forward, conv)
        conv._mi_factorized_attention = True


class DAGformerLineGraphClassifier(nn.Module):
    """The DAGformer backbone over dense line-graph episodes.

    Graph learning runs on each valid ``(support example, position)`` slice
    independently, and the Deep Sets pooling over positions and support
    examples happens only afterwards, so pooling never precedes message
    passing.
    """

    def __init__(
        self,
        input_dim: int,
        config: DAGformerConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or DAGformerConfig()
        dag_nodeformer = _load_dagformer_class()
        with _dagformer_modules_registered():
            self.model = dag_nodeformer(
                input_dim,
                self.config.hidden_channels,
                self.config.hidden_channels,
                num_layers=self.config.num_layers,
                num_heads=self.config.num_heads,
                dropout=self.config.dropout,
                nb_random_features=self.config.nb_random_features,
                use_bn=self.config.use_bn,
                use_gumbel=self.config.use_gumbel,
                use_residual=self.config.use_residual,
                use_act=self.config.use_act,
                use_jk=self.config.use_jk,
                nb_gumbel_sample=self.config.nb_gumbel_sample,
                rb_order=self.config.rb_order,
                rb_trans=self.config.rb_trans,
                use_edge_loss=self.config.use_edge_loss,
            )
        if self.config.attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
            _patch_dagformer_factorized_convs(
                self.model,
                projection_seed=self.config.factorized_projection_seed,
                numerical_stabilizer=self.config.factorized_numerical_stabilizer,
            )
        elif not self.config.use_edge_loss:
            _patch_dagformer_no_edge_loss_convs(self.model)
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

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run DAGformer on one line graph."""
        hidden_states, edge_losses = self._encode_graph_slice(node_features, edge_index)
        node_features = node_features.to(device=hidden_states.device)
        log_tensor("dagformer node_features", node_features)
        log_tensor("dagformer edge_index", edge_index)
        component_edge_hidden = self.component_edge_readout(hidden_states)
        logits = self.component_edge_pipeline.score_singleton_prompt(
            component_edge_hidden
        )
        log_tensor("dagformer logits", logits)
        log_cuda_devices("dagformer forward", logits, node_features)
        return logits, edge_losses

    def _encode_graph_slice(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        *,
        factorized_plan: FactorizedAttentionPlan | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run only the graph-learning backbone for one explicit graph slice."""
        device = next(self.model.parameters()).device
        node_features = node_features.to(device=device)
        edge_index = edge_index.to(device=device)
        num_nodes = int(node_features.shape[0])
        num_edges = int(edge_index.shape[1])
        profile_mark(
            "dagformer encode graph slice input",
            node_features,
            edge_index,
            num_nodes=num_nodes,
            num_edges=num_edges,
            input_dim=int(node_features.shape[-1]),
        )
        with profiled_stage(
            "dagformer encode graph slice build_adjs",
            edge_index,
            fields={
                "num_nodes": num_nodes,
                "num_edges": num_edges,
            },
        ):
            if self.config.attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
                if factorized_plan is None:
                    factorized_plan = repeat_factorized_attention_plan(
                        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
                        edge_index=edge_index,
                        topological_order=None,
                        num_nodes_per_graph=num_nodes,
                        num_graphs=1,
                        device=device,
                    )
                adjs = [
                    edge_index.new_empty((2, 0)),
                    factorized_plan.edge_index,
                    factorized_plan,
                ]
            else:
                if factorized_plan is not None:
                    raise ValueError(
                        "Quadratic DAGformer attention does not accept a factorized plan."
                    )
                adjs = build_dagformer_adjs(
                    edge_index,
                    num_nodes=num_nodes,
                )
        profile_mark(
            "dagformer encode graph slice adjs",
            adjs[0],
            adjs[1],
            num_nodes=num_nodes,
            self_loop_edges=int(adjs[0].shape[1]),
            graph_edges=int(adjs[1].shape[1]),
        )
        with profiled_stage(
            "dagformer encode graph slice model",
            node_features,
            edge_index,
            fields={
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "input_dim": int(node_features.shape[-1]),
            },
        ):
            output = self.model(node_features, adjs, tau=self.config.tau, sat=self.config.sat)
        if self.config.use_edge_loss:
            hidden_states, edge_losses = output
            return hidden_states, edge_losses
        return output, []

    def _encode_graph_slice_for_prompt_pool(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        *,
        factorized_plan: FactorizedAttentionPlan | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode one prompt-pool slice with the same graph path used at inference."""
        if factorized_plan is None:
            return self._encode_graph_slice(node_features, edge_index)
        return self._encode_graph_slice(
            node_features,
            edge_index,
            factorized_plan=factorized_plan,
        )

    def _encode_graph_context_batch(
        self,
        context_features: Tensor,
        edge_index: Tensor,
        *,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
        topological_order: Tensor | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode valid prompt-pool contexts as one disconnected PyG graph."""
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
        profile_mark(
            "dagformer context batch input",
            context_features,
            edge_index,
            num_contexts=num_contexts,
            num_nodes=num_nodes,
            input_dim=input_dim,
            base_edges=int(edge_index.shape[1]),
        )
        with profiled_stage(
            "dagformer context batch to_device",
            context_features,
            fields={
                "num_contexts": num_contexts,
                "num_nodes": num_nodes,
                "input_dim": input_dim,
                "target_device": str(model_device),
            },
        ):
            context_features = context_features.to(device=model_device)
        base_edge_count = int(edge_index.shape[1])
        chunk_size = _context_chunk_size(
            num_contexts,
            edge_counts=(base_edge_count + num_nodes,),
            max_context_edges_per_batch=self.config.max_context_edges_per_batch,
        )
        chunk_size = _apply_complete_dag_eval_context_cap(
            chunk_size,
            config=self.config,
            graph_connectivity=graph_connectivity,
            training_with_gradients=bool(self.training and torch.is_grad_enabled()),
        )
        if self.config.use_edge_loss and chunk_size < num_contexts:
            chunk_size = num_contexts
        _validate_context_chunking_contract(
            self.config,
            num_contexts=num_contexts,
            chunk_size=chunk_size,
            training=self.training,
        )
        profile_mark(
            "dagformer context batch plan",
            context_features,
            num_contexts=num_contexts,
            num_nodes=num_nodes,
            input_dim=input_dim,
            base_edges=base_edge_count,
            chunk_size=chunk_size,
            max_context_edges_per_batch=int(self.config.max_context_edges_per_batch),
            complete_dag_eval_contexts_per_batch=int(
                self.config.complete_dag_eval_contexts_per_batch
            ),
            graph_connectivity=graph_connectivity,
            training_with_gradients=bool(self.training and torch.is_grad_enabled()),
        )
        hidden_chunks: list[Tensor] = []
        aggregated_edge_losses: list[Tensor] = []
        for chunk_index, start in enumerate(range(0, num_contexts, chunk_size)):
            end = min(start + chunk_size, num_contexts)
            chunk_contexts = int(end - start)
            repeated_edges = chunk_contexts * base_edge_count
            with profiled_stage(
                "dagformer context batch chunk flatten",
                context_features,
                fields={
                    "chunk_index": chunk_index,
                    "start": start,
                    "end": end,
                    "chunk_contexts": chunk_contexts,
                    "chunk_nodes": chunk_contexts * num_nodes,
                    "repeated_edges": repeated_edges,
                },
            ):
                flat_features = context_features[start:end].reshape(
                    chunk_contexts * num_nodes,
                    input_dim,
                )
            with profiled_stage(
                "dagformer context batch chunk repeat_edges",
                edge_index,
                fields={
                    "chunk_index": chunk_index,
                    "chunk_contexts": chunk_contexts,
                    "num_nodes_per_context": num_nodes,
                    "base_edges": base_edge_count,
                    "repeated_edges": repeated_edges,
                },
            ):
                factorized_plan = None
                if self.config.attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
                    factorized_plan = repeat_factorized_attention_plan(
                        graph_connectivity=graph_connectivity,
                        edge_index=edge_index,
                        topological_order=topological_order,
                        num_nodes_per_graph=num_nodes,
                        num_graphs=chunk_contexts,
                        device=model_device,
                    )
                    batched_edge_index = factorized_plan.edge_index
                else:
                    batched_edge_index = _repeat_edge_index_for_disconnected_contexts(
                        edge_index,
                        num_nodes_per_context=num_nodes,
                        num_contexts=chunk_contexts,
                        device=model_device,
                    )
            profile_mark(
                "dagformer context batch chunk ready",
                flat_features,
                batched_edge_index,
                chunk_index=chunk_index,
                chunk_contexts=chunk_contexts,
                chunk_nodes=int(flat_features.shape[0]),
                repeated_edges=int(batched_edge_index.shape[1]),
            )
            with profiled_stage(
                "dagformer context batch chunk encode",
                flat_features,
                batched_edge_index,
                fields={
                    "chunk_index": chunk_index,
                    "chunk_contexts": chunk_contexts,
                    "chunk_nodes": int(flat_features.shape[0]),
                    "repeated_edges": int(batched_edge_index.shape[1]),
                },
            ):
                if factorized_plan is None:
                    hidden, edge_losses = self._encode_graph_slice_for_prompt_pool(
                        flat_features,
                        batched_edge_index,
                    )
                else:
                    hidden, edge_losses = self._encode_graph_slice_for_prompt_pool(
                        flat_features,
                        batched_edge_index,
                        factorized_plan=factorized_plan,
                    )
            with profiled_stage(
                "dagformer context batch chunk reshape_hidden",
                hidden,
                fields={
                    "chunk_index": chunk_index,
                    "chunk_contexts": chunk_contexts,
                    "num_nodes": num_nodes,
                    "hidden_dim": int(hidden.shape[-1]),
                },
            ):
                hidden_chunks.append(
                    hidden.reshape(chunk_contexts, num_nodes, int(hidden.shape[-1]))
                )
            aggregated_edge_losses.extend(edge_losses)
        with profiled_stage(
            "dagformer context batch concat_hidden",
            *hidden_chunks,
            fields={
                "num_chunks": len(hidden_chunks),
                "num_contexts": num_contexts,
                "num_nodes": num_nodes,
            },
        ):
            return torch.cat(hidden_chunks, dim=0), aggregated_edge_losses

    def _prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        """Build the shared reducer around this checkpoint-compatible pool state."""
        return self.component_edge_pipeline.prompt_pool_reducer()

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self._prompt_pool_reducer()

    def prompt_pool_device(self) -> torch.device:
        """Return the device where prompt-pool graph contexts are encoded."""
        return next(self.model.parameters()).device

    def prompt_pool_must_preserve_full_context_batch(self) -> bool:
        """Return whether context splitting would change this graph learner's math."""
        if self.config.use_edge_loss:
            return True
        return bool(
            self.training
            and torch.is_grad_enabled()
            and _requires_full_context_batch(self.config)
        )

    def _pool_graph_slice_states(
        self,
        slice_states: Tensor,
        *,
        position_mask: Tensor | None,
        reduce: str,
    ) -> Tensor:
        """Pool graph-conditioned states over positions and support examples."""
        return self._prompt_pool_reducer().pool_graph_slice_states(
            slice_states,
            position_mask=position_mask,
            reduce=reduce,
        )

    def _eval_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: Tensor,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> int:
        """Return the eval-time context chunk size for memory-bounded pooling."""
        if self.config.use_edge_loss:
            return int(num_contexts)
        edge_budget = int(self.config.max_context_edges_per_batch)
        if edge_budget <= 0:
            edge_budget = _DEFAULT_EVAL_CONTEXT_EDGES_PER_BATCH
        edge_chunk_size = _context_chunk_size(
            int(num_contexts),
            edge_counts=(int(edge_index.shape[1]) + int(num_nodes),),
            max_context_edges_per_batch=edge_budget,
        )
        return _apply_complete_dag_eval_context_cap(
            edge_chunk_size,
            config=self.config,
            graph_connectivity=graph_connectivity,
            training_with_gradients=False,
        )

    def _prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: Tensor,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> int:
        """Return a context chunk size that preserves training math."""
        resolved_contexts = int(num_contexts)
        if resolved_contexts <= 0:
            return 1
        if self.config.use_edge_loss:
            return resolved_contexts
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

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: Tensor,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    ) -> int:
        return self._prompt_pool_context_chunk_size(
            num_contexts=num_contexts,
            num_nodes=num_nodes,
            edge_index=edge_index,
            graph_connectivity=graph_connectivity,
        )

    def encode_prompt_pool_context_batch(
        self,
        context_features: Tensor,
        edge_index: Tensor,
        *,
        graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
        topological_order: Tensor | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden, auxiliary_outputs = self._encode_graph_context_batch(
            context_features,
            edge_index,
            graph_connectivity=graph_connectivity,
            topological_order=topological_order,
        )
        return self.component_edge_readout(hidden), auxiliary_outputs

    def _factorized_prompt_pool_kwargs(
        self,
        line_graph: DirectedLineGraph,
    ) -> dict[str, object]:
        """Return implicit topology metadata only for the factorized backend."""
        if self.config.attention_backend != DAGFORMER_ATTENTION_FACTORIZED:
            return {}
        if (
            line_graph.graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG
            and line_graph.complete_dag_materialized
        ):
            raise ValueError(
                "Factorized complete-DAG attention requires an implicit line-graph topology."
            )
        return {
            "graph_connectivity": line_graph.graph_connectivity,
            "topological_order": line_graph.topological_order,
        }

    def prompt_pool_topology_kwargs(
        self,
        line_graph: DirectedLineGraph,
    ) -> dict[str, object]:
        """Return backend-specific topology metadata for feature-attention wrappers."""
        return self._factorized_prompt_pool_kwargs(line_graph)

    def score_prompt_pool_hidden(self, pooled_hidden: Tensor) -> Tensor:
        """Map pooled graph-hidden states to graph-learner logits."""
        return self.component_edge_pipeline.score(pooled_hidden)

    def _forward_prompt_pool_4d_streamed(
        self,
        *,
        dense: Tensor,
        edge_index: Tensor,
        position_mask: Tensor,
        reduce: str,
        factorized_plan_kwargs: dict[str, object] | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode 4D prompt pools without materializing every hidden state."""
        model_device = next(self.model.parameters()).device
        batch_size, num_positions, num_nodes, _ = map(int, dense.shape)
        valid_contexts = int(position_mask.to(dtype=torch.bool).sum().item())
        graph_connectivity = str(
            (factorized_plan_kwargs or {}).get(
                "graph_connectivity",
                GRAPH_CONNECTIVITY_OBSERVED,
            )
        )
        chunk_size = self._prompt_pool_context_chunk_size(
            num_contexts=valid_contexts,
            num_nodes=num_nodes,
            edge_index=edge_index,
            graph_connectivity=graph_connectivity,
        )
        return self._prompt_pool_reducer().stream_4d_contexts(
            dense,
            position_mask=position_mask,
            encode_contexts=lambda chunk: self.encode_prompt_pool_context_batch(
                chunk,
                edge_index,
                **(factorized_plan_kwargs or {}),
            ),
            chunk_size=chunk_size,
            target_device=model_device,
            reduce=reduce,
            stage_prefix="dagformer prompt_pool streamed",
            plan_fields={
                "line_edges": int(edge_index.shape[1]),
                "batch_size": batch_size,
                "num_positions": num_positions,
                "training": bool(self.training and torch.is_grad_enabled()),
                "graph_connectivity": graph_connectivity,
                "complete_dag_eval_contexts_per_batch": int(
                    self.config.complete_dag_eval_contexts_per_batch
                ),
            },
        )

    def forward_prompt_pool(
        self,
        prompt_pool: DensePromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[Tensor, list[Tensor]]:
        """Run DAGformer per valid slice and pool only after graph learning."""
        log_tensor("dagformer prompt_pool dense_features", prompt_pool.dense_features)
        dense = prompt_pool.dense_features
        edge_index = prompt_pool.line_graph.edge_index
        factorized_plan_kwargs = self._factorized_prompt_pool_kwargs(
            prompt_pool.line_graph
        )
        profile_mark(
            "dagformer prompt_pool input",
            dense,
            edge_index,
            dense_ndim=int(dense.ndim),
            line_nodes=int(prompt_pool.line_graph.num_nodes),
            line_edges=int(edge_index.shape[1]),
            reduce=reduce,
        )
        aggregated_edge_losses: list[Tensor] = []
        if dense.ndim == 3:
            batch_size, num_nodes, _ = dense.shape
            with profiled_stage(
                "dagformer prompt_pool encode 3d",
                dense,
                edge_index,
                fields={
                    "batch_size": int(batch_size),
                    "num_nodes": int(num_nodes),
                    "line_edges": int(edge_index.shape[1]),
                },
            ):
                hidden_states, aggregated_edge_losses = self.encode_prompt_pool_context_batch(
                    dense,
                    edge_index,
                    **factorized_plan_kwargs,
                )
            if int(hidden_states.shape[0]) != batch_size or int(hidden_states.shape[1]) != num_nodes:
                raise RuntimeError(
                    "Batched DAGformer context output shape drifted; got "
                    f"{tuple(hidden_states.shape)} for dense shape {tuple(dense.shape)}."
                )
        elif dense.ndim == 4:
            pooled_hidden, aggregated_edge_losses = (
                self._forward_prompt_pool_4d_streamed(
                    dense=dense,
                    edge_index=edge_index,
                    position_mask=prompt_pool.position_mask,
                    reduce=reduce,
                    factorized_plan_kwargs=factorized_plan_kwargs,
                )
            )
        else:
            raise ValueError(
                "Expected DensePromptPool.dense_features with shape [B, N, F] or [B, P, N, F], "
                f"got {tuple(dense.shape)}."
            )
        if dense.ndim == 3:
            with profiled_stage(
                "dagformer prompt_pool pool graph slice states",
                hidden_states,
                fields={
                    "dense_ndim": int(dense.ndim),
                    "reduce": reduce,
                    "hidden_shape": tuple(hidden_states.shape),
                },
            ):
                pooled_hidden = self._pool_graph_slice_states(
                    hidden_states,
                    position_mask=None,
                    reduce=reduce,
                )
        with profiled_stage(
            "dagformer prompt_pool output head",
            pooled_hidden,
            fields={
                "num_nodes": int(pooled_hidden.shape[0]),
                "hidden_dim": int(pooled_hidden.shape[-1]),
            },
        ):
            logits = self.component_edge_pipeline.score(pooled_hidden)
        log_tensor("dagformer pooled hidden states", pooled_hidden)
        log_tensor("dagformer pooled logits", logits)
        profile_mark(
            "dagformer prompt_pool output",
            logits,
            num_logits=int(logits.shape[0]),
            edge_losses=len(aggregated_edge_losses),
        )
        return logits, aggregated_edge_losses


class StructuralHeterographDAGformerClassifier(nn.Module):
    """The DAGformer backbone over the component-edge incidence graph.

    The incidence graph's relation structure survives into graph learning
    rather than being flattened away first.
    Node-kind embeddings may be injected up front, relation-aware message
    passing runs both before and after the backbone, and component nodes and
    edge nodes are refined separately before the edge head reads them.
    """

    def __init__(
        self,
        input_dim: int,
        config: DAGformerConfig | None = None,
        *,
        num_pre_relation_layers: int = 2,
        num_post_relation_layers: int = 1,
        use_node_type_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = DAGformerLineGraphClassifier(input_dim=input_dim, config=config)
        self.use_node_type_embedding = bool(use_node_type_embedding)
        self.node_type_embedding = (
            nn.Embedding(NUM_STRUCTURAL_HETEROGRAPH_NODE_TYPES, int(input_dim))
            if self.use_node_type_embedding
            else None
        )
        self.input_norm = nn.LayerNorm(int(input_dim))
        self.pre_relation_layers = nn.ModuleList(
            [HeterographRelationMessagePassingLayer(int(input_dim)) for _ in range(int(num_pre_relation_layers))]
        )
        hidden_dim = int(self.backbone.config.hidden_channels)
        self.post_relation_layers = nn.ModuleList(
            [HeterographRelationMessagePassingLayer(hidden_dim) for _ in range(int(num_post_relation_layers))]
        )
        self.original_node_refinement = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_node_refinement = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.component_edge_readout = IndexedComponentEdgeReadout(hidden_dim)

    @property
    def component_edge_pipeline(self) -> ComponentEdgePromptClassifier:
        return self.backbone.component_edge_pipeline

    @property
    def output_head(self) -> nn.Linear:
        return self.component_edge_pipeline.classifier

    def _initialize_graph_slice(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        total_nodes = int(structural_graph.num_nodes)
        hidden_dim = int(node_features.shape[-1])
        initialized = torch.zeros(
            (total_nodes, hidden_dim),
            dtype=node_features.dtype,
            device=node_features.device,
        )
        initialized[structural_graph.original_node_indices.to(device=node_features.device)] = node_features
        initialized[structural_graph.edge_node_indices.to(device=node_features.device)] = edge_features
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
        """Initialize a disconnected union of component-edge incidence contexts."""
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
        if int(node_features.shape[-1]) != int(edge_features.shape[-1]):
            raise ValueError(
                "Component-edge incidence node and edge context batches must share feature dimension, "
                f"got {tuple(node_features.shape)} and {tuple(edge_features.shape)}."
            )
        num_contexts = int(node_features.shape[0])
        total_nodes = int(structural_graph.num_nodes)
        hidden_dim = int(node_features.shape[-1])
        initialized = torch.zeros(
            (num_contexts, total_nodes, hidden_dim),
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

    def _apply_structural_refinement(
        self,
        hidden_states: Tensor,
        structural_graph: StructuralHeterograph,
    ) -> Tensor:
        refined = hidden_states.clone()
        original_indices = structural_graph.original_node_indices.to(device=hidden_states.device)
        edge_indices = structural_graph.edge_node_indices.to(device=hidden_states.device)
        if int(original_indices.numel()) > 0:
            original_states = hidden_states.index_select(0, original_indices)
            refined.index_copy_(
                0,
                original_indices,
                original_states + self.original_node_refinement(original_states),
            )
        if int(edge_indices.numel()) > 0:
            edge_states = hidden_states.index_select(0, edge_indices)
            refined.index_copy_(
                0,
                edge_indices,
                edge_states + self.edge_node_refinement(edge_states),
            )
        return refined

    def _apply_structural_refinement_context_batch(
        self,
        hidden_states: Tensor,
        structural_graph: StructuralHeterograph,
    ) -> Tensor:
        """Apply structural refinements to a batched disconnected union."""
        if hidden_states.ndim != 3:
            raise ValueError(
                "Expected hidden_states with shape [C, N, D], "
                f"got {tuple(hidden_states.shape)}."
            )
        refined = hidden_states.clone()
        original_indices = structural_graph.original_node_indices.to(device=hidden_states.device)
        edge_indices = structural_graph.edge_node_indices.to(device=hidden_states.device)
        hidden_dim = int(hidden_states.shape[-1])
        if int(original_indices.numel()) > 0:
            original_states = hidden_states.index_select(1, original_indices)
            original_delta = self.original_node_refinement(
                original_states.reshape(-1, hidden_dim)
            ).reshape_as(original_states)
            refined[:, original_indices] = original_states + original_delta
        if int(edge_indices.numel()) > 0:
            edge_states = hidden_states.index_select(1, edge_indices)
            edge_delta = self.edge_node_refinement(
                edge_states.reshape(-1, hidden_dim)
            ).reshape_as(edge_states)
            refined[:, edge_indices] = edge_states + edge_delta
        return refined

    def _factorized_structural_plan(
        self,
        structural_graph: StructuralHeterograph,
        *,
        num_graphs: int,
        device: torch.device,
    ) -> FactorizedAttentionPlan | None:
        """Build the shared backbone/relation plan for structural contexts."""
        if self.backbone.config.attention_backend != DAGFORMER_ATTENTION_FACTORIZED:
            return None
        if (
            structural_graph.graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG
            and structural_graph.complete_dag_materialized
        ):
            raise ValueError(
                "Factorized complete-DAG attention requires an implicit structural topology."
            )
        return repeat_factorized_attention_plan(
            graph_connectivity=structural_graph.graph_connectivity,
            edge_index=structural_graph.edge_index,
            topological_order=structural_graph.topological_order,
            num_nodes_per_graph=int(structural_graph.num_nodes),
            num_graphs=int(num_graphs),
            device=device,
        )

    @staticmethod
    def _apply_relation_layer(
        relation_layer: HeterographRelationMessagePassingLayer,
        hidden_states: Tensor,
        edge_index: Tensor,
        relation_type: Tensor,
        *,
        factorized_plan: FactorizedAttentionPlan | None,
    ) -> Tensor:
        """Apply sparse or complete-DAG-prefix relation aggregation."""
        if (
            factorized_plan is not None
            and factorized_plan.graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG
        ):
            return relation_layer(
                hidden_states,
                edge_index,
                relation_type,
                topological_order=factorized_plan.topological_order,
                graph_ptr=factorized_plan.graph_ptr,
            )
        return relation_layer(hidden_states, edge_index, relation_type)

    def _encode_structural_graph_slice(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        graph_slice = self._initialize_graph_slice(structural_graph, node_features, edge_features)
        graph_edge_index = structural_graph.edge_index.to(device=graph_slice.device)
        message_edge_index = getattr(
            structural_graph,
            "message_passing_edge_index",
            structural_graph.edge_index,
        ).to(device=graph_slice.device)
        message_relation_type = getattr(
            structural_graph,
            "message_passing_relation_type",
            structural_graph.relation_type,
        ).to(device=graph_slice.device)
        factorized_plan = self._factorized_structural_plan(
            structural_graph,
            num_graphs=1,
            device=graph_slice.device,
        )
        for relation_layer in self.pre_relation_layers:
            graph_slice = self._apply_relation_layer(
                relation_layer,
                graph_slice,
                message_edge_index,
                message_relation_type,
                factorized_plan=factorized_plan,
            )
        if factorized_plan is None:
            hidden_states, edge_losses = self.backbone._encode_graph_slice(
                graph_slice,
                graph_edge_index,
            )
        else:
            hidden_states, edge_losses = self.backbone._encode_graph_slice(
                graph_slice,
                graph_edge_index,
                factorized_plan=factorized_plan,
            )
        for relation_layer in self.post_relation_layers:
            hidden_states = self._apply_relation_layer(
                relation_layer,
                hidden_states,
                message_edge_index,
                message_relation_type,
                factorized_plan=factorized_plan,
            )
        hidden_states = self._apply_structural_refinement(hidden_states, structural_graph)
        return hidden_states, edge_losses

    def _encode_structural_graph_slice_for_prompt_pool(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode one component-edge incidence slice with the same path used at inference."""
        return self._encode_structural_graph_slice(
            structural_graph,
            node_features,
            edge_features,
        )

    def _encode_structural_graph_context_batch(
        self,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode component-edge incidence contexts as one disconnected PyG-style graph."""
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
        hidden_dim = int(node_features.shape[-1])
        if num_contexts == 0:
            return (
                node_features.new_zeros(
                    (0, total_nodes, int(self.backbone.config.hidden_channels))
                ),
                [],
            )
        profile_mark(
            "dagformer structural context batch input",
            node_features,
            edge_features,
            num_contexts=num_contexts,
            total_nodes=total_nodes,
            num_original_nodes=int(structural_graph.num_original_nodes),
            num_edge_nodes=int(structural_graph.num_edge_nodes),
            hidden_dim=hidden_dim,
            graph_edges=int(structural_graph.edge_index.shape[1]),
        )
        message_edge_index_base = getattr(
            structural_graph,
            "message_passing_edge_index",
            structural_graph.edge_index,
        )
        message_relation_type_base = getattr(
            structural_graph,
            "message_passing_relation_type",
            structural_graph.relation_type,
        ).to(device=model_device)
        graph_edge_count = int(structural_graph.edge_index.shape[1]) + total_nodes
        message_edge_count = int(message_edge_index_base.shape[1])
        chunk_size = _context_chunk_size(
            num_contexts,
            edge_counts=(graph_edge_count, message_edge_count),
            max_context_edges_per_batch=self.backbone.config.max_context_edges_per_batch,
        )
        chunk_size = _apply_complete_dag_eval_context_cap(
            chunk_size,
            config=self.backbone.config,
            graph_connectivity=structural_graph.graph_connectivity,
            training_with_gradients=bool(self.training and torch.is_grad_enabled()),
        )
        if self.backbone.config.use_edge_loss and chunk_size < num_contexts:
            chunk_size = num_contexts
        _validate_context_chunking_contract(
            self.backbone.config,
            num_contexts=num_contexts,
            chunk_size=chunk_size,
            training=self.training,
        )
        profile_mark(
            "dagformer structural context batch plan",
            node_features,
            edge_features,
            num_contexts=num_contexts,
            total_nodes=total_nodes,
            chunk_size=chunk_size,
            graph_edge_count=graph_edge_count,
            message_edge_count=message_edge_count,
            max_context_edges_per_batch=int(self.backbone.config.max_context_edges_per_batch),
            complete_dag_eval_contexts_per_batch=int(
                self.backbone.config.complete_dag_eval_contexts_per_batch
            ),
            graph_connectivity=structural_graph.graph_connectivity,
            training_with_gradients=bool(self.training and torch.is_grad_enabled()),
        )
        hidden_chunks: list[Tensor] = []
        aggregated_edge_losses: list[Tensor] = []
        for chunk_index, start in enumerate(range(0, num_contexts, chunk_size)):
            end = min(start + chunk_size, num_contexts)
            chunk_contexts = int(end - start)
            with profiled_stage(
                "dagformer structural context batch initialize chunk",
                node_features,
                edge_features,
                fields={
                    "chunk_index": chunk_index,
                    "start": start,
                    "end": end,
                    "chunk_contexts": chunk_contexts,
                    "total_nodes": total_nodes,
                },
            ):
                graph_contexts = self._initialize_graph_context_batch(
                    structural_graph,
                    node_features[start:end],
                    edge_features[start:end],
                )
                flat_graph = graph_contexts.reshape(chunk_contexts * total_nodes, hidden_dim)
            with profiled_stage(
                "dagformer structural context batch repeat_edges",
                structural_graph.edge_index,
                message_edge_index_base,
                fields={
                    "chunk_index": chunk_index,
                    "chunk_contexts": chunk_contexts,
                    "total_nodes": total_nodes,
                    "graph_edges": int(structural_graph.edge_index.shape[1]) * chunk_contexts,
                    "message_edges": int(message_edge_index_base.shape[1]) * chunk_contexts,
                },
            ):
                factorized_plan = self._factorized_structural_plan(
                    structural_graph,
                    num_graphs=chunk_contexts,
                    device=model_device,
                )
                if factorized_plan is None:
                    graph_edge_index = _repeat_edge_index_for_disconnected_contexts(
                        structural_graph.edge_index,
                        num_nodes_per_context=total_nodes,
                        num_contexts=chunk_contexts,
                        device=model_device,
                    )
                else:
                    graph_edge_index = factorized_plan.edge_index
                message_edge_index = _repeat_edge_index_for_disconnected_contexts(
                    message_edge_index_base,
                    num_nodes_per_context=total_nodes,
                    num_contexts=chunk_contexts,
                    device=model_device,
                )
                message_relation_type = message_relation_type_base.repeat(chunk_contexts)
            for relation_layer in self.pre_relation_layers:
                with profiled_stage(
                    "dagformer structural context batch pre relation",
                    flat_graph,
                    message_edge_index,
                    fields={
                        "chunk_index": chunk_index,
                        "chunk_contexts": chunk_contexts,
                        "message_edges": int(message_edge_index.shape[1]),
                    },
                ):
                    flat_graph = self._apply_relation_layer(
                        relation_layer,
                        flat_graph,
                        message_edge_index,
                        message_relation_type,
                        factorized_plan=factorized_plan,
                    )
            with profiled_stage(
                "dagformer structural context batch backbone encode",
                flat_graph,
                graph_edge_index,
                fields={
                    "chunk_index": chunk_index,
                    "chunk_contexts": chunk_contexts,
                    "chunk_nodes": int(flat_graph.shape[0]),
                    "graph_edges": int(graph_edge_index.shape[1]),
                },
            ):
                if factorized_plan is None:
                    hidden_states, edge_losses = (
                        self.backbone._encode_graph_slice_for_prompt_pool(
                            flat_graph,
                            graph_edge_index,
                        )
                    )
                else:
                    hidden_states, edge_losses = (
                        self.backbone._encode_graph_slice_for_prompt_pool(
                            flat_graph,
                            graph_edge_index,
                            factorized_plan=factorized_plan,
                        )
                    )
            for relation_layer in self.post_relation_layers:
                with profiled_stage(
                    "dagformer structural context batch post relation",
                    hidden_states,
                    message_edge_index,
                    fields={
                        "chunk_index": chunk_index,
                        "chunk_contexts": chunk_contexts,
                        "message_edges": int(message_edge_index.shape[1]),
                    },
                ):
                    hidden_states = self._apply_relation_layer(
                        relation_layer,
                        hidden_states,
                        message_edge_index,
                        message_relation_type,
                        factorized_plan=factorized_plan,
                    )
            with profiled_stage(
                "dagformer structural context batch refine chunk",
                hidden_states,
                fields={
                    "chunk_index": chunk_index,
                    "chunk_contexts": chunk_contexts,
                    "total_nodes": total_nodes,
                },
            ):
                context_hidden = hidden_states.reshape(
                    chunk_contexts,
                    total_nodes,
                    int(hidden_states.shape[-1]),
                )
                hidden_chunks.append(
                    self._apply_structural_refinement_context_batch(
                        context_hidden,
                        structural_graph,
                    )
                )
            aggregated_edge_losses.extend(edge_losses)
        with profiled_stage(
            "dagformer structural context batch concat_hidden",
            *hidden_chunks,
            fields={
                "num_chunks": len(hidden_chunks),
                "num_contexts": num_contexts,
                "total_nodes": total_nodes,
            },
        ):
            return torch.cat(hidden_chunks, dim=0), aggregated_edge_losses

    def _eval_context_chunk_size(
        self,
        *,
        num_contexts: int,
        structural_graph: StructuralHeterograph,
    ) -> int:
        """Return an eval-time context chunk size for component-edge incidence streaming."""
        if self.backbone.config.use_edge_loss:
            return int(num_contexts)
        edge_budget = int(self.backbone.config.max_context_edges_per_batch)
        if edge_budget <= 0:
            edge_budget = _DEFAULT_EVAL_CONTEXT_EDGES_PER_BATCH
        message_edge_index = getattr(
            structural_graph,
            "message_passing_edge_index",
            structural_graph.edge_index,
        )
        edge_chunk_size = _context_chunk_size(
            int(num_contexts),
            edge_counts=(
                int(structural_graph.edge_index.shape[1]) + int(structural_graph.num_nodes),
                int(message_edge_index.shape[1]),
            ),
            max_context_edges_per_batch=edge_budget,
        )
        return _apply_complete_dag_eval_context_cap(
            edge_chunk_size,
            config=self.backbone.config,
            graph_connectivity=structural_graph.graph_connectivity,
            training_with_gradients=False,
        )

    def _prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        structural_graph: StructuralHeterograph,
    ) -> int:
        """Return a structural-context chunk size that preserves training math."""
        resolved_contexts = int(num_contexts)
        if resolved_contexts <= 0:
            return 1
        if self.backbone.config.use_edge_loss:
            return resolved_contexts
        if self.training and torch.is_grad_enabled():
            if _requires_full_context_batch(self.backbone.config):
                return resolved_contexts
            edge_budget = int(self.backbone.config.max_context_edges_per_batch)
            if edge_budget <= 0:
                return resolved_contexts
            message_edge_index = getattr(
                structural_graph,
                "message_passing_edge_index",
                structural_graph.edge_index,
            )
            return _context_chunk_size(
                resolved_contexts,
                edge_counts=(
                    int(structural_graph.edge_index.shape[1]) + int(structural_graph.num_nodes),
                    int(message_edge_index.shape[1]),
                ),
                max_context_edges_per_batch=edge_budget,
            )
        return max(
            1,
            self._eval_context_chunk_size(
                num_contexts=resolved_contexts,
                structural_graph=structural_graph,
            ),
        )

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self.backbone.prompt_pool_reducer()

    def prompt_pool_device(self) -> torch.device:
        """Return the device where structural prompt-pool contexts are encoded."""
        return self.backbone.prompt_pool_device()

    def prompt_pool_must_preserve_full_context_batch(self) -> bool:
        """Return whether context splitting would change this graph learner's math."""
        if self.backbone.config.use_edge_loss:
            return True
        return bool(
            self.training
            and torch.is_grad_enabled()
            and _requires_full_context_batch(self.backbone.config)
        )

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        structural_graph: StructuralHeterograph,
    ) -> int:
        return self._prompt_pool_context_chunk_size(
            num_contexts=num_contexts,
            structural_graph=structural_graph,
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
        """Map pooled component-edge states to graph-learner logits."""
        return self.component_edge_pipeline.score(pooled_hidden)

    def _forward_structural_heterograph_prompt_features_streamed(
        self,
        *,
        structural_graph: StructuralHeterograph,
        node_features: Tensor,
        edge_features: Tensor,
        position_mask: Tensor,
        reduce: str,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode component-edge incidence prompt pools without materializing every hidden state."""
        batch_size, num_positions = map(int, node_features.shape[:2])
        valid_contexts = int(position_mask.to(dtype=torch.bool).sum().item())
        chunk_size = self._prompt_pool_context_chunk_size(
            num_contexts=valid_contexts,
            structural_graph=structural_graph,
        )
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

        def _encode_context_indices(context_indices: Tensor) -> tuple[Tensor, list[Tensor]]:
            with profiled_stage(
                "dagformer structural prompt streamed select chunk",
                flat_node_features,
                flat_edge_features,
                context_indices,
                fields={
                    "chunk_contexts": int(context_indices.numel()),
                    "num_original_nodes": int(structural_graph.num_original_nodes),
                    "num_edge_nodes": int(structural_graph.num_edge_nodes),
                },
            ):
                resolved_indices = context_indices.to(
                    device=feature_index_device,
                    dtype=torch.long,
                )
                node_chunk = flat_node_features.index_select(0, resolved_indices)
                edge_chunk = flat_edge_features.index_select(0, resolved_indices)
            return self.encode_structural_prompt_pool_context_batch(
                structural_graph,
                node_chunk,
                edge_chunk,
            )

        pooled_hidden, aggregated_edge_losses = (
            self.prompt_pool_reducer().stream_context_indices(
                position_mask=position_mask,
                encode_context_indices=_encode_context_indices,
                chunk_size=chunk_size,
                target_device=self.prompt_pool_device(),
                reduce=reduce,
                num_nodes=int(structural_graph.num_edge_nodes),
                stage_prefix="dagformer structural prompt streamed",
                plan_fields={
                    "num_original_nodes": int(structural_graph.num_original_nodes),
                    "num_edge_nodes": int(structural_graph.num_edge_nodes),
                    "structural_edges": int(structural_graph.edge_index.shape[1]),
                    "message_edges": int(
                        getattr(
                            structural_graph,
                            "message_passing_edge_index",
                            structural_graph.edge_index,
                        ).shape[1]
                    ),
                    "batch_size": batch_size,
                    "num_positions": num_positions,
                    "training": bool(self.training and torch.is_grad_enabled()),
                },
            )
        )
        with profiled_stage(
            "dagformer structural prompt streamed output head",
            pooled_hidden,
            fields={
                "num_edge_nodes": int(pooled_hidden.shape[0]),
                "hidden_dim": int(pooled_hidden.shape[-1]),
            },
        ):
            edge_logits = self.component_edge_pipeline.score(pooled_hidden)
        profile_mark(
            "dagformer structural prompt streamed output",
            edge_logits,
            num_logits=int(edge_logits.shape[0]),
            edge_losses=len(aggregated_edge_losses),
        )
        return edge_logits, aggregated_edge_losses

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
                "StructuralHeterographDAGformerClassifier expects node and edge features with shape [B, P, N, D]."
            )
        if tuple(node_features.shape[:2]) != tuple(edge_features.shape[:2]):
            raise ValueError(
                "Component-edge incidence node and edge feature tensors must share [B, P], "
                f"got {tuple(node_features.shape[:2])} vs {tuple(edge_features.shape[:2])}."
            )
        batch_size, num_positions = node_features.shape[:2]
        total_nodes = int(structural_graph.num_nodes)
        hidden_dim = int(self.backbone.config.hidden_channels)
        model_device = self.prompt_pool_device()
        profile_mark(
            "dagformer structural prompt input",
            node_features,
            edge_features,
            position_mask,
            batch_size=int(batch_size),
            num_positions=int(num_positions),
            total_nodes=total_nodes,
            graph_edges=int(structural_graph.edge_index.shape[1]),
        )
        del batch_size, num_positions, total_nodes, hidden_dim, model_device
        return self._forward_structural_heterograph_prompt_features_streamed(
            structural_graph=structural_graph,
            node_features=node_features,
            edge_features=edge_features,
            position_mask=position_mask,
            reduce=reduce,
        )


__all__ = [
    "DeepSetsPool",
    "DAGformerConfig",
    "DAGformerLineGraphClassifier",
    "StructuralHeterographDAGformerClassifier",
    "HeterographRelationMessagePassingLayer",
    "build_dagformer_adjs",
]
