"""Turning a cached feature bank into the episodes a graph learner trains on.

An episode pairs one case's graph and operator artifacts with its prompt-pool
shards, split into support, query, and behavior pools.
Shards stay grouped by component-space edge state rather than being flattened,
so the feature aligner still sees each edge's native widths.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    LineGraphFeatureMetadata,
    require_complete_line_graph_feature_metadata,
)
from mi.importance.feature_alignment import (
    FeatureAlignmentSpec,
    FeatureAttentionAlignmentSpec,
    NeuronFeatureAlignmentSpec,
)
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_OBSERVED,
    normalize_graph_connectivity,
)
from mi.importance.modular_pipeline import FEATURE_CREATION_RAW
from mi.graphs.edge_payload import (
    EdgeShapeGroupPayload,
    build_edge_shape_groups,
    grouped_edge_payload_keys,
    grouped_edge_position_mask_key,
    load_grouped_edge_dynamic_payload,
)
from mi.graphs.line_graph import DirectedLineGraph, build_directed_line_graph
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
)
from mi.graphs.neuron_graph import (
    NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
    NeuronGraphArtifact,
    NeuronOperatorFactorGroup,
    build_neuron_graph_artifact,
    normalize_neuron_message_implementation,
)
from mi.utils.memory_profile import (
    log_tensor_mapping,
    profile_mark,
    profiled_stage,
)
from mi.utils.progress import progress_log, progress_stage


_PROMPT_POOLS = frozenset(
    {
        FeatureBankPool.TRAIN_SUPPORT,
        FeatureBankPool.TRAIN_QUERY,
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.VAL_QUERY,
        FeatureBankPool.TEST_SUPPORT,
        FeatureBankPool.TEST_QUERY,
    }
)
_BEHAVIOR_POOLS = frozenset(
    {
        FeatureBankPool.TRAIN_BEHAVIOR,
        FeatureBankPool.VAL_BEHAVIOR,
        FeatureBankPool.TEST_BEHAVIOR,
    }
)


class UnsupportedFeatureCreationError(ValueError):
    """Raised for any feature-creation mode other than ``raw_features``.

    A mode this code does not implement cannot be served, and is not silently
    downgraded to the raw path.
    """

    def __init__(self, feature_creation: object, *, surface: str) -> None:
        super().__init__(
            f"Unsupported feature_creation {feature_creation!r} for the "
            f"{surface}. Supported: {FEATURE_CREATION_RAW!r}."
        )
        self.feature_creation = feature_creation
        self.surface = surface


class UnsupportedTopKAlignmentError(ValueError):
    """Raised when ``top_k`` is supplied to a loader that takes an aligner spec."""

    def __init__(self, top_k: object, *, surface: str) -> None:
        super().__init__(
            f"Unsupported top_k {top_k!r} for the {surface}. "
            "Supported: an explicit alignment_spec."
        )
        self.top_k = top_k
        self.surface = surface


class LineGraphSplit(str, Enum):
    """Support/query/behavior split names for line-graph episodes."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"

    @property
    def support_pool(self) -> FeatureBankPool:
        if self is LineGraphSplit.TRAIN:
            return FeatureBankPool.TRAIN_SUPPORT
        if self is LineGraphSplit.VAL:
            return FeatureBankPool.VAL_SUPPORT
        return FeatureBankPool.TEST_SUPPORT

    @property
    def query_pool(self) -> FeatureBankPool:
        if self is LineGraphSplit.TRAIN:
            return FeatureBankPool.TRAIN_QUERY
        if self is LineGraphSplit.VAL:
            return FeatureBankPool.VAL_QUERY
        return FeatureBankPool.TEST_QUERY

    @property
    def behavior_pool(self) -> FeatureBankPool:
        if self is LineGraphSplit.TRAIN:
            return FeatureBankPool.TRAIN_BEHAVIOR
        if self is LineGraphSplit.VAL:
            return FeatureBankPool.VAL_BEHAVIOR
        return FeatureBankPool.TEST_BEHAVIOR


def required_feature_bank_pools_for_splits(
    splits: Sequence[LineGraphSplit],
) -> tuple[FeatureBankPool, ...]:
    """Return the unique pool set required to load the requested episode splits."""
    ordered: list[FeatureBankPool] = []
    seen: set[FeatureBankPool] = set()
    for split in splits:
        for pool in (split.support_pool, split.query_pool, split.behavior_pool):
            if pool in seen:
                continue
            seen.add(pool)
            ordered.append(pool)
    return tuple(ordered)


def required_support_feature_bank_pools_for_splits(
    splits: Sequence[LineGraphSplit],
) -> tuple[FeatureBankPool, ...]:
    ordered: list[FeatureBankPool] = []
    seen: set[FeatureBankPool] = set()
    for split in splits:
        pool = split.support_pool
        if pool in seen:
            continue
        seen.add(pool)
        ordered.append(pool)
    return tuple(ordered)


@dataclass(frozen=True)
class FeatureBankBehaviorPayload:
    """Held-out behavioral examples loaded from one feature-bank shard."""

    pool: FeatureBankPool
    clean_inputs: Tensor
    corrupt_inputs: Tensor
    baseline_outputs: Tensor

    @property
    def num_examples(self) -> int:
        return int(self.clean_inputs.shape[0])


@dataclass(frozen=True)
class DensePromptPool:
    """A prompt pool already aligned to fixed-width per-edge features.

    ``dense_features`` is what a dense backbone consumes directly.
    ``raw_graph`` and ``group_payloads`` are the constant inputs it was built
    from; they hold no model weights, so caching them is safe, and they are
    ``None`` for callers that do not expose them.

    Backends that align raw pools themselves construct this; the feature bank
    does not produce it.
    """

    pool: FeatureBankPool
    line_graph: DirectedLineGraph
    dense_features: Tensor
    node_labels: Tensor | None
    original_edge_index: Tensor
    position_mask: Tensor
    clean_inputs: Tensor
    corrupt_inputs: Tensor
    raw_graph: RawGraphArtifact | None = None
    group_payloads: tuple[EdgeShapeGroupPayload, ...] | None = None

    @property
    def num_examples(self) -> int:
        return int(self.clean_inputs.shape[0])


@dataclass(frozen=True)
class RawPromptPool:
    """Grouped raw prompt pool surface for raw feature-attention paths."""

    pool: FeatureBankPool
    raw_graph: RawGraphArtifact
    line_graph: DirectedLineGraph
    node_labels: Tensor | None
    group_payloads: tuple[EdgeShapeGroupPayload, ...]
    position_mask: Tensor
    clean_inputs: Tensor
    corrupt_inputs: Tensor

    @property
    def num_examples(self) -> int:
        return int(self.clean_inputs.shape[0])


@dataclass(frozen=True)
class NeuronPromptPool:
    """Grouped raw prompt pool interpreted through the neuron graph contract."""

    pool: FeatureBankPool
    raw_graph: RawGraphArtifact
    neuron_graph: NeuronGraphArtifact
    edge_labels: Tensor | None
    group_payloads: tuple[EdgeShapeGroupPayload, ...]
    position_mask: Tensor
    clean_inputs: Tensor
    corrupt_inputs: Tensor

    @property
    def num_examples(self) -> int:
        return int(self.clean_inputs.shape[0])


@dataclass(frozen=True)
class LineGraphEpisode:
    """Support/query/behavior episode loaded from one cached case."""

    benchmark: str
    case_id: str
    split: LineGraphSplit
    support: DensePromptPool | RawPromptPool | NeuronPromptPool
    query: DensePromptPool | RawPromptPool | NeuronPromptPool
    behavior: FeatureBankBehaviorPayload


def _torch_load(path: Path) -> object:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _tensor_mapping(payload: object, *, context: str) -> dict[str, Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload for {context}, got {type(payload).__name__}.")
    out: dict[str, Tensor] = {}
    for key, value in payload.items():
        if not torch.is_tensor(value):
            raise TypeError(
                f"Feature-bank shard {context} must contain tensors only; "
                f"key {key!r} has type {type(value).__name__}."
            )
        out[str(key)] = value.detach()
    return out


def _move_tensor_dict(payload: Mapping[str, Tensor], device: str | torch.device) -> dict[str, Tensor]:
    target = torch.device(device)
    return {key: value.to(device=target) for key, value in payload.items()}


def _cpu_tensor_dict(payload: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {key: value.detach().to(device="cpu") for key, value in payload.items()}


_BATCHED_PROMPT_PAYLOAD_KEYS = frozenset(
    {
        grouped_edge_position_mask_key(),
        "clean_inputs",
        "corrupt_inputs",
    }
)
_BATCHED_GROUPED_PROMPT_PREFIXES = (
    "source_clean_group_",
    "source_corrupt_group_",
    "dest_grad_group_",
    "source_grad_group_",
    "dest_clean_group_",
    "dest_corrupt_group_",
    "source_clean_token_ids_group_",
    "source_corrupt_token_ids_group_",
)


def _is_batched_prompt_payload_key(key: str) -> bool:
    return (
        key in _BATCHED_PROMPT_PAYLOAD_KEYS
        or key.startswith(_BATCHED_GROUPED_PROMPT_PREFIXES)
    )


def _prompt_pool_cache_token(
    pool: FeatureBankPool | str,
    *,
    example_limit: int | None,
    graph_connectivity: str | None = None,
    materialize_complete_dag: bool = True,
) -> FeatureBankPool | str:
    connectivity = normalize_graph_connectivity(graph_connectivity)
    materialization_suffix = (
        ":complete_dag:implicit"
        if connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG
        and not materialize_complete_dag
        else ""
    )
    if example_limit is None:
        if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
            if not materialization_suffix:
                return pool
            pool_name = pool.value if isinstance(pool, FeatureBankPool) else str(pool)
            return f"{pool_name}{materialization_suffix}"
        pool_name = pool.value if isinstance(pool, FeatureBankPool) else str(pool)
        return f"{pool_name}:connectivity:{connectivity}{materialization_suffix}"
    pool_name = pool.value if isinstance(pool, FeatureBankPool) else str(pool)
    token = f"{pool_name}:examples:{int(example_limit)}"
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        return f"{token}{materialization_suffix}"
    return f"{token}:connectivity:{connectivity}{materialization_suffix}"


def _subset_prompt_payload_examples(
    payload: Mapping[str, Tensor],
    *,
    example_limit: int | None,
) -> Mapping[str, Tensor]:
    if example_limit is None:
        return payload
    resolved_limit = int(example_limit)
    if resolved_limit <= 0:
        raise ValueError(
            "support_example_limit must be positive when provided, "
            f"got {example_limit!r}."
        )
    try:
        position_mask = payload[grouped_edge_position_mask_key()]
    except KeyError as exc:
        raise KeyError(
            "Cannot apply support_example_limit because the prompt payload is "
            "missing position_mask."
        ) from exc
    if position_mask.ndim < 1:
        raise ValueError(
            "Cannot apply support_example_limit to a prompt payload whose "
            f"position_mask has shape {tuple(position_mask.shape)}."
        )
    num_examples = int(position_mask.shape[0])
    if resolved_limit > num_examples:
        raise ValueError(
            "support_example_limit exceeds the loaded support pool size: "
            f"limit={resolved_limit} num_examples={num_examples}."
        )
    if resolved_limit == num_examples:
        return payload
    index_tensor = torch.arange(
        resolved_limit,
        dtype=torch.long,
        device=position_mask.device,
    )
    subset: dict[str, Tensor] = {}
    for key, value in payload.items():
        if _is_batched_prompt_payload_key(key):
            if value.ndim < 1 or int(value.shape[0]) != num_examples:
                raise ValueError(
                    f"Prompt payload key {key!r} is expected to be example-batched "
                    f"with leading size {num_examples}, got shape {tuple(value.shape)}."
                )
            subset[key] = value.index_select(0, index_tensor)
        else:
            subset[key] = value
    return subset


def _prepare_grouped_raw_prompt_payload(
    raw_graph: RawGraphArtifact,
    payload_cpu: Mapping[str, Tensor],
    *,
    device: str | torch.device,
    example_limit: int | None,
    keep_group_payloads_on_cpu: bool,
    details: str,
) -> tuple[tuple[EdgeShapeGroupPayload, ...], Tensor, Tensor, Tensor]:
    """Stage a grouped raw pool, leaving the bulk of it on the host.

    Only the position mask and the model inputs move to ``device``.
    The grouped state banks stay put and stream: each backend moves the chunks
    it is about to compute on, so a pool larger than device memory is still
    usable.
    """
    payload_subset = _subset_prompt_payload_examples(
        payload_cpu,
        example_limit=example_limit,
    )
    if keep_group_payloads_on_cpu:
        grouped_payload = _cpu_tensor_dict(payload_subset)
        with progress_stage("Raw prompt pool group", details=details):
            with profiled_stage(
                f"grouped_raw_prompt_pool group {details}",
                *grouped_payload.values(),
            ):
                payload_groups = load_grouped_edge_dynamic_payload(
                    raw_graph,
                    grouped_payload,
                )
        position_mask = payload_subset[grouped_edge_position_mask_key()].to(
            device=device,
        )
        clean_inputs = payload_subset["clean_inputs"].to(device=device)
        corrupt_inputs = payload_subset["corrupt_inputs"].to(device=device)
    else:
        with progress_stage("Raw prompt pool move", details=details):
            with profiled_stage(
                f"grouped_raw_prompt_pool move {details}",
                *payload_subset.values(),
            ):
                active_payload = _move_tensor_dict(payload_subset, device)
        payload_groups = load_grouped_edge_dynamic_payload(
            raw_graph,
            active_payload,
        )
        position_mask = active_payload[grouped_edge_position_mask_key()]
        clean_inputs = active_payload["clean_inputs"]
        corrupt_inputs = active_payload["corrupt_inputs"]
    return payload_groups, position_mask, clean_inputs, corrupt_inputs


def _subset_group_payloads(
    payload_groups: tuple[EdgeShapeGroupPayload, ...],
    *,
    example_indices: Sequence[int],
) -> tuple[EdgeShapeGroupPayload, ...]:
    indices = tuple(int(index) for index in example_indices)

    def _select(value: Tensor) -> Tensor:
        local_index = torch.tensor(
            indices,
            dtype=torch.long,
            device=value.device,
        )
        return value.index_select(0, local_index)

    return tuple(
        EdgeShapeGroupPayload(
            group_index=payload_group.group_index,
            edge_indices=payload_group.edge_indices,
            edge_source_state_indices=payload_group.edge_source_state_indices,
            edge_dest_state_indices=payload_group.edge_dest_state_indices,
            source_clean=(
                None
                if payload_group.source_clean is None
                else _select(payload_group.source_clean)
            ),
            source_corrupt=(
                None
                if payload_group.source_corrupt is None
                else _select(payload_group.source_corrupt)
            ),
            dest_grad=_select(payload_group.dest_grad),
            position_mask=_select(payload_group.position_mask),
            source_clean_token_ids=(
                None
                if payload_group.source_clean_token_ids is None
                else _select(payload_group.source_clean_token_ids)
            ),
            source_corrupt_token_ids=(
                None
                if payload_group.source_corrupt_token_ids is None
                else _select(payload_group.source_corrupt_token_ids)
            ),
            source_vocab_size=payload_group.source_vocab_size,
            source_pos_size=payload_group.source_pos_size,
            source_grad=(
                None
                if payload_group.source_grad is None
                else _select(payload_group.source_grad)
            ),
            dest_clean=(
                None
                if payload_group.dest_clean is None
                else _select(payload_group.dest_clean)
            ),
            dest_corrupt=(
                None
                if payload_group.dest_corrupt is None
                else _select(payload_group.dest_corrupt)
            ),
        )
        for payload_group in payload_groups
    )


def subset_prompt_pool_examples(
    prompt_pool: DensePromptPool | RawPromptPool | NeuronPromptPool,
    *,
    example_indices: Sequence[int],
) -> DensePromptPool | RawPromptPool | NeuronPromptPool:
    """Take an example subset from a dense, raw, or neuron prompt pool alike."""
    index_tensor = torch.tensor(
        list(example_indices),
        dtype=torch.long,
        device=prompt_pool.clean_inputs.device,
    )
    if isinstance(prompt_pool, DensePromptPool):
        return DensePromptPool(
            pool=prompt_pool.pool,
            line_graph=prompt_pool.line_graph,
            dense_features=prompt_pool.dense_features.index_select(0, index_tensor),
            node_labels=prompt_pool.node_labels,
            original_edge_index=prompt_pool.original_edge_index,
            position_mask=prompt_pool.position_mask.index_select(0, index_tensor),
            clean_inputs=prompt_pool.clean_inputs.index_select(0, index_tensor),
            corrupt_inputs=prompt_pool.corrupt_inputs.index_select(0, index_tensor),
            raw_graph=prompt_pool.raw_graph,
            group_payloads=(
                None
                if prompt_pool.group_payloads is None
                else _subset_group_payloads(
                    prompt_pool.group_payloads,
                    example_indices=example_indices,
                )
            ),
        )
    if isinstance(prompt_pool, RawPromptPool):
        return RawPromptPool(
            pool=prompt_pool.pool,
            raw_graph=prompt_pool.raw_graph,
            line_graph=prompt_pool.line_graph,
            node_labels=prompt_pool.node_labels,
            group_payloads=_subset_group_payloads(
                prompt_pool.group_payloads,
                example_indices=example_indices,
            ),
            position_mask=prompt_pool.position_mask.index_select(0, index_tensor),
            clean_inputs=prompt_pool.clean_inputs.index_select(0, index_tensor),
            corrupt_inputs=prompt_pool.corrupt_inputs.index_select(0, index_tensor),
        )
    if isinstance(prompt_pool, NeuronPromptPool):
        return NeuronPromptPool(
            pool=prompt_pool.pool,
            raw_graph=prompt_pool.raw_graph,
            neuron_graph=prompt_pool.neuron_graph,
            edge_labels=prompt_pool.edge_labels,
            group_payloads=_subset_group_payloads(
                prompt_pool.group_payloads,
                example_indices=example_indices,
            ),
            position_mask=prompt_pool.position_mask.index_select(0, index_tensor),
            clean_inputs=prompt_pool.clean_inputs.index_select(0, index_tensor),
            corrupt_inputs=prompt_pool.corrupt_inputs.index_select(0, index_tensor),
        )
    raise TypeError(
        "Unsupported prompt-pool surface for example subsetting: "
        f"{type(prompt_pool).__name__}."
    )


def _move_directed_line_graph(
    line_graph: DirectedLineGraph,
    device: str | torch.device,
) -> DirectedLineGraph:
    """Move one line-graph topology, including its implicit complete-DAG order."""
    target = torch.device(device)
    return DirectedLineGraph(
        edge_index=line_graph.edge_index.to(device=target),
        pivot_node_index=line_graph.pivot_node_index.to(device=target),
        num_nodes=line_graph.num_nodes,
        graph_connectivity=line_graph.graph_connectivity,
        topological_order=(
            None
            if line_graph.topological_order is None
            else line_graph.topological_order.to(device=target)
        ),
        complete_dag_materialized=line_graph.complete_dag_materialized,
    )


def _move_edge_shape_group_payload(
    payload_group: EdgeShapeGroupPayload,
    target: torch.device,
) -> EdgeShapeGroupPayload:
    return EdgeShapeGroupPayload(
        group_index=payload_group.group_index,
        edge_indices=payload_group.edge_indices.to(device=target),
        edge_source_state_indices=payload_group.edge_source_state_indices.to(device=target),
        edge_dest_state_indices=payload_group.edge_dest_state_indices.to(device=target),
        source_clean=(
            None
            if payload_group.source_clean is None
            else payload_group.source_clean.to(device=target)
        ),
        source_corrupt=(
            None
            if payload_group.source_corrupt is None
            else payload_group.source_corrupt.to(device=target)
        ),
        dest_grad=payload_group.dest_grad.to(device=target),
        position_mask=payload_group.position_mask.to(device=target),
        source_clean_token_ids=(
            None
            if payload_group.source_clean_token_ids is None
            else payload_group.source_clean_token_ids.to(device=target)
        ),
        source_corrupt_token_ids=(
            None
            if payload_group.source_corrupt_token_ids is None
            else payload_group.source_corrupt_token_ids.to(device=target)
        ),
        source_vocab_size=payload_group.source_vocab_size,
        source_pos_size=payload_group.source_pos_size,
        source_grad=(
            None
            if payload_group.source_grad is None
            else payload_group.source_grad.to(device=target)
        ),
        dest_clean=(
            None
            if payload_group.dest_clean is None
            else payload_group.dest_clean.to(device=target)
        ),
        dest_corrupt=(
            None
            if payload_group.dest_corrupt is None
            else payload_group.dest_corrupt.to(device=target)
        ),
    )


def _move_raw_prompt_pool(
    prompt_pool: RawPromptPool,
    device: str | torch.device,
) -> RawPromptPool:
    """Move one grouped raw prompt pool to a target device."""
    target = torch.device(device)

    return RawPromptPool(
        pool=prompt_pool.pool,
        raw_graph=prompt_pool.raw_graph,
        line_graph=_move_directed_line_graph(prompt_pool.line_graph, target),
        node_labels=(
            None
            if prompt_pool.node_labels is None
            else prompt_pool.node_labels.to(device=target)
        ),
        group_payloads=tuple(
            _move_edge_shape_group_payload(payload_group, target)
            for payload_group in prompt_pool.group_payloads
        ),
        position_mask=prompt_pool.position_mask.to(device=target),
        clean_inputs=prompt_pool.clean_inputs.to(device=target),
        corrupt_inputs=prompt_pool.corrupt_inputs.to(device=target),
    )


def _move_neuron_graph_artifact(
    neuron_graph: NeuronGraphArtifact,
    device: str | torch.device,
) -> NeuronGraphArtifact:
    target = torch.device(device)
    return NeuronGraphArtifact(
        component_edge_index=neuron_graph.component_edge_index.to(device=target),
        component_node_names=neuron_graph.component_node_names,
        component_neuron_ptr=neuron_graph.component_neuron_ptr.to(device=target),
        neuron_component_index=neuron_graph.neuron_component_index.to(device=target),
        neuron_coordinate_index=neuron_graph.neuron_coordinate_index.to(device=target),
        neuron_edge_index=neuron_graph.neuron_edge_index.to(device=target),
        neuron_edge_weight=neuron_graph.neuron_edge_weight.to(device=target),
        neuron_edge_component_index=neuron_graph.neuron_edge_component_index.to(device=target),
        edge_source_neuron_ptr=neuron_graph.edge_source_neuron_ptr.to(device=target),
        edge_source_neuron_indices=neuron_graph.edge_source_neuron_indices.to(device=target),
        edge_dest_neuron_ptr=neuron_graph.edge_dest_neuron_ptr.to(device=target),
        edge_dest_neuron_indices=neuron_graph.edge_dest_neuron_indices.to(device=target),
        edge_labels=(
            None
            if neuron_graph.edge_labels is None
            else neuron_graph.edge_labels.to(device=target)
        ),
        num_component_nodes=neuron_graph.num_component_nodes,
        num_component_edges=neuron_graph.num_component_edges,
        num_neurons=neuron_graph.num_neurons,
        num_neuron_edges=neuron_graph.num_neuron_edges,
        graph_connectivity=neuron_graph.graph_connectivity,
        operator_factor_groups=tuple(
            NeuronOperatorFactorGroup(
                edge_indices=group.edge_indices.to(device=target),
                write_factors=group.write_factors.to(device=target),
                read_factors=group.read_factors.to(device=target),
            )
            for group in neuron_graph.operator_factor_groups
        ),
        message_implementation=neuron_graph.message_implementation,
    )


def _move_neuron_prompt_pool(
    prompt_pool: NeuronPromptPool,
    device: str | torch.device,
) -> NeuronPromptPool:
    """Move one grouped neuron prompt pool to a target device."""
    target = torch.device(device)
    return NeuronPromptPool(
        pool=prompt_pool.pool,
        raw_graph=prompt_pool.raw_graph,
        neuron_graph=_move_neuron_graph_artifact(prompt_pool.neuron_graph, target),
        edge_labels=(
            None
            if prompt_pool.edge_labels is None
            else prompt_pool.edge_labels.to(device=target)
        ),
        group_payloads=tuple(
            _move_edge_shape_group_payload(payload_group, target)
            for payload_group in prompt_pool.group_payloads
        ),
        position_mask=prompt_pool.position_mask.to(device=target),
        clean_inputs=prompt_pool.clean_inputs.to(device=target),
        corrupt_inputs=prompt_pool.corrupt_inputs.to(device=target),
    )


_CACHEABLE_PROMPT_POOLS = frozenset(
    {
        FeatureBankPool.TRAIN_SUPPORT,
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.TEST_SUPPORT,
    }
)

_DEFAULT_INTERPBENCH_EVAL_MATERIALIZE_BATCH_SIZE = 32


def _interpbench_eval_cache_token(
    split: LineGraphSplit,
    *,
    example_count: int,
) -> str:
    return f"interpbench_eval:{split.value}:examples={int(example_count)}"


def _resolve_interpbench_eval_materialize_batch_size(
    batch_size: int | None,
) -> int:
    resolved = (
        _DEFAULT_INTERPBENCH_EVAL_MATERIALIZE_BATCH_SIZE
        if batch_size is None
        else int(batch_size)
    )
    if resolved <= 0:
        raise ValueError(
            "InterpBench eval materialization requires a positive batch_size, "
            f"got {resolved}."
    )
    return resolved


def _materialize_interpbench_eval_payload(
    case_id: str,
    *,
    raw_graph: RawGraphArtifact | Mapping[str, object],
    example_count: int,
    batch_size: int,
    pool: FeatureBankPool,
    device: str = "cpu",
) -> dict[str, Tensor]:
    """Late-import sampled eval payload materialization for InterpBench."""
    from mi.data.interpbench_feature_bank import (
        materialize_interpbench_eval_payload as _impl,
    )

    return _impl(
        case_id,
        raw_graph=raw_graph,
        example_count=example_count,
        batch_size=batch_size,
        pool=pool,
        device=device,
    )


def _validate_prompt_pool_tensor_contract(
    raw_graph: RawGraphArtifact,
    *,
    pool: FeatureBankPool,
    payload: Mapping[str, Tensor],
    require_complete_component_roles: bool = False,
) -> None:
    """Fail fast when a prompt-pool shard cannot satisfy grouped-edge loading."""
    key_set = set(str(key) for key in payload)
    missing_messages: list[str] = []
    position_mask_key = grouped_edge_position_mask_key()
    if position_mask_key not in key_set:
        missing_messages.append(f"missing shared {position_mask_key}")
    for group in build_edge_shape_groups(raw_graph):
        keys = grouped_edge_payload_keys(group.group_index)
        if keys["dest_grad"] not in key_set:
            missing_messages.append(
                f"group {group.group_index} missing {keys['dest_grad']}"
            )
            continue
        has_dense_source = (
            keys["source_clean"] in key_set and keys["source_corrupt"] in key_set
        )
        has_token_source = (
            keys["source_clean_token_ids"] in key_set
            and keys["source_corrupt_token_ids"] in key_set
            and keys["source_vocab_size"] in key_set
            and keys["source_pos_size"] in key_set
        )
        if not (has_dense_source or has_token_source):
            missing_messages.append(
                "group "
                f"{group.group_index} missing source tensors; expected either "
                f"{{{keys['source_clean']}, {keys['source_corrupt']}}} or "
                f"{{{keys['source_clean_token_ids']}, {keys['source_corrupt_token_ids']}, "
                f"{keys['source_vocab_size']}, {keys['source_pos_size']}}}"
            )
        if require_complete_component_roles:
            for role in ("source_grad", "dest_clean", "dest_corrupt"):
                if keys[role] not in key_set:
                    missing_messages.append(
                        f"group {group.group_index} missing {keys[role]} for "
                        "the complete-role grouped-edge payload contract"
                    )
    if missing_messages:
        raise ValueError(
            "Prompt-pool shard does not satisfy the grouped-edge payload contract for "
            f"{pool.value}: {'; '.join(missing_messages)}"
        )
    try:
        load_grouped_edge_dynamic_payload(raw_graph, payload)
    except Exception as exc:
        raise ValueError(
            "Prompt-pool shard failed grouped-edge payload loading for "
            f"{pool.value}: {exc}"
        ) from exc


def _manifest_feature_metadata(manifest: FeatureBankCaseManifest) -> LineGraphFeatureMetadata:
    return require_complete_line_graph_feature_metadata(
        manifest.metadata,
        surface=(
            "Feature-bank manifest "
            f"{manifest.benchmark}/{manifest.case_id}"
        ),
    )


class FeatureBankCaseStore:
    """Lazy loader for one cached feature-bank case."""

    def __init__(
        self,
        layout: FeatureBankLayout,
        manifest: FeatureBankCaseManifest,
    ) -> None:
        self.layout = layout
        self.manifest = manifest
        self._raw_graph: RawGraphArtifact | None = None
        self._pool_cache: dict[FeatureBankPool, dict[str, Tensor]] = {}
        self._dynamic_prompt_pool_cache: dict[str, dict[str, Tensor]] = {}
        self._raw_prompt_pool_cache: dict[FeatureBankPool | str, RawPromptPool] = {}
        self._neuron_prompt_pool_cache: dict[FeatureBankPool | str, NeuronPromptPool] = {}

    @property
    def case_dir(self) -> Path:
        return self.layout.case_dir(self.manifest.benchmark, self.manifest.case_id)

    def load_raw_graph(self) -> RawGraphArtifact:
        """Load the exact operator graph artifact for this case."""
        if self._raw_graph is None:
            graph_path = self.case_dir / self.manifest.graph.relative_path
            details = f"benchmark={self.manifest.benchmark} case={self.manifest.case_id}"
            with profiled_stage(f"feature-bank load_raw_graph disk {details}"):
                payload = _torch_load(graph_path)
                if not isinstance(payload, Mapping):
                    raise TypeError(
                        f"Expected mapping payload in {graph_path}, got {type(payload).__name__}."
                    )
            with profiled_stage(
                f"feature-bank load_raw_graph coerce {details}",
                fields={"manifest_edges": int(self.manifest.graph.num_edges)},
            ):
                raw_graph = coerce_raw_graph_artifact(payload)
            with profiled_stage(
                f"feature-bank load_raw_graph hash {details}",
                raw_graph.edge_index,
                fields={
                    "num_nodes": int(raw_graph.num_nodes),
                    "num_edges": int(raw_graph.num_edges),
                },
            ):
                loaded_graph_spec = FeatureBankGraphSpec(
                    relative_path=self.manifest.graph.relative_path,
                    num_nodes=int(raw_graph.num_nodes),
                    num_edges=int(raw_graph.num_edges),
                    graph_hash=raw_graph_artifact_hash(raw_graph),
                )
            if not self.manifest.graph.compatible_with(loaded_graph_spec):
                raise ValueError(
                    "Loaded raw graph does not match manifest graph spec for "
                    f"{self.manifest.benchmark}/{self.manifest.case_id}: "
                    f"manifest={self.manifest.graph} loaded={loaded_graph_spec}."
                )
            profile_mark(
                "feature-bank raw_graph ready",
                raw_graph.edge_index,
                benchmark=self.manifest.benchmark,
                case_id=self.manifest.case_id,
                num_nodes=int(raw_graph.num_nodes),
                num_edges=int(raw_graph.num_edges),
            )
            self._raw_graph = raw_graph
        return self._raw_graph

    def _load_pool_payload_from_disk(self, pool: FeatureBankPool) -> dict[str, Tensor]:
        shard = self.manifest.shard_for(pool)
        shard_path = self.case_dir / shard.relative_path
        payload = _tensor_mapping(
            _torch_load(shard_path),
            context=str(shard_path),
        )
        if pool in _PROMPT_POOLS:
            _validate_prompt_pool_tensor_contract(
                self.load_raw_graph(),
                pool=pool,
                payload=payload,
                require_complete_component_roles=(
                    _manifest_feature_metadata(self.manifest).dynamic_payload_format
                    == GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
                ),
            )
        return payload

    def load_pool_payload(
        self,
        pool: FeatureBankPool,
        *,
        cacheable: bool = True,
    ) -> dict[str, Tensor]:
        """Load one shard payload from disk, optionally keeping a CPU copy cached."""
        if not cacheable:
            payload = self._load_pool_payload_from_disk(pool)
            log_tensor_mapping(
                f"feature-bank cpu uncached shard benchmark={self.manifest.benchmark} "
                f"case={self.manifest.case_id} pool={pool.value}",
                payload,
            )
            return payload
        if pool not in self._pool_cache:
            self._pool_cache[pool] = self._load_pool_payload_from_disk(pool)
            log_tensor_mapping(
                f"feature-bank cpu shard benchmark={self.manifest.benchmark} "
                f"case={self.manifest.case_id} pool={pool.value}",
                self._pool_cache[pool],
            )
        return self._pool_cache[pool]

    def _load_interpbench_eval_payload(
        self,
        split: LineGraphSplit,
        *,
        example_count: int,
        batch_size: int | None = None,
        device: str | torch.device = "cpu",
        cacheable: bool = True,
    ) -> dict[str, Tensor]:
        """Materialize the deterministic sampled InterpBench support pool for eval."""
        if self.manifest.benchmark != "interpbench":
            raise ValueError(
                "Sampled eval prompt-pool materialization is only implemented for InterpBench."
            )
        if split is LineGraphSplit.TRAIN:
            raise ValueError(
                "Sampled eval prompt-pool materialization is only defined for validation/test splits."
            )
        resolved_example_count = int(example_count)
        if resolved_example_count <= 0:
            raise ValueError(
                "Sampled InterpBench eval loading requires a positive example_count, "
                f"got {example_count!r}."
            )
        cache_token = _interpbench_eval_cache_token(
            split,
            example_count=resolved_example_count,
        )
        if cacheable and cache_token in self._dynamic_prompt_pool_cache:
            return self._dynamic_prompt_pool_cache[cache_token]
        resolved_batch_size = _resolve_interpbench_eval_materialize_batch_size(
            batch_size
        )
        details = (
            f"benchmark={self.manifest.benchmark} case={self.manifest.case_id} "
            f"split={split.value} pool={split.support_pool.value} "
            f"examples={resolved_example_count} "
            f"batch_size={resolved_batch_size} device={device}"
        )
        raw_graph = self.load_raw_graph()
        with profiled_stage(
            f"line_graph sampled_eval materialize {details}",
            raw_graph.edge_index,
        ):
            payload = _materialize_interpbench_eval_payload(
                self.manifest.case_id,
                raw_graph=raw_graph,
                example_count=resolved_example_count,
                batch_size=resolved_batch_size,
                pool=split.support_pool,
                device=str(device),
            )
        profile_mark(
            "line_graph sampled_eval materialized",
            *payload.values(),
            benchmark=self.manifest.benchmark,
            case_id=self.manifest.case_id,
            split=split.value,
            requested_examples=int(resolved_example_count),
            payload_keys=len(payload),
        )
        with profiled_stage(
            f"line_graph sampled_eval validate_contract {details}",
            *payload.values(),
        ):
            _validate_prompt_pool_tensor_contract(
                raw_graph,
                pool=split.support_pool,
                payload=payload,
                require_complete_component_roles=(
                    _manifest_feature_metadata(self.manifest).dynamic_payload_format
                    == GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
                ),
            )
        if not cacheable:
            with profiled_stage(
                f"line_graph sampled_eval detach {details}",
                *payload.values(),
            ):
                payload_detached = {
                    key: value.detach()
                    for key, value in payload.items()
                }
            log_tensor_mapping(
                "feature-bank uncached dynamic shard "
                f"benchmark={self.manifest.benchmark} case={self.manifest.case_id} "
                f"pool={cache_token}",
                payload_detached,
            )
            return payload_detached
        with profiled_stage(
            f"line_graph sampled_eval detach_cpu {details}",
            *payload.values(),
        ):
            payload_cpu = {
                key: value.detach().cpu()
                for key, value in payload.items()
            }
        self._dynamic_prompt_pool_cache[cache_token] = payload_cpu
        log_tensor_mapping(
            "feature-bank cpu dynamic shard "
            f"benchmark={self.manifest.benchmark} case={self.manifest.case_id} "
            f"pool={cache_token}",
            self._dynamic_prompt_pool_cache[cache_token],
        )
        return self._dynamic_prompt_pool_cache[cache_token]

    def preflight_interpbench_eval_support_payload(
        self,
        split: LineGraphSplit,
        *,
        example_count: int,
        batch_size: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        """Materialize and validate one sampled InterpBench support payload."""
        self._load_interpbench_eval_payload(
            split,
            example_count=example_count,
            batch_size=batch_size,
            device=device,
            cacheable=False,
        )

    def _load_raw_prompt_pool_from_payload(
        self,
        *,
        cache_token: FeatureBankPool | str,
        pool: FeatureBankPool,
        payload_cpu: Mapping[str, Tensor],
        device: str | torch.device = "cpu",
        cacheable: bool = True,
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
        materialize_complete_dag: bool = True,
        keep_group_payloads_on_cpu: bool = False,
    ) -> RawPromptPool:
        if keep_group_payloads_on_cpu:
            cacheable = False
        resolved_cache_token = _prompt_pool_cache_token(
            cache_token,
            example_limit=example_limit,
            graph_connectivity=graph_connectivity,
            materialize_complete_dag=materialize_complete_dag,
        )
        if cacheable and resolved_cache_token in self._raw_prompt_pool_cache:
            progress_log(
                "Raw prompt-pool cache hit: "
                f"benchmark={self.manifest.benchmark} case={self.manifest.case_id} "
                f"pool={resolved_cache_token} device={device}"
            )
            return _move_raw_prompt_pool(
                self._raw_prompt_pool_cache[resolved_cache_token],
                device,
            )
        details = (
            f"benchmark={self.manifest.benchmark} case={self.manifest.case_id} "
            f"pool={resolved_cache_token} device={device}"
        )
        progress_log(f"Raw prompt pool load start: {details}")
        raw_graph = self.load_raw_graph()
        (
            payload_groups,
            position_mask,
            clean_inputs,
            corrupt_inputs,
        ) = _prepare_grouped_raw_prompt_payload(
            raw_graph,
            payload_cpu,
            device=device,
            example_limit=example_limit,
            keep_group_payloads_on_cpu=keep_group_payloads_on_cpu,
            details=details,
        )
        line_graph = build_directed_line_graph(
            raw_graph,
            graph_connectivity=graph_connectivity,
            materialize_complete_dag=materialize_complete_dag,
        )
        prompt_pool = RawPromptPool(
            pool=pool,
            raw_graph=raw_graph,
            line_graph=_move_directed_line_graph(line_graph, device),
            node_labels=(
                None
                if raw_graph.ground_truth_mask is None
                else raw_graph.ground_truth_mask.to(device=device)
            ),
            group_payloads=payload_groups,
            position_mask=position_mask,
            clean_inputs=clean_inputs,
            corrupt_inputs=corrupt_inputs,
        )
        if cacheable:
            self._raw_prompt_pool_cache[resolved_cache_token] = _move_raw_prompt_pool(
                prompt_pool,
                "cpu",
            )
        return prompt_pool

    def _load_neuron_prompt_pool_from_payload(
        self,
        *,
        cache_token: FeatureBankPool | str,
        pool: FeatureBankPool,
        payload_cpu: Mapping[str, Tensor],
        device: str | torch.device = "cpu",
        cacheable: bool = True,
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
        message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
        keep_group_payloads_on_cpu: bool = False,
    ) -> NeuronPromptPool:
        if keep_group_payloads_on_cpu:
            cacheable = False
        resolved_message_implementation = normalize_neuron_message_implementation(
            message_implementation
        )
        cache_token_name = (
            cache_token.value
            if isinstance(cache_token, FeatureBankPool)
            else str(cache_token)
        )
        resolved_cache_token = _prompt_pool_cache_token(
            (
                f"{cache_token_name}:neuron_messages:"
                f"{resolved_message_implementation}"
            ),
            example_limit=example_limit,
            graph_connectivity=graph_connectivity,
        )
        if cacheable and resolved_cache_token in self._neuron_prompt_pool_cache:
            progress_log(
                "Neuron prompt-pool cache hit: "
                f"benchmark={self.manifest.benchmark} case={self.manifest.case_id} "
                f"pool={resolved_cache_token} device={device}"
            )
            return _move_neuron_prompt_pool(
                self._neuron_prompt_pool_cache[resolved_cache_token],
                device,
            )
        details = (
            f"benchmark={self.manifest.benchmark} case={self.manifest.case_id} "
            f"pool={resolved_cache_token} device={device}"
        )
        progress_log(f"Neuron prompt pool load start: {details}")
        raw_graph = self.load_raw_graph()
        (
            payload_groups,
            position_mask,
            clean_inputs,
            corrupt_inputs,
        ) = _prepare_grouped_raw_prompt_payload(
            raw_graph,
            payload_cpu=payload_cpu,
            device=device,
            example_limit=example_limit,
            keep_group_payloads_on_cpu=keep_group_payloads_on_cpu,
            details=details,
        )
        neuron_graph = build_neuron_graph_artifact(
            raw_graph,
            graph_connectivity=graph_connectivity,
            device=device,
            message_implementation=resolved_message_implementation,
        )
        prompt_pool = NeuronPromptPool(
            pool=pool,
            raw_graph=raw_graph,
            neuron_graph=neuron_graph,
            edge_labels=(
                None
                if raw_graph.ground_truth_mask is None
                else raw_graph.ground_truth_mask.to(device=device)
            ),
            group_payloads=payload_groups,
            position_mask=position_mask,
            clean_inputs=clean_inputs,
            corrupt_inputs=corrupt_inputs,
        )
        if cacheable:
            self._neuron_prompt_pool_cache[resolved_cache_token] = _move_neuron_prompt_pool(
                prompt_pool,
                "cpu",
            )
        return prompt_pool

    def load_behavior_pool(
        self,
        pool: FeatureBankPool,
        *,
        device: str | torch.device = "cpu",
    ) -> FeatureBankBehaviorPayload:
        if pool not in _BEHAVIOR_POOLS:
            raise ValueError(f"{pool.value!r} is not a behavior pool.")
        payload = _move_tensor_dict(self.load_pool_payload(pool), device)
        return FeatureBankBehaviorPayload(
            pool=pool,
            clean_inputs=payload["clean_inputs"],
            corrupt_inputs=payload["corrupt_inputs"],
            baseline_outputs=payload["baseline_outputs"],
        )

    def load_raw_prompt_pool(
        self,
        pool: FeatureBankPool,
        *,
        device: str | torch.device = "cpu",
        cacheable: bool = True,
        cache_payload: bool | None = None,
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
        materialize_complete_dag: bool = True,
        keep_group_payloads_on_cpu: bool = False,
    ) -> RawPromptPool:
        """Load a grouped raw pool with independent payload and pool caches.

        ``cacheable`` controls the derived prompt-pool representation.
        ``cache_payload`` controls the CPU shard payload and inherits
        ``cacheable`` when omitted.
        """
        if pool not in _PROMPT_POOLS:
            raise ValueError(f"{pool.value!r} is not a prompt pool.")
        resolved_cache_payload = (
            cacheable if cache_payload is None else bool(cache_payload)
        )
        return self._load_raw_prompt_pool_from_payload(
            cache_token=pool,
            pool=pool,
            payload_cpu=self.load_pool_payload(
                pool,
                cacheable=resolved_cache_payload,
            ),
            device=device,
            cacheable=cacheable and pool in _CACHEABLE_PROMPT_POOLS,
            example_limit=example_limit,
            graph_connectivity=graph_connectivity,
            materialize_complete_dag=materialize_complete_dag,
            keep_group_payloads_on_cpu=keep_group_payloads_on_cpu,
        )

    def load_neuron_prompt_pool(
        self,
        pool: FeatureBankPool,
        *,
        device: str | torch.device = "cpu",
        cacheable: bool = True,
        cache_payload: bool | None = None,
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
        message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
        keep_group_payloads_on_cpu: bool = False,
    ) -> NeuronPromptPool:
        """Load a neuron pool with independent payload and pool caches.

        ``cacheable`` controls the derived prompt-pool representation.
        ``cache_payload`` controls the CPU shard payload and inherits
        ``cacheable`` when omitted.
        """
        if pool not in _PROMPT_POOLS:
            raise ValueError(f"{pool.value!r} is not a prompt pool.")
        resolved_cache_payload = (
            cacheable if cache_payload is None else bool(cache_payload)
        )
        return self._load_neuron_prompt_pool_from_payload(
            cache_token=pool,
            pool=pool,
            payload_cpu=self.load_pool_payload(
                pool,
                cacheable=resolved_cache_payload,
            ),
            device=device,
            cacheable=cacheable and pool in _CACHEABLE_PROMPT_POOLS,
            example_limit=example_limit,
            graph_connectivity=graph_connectivity,
            message_implementation=message_implementation,
            keep_group_payloads_on_cpu=keep_group_payloads_on_cpu,
        )

    def load_aligned_prompt_pool(
        self,
        pool: FeatureBankPool,
        *,
        alignment_spec: FeatureAlignmentSpec,
        device: str | torch.device = "cpu",
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
        materialize_complete_dag: bool = True,
    ) -> DensePromptPool | RawPromptPool | NeuronPromptPool:
        """Load one prompt pool through the shared feature-alignment interface."""
        if isinstance(alignment_spec, FeatureAttentionAlignmentSpec):
            feature_creation = getattr(alignment_spec, "feature_creation", None)
            if feature_creation is None:
                raise ValueError(
                    "Feature-attention feature-bank loading requires explicit feature_creation metadata."
                )
            if feature_creation == FEATURE_CREATION_RAW:
                return self.load_raw_prompt_pool(
                    pool,
                    device=device,
                    cacheable=False,
                    cache_payload=pool in _CACHEABLE_PROMPT_POOLS,
                    example_limit=example_limit,
                    graph_connectivity=graph_connectivity,
                    materialize_complete_dag=materialize_complete_dag,
                    keep_group_payloads_on_cpu=True,
                )
            raise UnsupportedFeatureCreationError(
                feature_creation,
                surface="feature-bank loader",
            )
        if isinstance(alignment_spec, NeuronFeatureAlignmentSpec):
            return self.load_neuron_prompt_pool(
                pool,
                device=device,
                cacheable=False,
                cache_payload=pool in _CACHEABLE_PROMPT_POOLS,
                example_limit=example_limit,
                graph_connectivity=graph_connectivity,
                message_implementation=alignment_spec.message_implementation,
                keep_group_payloads_on_cpu=True,
            )
        raise NotImplementedError(
            "Unsupported shared feature-alignment spec "
            f"{type(alignment_spec).__name__} for the feature-bank loader."
        )

    def load_interpbench_eval_support_pool(
        self,
        split: LineGraphSplit,
        *,
        example_count: int,
        alignment_spec: FeatureAlignmentSpec | None = None,
        top_k: int | None = None,
        device: str | torch.device = "cpu",
        support_materialize_batch_size: int | None = None,
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
        materialize_complete_dag: bool = True,
    ) -> DensePromptPool | RawPromptPool | NeuronPromptPool:
        """Load a deterministic sampled InterpBench support set for validation/test."""
        if self.manifest.benchmark != "interpbench":
            raise ValueError(
                "Sampled eval support loading is only implemented for InterpBench."
            )
        if split is LineGraphSplit.TRAIN:
            raise ValueError(
                "Sampled eval support loading is only defined for validation/test splits."
            )
        if example_limit is not None:
            raise ValueError(
                "Sampled eval support loading cannot be combined with "
                "support_example_limit."
            )
        resolved_example_count = int(example_count)
        if resolved_example_count <= 0:
            raise ValueError(
                "Sampled InterpBench eval support loading requires a positive "
                f"example_count, got {example_count!r}."
            )
        active_specs = sum(
            int(option is not None)
            for option in (alignment_spec, top_k)
        )
        if active_specs > 1:
            raise ValueError("Pass only one of alignment_spec or top_k.")
        cache_token = _interpbench_eval_cache_token(
            split,
            example_count=resolved_example_count,
        )
        if alignment_spec is not None:
            if isinstance(alignment_spec, FeatureAttentionAlignmentSpec):
                feature_creation = getattr(alignment_spec, "feature_creation", None)
                if feature_creation is None:
                    raise ValueError(
                        "Feature-attention sampled eval feature-bank loading requires explicit feature_creation metadata."
                    )
                if feature_creation != FEATURE_CREATION_RAW:
                    raise UnsupportedFeatureCreationError(
                        feature_creation,
                        surface="sampled eval feature-bank loader",
                    )
                payload_cpu = self._load_interpbench_eval_payload(
                    split,
                    example_count=resolved_example_count,
                    batch_size=support_materialize_batch_size,
                    device=device,
                    cacheable=True,
                )
                return self._load_raw_prompt_pool_from_payload(
                    cache_token=cache_token,
                    pool=split.support_pool,
                    payload_cpu=payload_cpu,
                    device=device,
                    cacheable=False,
                    example_limit=example_limit,
                    graph_connectivity=graph_connectivity,
                    materialize_complete_dag=materialize_complete_dag,
                    keep_group_payloads_on_cpu=True,
                )
            if isinstance(alignment_spec, NeuronFeatureAlignmentSpec):
                payload_cpu = self._load_interpbench_eval_payload(
                    split,
                    example_count=resolved_example_count,
                    batch_size=support_materialize_batch_size,
                    device=device,
                    cacheable=True,
                )
                return self._load_neuron_prompt_pool_from_payload(
                    cache_token=cache_token,
                    pool=split.support_pool,
                    payload_cpu=payload_cpu,
                    device=device,
                    cacheable=False,
                    example_limit=example_limit,
                    graph_connectivity=graph_connectivity,
                    message_implementation=alignment_spec.message_implementation,
                    keep_group_payloads_on_cpu=True,
                )
            raise NotImplementedError(
                "Unsupported shared feature-alignment spec "
                f"{type(alignment_spec).__name__} for the sampled eval feature-bank loader."
            )
        if top_k is not None:
            raise UnsupportedTopKAlignmentError(
                top_k,
                surface="sampled eval feature-bank loader",
            )
        raise ValueError(
            "Sampled eval support loading requires an explicit alignment_spec."
        )

    def load_support_episode(
        self,
        split: LineGraphSplit,
        *,
        alignment_spec: FeatureAlignmentSpec | None = None,
        top_k: int | None = None,
        device: str | torch.device = "cpu",
        full_support: bool = False,
        interpbench_eval_example_count: int | None = None,
        support_materialize_batch_size: int | None = None,
        support_example_limit: int | None = None,
        graph_connectivity: str | None = None,
        materialize_complete_dag: bool = True,
    ) -> LineGraphEpisode:
        """Load the split's support pool alone.

        Held-out evaluation predicts a circuit from support examples only, so
        loading the query and behavior pools would move large tensors onto the
        GPU that nothing then reads.
        """
        if full_support:
            raise ValueError(
                "full_support=True has been removed for InterpBench evaluation; "
                "pass interpbench_eval_example_count instead."
            )
        if interpbench_eval_example_count is not None:
            support_pool = self.load_interpbench_eval_support_pool(
                split,
                example_count=int(interpbench_eval_example_count),
                alignment_spec=alignment_spec,
                top_k=top_k,
                device=device,
                support_materialize_batch_size=support_materialize_batch_size,
                example_limit=support_example_limit,
                graph_connectivity=graph_connectivity,
                materialize_complete_dag=materialize_complete_dag,
            )
        else:
            required_pools = (split.support_pool,)
            missing = self.manifest.missing_pools(required_pools)
            if missing:
                raise RuntimeError(
                    "Feature bank is incomplete for "
                    f"{self.manifest.benchmark}/{self.manifest.case_id}: "
                    f"missing pools {[pool.value for pool in missing]}"
                )
            active_specs = sum(
                int(option is not None)
                for option in (alignment_spec, top_k)
            )
            if active_specs > 1:
                raise ValueError("Pass only one of alignment_spec or top_k.")
            if alignment_spec is not None:
                support_pool = self.load_aligned_prompt_pool(
                    split.support_pool,
                    alignment_spec=alignment_spec,
                    device=device,
                    example_limit=support_example_limit,
                    graph_connectivity=graph_connectivity,
                    materialize_complete_dag=materialize_complete_dag,
                )
            elif top_k is not None:
                raise UnsupportedTopKAlignmentError(
                    top_k,
                    surface="support-episode feature-bank loader",
                )
            else:
                raise ValueError(
                    "Support-episode loading requires an explicit alignment_spec."
                )
        empty_behavior = FeatureBankBehaviorPayload(
            pool=split.behavior_pool,
            clean_inputs=support_pool.clean_inputs[:0].detach(),
            corrupt_inputs=support_pool.corrupt_inputs[:0].detach(),
            baseline_outputs=torch.empty(0, device=torch.device(device)),
        )
        return LineGraphEpisode(
            benchmark=self.manifest.benchmark,
            case_id=self.manifest.case_id,
            split=split,
            support=support_pool,
            query=support_pool,
            behavior=empty_behavior,
        )

    def load_episode(
        self,
        split: LineGraphSplit,
        *,
        alignment_spec: FeatureAlignmentSpec | None = None,
        top_k: int | None = None,
        device: str | torch.device = "cpu",
        graph_connectivity: str | None = None,
        materialize_complete_dag: bool = True,
    ) -> LineGraphEpisode:
        """Load one split episode from the cached feature bank."""
        required_pools = (
            split.support_pool,
            split.query_pool,
            split.behavior_pool,
        )
        missing = self.manifest.missing_pools(required_pools)
        if missing:
            raise RuntimeError(
                "Feature bank is incomplete for "
                f"{self.manifest.benchmark}/{self.manifest.case_id}: "
                f"missing pools {[pool.value for pool in missing]}"
            )
        active_specs = sum(
            int(option is not None)
            for option in (alignment_spec, top_k)
        )
        if active_specs > 1:
            raise ValueError("Pass only one of alignment_spec or top_k.")
        if alignment_spec is not None:
            support_pool = self.load_aligned_prompt_pool(
                split.support_pool,
                alignment_spec=alignment_spec,
                device=device,
                graph_connectivity=graph_connectivity,
                materialize_complete_dag=materialize_complete_dag,
            )
            query_pool = self.load_aligned_prompt_pool(
                split.query_pool,
                alignment_spec=alignment_spec,
                device=device,
                graph_connectivity=graph_connectivity,
                materialize_complete_dag=materialize_complete_dag,
            )
        elif top_k is not None:
            raise UnsupportedTopKAlignmentError(
                top_k,
                surface="episode feature-bank loader",
            )
        else:
            raise ValueError(
                "Episode loading requires an explicit alignment_spec."
            )
        behavior_pool = self.load_behavior_pool(split.behavior_pool, device=device)
        return LineGraphEpisode(
            benchmark=self.manifest.benchmark,
            case_id=self.manifest.case_id,
            split=split,
            support=support_pool,
            query=query_pool,
            behavior=behavior_pool,
        )


__all__ = [
    "DensePromptPool",
    "FeatureBankBehaviorPayload",
    "FeatureBankCaseStore",
    "LineGraphEpisode",
    "LineGraphSplit",
    "NeuronPromptPool",
    "RawPromptPool",
    "UnsupportedFeatureCreationError",
    "UnsupportedTopKAlignmentError",
    "required_feature_bank_pools_for_splits",
    "required_support_feature_bank_pools_for_splits",
    "subset_prompt_pool_examples",
]
