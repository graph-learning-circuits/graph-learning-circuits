"""Load feature bank pools as inputs for GCL training and evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch
from torch import Tensor

from mi.data.feature_bank import (
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    FeatureBankCaseManifest,
    FeatureBankLayout,
    FeatureBankMetadata,
    FeatureBankPool,
    require_complete_feature_bank_metadata,
)
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_OBSERVED,
    normalize_graph_connectivity,
)
from mi.graphs.edge_payload import (
    EdgeShapeGroupPayload,
    build_edge_shape_groups,
    grouped_edge_payload_keys,
    grouped_edge_position_mask_key,
    load_grouped_edge_dynamic_payload,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
)
from mi.importance.feature_alignment import (
    FeatureAlignmentSpec,
    FeatureAttentionAlignmentSpec,
)
from mi.importance.modular_pipeline import FEATURE_CREATION_RAW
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


class UnsupportedFeatureCreationError(ValueError):
    """Raised for an unsupported ``feature_creation`` value."""

    def __init__(self, feature_creation: object, *, surface: str) -> None:
        super().__init__(
            f"Unsupported feature_creation {feature_creation!r} for the "
            f"{surface}. Supported: {FEATURE_CREATION_RAW!r}."
        )
        self.feature_creation = feature_creation
        self.surface = surface


class FeatureBankSplit(str, Enum):
    """Data split of a feature bank episode, with its support pool, query pool, and pool for behavioral evaluation."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"

    @property
    def support_pool(self) -> FeatureBankPool:
        if self is FeatureBankSplit.TRAIN:
            return FeatureBankPool.TRAIN_SUPPORT
        if self is FeatureBankSplit.VAL:
            return FeatureBankPool.VAL_SUPPORT
        return FeatureBankPool.TEST_SUPPORT

    @property
    def query_pool(self) -> FeatureBankPool:
        if self is FeatureBankSplit.TRAIN:
            return FeatureBankPool.TRAIN_QUERY
        if self is FeatureBankSplit.VAL:
            return FeatureBankPool.VAL_QUERY
        return FeatureBankPool.TEST_QUERY

    @property
    def behavior_pool(self) -> FeatureBankPool:
        if self is FeatureBankSplit.TRAIN:
            return FeatureBankPool.TRAIN_BEHAVIOR
        if self is FeatureBankSplit.VAL:
            return FeatureBankPool.VAL_BEHAVIOR
        return FeatureBankPool.TEST_BEHAVIOR


def required_feature_bank_pools_for_splits(
    splits: Sequence[FeatureBankSplit],
) -> tuple[FeatureBankPool, ...]:
    """Return the pools needed to load episodes of ``splits``, without duplicates."""
    ordered: list[FeatureBankPool] = []
    seen: set[FeatureBankPool] = set()
    for split in splits:
        for pool in (split.support_pool, split.query_pool, split.behavior_pool):
            if pool in seen:
                continue
            seen.add(pool)
            ordered.append(pool)
    return tuple(ordered)


@dataclass(frozen=True)
class FeatureBankBehaviorPayload:
    """Examples for behavioral evaluation loaded from one pool file."""

    pool: FeatureBankPool
    clean_inputs: Tensor
    corrupt_inputs: Tensor
    baseline_outputs: Tensor

    @property
    def num_examples(self) -> int:
        return int(self.clean_inputs.shape[0])


@dataclass(frozen=True)
class RawPromptPool:
    """Features of a prompt pool, grouped by edge shape."""

    pool: FeatureBankPool
    raw_graph: RawGraphArtifact
    graph_connectivity: str
    node_labels: Tensor | None
    group_payloads: tuple[EdgeShapeGroupPayload, ...]
    position_mask: Tensor
    clean_inputs: Tensor
    corrupt_inputs: Tensor

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "graph_connectivity",
            normalize_graph_connectivity(self.graph_connectivity),
        )

    @property
    def num_examples(self) -> int:
        return int(self.clean_inputs.shape[0])


@dataclass(frozen=True)
class FeatureBankEpisode:
    """Support pool, query pool, and pool for behavioral evaluation of one case and split."""

    benchmark: str
    case_id: str
    split: FeatureBankSplit
    support: RawPromptPool
    query: RawPromptPool
    behavior: FeatureBankBehaviorPayload


def _tensor_mapping(payload: object, *, context: str) -> dict[str, Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Expected mapping payload for {context}, got {type(payload).__name__}."
        )
    out: dict[str, Tensor] = {}
    for key, value in payload.items():
        if not torch.is_tensor(value):
            raise TypeError(
                f"Expected only tensors in {context}, got {type(value).__name__} "
                f"for key {key!r}."
            )
        out[str(key)] = value.detach()
    return out


def _move_tensor_dict(
    payload: Mapping[str, Tensor], device: str | torch.device
) -> dict[str, Tensor]:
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
    return key in _BATCHED_PROMPT_PAYLOAD_KEYS or key.startswith(
        _BATCHED_GROUPED_PROMPT_PREFIXES
    )


def _prompt_pool_cache_token(
    pool: FeatureBankPool | str,
    *,
    example_limit: int | None,
    graph_connectivity: str | None = None,
) -> FeatureBankPool | str:
    connectivity = normalize_graph_connectivity(graph_connectivity)
    if example_limit is None:
        if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
            return pool
        pool_name = pool.value if isinstance(pool, FeatureBankPool) else str(pool)
        return f"{pool_name}:connectivity:{connectivity}"
    pool_name = pool.value if isinstance(pool, FeatureBankPool) else str(pool)
    token = f"{pool_name}:examples:{int(example_limit)}"
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        return token
    return f"{token}:connectivity:{connectivity}"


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
            f"Expected a positive support_example_limit, got {example_limit!r}."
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
                    f"Expected prompt payload key {key!r} to have leading size "
                    f"{num_examples}, got shape {tuple(value.shape)}."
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
    """Return the grouped features, position mask, and clean and corrupted inputs.

    With ``keep_group_payloads_on_cpu``, the grouped features stay on CPU.
    The model then moves the parts it needs to the device for each computation.
    """
    payload_subset = _subset_prompt_payload_examples(
        payload_cpu,
        example_limit=example_limit,
    )
    if keep_group_payloads_on_cpu:
        grouped_payload = _cpu_tensor_dict(payload_subset)
        with progress_stage("Raw prompt pool group", details=details):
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
            active_payload = _move_tensor_dict(payload_subset, device)
        payload_groups = load_grouped_edge_dynamic_payload(
            raw_graph,
            active_payload,
        )
        position_mask = active_payload[grouped_edge_position_mask_key()]
        clean_inputs = active_payload["clean_inputs"]
        corrupt_inputs = active_payload["corrupt_inputs"]
    return payload_groups, position_mask, clean_inputs, corrupt_inputs


def _move_edge_shape_group_payload(
    payload_group: EdgeShapeGroupPayload,
    target: torch.device,
) -> EdgeShapeGroupPayload:
    return EdgeShapeGroupPayload(
        group_index=payload_group.group_index,
        edge_indices=payload_group.edge_indices.to(device=target),
        edge_source_state_indices=payload_group.edge_source_state_indices.to(
            device=target
        ),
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
    """Return a copy of a prompt pool on ``device``."""
    target = torch.device(device)

    return RawPromptPool(
        pool=prompt_pool.pool,
        raw_graph=prompt_pool.raw_graph,
        graph_connectivity=prompt_pool.graph_connectivity,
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


_CACHEABLE_PROMPT_POOLS = frozenset(
    {
        FeatureBankPool.TRAIN_SUPPORT,
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.TEST_SUPPORT,
    }
)

_DEFAULT_INTERPBENCH_EVAL_MATERIALIZE_BATCH_SIZE = 32


def _interpbench_eval_cache_token(
    split: FeatureBankSplit,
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
        raise ValueError(f"Expected a positive batch_size, got {resolved}.")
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
    """Import ``materialize_interpbench_eval_payload`` on first use and call it."""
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
    """Raise ValueError if a prompt pool payload lacks tensors or fails to load as edge groups."""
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
                f"{group.group_index} missing source tensors, expected "
                f"{{{keys['source_clean']}, {keys['source_corrupt']}}} or "
                f"{{{keys['source_clean_token_ids']}, {keys['source_corrupt_token_ids']}, "
                f"{keys['source_vocab_size']}, {keys['source_pos_size']}}}"
            )
        if require_complete_component_roles:
            for role in ("source_grad", "dest_clean", "dest_corrupt"):
                if keys[role] not in key_set:
                    missing_messages.append(
                        f"group {group.group_index} missing {keys[role]}"
                    )
    if missing_messages:
        raise ValueError(
            f"Payload of pool {pool.value} is missing tensors: "
            f"{'; '.join(missing_messages)}."
        )
    try:
        load_grouped_edge_dynamic_payload(raw_graph, payload)
    except Exception as exc:
        raise ValueError(
            f"Failed to load the edge groups of pool {pool.value}: {exc}"
        ) from exc


def _manifest_feature_metadata(
    manifest: FeatureBankCaseManifest,
) -> FeatureBankMetadata:
    return require_complete_feature_bank_metadata(
        manifest.metadata,
        surface=(f"Feature bank manifest {manifest.benchmark}/{manifest.case_id}"),
    )


class FeatureBankCaseStore:
    """Load the graph and pools of one feature bank case on first use."""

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

    @property
    def case_dir(self) -> Path:
        return self.layout.case_dir(self.manifest.benchmark, self.manifest.case_id)

    def load_raw_graph(self) -> RawGraphArtifact:
        """Return the graph of the case."""
        if self._raw_graph is None:
            graph_path = self.case_dir / self.manifest.graph.relative_path
            payload = torch.load(graph_path, map_location="cpu", weights_only=True)
            if not isinstance(payload, Mapping):
                raise TypeError(
                    f"Expected mapping payload in {graph_path}, got {type(payload).__name__}."
                )
            raw_graph = coerce_raw_graph_artifact(payload)
            self._raw_graph = raw_graph
        return self._raw_graph

    def _load_pool_payload_from_disk(self, pool: FeatureBankPool) -> dict[str, Tensor]:
        shard = self.manifest.shard_for(pool)
        shard_path = self.case_dir / shard.relative_path
        payload = _tensor_mapping(
            torch.load(shard_path, map_location="cpu", weights_only=True),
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
        """Load the tensors of one pool from disk.

        With ``cacheable``, the store keeps the tensors for later calls.
        """
        if not cacheable:
            payload = self._load_pool_payload_from_disk(pool)
            return payload
        if pool not in self._pool_cache:
            self._pool_cache[pool] = self._load_pool_payload_from_disk(pool)
        return self._pool_cache[pool]

    def _load_interpbench_eval_payload(
        self,
        split: FeatureBankSplit,
        *,
        example_count: int,
        batch_size: int | None = None,
        device: str | torch.device = "cpu",
        cacheable: bool = True,
    ) -> dict[str, Tensor]:
        """Compute the features of a sampled support pool for validation or test."""
        if self.manifest.benchmark != "interpbench":
            raise ValueError(
                "Sampled evaluation examples are only supported for InterpBench."
            )
        if split is FeatureBankSplit.TRAIN:
            raise ValueError(
                "Sampled evaluation examples are only supported for the validation and test splits."
            )
        resolved_example_count = int(example_count)
        if resolved_example_count <= 0:
            raise ValueError(
                f"Expected a positive example_count, got {example_count!r}."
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
        raw_graph = self.load_raw_graph()
        payload = _materialize_interpbench_eval_payload(
            self.manifest.case_id,
            raw_graph=raw_graph,
            example_count=resolved_example_count,
            batch_size=resolved_batch_size,
            pool=split.support_pool,
            device=str(device),
        )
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
            payload_detached = {key: value.detach() for key, value in payload.items()}
            return payload_detached
        payload_cpu = {key: value.detach().cpu() for key, value in payload.items()}
        self._dynamic_prompt_pool_cache[cache_token] = payload_cpu
        return self._dynamic_prompt_pool_cache[cache_token]

    def preflight_interpbench_eval_support_payload(
        self,
        split: FeatureBankSplit,
        *,
        example_count: int,
        batch_size: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        """Compute and check the features of a sampled support pool without caching them."""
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
        keep_group_payloads_on_cpu: bool = False,
    ) -> RawPromptPool:
        if keep_group_payloads_on_cpu:
            cacheable = False
        resolved_cache_token = _prompt_pool_cache_token(
            cache_token,
            example_limit=example_limit,
            graph_connectivity=graph_connectivity,
        )
        if cacheable and resolved_cache_token in self._raw_prompt_pool_cache:
            progress_log(
                "Raw prompt pool cache hit: "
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
        prompt_pool = RawPromptPool(
            pool=pool,
            raw_graph=raw_graph,
            graph_connectivity=normalize_graph_connectivity(graph_connectivity),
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

    def load_raw_prompt_pool(
        self,
        pool: FeatureBankPool,
        *,
        device: str | torch.device = "cpu",
        cacheable: bool = True,
        cache_payload: bool | None = None,
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
        keep_group_payloads_on_cpu: bool = False,
    ) -> RawPromptPool:
        """Load a prompt pool with its features grouped by edge shape.

        ``cacheable`` controls caching of the loaded pool.
        ``cache_payload`` controls caching of the tensors read from disk.
        It defaults to ``cacheable``.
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
    ) -> RawPromptPool:
        """Load a prompt pool in the form that ``alignment_spec`` requires."""
        if isinstance(alignment_spec, FeatureAttentionAlignmentSpec):
            feature_creation = getattr(alignment_spec, "feature_creation", None)
            if feature_creation is None:
                raise ValueError("alignment_spec.feature_creation must be set.")
            if feature_creation == FEATURE_CREATION_RAW:
                return self.load_raw_prompt_pool(
                    pool,
                    device=device,
                    cacheable=False,
                    cache_payload=pool in _CACHEABLE_PROMPT_POOLS,
                    example_limit=example_limit,
                    graph_connectivity=graph_connectivity,
                    keep_group_payloads_on_cpu=True,
                )
            raise UnsupportedFeatureCreationError(
                feature_creation,
                surface="feature bank loader",
            )
        raise NotImplementedError(
            f"Unsupported alignment spec type {type(alignment_spec).__name__}."
        )

    def load_interpbench_eval_support_pool(
        self,
        split: FeatureBankSplit,
        *,
        example_count: int,
        alignment_spec: FeatureAlignmentSpec | None = None,
        device: str | torch.device = "cpu",
        support_materialize_batch_size: int | None = None,
        example_limit: int | None = None,
        graph_connectivity: str | None = None,
    ) -> RawPromptPool:
        """Load a support pool of sampled validation or test examples."""
        if self.manifest.benchmark != "interpbench":
            raise ValueError(
                "Sampled evaluation examples are only supported for InterpBench."
            )
        if split is FeatureBankSplit.TRAIN:
            raise ValueError(
                "Sampled evaluation examples are only supported for the validation and test splits."
            )
        if example_limit is not None:
            raise ValueError(
                "support_example_limit cannot be used with sampled evaluation examples."
            )
        resolved_example_count = int(example_count)
        if resolved_example_count <= 0:
            raise ValueError(
                f"Expected a positive example_count, got {example_count!r}."
            )
        cache_token = _interpbench_eval_cache_token(
            split,
            example_count=resolved_example_count,
        )
        if alignment_spec is not None:
            if isinstance(alignment_spec, FeatureAttentionAlignmentSpec):
                feature_creation = getattr(alignment_spec, "feature_creation", None)
                if feature_creation is None:
                    raise ValueError("alignment_spec.feature_creation must be set.")
                if feature_creation != FEATURE_CREATION_RAW:
                    raise UnsupportedFeatureCreationError(
                        feature_creation,
                        surface="loader of sampled evaluation examples",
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
                    keep_group_payloads_on_cpu=True,
                )
            raise NotImplementedError(
                f"Unsupported alignment spec type {type(alignment_spec).__name__}."
            )
        raise ValueError("Sampled evaluation examples require an alignment_spec.")

    def load_support_episode(
        self,
        split: FeatureBankSplit,
        *,
        alignment_spec: FeatureAlignmentSpec | None = None,
        device: str | torch.device = "cpu",
        interpbench_eval_example_count: int | None = None,
        support_materialize_batch_size: int | None = None,
        support_example_limit: int | None = None,
        graph_connectivity: str | None = None,
    ) -> FeatureBankEpisode:
        """Load the support pool without the query pool or the pool for behavioral evaluation."""
        if interpbench_eval_example_count is not None:
            support_pool = self.load_interpbench_eval_support_pool(
                split,
                example_count=int(interpbench_eval_example_count),
                alignment_spec=alignment_spec,
                device=device,
                support_materialize_batch_size=support_materialize_batch_size,
                example_limit=support_example_limit,
                graph_connectivity=graph_connectivity,
            )
        else:
            required_pools = (split.support_pool,)
            missing = self.manifest.missing_pools(required_pools)
            if missing:
                raise RuntimeError(
                    "Feature bank is incomplete for "
                    f"{self.manifest.benchmark}/{self.manifest.case_id}: "
                    f"missing pools {[pool.value for pool in missing]}."
                )
            if alignment_spec is not None:
                support_pool = self.load_aligned_prompt_pool(
                    split.support_pool,
                    alignment_spec=alignment_spec,
                    device=device,
                    example_limit=support_example_limit,
                    graph_connectivity=graph_connectivity,
                )
            else:
                raise ValueError(
                    "Loading a support episode requires an alignment_spec."
                )
        empty_behavior = FeatureBankBehaviorPayload(
            pool=split.behavior_pool,
            clean_inputs=support_pool.clean_inputs[:0].detach(),
            corrupt_inputs=support_pool.corrupt_inputs[:0].detach(),
            baseline_outputs=torch.empty(0, device=torch.device(device)),
        )
        return FeatureBankEpisode(
            benchmark=self.manifest.benchmark,
            case_id=self.manifest.case_id,
            split=split,
            support=support_pool,
            query=support_pool,
            behavior=empty_behavior,
        )
