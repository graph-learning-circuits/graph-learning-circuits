"""Compute GCL input features for InterpBench cases and write them to a feature bank."""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from mi.data.feature_bank import (
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    INTERPBENCH_RAW_FEATURE_VERSION,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    FeatureGradientFamily,
    FeatureInputBoundaryKind,
    FeaturePositionAxisKind,
    FeatureRepresentationKind,
    atomic_torch_save,
    canonicalize_feature_version,
    default_feature_bank_metadata,
    tensor_specs_from_payload,
    write_feature_bank_manifest,
)
from mi.data.interpbench import load_interpbench_task
from mi.data.interpbench_case_adapter import (
    InterpBenchBehaviorPool,
    InterpBenchPromptPool,
    build_interpbench_eval_prompt_pool,
    build_interpbench_example_pools,
)
from mi.data.interpbench_training_labels import (
    INTERPBENCH_GROUND_TRUTH_METADATA,
    build_interpbench_training_label_graph,
    describe_interpbench_behavior_metric,
)
from mi.graphs.component_space_features import extract_component_features
from mi.graphs.edge_payload import (
    build_edge_shape_groups,
    build_grouped_edge_dynamic_payload,
    grouped_edge_payload_keys,
    load_grouped_edge_dynamic_payload,
)
from mi.graphs.from_auto_circuit import CircuitGraphBuilder
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
)
from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload


def _to_cpu_tensor(value: Tensor) -> Tensor:
    return value.detach().to(device="cpu")


def _is_static_grouped_payload_key(key: str) -> bool:
    return key.startswith(
        (
            "edge_source_state_indices_",
            "edge_dest_state_indices_",
            "source_vocab_size_",
            "source_pos_size_",
        )
    )


def _batch_example_indices(
    batch: object,
    *,
    batch_size: int,
    total_examples: int,
    write_offset: int,
    pool: FeatureBankPool,
) -> Tensor:
    indices = getattr(batch, "indices", None)
    if indices is None:
        indices = getattr(batch, "example_indices", None)
    if indices is None:
        return torch.arange(write_offset, write_offset + batch_size, dtype=torch.long)
    if not torch.is_tensor(indices):
        raise TypeError(f"Batch indices for pool {pool.value} must be a tensor.")
    resolved = indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if int(resolved.numel()) != int(batch_size):
        raise ValueError(
            f"Batch for pool {pool.value} has {int(resolved.numel())} indices, "
            f"expected {int(batch_size)}."
        )
    if int(resolved.numel()) > 0:
        min_index = int(resolved.min().item())
        max_index = int(resolved.max().item())
        if min_index < 0 or max_index >= int(total_examples):
            raise ValueError(
                f"Batch for pool {pool.value} has indices outside [0, {int(total_examples)}): "
                f"min={min_index} max={max_index}."
            )
    if int(resolved.unique().numel()) != int(resolved.numel()):
        raise ValueError(f"Batch for pool {pool.value} has duplicate indices.")
    return resolved


@dataclass(frozen=True)
class AutoCircuitComponentFeatureExtractor:
    """Compute the component features of one batch for one auto-circuit graph."""

    patch_model: object
    graph_data: object

    def extract_batch(self, batch: object):
        with torch.enable_grad():
            features = extract_component_features(
                self.patch_model,
                self.graph_data,
                batch,
            )
        self.patch_model.zero_grad(set_to_none=True)
        return features


def materialize_prompt_pool_payload(
    prompt_pool: InterpBenchPromptPool,
    *,
    pool: FeatureBankPool,
    extractor: AutoCircuitComponentFeatureExtractor,
    raw_graph_payload: Mapping[str, object] | RawGraphArtifact,
    require_complete_component_roles: bool = False,
) -> dict[str, Tensor]:
    """Return the features of every example in a prompt pool, grouped by edge shape."""
    raw_graph = (
        raw_graph_payload
        if isinstance(raw_graph_payload, RawGraphArtifact)
        else coerce_raw_graph_artifact(raw_graph_payload)
    )
    payload: dict[str, Tensor] = {}
    write_offset = 0
    num_batches = len(prompt_pool.prompt_dataloader)
    total_examples = int(prompt_pool.clean_inputs.shape[0])
    written_examples = torch.zeros(total_examples, dtype=torch.bool)
    print(
        "  [feature-bank] pool="
        f"{pool.value} examples={total_examples} batches={num_batches}",
        flush=True,
    )
    started_at = time.perf_counter()
    for batch_idx, batch in enumerate(prompt_pool.prompt_dataloader, start=1):
        batch_features = extractor.extract_batch(batch)
        current_batch_size = int(batch_features.position_mask.shape[0])
        batch_payload = build_grouped_edge_dynamic_payload(raw_graph, batch_features)
        batch_indices = _batch_example_indices(
            batch,
            batch_size=current_batch_size,
            total_examples=total_examples,
            write_offset=int(write_offset),
            pool=pool,
        )
        if bool(written_examples.index_select(0, batch_indices).any().item()):
            raise ValueError(f"Batches of pool {pool.value} repeat an example index.")
        written_examples.index_fill_(0, batch_indices, True)
        for key, value in batch_payload.items():
            value_cpu = _to_cpu_tensor(value)
            if _is_static_grouped_payload_key(key):
                existing = payload.get(key)
                if existing is None:
                    payload[key] = value_cpu.clone()
                elif not torch.equal(existing, value_cpu):
                    raise ValueError(
                        f"Payload key {key!r} differs between batches of pool {pool.value}."
                    )
                continue
            if value_cpu.ndim == 0:
                raise ValueError(
                    f"Expected batched tensor for grouped payload key {key!r}, got scalar."
                )
            if key not in payload:
                payload[key] = torch.empty(
                    (total_examples, *value_cpu.shape[1:]),
                    dtype=value_cpu.dtype,
                )
            batch_size = int(value_cpu.shape[0])
            if batch_size != current_batch_size:
                raise ValueError(
                    f"Grouped payload key {key!r} has leading size {batch_size}, "
                    f"expected batch size {current_batch_size} for {pool.value}."
                )
            payload[key].index_copy_(0, batch_indices, value_cpu)
        print(
            f"    [feature-bank] {pool.value} batch={batch_idx}/{num_batches}",
            flush=True,
        )
        write_offset += current_batch_size
        del batch_features
        del batch_payload
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if write_offset != total_examples or not bool(written_examples.all().item()):
        raise ValueError(
            f"Wrote {write_offset} examples for pool {pool.value}, "
            f"expected {total_examples}."
        )
    payload["clean_inputs"] = _to_cpu_tensor(prompt_pool.clean_inputs)
    payload["corrupt_inputs"] = _to_cpu_tensor(prompt_pool.corrupt_inputs)
    if require_complete_component_roles:
        _validate_complete_role_grouped_payload(raw_graph, payload, pool=pool)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        "  [feature-bank] completed "
        f"{pool.value} in {time.perf_counter() - started_at:.1f}s",
        flush=True,
    )
    return payload


def _validate_complete_role_grouped_payload(
    raw_graph: RawGraphArtifact,
    payload: Mapping[str, Tensor],
    *,
    pool: FeatureBankPool,
) -> None:
    """Check that every edge group has all of its tensors.

    Raises ValueError if a group lacks ``source_grad``, ``dest_clean``, or ``dest_corrupt``.
    """
    missing: list[str] = []
    for group in build_edge_shape_groups(raw_graph):
        keys = grouped_edge_payload_keys(group.group_index)
        for role in ("source_grad", "dest_clean", "dest_corrupt"):
            key = keys[role]
            if key not in payload:
                missing.append(key)
    if missing:
        raise ValueError(
            f"Payload for pool {pool.value} is missing grouped tensors: {missing}."
        )
    groups = load_grouped_edge_dynamic_payload(raw_graph, payload)
    incomplete_groups = [
        group.group_index
        for group in groups
        if group.source_grad is None
        or group.dest_clean is None
        or group.dest_corrupt is None
    ]
    if incomplete_groups:
        raise ValueError(
            "Payload for pool "
            f"{pool.value} has incomplete tensors for edge groups "
            f"{incomplete_groups}."
        )


def _validate_rebuilt_raw_graph_matches_cached(
    *,
    case_id: str,
    expected_raw_graph: RawGraphArtifact,
    rebuilt_raw_graph_payload: Mapping[str, object] | RawGraphArtifact,
) -> None:
    rebuilt_raw_graph = (
        rebuilt_raw_graph_payload
        if isinstance(rebuilt_raw_graph_payload, RawGraphArtifact)
        else coerce_raw_graph_artifact(rebuilt_raw_graph_payload)
    )
    expected_hash = raw_graph_artifact_hash(expected_raw_graph)
    rebuilt_hash = raw_graph_artifact_hash(rebuilt_raw_graph)
    if expected_hash != rebuilt_hash:
        raise ValueError(
            f"Rebuilt InterpBench graph for case {case_id!r} does not match the "
            "graph in the feature bank: "
            f"cached_hash={expected_hash} rebuilt_hash={rebuilt_hash}."
        )


def materialize_interpbench_eval_payload(
    case_id: str,
    *,
    raw_graph: RawGraphArtifact | Mapping[str, object],
    example_count: int,
    batch_size: int,
    pool: FeatureBankPool,
    device: str = "cpu",
) -> dict[str, Tensor]:
    """Compute the features of sampled evaluation examples for one case."""
    resolved_example_count = int(example_count)
    if resolved_example_count <= 0:
        raise ValueError(f"Expected a positive example_count, got {example_count!r}.")
    if pool not in {
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.TEST_SUPPORT,
    }:
        raise ValueError(
            f"Expected pool 'val_support' or 'test_support', got {pool.value!r}."
        )
    task = load_interpbench_task(case_id, device=device)
    patch_model, gt_edge_set = build_interpbench_training_label_graph(
        task,
        device=device,
    )
    builder = CircuitGraphBuilder()
    graph_data = builder.build(patch_model, ground_truth_edges=gt_edge_set)
    expected_raw_graph = (
        raw_graph
        if isinstance(raw_graph, RawGraphArtifact)
        else coerce_raw_graph_artifact(raw_graph)
    )
    rebuilt_raw_graph_payload = build_autocircuit_raw_graph_payload(
        patch_model=patch_model,
        graph_data=graph_data,
    )
    _validate_rebuilt_raw_graph_matches_cached(
        case_id=case_id,
        expected_raw_graph=expected_raw_graph,
        rebuilt_raw_graph_payload=rebuilt_raw_graph_payload,
    )
    prompt_pool = build_interpbench_eval_prompt_pool(
        task,
        example_count=resolved_example_count,
        batch_size=batch_size,
        device=device,
    )
    extractor = AutoCircuitComponentFeatureExtractor(
        patch_model=patch_model,
        graph_data=graph_data,
    )
    return materialize_prompt_pool_payload(
        prompt_pool,
        pool=pool,
        extractor=extractor,
        raw_graph_payload=expected_raw_graph,
        require_complete_component_roles=True,
    )


def materialize_behavior_pool_payload(
    behavior_pool: InterpBenchBehaviorPool,
    *,
    pool: FeatureBankPool,
) -> dict[str, Tensor]:
    print(
        "  [feature-bank] pool="
        f"{pool.value} examples={int(behavior_pool.clean_inputs.shape[0])}",
        flush=True,
    )
    return {
        "clean_inputs": _to_cpu_tensor(behavior_pool.clean_inputs),
        "corrupt_inputs": _to_cpu_tensor(behavior_pool.corrupt_inputs),
        "baseline_outputs": _to_cpu_tensor(behavior_pool.baseline_outputs),
    }


def _write_tensor_payload(
    path: os.PathLike[str] | str, payload: Mapping[str, Tensor]
) -> None:
    atomic_torch_save(path, dict(payload))


def materialize_interpbench_case_feature_bank(
    case_id: str,
    *,
    layout: FeatureBankLayout,
    batch_size: int,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    device: str = "cpu",
    feature_version: str = INTERPBENCH_RAW_FEATURE_VERSION,
) -> FeatureBankCaseManifest:
    feature_version = canonicalize_feature_version(feature_version)
    started_at = time.perf_counter()
    print(
        f"[feature-bank] loading interpbench case {case_id} on device={device}",
        flush=True,
    )
    task = load_interpbench_task(case_id, device=device)
    patch_model, gt_edge_set = build_interpbench_training_label_graph(
        task,
        device=device,
    )
    builder = CircuitGraphBuilder()
    graph_data = builder.build(patch_model, ground_truth_edges=gt_edge_set)
    print(
        "[feature-bank] built graph "
        f"case={case_id} nodes={graph_data.num_nodes} edges={graph_data.num_edges}",
        flush=True,
    )
    pools = build_interpbench_example_pools(
        task,
        batch_size=batch_size,
        train_query_size=train_query_size,
        val_query_size=val_query_size,
        train_support_size=train_support_size,
        val_support_size=val_support_size,
        device=device,
    )
    metric_name = describe_interpbench_behavior_metric(
        pools.case_name,
        bool(pools.benchmark_case.is_categorical()),
    )
    extractor = AutoCircuitComponentFeatureExtractor(
        patch_model=patch_model,
        graph_data=graph_data,
    )

    case_dir = layout.case_dir("interpbench", case_id)
    case_dir.mkdir(parents=True, exist_ok=True)

    graph_path = layout.graph_path("interpbench", case_id)
    raw_graph_payload = build_autocircuit_raw_graph_payload(
        patch_model=patch_model,
        graph_data=graph_data,
    )
    atomic_torch_save(graph_path, raw_graph_payload)

    shard_payloads: list[tuple[FeatureBankPool, dict[str, Tensor]]] = [
        (
            FeatureBankPool.TRAIN_SUPPORT,
            materialize_prompt_pool_payload(
                pools.train_support,
                pool=FeatureBankPool.TRAIN_SUPPORT,
                extractor=extractor,
                raw_graph_payload=raw_graph_payload,
                require_complete_component_roles=True,
            ),
        ),
        (
            FeatureBankPool.TRAIN_QUERY,
            materialize_prompt_pool_payload(
                pools.train_query,
                pool=FeatureBankPool.TRAIN_QUERY,
                extractor=extractor,
                raw_graph_payload=raw_graph_payload,
                require_complete_component_roles=True,
            ),
        ),
        (
            FeatureBankPool.VAL_SUPPORT,
            materialize_prompt_pool_payload(
                pools.val_support,
                pool=FeatureBankPool.VAL_SUPPORT,
                extractor=extractor,
                raw_graph_payload=raw_graph_payload,
                require_complete_component_roles=True,
            ),
        ),
        (
            FeatureBankPool.VAL_QUERY,
            materialize_prompt_pool_payload(
                pools.val_query,
                pool=FeatureBankPool.VAL_QUERY,
                extractor=extractor,
                raw_graph_payload=raw_graph_payload,
                require_complete_component_roles=True,
            ),
        ),
        (
            FeatureBankPool.TRAIN_BEHAVIOR,
            materialize_behavior_pool_payload(
                pools.train_behavior,
                pool=FeatureBankPool.TRAIN_BEHAVIOR,
            ),
        ),
        (
            FeatureBankPool.VAL_BEHAVIOR,
            materialize_behavior_pool_payload(
                pools.val_behavior,
                pool=FeatureBankPool.VAL_BEHAVIOR,
            ),
        ),
    ]

    shards: list[FeatureBankShard] = []
    for pool, payload in shard_payloads:
        shard_path = layout.pool_path("interpbench", case_id, pool)
        print(
            f"[feature-bank] writing {pool.value} -> {shard_path}",
            flush=True,
        )
        _write_tensor_payload(shard_path, payload)
        example_count = next(iter(payload.values())).shape[0]
        shards.append(
            FeatureBankShard(
                pool=pool,
                relative_path=shard_path.name,
                example_count=int(example_count),
                tensors=tensor_specs_from_payload(payload),
            )
        )

    raw_graph_hash = raw_graph_artifact_hash(raw_graph_payload)
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id=case_id,
        feature_version=feature_version,
        graph=FeatureBankGraphSpec(
            relative_path=graph_path.name,
            num_nodes=int(graph_data.num_nodes),
            num_edges=int(graph_data.num_edges),
            graph_hash=raw_graph_hash,
        ),
        shards=tuple(shards),
        metadata={
            **default_feature_bank_metadata(
                dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
                gradient_family=FeatureGradientFamily.SINGLE_POINT,
                representation_kind=FeatureRepresentationKind.RAW_COMPONENT,
                position_axis_kind=FeaturePositionAxisKind.EXPLICIT_MASKED,
                input_boundary_kind=FeatureInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS,
            ),
            **INTERPBENCH_GROUND_TRUTH_METADATA,
            "case_name": pools.case_name,
            "metric_name": metric_name,
            "train_support_size": int(train_support_size),
            "train_query_size": int(train_query_size),
            "val_support_size": int(val_support_size),
            "val_query_size": int(val_query_size),
        },
    )
    write_feature_bank_manifest(layout, manifest)
    print(
        "[feature-bank] finished "
        f"interpbench/{case_id} in {time.perf_counter() - started_at:.1f}s",
        flush=True,
    )
    return manifest
