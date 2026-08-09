"""Offline raw feature-bank materialization for InterpBench cases."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
import time
from typing import Mapping

import torch
from torch import Tensor

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    INTERPBENCH_RAW_FEATURE_VERSION,
    LineGraphGradientFamily,
    LineGraphInputBoundaryKind,
    LineGraphPositionAxisKind,
    LineGraphRepresentationKind,
    atomic_torch_save,
    canonicalize_feature_version,
    default_line_graph_feature_metadata,
    tensor_specs_from_payload,
    write_feature_bank_manifest,
)
from mi.data.benchmark_statistics import write_graph_statistics_sidecar
from mi.data.interpbench import load_interpbench_task
from mi.data.interpbench_case_adapter import (
    InterpBenchBehaviorPool,
    InterpBenchPromptPool,
    build_interpbench_eval_prompt_pool,
    build_interpbench_example_pools,
)
from mi.data.interpbench_training_labels import (
    describe_interpbench_behavior_metric,
)
from mi.data.interpbench_training_labels import build_interpbench_training_label_graph
from mi.graphs import CircuitGraphBuilder
from mi.graphs.component_space_features import extract_component_features
from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload
from mi.graphs.edge_payload import (
    build_edge_shape_groups,
    build_grouped_edge_dynamic_payload,
    grouped_edge_payload_keys,
    load_grouped_edge_dynamic_payload,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
)
from mi.utils.memory_profile import log_tensor_mapping, profile_mark, profiled_stage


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
        raise TypeError(f"Prompt-pool batch for {pool.value} exposes non-tensor indices.")
    resolved = indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if int(resolved.numel()) != int(batch_size):
        raise ValueError(
            f"Prompt-pool batch for {pool.value} exposes {int(resolved.numel())} indices, "
            f"expected batch size {int(batch_size)}."
        )
    if int(resolved.numel()) > 0:
        min_index = int(resolved.min().item())
        max_index = int(resolved.max().item())
        if min_index < 0 or max_index >= int(total_examples):
            raise ValueError(
                f"Prompt-pool batch for {pool.value} has indices outside [0, {int(total_examples)}): "
                f"min={min_index} max={max_index}."
            )
    if int(resolved.unique().numel()) != int(resolved.numel()):
        raise ValueError(f"Prompt-pool batch for {pool.value} contains duplicate indices.")
    return resolved


@dataclass(frozen=True)
class AutoCircuitComponentFeatureExtractor:
    """Extract per-batch component-space node tensors for one graph."""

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
    """Materialize one prompt pool into grouped raw edge-state tensors."""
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
        profile_target = getattr(extractor, "patch_model", extractor)
        profile_target = getattr(profile_target, "wrapped_model", profile_target)
        with profiled_stage(
            f"feature-bank {pool.value} batch={batch_idx}/{num_batches}",
            profile_target,
            fields={"total_examples": total_examples},
        ):
            with profiled_stage(
                f"feature-bank {pool.value} extract batch={batch_idx}/{num_batches}",
                profile_target,
            ):
                batch_features = extractor.extract_batch(batch)
            current_batch_size = int(batch_features.position_mask.shape[0])
            profile_mark(
                f"feature-bank {pool.value} extracted batch={batch_idx}/{num_batches}",
                batch_features.position_mask,
                batch_size=current_batch_size,
                write_offset=int(write_offset),
            )
            with profiled_stage(
                f"feature-bank {pool.value} grouped_payload batch={batch_idx}/{num_batches}",
                batch_features.position_mask,
                fields={"batch_size": current_batch_size},
            ):
                batch_payload = build_grouped_edge_dynamic_payload(raw_graph, batch_features)
            profile_mark(
                f"feature-bank {pool.value} grouped_payload ready batch={batch_idx}/{num_batches}",
                *batch_payload.values(),
                batch_size=current_batch_size,
                payload_keys=len(batch_payload),
            )
            with profiled_stage(
                f"feature-bank {pool.value} payload_copy batch={batch_idx}/{num_batches}",
                *batch_payload.values(),
                fields={
                    "batch_size": current_batch_size,
                    "payload_keys": len(batch_payload),
                    "total_examples": total_examples,
                    "write_offset": int(write_offset),
                },
            ):
                batch_indices = _batch_example_indices(
                    batch,
                    batch_size=current_batch_size,
                    total_examples=total_examples,
                    write_offset=int(write_offset),
                    pool=pool,
                )
                if bool(written_examples.index_select(0, batch_indices).any().item()):
                    raise ValueError(
                        f"Prompt-pool materialization for {pool.value} saw duplicate batch indices."
                    )
                written_examples.index_fill_(0, batch_indices, True)
                for key, value in batch_payload.items():
                    value_cpu = _to_cpu_tensor(value)
                    if _is_static_grouped_payload_key(key):
                        existing = payload.get(key)
                        if existing is None:
                            payload[key] = value_cpu.clone()
                        elif not torch.equal(existing, value_cpu):
                            raise ValueError(
                                f"Static grouped payload key {key!r} changed across batches for {pool.value}."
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
            "    [feature-bank] "
            f"{pool.value} batch={batch_idx}/{num_batches}",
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
            f"Prompt-pool materialization for {pool.value} wrote {write_offset} examples, "
            f"expected {total_examples}."
        )
    payload["clean_inputs"] = _to_cpu_tensor(prompt_pool.clean_inputs)
    payload["corrupt_inputs"] = _to_cpu_tensor(prompt_pool.corrupt_inputs)
    if require_complete_component_roles:
        _validate_complete_role_grouped_payload(raw_graph, payload, pool=pool)
    log_tensor_mapping(f"feature-bank {pool.value} payload", payload)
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
    """Fail closed when an InterpBench prompt payload does not match its manifest contract."""
    missing: list[str] = []
    for group in build_edge_shape_groups(raw_graph):
        keys = grouped_edge_payload_keys(group.group_index)
        for role in ("source_grad", "dest_clean", "dest_corrupt"):
            key = keys[role]
            if key not in payload:
                missing.append(key)
    if missing:
        raise ValueError(
            "Prompt-pool payload for "
            f"{pool.value} is missing complete-role grouped tensors: {missing}."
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
            "Prompt-pool payload for "
            f"{pool.value} did not load complete raw component roles for groups "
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
            "Rebuilt InterpBench graph for sampled eval materialization does not "
            f"match the cached raw graph for case {case_id!r}: "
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
    """Materialize the sampled support set evaluation conditions on.

    Training draws from fixed support pools, but validation and held-out
    evaluation sample theirs through the benchmark's own sampler, so a reported
    result reflects the benchmark's data distribution rather than a pool chosen
    once.
    """
    resolved_example_count = int(example_count)
    if resolved_example_count <= 0:
        raise ValueError(
            "Sampled InterpBench eval materialization requires a positive "
            f"example_count, got {example_count!r}."
        )
    if pool not in {
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.TEST_SUPPORT,
    }:
        raise ValueError(
            "Sampled InterpBench eval payload materialization is only defined for "
            f"validation/test support pools, got {pool.value!r}."
        )
    details = (
        f"case={case_id} pool={pool.value} examples={resolved_example_count} "
        f"batch_size={batch_size} device={device}"
    )
    with profiled_stage(f"interpbench sampled_eval load_task {details}"):
        task = load_interpbench_task(case_id, device=device)
    with profiled_stage(f"interpbench sampled_eval patchable_model {details}"):
        patch_model, gt_edge_set = build_interpbench_training_label_graph(
            task,
            device=device,
        )
    builder = CircuitGraphBuilder()
    with profiled_stage(
        f"interpbench sampled_eval graph {details}",
        patch_model,
    ):
        graph_data = builder.build(patch_model, ground_truth_edges=gt_edge_set)
    expected_raw_graph = (
        raw_graph
        if isinstance(raw_graph, RawGraphArtifact)
        else coerce_raw_graph_artifact(raw_graph)
    )
    with profiled_stage(
        f"interpbench sampled_eval graph_contract {details}",
        patch_model,
    ):
        rebuilt_raw_graph_payload = build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
        _validate_rebuilt_raw_graph_matches_cached(
            case_id=case_id,
            expected_raw_graph=expected_raw_graph,
            rebuilt_raw_graph_payload=rebuilt_raw_graph_payload,
        )
    with profiled_stage(
        f"interpbench sampled_eval prompt_pool {details}",
        patch_model,
    ):
        prompt_pool = build_interpbench_eval_prompt_pool(
            task,
            example_count=resolved_example_count,
            batch_size=batch_size,
            device=device,
        )
    profile_mark(
        "interpbench sampled_eval graph and prompt_pool ready",
        prompt_pool.clean_inputs,
        prompt_pool.corrupt_inputs,
        case_id=case_id,
        pool=pool.value,
        requested_examples=int(resolved_example_count),
        graph_nodes=int(graph_data.num_nodes),
        graph_edges=int(graph_data.num_edges),
        prompt_examples=int(prompt_pool.clean_inputs.shape[0]),
        prompt_batches=len(prompt_pool.prompt_dataloader),
    )
    extractor = AutoCircuitComponentFeatureExtractor(
        patch_model=patch_model,
        graph_data=graph_data,
    )
    with profiled_stage(
        f"interpbench sampled_eval materialize_payload {details}",
        prompt_pool.clean_inputs,
        prompt_pool.corrupt_inputs,
        fields={
            "graph_nodes": int(graph_data.num_nodes),
            "graph_edges": int(graph_data.num_edges),
            "requested_examples": int(resolved_example_count),
            "prompt_examples": int(prompt_pool.clean_inputs.shape[0]),
            "prompt_batches": len(prompt_pool.prompt_dataloader),
        },
    ):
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


def _write_tensor_payload(path: os.PathLike[str] | str, payload: Mapping[str, Tensor]) -> None:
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
    with profiled_stage(f"interpbench feature-bank build_patchable_model case={case_id}"):
        patch_model, gt_edge_set = build_interpbench_training_label_graph(
            task,
            device=device,
        )
    builder = CircuitGraphBuilder()
    with profiled_stage(f"interpbench feature-bank build_graph case={case_id}", patch_model):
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
    with profiled_stage(
        f"interpbench feature-bank build_raw_graph_payload case={case_id}",
        patch_model,
    ):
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
            **default_line_graph_feature_metadata(
                dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
                gradient_family=LineGraphGradientFamily.SINGLE_POINT,
                representation_kind=LineGraphRepresentationKind.RAW_COMPONENT,
                position_axis_kind=LineGraphPositionAxisKind.EXPLICIT_MASKED,
                input_boundary_kind=LineGraphInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS,
            ),
            "case_name": pools.case_name,
            "metric_name": metric_name,
            "train_support_size": int(train_support_size),
            "train_query_size": int(train_query_size),
            "val_support_size": int(val_support_size),
            "val_query_size": int(val_query_size),
        },
    )
    write_graph_statistics_sidecar(
        layout,
        manifest,
        raw_graph_payload,
        raw_graph_hash=raw_graph_hash,
    )
    write_feature_bank_manifest(layout, manifest)
    print(
        "[feature-bank] finished "
        f"interpbench/{case_id} in {time.perf_counter() - started_at:.1f}s",
        flush=True,
    )
    return manifest


__all__ = [
    "AutoCircuitComponentFeatureExtractor",
    "build_autocircuit_raw_graph_payload",
    "materialize_behavior_pool_payload",
    "materialize_interpbench_eval_payload",
    "materialize_interpbench_case_feature_bank",
    "materialize_prompt_pool_payload",
]
