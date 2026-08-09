"""Task-local raw feature-bank materialization for MIB."""

from __future__ import annotations

import time
from typing import Any

import torch

from auto_circuit.utils.graph_utils import patchable_model

from mi.data.benchmark_statistics import write_graph_statistics_sidecar
from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    LineGraphGradientFamily,
    LineGraphInputBoundaryKind,
    LineGraphPositionAxisKind,
    LineGraphRepresentationKind,
    MIB_RAW_FEATURE_VERSION,
    atomic_torch_save,
    default_line_graph_feature_metadata,
    tensor_specs_from_payload,
    write_feature_bank_manifest,
)
from mi.data.interpbench_feature_bank import (
    AutoCircuitComponentFeatureExtractor,
    materialize_prompt_pool_payload,
)
from mi.data.mib import load_mib_task
from mi.data.mib_case_adapter import build_mib_localization_context
from mi.data.mib_localization_identity import (
    MIB_LOCALIZATION_IDENTITY_METADATA_FIELD,
    build_mib_localization_identity,
)
from mi.data.mib_protocol import (
    MIB_LOCALIZATION_CONTEXT_BUDGET,
    MIB_LOCALIZATION_SPLIT,
)
from mi.graphs import CircuitGraphBuilder
from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash
from mi.utils.memory_profile import (
    log_model_device_bytes,
    log_visible_cuda_memory,
    profiled_stage,
)


def _mib_ground_truth_mask(task: Any, graph_data: Any) -> torch.Tensor | None:
    """Map the official reference graph onto cached edge order."""
    if not bool(getattr(task, "has_ground_truth", False)):
        return None
    graph = getattr(task, "gt_graph", None)
    if graph is None:
        raise ValueError(f"MIB task {task.task_id!r} has no reference graph.")
    reference_edges = {
        str(name)
        for name, edge in getattr(graph, "edges", {}).items()
        if bool(getattr(edge, "in_graph", False))
    }
    if not reference_edges:
        raise ValueError(f"MIB task {task.task_id!r} has an empty reference graph.")

    from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name

    edge_to_idx = getattr(graph_data, "edge_to_idx", None)
    if edge_to_idx is None:
        raise ValueError("Cached MIB graph has no edge_to_idx mapping.")
    mask = torch.zeros(int(graph_data.num_edges), dtype=torch.float32)
    matched: set[str] = set()
    for edge, index in edge_to_idx.items():
        name = autocircuit_edge_to_mib_name(edge)
        if name in reference_edges:
            mask[int(index)] = 1.0
            matched.add(name)
    missing = reference_edges - matched
    if missing:
        raise ValueError(
            f"MIB reference graph has {len(missing)} edges absent from the cached graph; "
            f"examples={sorted(missing)[:5]}."
        )
    return mask


def _ground_truth_metadata(
    task: Any,
    mask: torch.Tensor | None,
) -> dict[str, str]:
    if not bool(getattr(task, "has_ground_truth", False)):
        return {
            "ground_truth_provenance": "none_behavior_only",
            "ground_truth_format": "none",
            "ground_truth_reference": "",
            "ground_truth_evaluation": "cmd_cpr",
        }
    if mask is None:
        raise ValueError(f"MIB task {task.task_id!r} did not produce a reference mask.")
    return {
        "ground_truth_provenance": "mib_hf_interpbench_graph_json",
        "ground_truth_format": "autocircuit_edge_mask_mapped_from_mib_eap_graph",
        "ground_truth_reference": "hf://mib-bench/interpbench/interpbench_graph.json",
        "ground_truth_evaluation": "mib_auroc",
    }


def materialize_mib_task_feature_bank(
    task_id: str,
    *,
    layout: FeatureBankLayout,
    batch_size: int,
    device: str = "cpu",
    n_devices: int = 1,
    require_complete_component_roles: bool = False,
) -> FeatureBankCaseManifest:
    """Materialize one MIB task's localization context without overwriting data."""
    case_dir = layout.case_dir("mib", task_id)
    if case_dir.exists() and any(case_dir.iterdir()):
        raise FileExistsError(
            f"MIB feature-bank directory already contains data: {case_dir}"
        )
    started_at = time.perf_counter()
    print(
        f"[feature-bank] loading MIB task {task_id} on device={device} n_devices={n_devices}",
        flush=True,
    )
    with profiled_stage(f"mib feature-bank load_task task={task_id}", device):
        task = load_mib_task(task_id, device=device, n_devices=n_devices)
    model = task.model
    if model is None:
        raise ValueError(f"Failed to load the MIB model for {task_id!r}.")
    log_model_device_bytes(f"mib feature-bank loaded model task={task_id}", task_model=model)
    log_visible_cuda_memory(f"mib feature-bank after load_task task={task_id}")

    with profiled_stage(f"mib localization context task={task_id}", model):
        context = build_mib_localization_context(
            task,
            batch_size=batch_size,
            device=device,
        )
    with profiled_stage(f"mib feature-bank graph task={task_id}", model):
        patch_model = patchable_model(
            model,
            factorized=True,
            separate_qkv=True,
            device=torch.device(device),
        )
        graph_data = CircuitGraphBuilder().build(patch_model)
        ground_truth_mask = _mib_ground_truth_mask(task, graph_data)
        if ground_truth_mask is not None and getattr(graph_data, "data", None) is not None:
            graph_data.data.y = ground_truth_mask
        raw_graph_payload = build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
        if ground_truth_mask is not None:
            raw_graph_payload = dict(raw_graph_payload)
            raw_graph_payload["ground_truth_mask"] = ground_truth_mask.detach().cpu()

    extractor = AutoCircuitComponentFeatureExtractor(
        patch_model=patch_model,
        graph_data=graph_data,
    )
    with profiled_stage(f"mib feature-bank features task={task_id}", patch_model):
        pool_payload = materialize_prompt_pool_payload(
            context,
            pool=FeatureBankPool.TEST_SUPPORT,
            extractor=extractor,
            raw_graph_payload=raw_graph_payload,
            require_complete_component_roles=require_complete_component_roles,
        )

    dynamic_payload_format = (
        GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
        if require_complete_component_roles
        else GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT
    )
    graph_path = layout.graph_path("mib", task_id)
    pool_path = layout.pool_path("mib", task_id, FeatureBankPool.TEST_SUPPORT)
    graph_hash = raw_graph_artifact_hash(raw_graph_payload)
    graph_spec = FeatureBankGraphSpec(
        relative_path=graph_path.name,
        num_nodes=int(graph_data.num_nodes),
        num_edges=int(graph_data.num_edges),
        graph_hash=graph_hash,
    )
    example_count = int(next(iter(pool_payload.values())).shape[0])
    with profiled_stage(f"mib localization identity task={task_id}", model):
        localization_identity = build_mib_localization_identity(
            task,
            realized_count=example_count,
        )
    manifest = FeatureBankCaseManifest(
        benchmark="mib",
        case_id=task_id,
        feature_version=MIB_RAW_FEATURE_VERSION,
        graph=graph_spec,
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TEST_SUPPORT,
                relative_path=pool_path.name,
                example_count=example_count,
                tensors=tensor_specs_from_payload(pool_payload),
            ),
        ),
        metadata={
            **default_line_graph_feature_metadata(
                dynamic_payload_format=dynamic_payload_format,
                gradient_family=LineGraphGradientFamily.SINGLE_POINT,
                representation_kind=LineGraphRepresentationKind.RAW_COMPONENT,
                position_axis_kind=LineGraphPositionAxisKind.EXPLICIT_MASKED,
                input_boundary_kind=(
                    LineGraphInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS
                ),
            ),
            **_ground_truth_metadata(task, ground_truth_mask),
            "model_name": task.model_name,
            "task_name": task.task_name,
            "localization_split": MIB_LOCALIZATION_SPLIT,
            "localization_max_examples": MIB_LOCALIZATION_CONTEXT_BUDGET,
            "localization_examples": example_count,
            MIB_LOCALIZATION_IDENTITY_METADATA_FIELD: (
                localization_identity.to_metadata()
            ),
        },
    )

    atomic_torch_save(graph_path, raw_graph_payload)
    atomic_torch_save(pool_path, dict(pool_payload))
    write_graph_statistics_sidecar(
        layout,
        manifest,
        raw_graph_payload,
        raw_graph_hash=graph_hash,
    )
    write_feature_bank_manifest(layout, manifest)
    print(
        f"[feature-bank] finished mib/{task_id} in "
        f"{time.perf_counter() - started_at:.1f}s",
        flush=True,
    )
    return manifest


__all__ = ["materialize_mib_task_feature_bank"]
