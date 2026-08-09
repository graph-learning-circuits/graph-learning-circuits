"""InterpBench data and differentiable masking for target-local PGExplainer.

The optimizer population follows the pinned InterpBench Subnetwork Probing
runner: request 1,200 clean and corrupt examples with seeds 42 and 43, then use
the first 1,000 paired rows, or the whole returned finite population when
fewer examples exist, for optimization.
The scorer never consumes the ground-truth edge mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from auto_circuit.prune import src_ablations
from auto_circuit.types import AblationType
from auto_circuit.utils.graph_utils import patch_mode
from auto_circuit.utils.patchable_model import PatchableModel

from mi.data.interpbench import load_interpbench_task
from mi.data.interpbench_case_adapter import (
    InterpBenchPromptPool,
    build_interpbench_eval_prompt_pool,
    subset_interpbench_prompt_pool,
)
from mi.data.interpbench_training_labels import (
    build_interpbench_training_label_graph,
)
from mi.graphs.from_auto_circuit import (
    CircuitGraphBuilder,
    CircuitGraphData,
    edge_labels_to_prune_scores,
)
from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    validate_raw_graph_artifact,
)
from mi.importance.pg_explainer.training import PGTrainingBatch


INTERPBENCH_PG_REQUESTED_EXAMPLES = 1_200
INTERPBENCH_PG_OPTIMIZER_EXAMPLES = 1_000
INTERPBENCH_PG_CLEAN_SEED = 42
INTERPBENCH_PG_CORRUPT_SEED = 43


@dataclass(frozen=True)
class InterpBenchPGCase:
    """One live target case prepared for target-local PG optimization."""

    case_id: str
    patch_model: PatchableModel
    graph_data: CircuitGraphData
    raw_graph: RawGraphArtifact
    optimizer_pool: InterpBenchPromptPool
    requested_example_count: int
    returned_example_count: int
    optimizer_example_count: int


def load_interpbench_pg_case(
    case_id: str,
    *,
    device: str = "cuda:0",
    batch_size: int = 32,
    requested_example_count: int = INTERPBENCH_PG_REQUESTED_EXAMPLES,
    optimizer_example_count: int = INTERPBENCH_PG_OPTIMIZER_EXAMPLES,
) -> InterpBenchPGCase:
    """Load one canonical graph and the official-SP-compatible optimizer pool."""
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive.")
    requested = int(requested_example_count)
    optimizer_count = int(optimizer_example_count)
    if requested <= optimizer_count or optimizer_count <= 0:
        raise ValueError(
            "requested_example_count must exceed positive optimizer_example_count."
        )

    task = load_interpbench_task(str(case_id), device=device)
    patch_model, ground_truth_edges = build_interpbench_training_label_graph(
        task,
        device=device,
    )
    patch_model.eval()
    for parameter in patch_model.parameters():
        parameter.requires_grad_(False)

    graph_data = CircuitGraphBuilder().build(
        patch_model,
        ground_truth_edges=ground_truth_edges,
    )
    raw_graph = coerce_raw_graph_artifact(
        build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
    )
    validate_raw_graph_artifact(raw_graph)
    if int(graph_data.num_edges) != raw_graph.num_edges:
        raise ValueError("Live graph and canonical raw graph disagree on edge count.")

    sampled_pool = build_interpbench_eval_prompt_pool(
        task,
        example_count=requested,
        batch_size=int(batch_size),
        clean_seed=INTERPBENCH_PG_CLEAN_SEED,
        corrupt_seed=INTERPBENCH_PG_CORRUPT_SEED,
        device=device,
    )
    returned = min(
        int(sampled_pool.clean_inputs.shape[0]),
        int(sampled_pool.corrupt_inputs.shape[0]),
    )
    selected_count = min(optimizer_count, returned)
    optimizer_pool = subset_interpbench_prompt_pool(
        sampled_pool,
        example_indices=tuple(range(selected_count)),
        batch_size=int(batch_size),
    )
    return InterpBenchPGCase(
        case_id=str(case_id),
        patch_model=patch_model,
        graph_data=graph_data,
        raw_graph=raw_graph,
        optimizer_pool=optimizer_pool,
        requested_example_count=requested,
        returned_example_count=returned,
        optimizer_example_count=selected_count,
    )


def build_edge_features(
    graph_data: CircuitGraphData,
    *,
    device: str | torch.device | None = None,
) -> Tensor:
    """Return the fixed operator-sketch feature for every candidate edge."""
    edge_attr = graph_data.data.edge_attr
    if edge_attr is None:
        raise ValueError("graph_data has no edge_attr to use as edge features.")
    features = edge_attr.detach().to(dtype=torch.float32)
    if device is not None:
        features = features.to(device=device)
    if features.ndim != 2 or features.shape[0] != int(graph_data.num_edges):
        raise ValueError(
            "edge_attr must have shape [E, D] in canonical graph order; "
            f"got {tuple(features.shape)} for E={graph_data.num_edges}."
        )
    if features.shape[1] == 0 or not bool(torch.isfinite(features).all()):
        raise ValueError("edge_attr must contain finite non-empty edge features.")
    return features


def _resolve_mask_parameter_names(
    patch_model: PatchableModel,
) -> dict[str, str]:
    """Map each patched destination module to its full parameter name."""
    full_names = tuple(
        name
        for name, _ in patch_model.named_parameters()
        if name.endswith("patch_mask")
    )
    mapping: dict[str, str] = {}
    for destination in patch_model.dests:
        module_name = destination.module_name
        if module_name not in patch_model.patch_masks:
            continue
        matches = [
            name
            for name in full_names
            if name.endswith(f"{module_name}.patch_mask")
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Expected exactly one patch-mask parameter for "
                f"{module_name!r}, got {matches}."
            )
        mapping[module_name] = matches[0]
    if not mapping:
        raise RuntimeError("PatchableModel exposes no patch-mask parameters.")
    return mapping


def _flatten_output_logits(logits: Tensor, *, output_slice: Any) -> Tensor:
    """Flatten the model-selected output rows to the PG ``[N, V]`` contract."""
    selected = logits[output_slice]
    if selected.ndim == 2:
        flattened = selected
    elif selected.ndim == 3:
        flattened = selected.reshape(-1, selected.shape[-1])
    else:
        raise ValueError(
            "PatchableModel output slice must produce [B, V] or [B, P, V], "
            f"got {tuple(selected.shape)}."
        )
    if flattened.shape[0] == 0 or flattened.shape[1] == 0:
        raise ValueError(
            "PatchableModel output slice produced no valid prediction rows."
        )
    if not bool(torch.isfinite(flattened).all()):
        raise FloatingPointError("PatchableModel output logits are non-finite.")
    return flattened


def _build_training_batch(
    *,
    patch_model: PatchableModel,
    graph_data: CircuitGraphData,
    prompt_batch: Any,
    mask_parameter_names: dict[str, str],
    ablation_type: AblationType,
) -> PGTrainingBatch:
    clean_tokens = prompt_batch.clean
    corrupt_tokens = prompt_batch.corrupt
    with torch.no_grad():
        patch_source_outputs = src_ablations(
            patch_model,
            corrupt_tokens,
            ablation_type,
        )
        clean_logits = _flatten_output_logits(
            patch_model(clean_tokens),
            output_slice=patch_model.out_slice,
        ).detach()

    def masked_forward(keep_mask: Tensor) -> Tensor:
        if keep_mask.ndim != 1 or keep_mask.numel() != int(graph_data.num_edges):
            raise ValueError(
                "keep_mask must contain one value per canonical edge; "
                f"got {tuple(keep_mask.shape)} for E={graph_data.num_edges}."
            )
        if keep_mask.device != clean_tokens.device:
            raise ValueError(
                "keep_mask and target inputs must be on the same device."
            )
        ablation_mask = 1.0 - keep_mask
        prune_scores = edge_labels_to_prune_scores(
            patch_model,
            graph_data,
            ablation_mask,
        )
        overrides = {
            mask_parameter_names[module_name]: mask
            for module_name, mask in prune_scores.items()
        }
        if set(overrides) != set(mask_parameter_names.values()):
            missing = sorted(set(mask_parameter_names.values()) - set(overrides))
            extra = sorted(set(overrides) - set(mask_parameter_names.values()))
            raise RuntimeError(
                "Canonical edge mask did not cover every patch-mask parameter; "
                f"missing={missing}, extra={extra}."
            )
        with patch_mode(patch_model, patch_source_outputs):
            logits = torch.func.functional_call(
                patch_model,
                overrides,
                (clean_tokens,),
            )
        return _flatten_output_logits(
            logits,
            output_slice=patch_model.out_slice,
        )

    return PGTrainingBatch(
        masked_forward=masked_forward,
        clean_logits=clean_logits,
    )


def build_pg_training_batches(
    case: InterpBenchPGCase,
    *,
    ablation_type: AblationType = AblationType.RESAMPLE,
) -> tuple[PGTrainingBatch, ...]:
    """Cache corrupt activations and clean targets for all optimizer microbatches."""
    mask_parameter_names = _resolve_mask_parameter_names(case.patch_model)
    batches = tuple(
        _build_training_batch(
            patch_model=case.patch_model,
            graph_data=case.graph_data,
            prompt_batch=prompt_batch,
            mask_parameter_names=mask_parameter_names,
            ablation_type=ablation_type,
        )
        for prompt_batch in case.optimizer_pool.prompt_dataloader
    )
    if not batches:
        raise ValueError("The InterpBench optimizer pool produced no batches.")
    num_rows = sum(int(batch.clean_logits.shape[0]) for batch in batches)
    if num_rows < case.optimizer_example_count:
        raise ValueError(
            "The flattened optimizer population unexpectedly contains fewer "
            "output rows than input examples."
        )
    return batches


__all__ = [
    "INTERPBENCH_PG_CLEAN_SEED",
    "INTERPBENCH_PG_CORRUPT_SEED",
    "INTERPBENCH_PG_OPTIMIZER_EXAMPLES",
    "INTERPBENCH_PG_REQUESTED_EXAMPLES",
    "InterpBenchPGCase",
    "build_edge_features",
    "build_pg_training_batches",
    "load_interpbench_pg_case",
]
