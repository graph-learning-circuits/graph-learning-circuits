"""Prepare InterpBench examples and masks for PGExplainer training.

``load_interpbench_pg_case`` samples 1,200 clean and corrupted examples with seeds
42 and 43, as InterpBench does for Subnetwork Probing.
PGExplainer trains on the first 1,000 example pairs, or on all pairs if fewer are returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from auto_circuit.types import AblationType
from auto_circuit.utils.patchable_model import PatchableModel
from torch import Tensor

from mi.data.interpbench import load_interpbench_task
from mi.data.interpbench_case_adapter import (
    InterpBenchPromptPool,
    build_interpbench_eval_prompt_pool,
    load_interpbench_benchmark_case,
    subset_interpbench_prompt_pool,
)
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchInMemoryEvaluationContext,
    build_official_interpbench_model_context,
)
from mi.graphs.from_auto_circuit import CircuitGraphData
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    validate_raw_graph_artifact,
)
from mi.importance.differentiable_masking import (
    build_differentiable_mask_batch,
)
from mi.importance.pg_explainer.training import PGTrainingBatch

INTERPBENCH_PG_REQUESTED_EXAMPLES = 1_200
INTERPBENCH_PG_OPTIMIZER_EXAMPLES = 1_000
INTERPBENCH_PG_CLEAN_SEED = 42
INTERPBENCH_PG_CORRUPT_SEED = 43


@dataclass(frozen=True)
class InterpBenchPGCase:
    """Case model, graph, and examples for PGExplainer training."""

    case_id: str
    patch_model: PatchableModel
    graph_data: CircuitGraphData
    raw_graph: RawGraphArtifact
    official_evaluation_context: OfficialInterpBenchInMemoryEvaluationContext
    optimizer_pool: InterpBenchPromptPool
    requested_example_count: int
    returned_example_count: int
    optimizer_example_count: int


def _build_interpbench_case_graph_context(
    case_id: str,
    *,
    task: Any,
    device: str,
) -> OfficialInterpBenchInMemoryEvaluationContext:
    """Build the graph of one case and its evaluation context without sampling examples."""
    resolved_case_id = str(case_id)
    benchmark_case = load_interpbench_benchmark_case(resolved_case_id, task=task)
    get_correspondence = getattr(benchmark_case, "get_correspondence", None)
    get_ll_gt_circuit = getattr(benchmark_case, "get_ll_gt_circuit", None)
    if not callable(get_correspondence) or not callable(get_ll_gt_circuit):
        raise TypeError(
            "PGExplainer requires an InterpBench case with get_correspondence() "
            "and get_ll_gt_circuit()."
        )
    context = build_official_interpbench_model_context(
        case=benchmark_case,
        ll_model=task.model,
        hl_ll_corr=get_correspondence(same_size=False),
        device=device,
    )
    validate_raw_graph_artifact(context.raw_graph)
    if int(context.graph_data.num_edges) != context.raw_graph.num_edges:
        raise ValueError(
            "The auto-circuit graph and the raw graph have different edge counts."
        )
    return context


def load_interpbench_case_graph_context(
    case_id: str,
    *,
    device: str = "cuda:0",
) -> OfficialInterpBenchInMemoryEvaluationContext:
    """Load a case model and build its graph without sampling examples."""
    return _build_interpbench_case_graph_context(
        case_id, task=load_interpbench_task(case_id, device=device), device=device
    )


def load_interpbench_pg_case(
    case_id: str,
    *,
    device: str = "cuda:0",
    batch_size: int = 32,
    requested_example_count: int = INTERPBENCH_PG_REQUESTED_EXAMPLES,
    optimizer_example_count: int = INTERPBENCH_PG_OPTIMIZER_EXAMPLES,
) -> InterpBenchPGCase:
    """Load the graph and the training examples of one case."""
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive.")
    requested = int(requested_example_count)
    optimizer_count = int(optimizer_example_count)
    if requested <= optimizer_count or optimizer_count <= 0:
        raise ValueError(
            "Expected 0 < optimizer_example_count < requested_example_count."
        )

    resolved_case_id = str(case_id)
    task = load_interpbench_task(resolved_case_id, device=device)
    official_context = _build_interpbench_case_graph_context(
        resolved_case_id, task=task, device=device
    )
    patch_model = official_context.patch_model
    patch_model.eval()
    for parameter in patch_model.parameters():
        parameter.requires_grad_(False)

    graph_data = official_context.graph_data
    raw_graph = official_context.raw_graph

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
        case_id=resolved_case_id,
        patch_model=patch_model,
        graph_data=graph_data,
        raw_graph=raw_graph,
        official_evaluation_context=official_context,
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
    """Return the operator sketch edge features of a graph as a float32 tensor."""
    edge_attr = graph_data.data.edge_attr
    if edge_attr is None:
        raise ValueError("graph_data has no edge_attr to use as edge features.")
    features = edge_attr.detach().to(dtype=torch.float32)
    if device is not None:
        features = features.to(device=device)
    if features.ndim != 2 or features.shape[0] != int(graph_data.num_edges):
        raise ValueError(
            "edge_attr must have shape [E, D], "
            f"got {tuple(features.shape)} for E={graph_data.num_edges}."
        )
    if features.shape[1] == 0 or not bool(torch.isfinite(features).all()):
        raise ValueError("edge_attr must contain finite non-empty edge features.")
    return features


def _build_training_batch(
    *,
    patch_model: PatchableModel,
    graph_data: CircuitGraphData,
    prompt_batch: Any,
    ablation_type: AblationType,
) -> PGTrainingBatch:
    return build_differentiable_mask_batch(
        patch_model=patch_model,
        graph_data=graph_data,
        clean_tokens=prompt_batch.clean,
        corrupt_tokens=prompt_batch.corrupt,
        ablation_type=ablation_type,
    )


def build_pg_training_batches(
    case: InterpBenchPGCase,
    *,
    ablation_type: AblationType = AblationType.RESAMPLE,
) -> tuple[PGTrainingBatch, ...]:
    """Compute the corrupted activations and clean logits for every training batch."""
    batches = tuple(
        _build_training_batch(
            patch_model=case.patch_model,
            graph_data=case.graph_data,
            prompt_batch=prompt_batch,
            ablation_type=ablation_type,
        )
        for prompt_batch in case.optimizer_pool.prompt_dataloader
    )
    if not batches:
        raise ValueError("The training examples produced no batches.")
    num_rows = sum(int(batch.clean_logits.shape[0]) for batch in batches)
    if num_rows < case.optimizer_example_count:
        raise ValueError(
            "The training batches contain fewer output rows than training examples."
        )
    return batches
