"""Build InterpBench ground-truth edge labels for training GCL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from auto_circuit.types import Edge
from auto_circuit.utils.patchable_model import PatchableModel

from mi.data.interpbench import InterpBenchTask
from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case
from mi.evaluation.official_interpbench_api import (
    OfficialInterpBenchStructuralApi,
    load_official_interpbench_structural_api,
)
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchPromotedEdgeTargets,
    build_official_interpbench_ground_truth_circuits,
    build_official_interpbench_patchable_model,
    build_official_interpbench_promoted_edge_groups_from_identities,
    build_official_interpbench_promoted_edge_targets,
)

INTERPBENCH_GROUND_TRUTH_METADATA = {
    "ground_truth_provenance": "official_interpbench_get_gt_circuit",
    "ground_truth_format": "official_promoted_labels_duplicated_to_raw_constituents",
    "ground_truth_reference": "circuits_benchmark.utils.iit._acdc_utils.get_gt_circuit",
    "ground_truth_evaluation": "interpbench_promoted_head_auroc",
    "officially_dropped_raw_edges": "excluded_from_supervision",
}


@dataclass(frozen=True)
class InterpBenchTrainingLabelContext:
    """The model, edges, and ground-truth labels of one case."""

    case: Any
    patch_model: PatchableModel
    ordered_edges: tuple[Edge, ...]
    full_circuit: Any
    gt_circuit: Any
    targets: OfficialInterpBenchPromotedEdgeTargets
    positive_edges: frozenset[Edge]


def _raw_identity(edge: Edge) -> tuple[str, int | None, str, int | None]:
    return (
        str(edge.src.module_name),
        None if edge.src.head_idx is None else int(edge.src.head_idx),
        str(edge.dest.module_name),
        None if edge.dest.head_idx is None else int(edge.dest.head_idx),
    )


def _ordered_patch_edges(patch_model: PatchableModel) -> tuple[Edge, ...]:
    return tuple(sorted(patch_model.edges, key=lambda edge: repr(_raw_identity(edge))))


def _require_official_case_interface(case: Any) -> Any:
    get_correspondence = getattr(case, "get_correspondence", None)
    get_ll_gt_circuit = getattr(case, "get_ll_gt_circuit", None)
    if not callable(get_correspondence) or not callable(get_ll_gt_circuit):
        raise TypeError(
            "Expected an InterpBench case with get_correspondence and "
            "get_ll_gt_circuit methods."
        )
    return get_correspondence(same_size=False)


def build_interpbench_training_label_context(
    task: InterpBenchTask,
    factorized: bool = True,
    separate_qkv: bool = True,
    device: str = "cpu",
    *,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> InterpBenchTrainingLabelContext:
    """Label the factorized edges of one case with the InterpBench ground truth.

    InterpBench's head-promotion rule merges the query, key, and value edges of a head.
    The function copies each merged label to the query, key, and value edges.
    Edges that InterpBench drops keep label zero and are excluded from training.
    """
    if factorized is not True or separate_qkv is not True:
        raise ValueError("Expected factorized=True and separate_qkv=True.")
    resolved_api = api or load_official_interpbench_structural_api()
    case = load_interpbench_benchmark_case(str(task.case_id), task=task)
    hl_ll_corr = _require_official_case_interface(case)
    patch_model = build_official_interpbench_patchable_model(
        ll_model=task.model,
        case=case,
        api=resolved_api,
        device=device,
    )
    full_circuit, gt_circuit = build_official_interpbench_ground_truth_circuits(
        case=case,
        ll_model=task.model,
        hl_ll_corr=hl_ll_corr,
        api=resolved_api,
    )
    ordered_edges = _ordered_patch_edges(patch_model)
    groups = build_official_interpbench_promoted_edge_groups_from_identities(
        tuple(_raw_identity(edge) for edge in ordered_edges),
        api=resolved_api,
    )
    targets = build_official_interpbench_promoted_edge_targets(
        groups,
        full_circuit=full_circuit,
        gt_circuit=gt_circuit,
        api=resolved_api,
    )
    positive_edges = frozenset(
        edge
        for edge, label in zip(ordered_edges, targets.raw_labels.tolist(), strict=True)
        if label == 1.0
    )
    return InterpBenchTrainingLabelContext(
        case=case,
        patch_model=patch_model,
        ordered_edges=ordered_edges,
        full_circuit=full_circuit,
        gt_circuit=gt_circuit,
        targets=targets,
        positive_edges=positive_edges,
    )


def build_interpbench_training_label_graph(
    task: InterpBenchTask,
    factorized: bool = True,
    separate_qkv: bool = True,
    device: str = "cpu",
    *,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> tuple[PatchableModel, set[Edge]]:
    """Return the factorized auto-circuit model and its set of ground-truth edges."""
    context = build_interpbench_training_label_context(
        task,
        factorized=factorized,
        separate_qkv=separate_qkv,
        device=device,
        api=api,
    )
    return context.patch_model, set(context.positive_edges)


def describe_interpbench_behavior_metric(case_name: str, is_categorical: bool) -> str:
    """Return the name of the output distance for the behavioral evaluation of a case."""
    if "ioi" in case_name.lower():
        return "ioi_kl"
    return "kl" if is_categorical else "l2"
