"""Development and official evaluation boundaries for PGExplainer scores."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import torch
from torch import Tensor

from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchScoreVector,
    ordered_raw_edge_identities,
)
from mi.file_io import sha256_file
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    raw_graph_artifact_hash,
    validate_raw_graph_artifact,
)
from mi.importance.pg_explainer.config import PGExplainerGridPoint
from mi.importance.training.internal_edge_metrics import auroc


def evaluate_development_scores(
    scores: Tensor,
    raw_graph: RawGraphArtifact,
) -> tuple[float, float]:
    """Return development structural AUROC and expected mask density.

    These are not InterpBench numbers: the 50-case development inventory
    includes AdditionalTracrBench cases that upstream InterpBench does not
    contain, so the two are computed over different case sets.
    """
    validate_raw_graph_artifact(raw_graph)
    labels = raw_graph.ground_truth_mask
    if labels is None:
        raise ValueError("Development structural AUROC requires ground-truth edges.")
    resolved = scores.detach().to(device="cpu", dtype=torch.float64)
    if resolved.ndim != 1 or resolved.numel() != raw_graph.num_edges:
        raise ValueError("Development scores must contain one value per raw edge.")
    if not bool(torch.isfinite(resolved).all()):
        raise ValueError("Development scores must be finite.")
    binary_labels = labels.detach().to(device="cpu", dtype=torch.float64)
    if binary_labels.shape != resolved.shape or not bool(
        ((binary_labels == 0) | (binary_labels == 1)).all()
    ):
        raise ValueError("Development ground-truth mask must be complete and binary.")
    return float(auroc(resolved, binary_labels)), float(resolved.mean().item())


def pg_prediction_provenance(
    *,
    checkpoint_path: str,
    source_commit: str,
    grid_point: PGExplainerGridPoint,
    training_seed: int,
    optimizer_example_count: int,
    returned_example_count: int,
) -> dict[str, object]:
    """Describe one fitted target-local scorer for the official score vector."""
    checkpoint_sha256 = sha256_file(checkpoint_path)
    return {
        "procedure_id": "pgexplainer/target_local",
        "checkpoint_schema_version": "1",
        "checkpoint_sha256": checkpoint_sha256,
        "training_seed": int(training_seed),
        "source_commit": str(source_commit),
        "config_index": int(grid_point.config_index),
        "reference_edge_count": float(grid_point.reference_edge_count),
        "source_size_coefficient": float(grid_point.source_size_coefficient),
        "density_coefficient": float(grid_point.config.density_coefficient),
        "entropy_coefficient": float(grid_point.config.entropy_coefficient),
        "learning_rate": float(grid_point.config.learning_rate),
        "epochs": int(grid_point.config.epochs),
        "temperature": list(grid_point.config.temperature),
        "sampling_bias": float(grid_point.config.sampling_bias),
        "feature_representation": "autocircuit_static_operator_sketch",
        "optimizer_population": "official_sp_first_1000_of_requested_1200",
        "optimizer_example_count": int(optimizer_example_count),
        "returned_example_count": int(returned_example_count),
    }


def build_official_interpbench_score_vector(
    *,
    case_id: str,
    scores: Tensor,
    raw_graph: RawGraphArtifact,
    prediction_provenance: Mapping[str, object],
) -> OfficialInterpBenchScoreVector:
    """Bind a complete PG score vector to the exact official edge universe."""
    validate_raw_graph_artifact(raw_graph)
    resolved = scores.detach().to(device="cpu", dtype=torch.float64)
    if resolved.ndim != 1 or resolved.numel() != raw_graph.num_edges:
        raise ValueError("Official PG scores must contain one value per raw edge.")
    if not bool(torch.isfinite(resolved).all()):
        raise ValueError("Official PG scores must be finite.")
    return OfficialInterpBenchScoreVector(
        case_id=str(case_id),
        scores=resolved,
        ordered_edge_identities=ordered_raw_edge_identities(raw_graph),
        expected_raw_graph_hash=raw_graph_artifact_hash(raw_graph),
        expected_structure_hash=raw_graph_artifact_hash(
            replace(raw_graph, ground_truth_mask=None)
        ),
        prediction_provenance=dict(prediction_provenance),
    )


__all__ = [
    "build_official_interpbench_score_vector",
    "evaluate_development_scores",
    "pg_prediction_provenance",
]
