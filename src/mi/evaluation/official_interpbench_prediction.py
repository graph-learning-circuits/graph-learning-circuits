"""Predict edge scores with a trained graph learner for InterpBench evaluation."""

from __future__ import annotations

import torch

from mi.data.feature_bank_dataset import FeatureBankCaseStore, FeatureBankSplit
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchScoreVector,
    ordered_raw_edge_identities,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact
from mi.importance.training.graph_learner import (
    LineGraphBackendSetup,
    preflight_support_pool_contracts,
    require_line_graph_setup_launch_ready,
)


def predict_official_interpbench_score_vector(
    *,
    setup: LineGraphBackendSetup,
    store: FeatureBankCaseStore,
    device: str,
    eval_example_count: int,
    support_materialize_batch_size: int,
) -> tuple[RawGraphArtifact, OfficialInterpBenchScoreVector]:
    """Return the raw graph and the predicted score of each raw edge in graph order."""
    if device != "cuda:0":
        raise ValueError(
            "Prediction for InterpBench evaluation requires device cuda:0."
        )
    if store.manifest.benchmark != "interpbench":
        raise ValueError(
            "Prediction for InterpBench evaluation requires an InterpBench store."
        )
    require_line_graph_setup_launch_ready(setup)
    preflight_support_pool_contracts(
        {store.manifest.case_id: store},
        splits=(FeatureBankSplit.VAL,),
        interpbench_eval_example_count=eval_example_count,
        device=device,
    )
    episode = store.load_support_episode(
        FeatureBankSplit.VAL,
        alignment_spec=setup.feature_alignment_spec,
        device=device,
        graph_connectivity=setup.graph_connectivity,
        interpbench_eval_example_count=eval_example_count,
        support_materialize_batch_size=support_materialize_batch_size,
    )
    setup.model.to(device)
    setup.model.eval()
    with torch.no_grad():
        scores = (
            setup.predict_fn(
                setup.model,
                episode,
                support_reduce=setup.support_reduce,
            )
            .detach()
            .cpu()
        )
    raw_graph = store.load_raw_graph()
    if scores.ndim != 1 or scores.numel() != raw_graph.num_edges:
        raise ValueError(
            "The prediction must contain one score for every raw edge. "
            f"Got shape {tuple(scores.shape)}, expected ({raw_graph.num_edges},)."
        )
    if not torch.is_floating_point(scores) or not bool(torch.isfinite(scores).all()):
        raise ValueError("The prediction contains non-finite scores.")
    return raw_graph, OfficialInterpBenchScoreVector(
        case_id=store.manifest.case_id,
        scores=scores,
        ordered_edge_identities=ordered_raw_edge_identities(raw_graph),
    )
