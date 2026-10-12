"""Load PGExplainer checkpoints and recompute their edge scores."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose
from pathlib import Path

import torch
from torch import Tensor

from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchScoreVector,
    ordered_raw_edge_identities,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    validate_raw_graph_artifact,
)
from mi.importance.pg_explainer.adapter import CircuitPGExplainer
from mi.importance.pg_explainer.config import PGExplainerConfig


def replay_pg_edge_logits(
    checkpoint: Mapping[str, object], edge_features: Tensor
) -> Tensor:
    """Recompute the raw edge logits of a checkpoint and check them against its saved probabilities."""
    if edge_features.shape[0] != checkpoint["num_edges"]:
        raise ValueError(
            "PGExplainer checkpoint and edge features differ in edge count."
        )
    config = PGExplainerConfig(**checkpoint["config"])
    explainer = CircuitPGExplainer(
        epochs=config.epochs,
        density_coefficient=config.density_coefficient,
        lr=config.learning_rate,
        entropy_coefficient=config.entropy_coefficient,
        temperature=config.temperature,
        sampling_bias=config.sampling_bias,
    ).to(device=edge_features.device, dtype=edge_features.dtype)
    with torch.no_grad():
        explainer.edge_logits(edge_features)
        explainer.load_state_dict(checkpoint["explainer_state_dict"])
        explainer.mlp.eval()
        logits = explainer.edge_logits(edge_features).detach().cpu().float()
    saved_probabilities = checkpoint["edge_scores"].detach().cpu().float()
    if (
        logits.shape != saved_probabilities.shape
        or not bool(torch.isfinite(logits).all())
        or not torch.allclose(
            logits.sigmoid(), saved_probabilities, atol=1e-5, rtol=1e-5
        )
    ):
        raise ValueError(
            "PGExplainer checkpoint logits do not reproduce its saved probabilities."
        )
    return logits


def load_pg_fit_checkpoint(
    path: Path | str,
    *,
    plan: Mapping[str, object],
    study: str,
    case_id: str,
    config_index: int,
    seed: int,
    num_edges: int,
) -> tuple[dict[str, object], dict[str, object]]:
    """Load the checkpoint and result record of one fit and check them against the training plan."""
    from mi.importance.pg_explainer.artifacts import (
        PG_CHECKPOINT_SCHEMA_VERSION,
        PG_METHOD,
        load_pg_fit_result,
    )
    from mi.importance.pg_explainer.config import serialize_pgexplainer_grid_point
    from mi.importance.pg_explainer.study import (
        HPO_STUDY,
        PG_FINAL_SEEDS,
        PG_HPO_SEED,
        grid_point_from_plan,
        require_development_case,
        require_heldout_case,
    )
    from mi.utils.structural_splits import heldout_set_name

    if study == HPO_STUDY:
        case_id = require_development_case(plan, case_id)
        seeds = (PG_HPO_SEED,)
        if num_edges != plan["edge_counts"][case_id]:
            raise ValueError(
                "PGExplainer graph edge count differs from the training plan."
            )
    elif study == heldout_set_name():
        case_id = require_heldout_case(plan, case_id)
        seeds = PG_FINAL_SEEDS
    else:
        raise ValueError(f"Unsupported PGExplainer fit study {study!r}.")
    if isinstance(seed, bool) or seed not in seeds:
        raise ValueError(
            "PGExplainer training seed is not used in the requested study."
        )
    point = grid_point_from_plan(plan, config_index)
    path = Path(path)
    if path.name != f"config_{config_index:02d}_seed_{seed}.pt":
        raise ValueError(
            "PGExplainer checkpoint filename differs from the requested fit."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "schema_version": PG_CHECKPOINT_SCHEMA_VERSION,
        "method": PG_METHOD,
        "study": study,
        "case_id": case_id,
        "config_index": config_index,
        "training_seed": seed,
        "grid_point": serialize_pgexplainer_grid_point(point),
        "reference_edge_count": point.reference_edge_count,
        "source_size_coefficient": point.source_size_coefficient,
        "num_edges": num_edges,
    }
    if not isinstance(checkpoint, dict) or any(
        checkpoint.get(key) != value for key, value in expected.items()
    ):
        raise ValueError(
            "PGExplainer checkpoint does not match the requested fit in the training plan."
        )
    try:
        saved_config = PGExplainerConfig(**checkpoint["config"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "PGExplainer checkpoint has an invalid training configuration."
        ) from exc
    if saved_config != point.config:
        raise ValueError(
            "PGExplainer checkpoint training configuration differs from the plan."
        )
    steps = checkpoint.get("training_steps")
    if (
        not isinstance(steps, list)
        or any(not isinstance(step, Mapping) for step in steps)
        or [step.get("epoch") for step in steps] != list(range(point.config.epochs))
    ):
        raise ValueError("PGExplainer checkpoint does not record every training epoch.")
    probabilities = checkpoint.get("edge_scores")
    if (
        not isinstance(probabilities, Tensor)
        or probabilities.shape != (expected["num_edges"],)
        or not bool(torch.isfinite(probabilities).all())
        or bool(((probabilities < 0) | (probabilities > 1)).any())
    ):
        raise ValueError("PGExplainer checkpoint has invalid saved edge probabilities.")
    state = checkpoint.get("explainer_state_dict")
    if (
        not isinstance(state, Mapping)
        or not state
        or any(
            not isinstance(value, Tensor) or not bool(torch.isfinite(value).all())
            for value in state.values()
        )
    ):
        raise ValueError(
            "PGExplainer checkpoint has an empty or non-finite explainer state."
        )
    result = load_pg_fit_result(path.with_suffix(".json"))
    if (
        any(
            result.get(key) != value
            for key, value in expected.items()
            if key != "schema_version"
        )
        or result["checkpoint_filename"] != path.name
    ):
        raise ValueError(
            "PGExplainer fit result differs from its checkpoint or training plan."
        )
    if not isclose(
        float(result["mean_density"]),
        float(probabilities.double().mean().item()),
        rel_tol=1e-7,
        abs_tol=1e-7,
    ):
        raise ValueError(
            "PGExplainer fit density differs from the mean of its saved edge probabilities."
        )
    return checkpoint, result


def build_official_interpbench_score_vector(
    *,
    case_id: str,
    scores: Tensor,
    raw_graph: RawGraphArtifact,
) -> OfficialInterpBenchScoreVector:
    """Pair PGExplainer scores with the raw edge identifiers in graph order."""
    validate_raw_graph_artifact(raw_graph)
    resolved = scores.detach().to(device="cpu", dtype=torch.float64)
    if resolved.ndim != 1 or resolved.numel() != raw_graph.num_edges:
        raise ValueError("PGExplainer scores must contain one value per raw edge.")
    if not bool(torch.isfinite(resolved).all()):
        raise ValueError("PGExplainer scores must be finite.")
    return OfficialInterpBenchScoreVector(
        case_id=str(case_id),
        scores=resolved,
        ordered_edge_identities=ordered_raw_edge_identities(raw_graph),
    )
