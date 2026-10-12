"""Select the training duration, the scores, and the sampling method by validation edge AUROC.

``PIPELINES`` lists the four combinations of raw or absolute scores with top-k or
backward greedy sampling from MIB.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.evaluation.official_mib_api import MIB_OFFICIAL_PERCENTAGES

PIPELINES = (
    ("identity", "top_k"),
    ("identity", "greedy"),
    ("absolute", "top_k"),
    ("absolute", "greedy"),
)


def pipeline_metric(transform: str, sampler: str) -> str:
    return f"{OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC}/{transform}/{sampler}"


_SPEC = {
    "schema_version": 2,
    "name": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    "purpose": "training_validation_model_selection_and_reporting",
    "edge_unit": "official_promoted_attention_head_edges",
    "score_semantics": "keep_logit",
    "fractions": list(MIB_OFFICIAL_PERCENTAGES),
    "rounding": "ceil_native_edge_count",
    "samplers": ["top_k", "greedy"],
    "score_transforms": ["identity", "absolute"],
    "qkv_promotion": "official_qkv_input_to_attention_head",
    "integration": "MIB_trapezoid_normalized_by_final_fpr_no_added_endpoints",
}
SAMPLED_STRUCTURAL_METRIC_SPEC = {
    **_SPEC,
    "evaluation_spec_sha256": hashlib.sha256(
        json.dumps(_SPEC, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest(),
}


def sampled_structural_metric_spec_is_compatible(value: object) -> bool:
    return isinstance(value, Mapping) and dict(value) == SAMPLED_STRUCTURAL_METRIC_SPEC


def evaluate_structural_pipelines(context, scores) -> dict[str, float]:
    """Return the edge AUROC of each combination in ``PIPELINES`` for one vector of edge scores."""
    from mi.evaluation.interpbench_mib_cmd_cpr import evaluate_mib_structural_curve

    metrics = {}
    for transform, sampler in PIPELINES:
        value = evaluate_mib_structural_curve(
            context, scores, sampler=sampler, score_transform=transform
        )["summary"]["trapezoidal_auroc"]
        if value is None or not math.isfinite(value):
            raise ValueError(
                f"Edge AUROC is undefined for scores {transform!r} and sampling method {sampler!r}."
            )
        metrics[pipeline_metric(transform, sampler)] = float(value)
    # The metric without a suffix reports raw scores with top-k sampling for one fold.
    # ``select_pipeline`` makes the final choice on metrics averaged over folds.
    metrics[OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC] = metrics[
        pipeline_metric(*PIPELINES[0])
    ]
    return metrics


def select_pipeline(metrics: Mapping[str, float]) -> tuple[str, str]:
    """Return the combination in ``PIPELINES`` with the highest AUROC in ``metrics``.

    Ties go to the earlier combination.
    """
    values = [metrics[pipeline_metric(*pipeline)] for pipeline in PIPELINES]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(
            "Expected four finite AUROCs, one for each combination of raw or absolute scores and sampling method."
        )
    return PIPELINES[max(range(len(PIPELINES)), key=values.__getitem__)]


def select_structural_step(
    rows: Sequence[tuple[int, Mapping[str, float]]],
    *,
    patience_evals: int,
    min_delta: float,
) -> tuple[int, float, dict[str, float]]:
    """Return the step, AUROC, and metrics of the best validation step under early stopping.

    At each step, the function takes the highest AUROC of the combinations in ``PIPELINES``.
    The search stops after ``patience_evals`` validation evaluations in a row without an improvement larger than
    ``min_delta``.
    Ties go to the earliest step.
    """
    if not rows or patience_evals < 1 or min_delta < 0:
        raise ValueError(
            "Expected at least one validation step, patience_evals >= 1, and min_delta >= 0."
        )
    candidates = []
    running_best, stale = -math.inf, 0
    previous_step = 0
    for step, metrics in rows:
        if step <= previous_step:
            raise ValueError(
                "Validation steps must be positive and strictly increasing."
            )
        previous_step = step
        pipeline = select_pipeline(metrics)
        value = float(metrics[pipeline_metric(*pipeline)])
        selected = dict(metrics)
        selected[OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC] = value
        candidates.append((step, value, selected))
        if value > running_best + min_delta:
            running_best, stale = value, 0
        else:
            stale += 1
        if stale >= patience_evals:
            break
    return min(candidates, key=lambda row: (-row[1], row[0]))
