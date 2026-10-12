"""Test the selection of the sampling method and training duration."""

import pytest

from mi.evaluation.structural_selection import (
    PIPELINES,
    SAMPLED_STRUCTURAL_METRIC_SPEC,
    pipeline_metric,
    sampled_structural_metric_spec_is_compatible,
    select_pipeline,
    select_structural_step,
)


def metrics(values):
    return {
        pipeline_metric(*pipeline): value
        for pipeline, value in zip(PIPELINES, values, strict=True)
    }


def test_global_pipeline_selection_does_not_average_local_winners():
    folds = [metrics((0.95, 0.7, 0.2, 0.1)), metrics((0.05, 0.7, 0.9, 0.1))]
    aggregate = {key: sum(fold[key] for fold in folds) / 2 for key in folds[0]}
    assert select_pipeline(aggregate) == ("identity", "greedy")
    assert aggregate[pipeline_metric(*select_pipeline(aggregate))] == 0.7


def test_duration_patience_uses_the_global_envelope_and_excludes_later_recovery():
    rows = [
        (100, metrics((0.8, 0.5, 0.4, 0.3))),
        (200, metrics((0.7, 0.9, 0.4, 0.3))),
        *[(step, metrics((0.7, 0.85, 0.4, 0.3))) for step in (300, 400, 500, 600, 700)],
        (800, metrics((0.99, 0.99, 0.99, 0.99))),
    ]
    step, value, chosen = select_structural_step(rows, patience_evals=5, min_delta=0)
    assert (step, value, select_pipeline(chosen)) == (200, 0.9, ("identity", "greedy"))


def test_pipeline_and_duration_ties_use_the_declared_order():
    rows = [(100, metrics((0.8,) * 4)), (200, metrics((0.8,) * 4))]
    step, _, chosen = select_structural_step(rows, patience_evals=5, min_delta=0)
    assert step == 100
    assert select_pipeline(chosen) == PIPELINES[0]


def test_sampled_metric_rejects_exhaustive_validation_artifacts():
    assert sampled_structural_metric_spec_is_compatible(SAMPLED_STRUCTURAL_METRIC_SPEC)
    assert not sampled_structural_metric_spec_is_compatible(
        {"schema_version": 1, "thresholds": "all_unique_scores"}
    )


def test_nonfinite_pipeline_scores_fail_closed():
    with pytest.raises(ValueError, match="finite"):
        select_pipeline(metrics((0.8, float("nan"), 0.7, 0.6)))
