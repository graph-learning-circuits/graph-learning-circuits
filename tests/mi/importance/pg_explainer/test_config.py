from __future__ import annotations

import pytest

from mi.importance.pg_explainer.config import (
    PG_DEFAULT_EPOCHS,
    PG_DEFAULT_LEARNING_RATE,
    PG_DEFAULT_SAMPLING_BIAS,
    PG_DEFAULT_TEMPERATURE,
    PG_ENTROPY_COEFFICIENTS,
    PG_SOURCE_SIZE_COEFFICIENTS,
    PGExplainerConfig,
    build_pgexplainer_grid,
    compute_reference_edge_count,
)


def test_reference_edge_count_uses_arithmetic_median():
    assert compute_reference_edge_count([3, 9, 5]) == 5.0
    assert compute_reference_edge_count([2, 4, 10, 20]) == 7.0


@pytest.mark.parametrize("edge_counts", [[], [0], [1, -2], [1, 2.0], [True, 3]])
def test_reference_edge_count_rejects_invalid_inventory(edge_counts):
    with pytest.raises(ValueError):
        compute_reference_edge_count(edge_counts)


def test_grid_is_deterministic_six_by_three_cartesian_product():
    reference_edge_count = 100.0
    grid = build_pgexplainer_grid(reference_edge_count)

    assert len(grid) == 18
    assert [point.config_index for point in grid] == list(range(18))
    assert [
        (point.source_size_coefficient, point.config.entropy_coefficient)
        for point in grid
    ] == [
        (size, entropy)
        for size in PG_SOURCE_SIZE_COEFFICIENTS
        for entropy in PG_ENTROPY_COEFFICIENTS
    ]
    for point in grid:
        assert point.reference_edge_count == reference_edge_count
        assert point.config.density_coefficient == pytest.approx(
            reference_edge_count * point.source_size_coefficient
        )
        assert point.config.epochs == PG_DEFAULT_EPOCHS
        assert point.config.learning_rate == PG_DEFAULT_LEARNING_RATE
        assert point.config.temperature == PG_DEFAULT_TEMPERATURE
        assert point.config.sampling_bias == PG_DEFAULT_SAMPLING_BIAS


def test_invalid_grid_reference_is_rejected():
    for value in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            build_pgexplainer_grid(value)


def test_config_rejects_non_finite_or_negative_coefficients():
    with pytest.raises(ValueError, match="density"):
        PGExplainerConfig(
            density_coefficient=float("nan"),
            entropy_coefficient=1.0,
        )
    with pytest.raises(ValueError, match="entropy"):
        PGExplainerConfig(
            density_coefficient=1.0,
            entropy_coefficient=-0.1,
        )
