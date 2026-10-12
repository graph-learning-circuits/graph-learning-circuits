"""Training settings and hyperparameter grid for PGExplainer."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from statistics import median
from typing import Final

PG_SOURCE_SIZE_COEFFICIENTS: Final[tuple[float, ...]] = (
    0.01,
    0.05,
    0.1,
    0.5,
    1.0,
    5.0,
)
PG_ENTROPY_COEFFICIENTS: Final[tuple[float, ...]] = (0.1, 1.0, 5.0)
PG_DEFAULT_EPOCHS: Final = 30
PG_DEFAULT_LEARNING_RATE: Final = 0.003
PG_DEFAULT_TEMPERATURE: Final = (5.0, 2.0)
PG_DEFAULT_SAMPLING_BIAS: Final = 0.01


@dataclass(frozen=True)
class PGExplainerConfig:
    """Training settings for PGExplainer."""

    density_coefficient: float
    entropy_coefficient: float
    epochs: int = PG_DEFAULT_EPOCHS
    learning_rate: float = PG_DEFAULT_LEARNING_RATE
    temperature: tuple[float, float] = PG_DEFAULT_TEMPERATURE
    sampling_bias: float = PG_DEFAULT_SAMPLING_BIAS

    def __post_init__(self) -> None:
        object.__setattr__(self, "density_coefficient", float(self.density_coefficient))
        object.__setattr__(self, "entropy_coefficient", float(self.entropy_coefficient))
        object.__setattr__(self, "learning_rate", float(self.learning_rate))
        object.__setattr__(
            self,
            "temperature",
            tuple(float(value) for value in self.temperature),
        )
        object.__setattr__(self, "sampling_bias", float(self.sampling_bias))
        if not math.isfinite(self.density_coefficient) or self.density_coefficient < 0:
            raise ValueError("density_coefficient must be finite and non-negative.")
        if not math.isfinite(self.entropy_coefficient) or self.entropy_coefficient < 0:
            raise ValueError("entropy_coefficient must be finite and non-negative.")
        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or self.epochs <= 0
        ):
            raise ValueError("epochs must be positive.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if len(self.temperature) != 2 or any(
            not math.isfinite(value) or value <= 0 for value in self.temperature
        ):
            raise ValueError("temperature must contain two finite positive values.")
        if not math.isfinite(self.sampling_bias) or not 0 <= self.sampling_bias < 0.5:
            raise ValueError("sampling_bias must satisfy 0 <= bias < 0.5.")


@dataclass(frozen=True)
class PGExplainerGridPoint:
    """One hyperparameter setting of the PGExplainer grid.

    ``source_size_coefficient`` applies to the sum of the edge mask, and
    ``config.density_coefficient`` applies to its mean.
    """

    config_index: int
    reference_edge_count: float
    source_size_coefficient: float
    config: PGExplainerConfig


def serialize_pgexplainer_grid_point(
    point: PGExplainerGridPoint,
) -> dict[str, object]:
    """Return one hyperparameter setting as a JSON-serializable dictionary."""
    return {
        "config_index": int(point.config_index),
        "reference_edge_count": float(point.reference_edge_count),
        "source_size_coefficient": float(point.source_size_coefficient),
        "config": {
            **asdict(point.config),
            "temperature": list(point.config.temperature),
        },
    }


def compute_reference_edge_count(edge_counts: Iterable[int]) -> float:
    """Return the median number of edges over the cases.

    For an even number of cases, the median is the mean of the two middle counts,
    so it need not be an integer.
    """
    counts = tuple(edge_counts)
    if not counts:
        raise ValueError("edge_counts must not be empty.")
    if any(
        isinstance(count, bool) or not isinstance(count, int) or count <= 0
        for count in counts
    ):
        raise ValueError("edge_counts must contain positive integers.")
    return float(median(counts))


def build_pgexplainer_grid(
    reference_edge_count: float,
) -> tuple[PGExplainerGridPoint, ...]:
    """Return the 18 hyperparameter settings from six size and three entropy coefficients.

    The size coefficients apply to the sum of the edge mask.
    The function multiplies them by the reference edge count because the size penalty
    of ``CircuitPGExplainer`` uses the mean of the edge mask.
    Both penalties agree on a graph with the reference number of edges.
    """
    if not math.isfinite(reference_edge_count) or reference_edge_count <= 0:
        raise ValueError("reference_edge_count must be finite and positive.")

    points: list[PGExplainerGridPoint] = []
    for source_size in PG_SOURCE_SIZE_COEFFICIENTS:
        for entropy in PG_ENTROPY_COEFFICIENTS:
            density_coefficient = float(reference_edge_count * source_size)
            points.append(
                PGExplainerGridPoint(
                    config_index=len(points),
                    reference_edge_count=float(reference_edge_count),
                    source_size_coefficient=source_size,
                    config=PGExplainerConfig(
                        density_coefficient=density_coefficient,
                        entropy_coefficient=entropy,
                    ),
                )
            )
    return tuple(points)
