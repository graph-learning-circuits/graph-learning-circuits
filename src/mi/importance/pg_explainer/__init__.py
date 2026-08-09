"""PGExplainer, fitted separately per target case.

Unlike the graph learners elsewhere in this package, nothing here transfers
between cases: each fit sees one case and explains only that case.
"""

from mi.importance.pg_explainer.adapter import (
    CircuitLossMetrics,
    CircuitPGExplainer,
    KeepMaskFaithfulness,
    MaskedForward,
    WeightedKeepMaskFaithfulness,
    prediction_preservation_loss,
)
from mi.importance.pg_explainer.config import (
    PG_DEFAULT_EPOCHS,
    PG_DEFAULT_LEARNING_RATE,
    PG_DEFAULT_SAMPLING_BIAS,
    PG_DEFAULT_TEMPERATURE,
    PG_ENTROPY_COEFFICIENTS,
    PG_SOURCE_SIZE_COEFFICIENTS,
    PGExplainerConfig,
    PGExplainerGridPoint,
    build_pgexplainer_grid,
    compute_reference_edge_count,
)
from mi.importance.pg_explainer.selection import (
    FoldRecipeSelection,
    GroupedRecipeSelection,
    evaluate_grouped_recipe_selection,
    group_weighted_mean,
)
from mi.importance.pg_explainer.training import (
    PGTrainingBatch,
    PGTrainingStep,
    TargetLocalPGFit,
    fit_target_local_pgexplainer,
)

__all__ = [
    "CircuitLossMetrics",
    "CircuitPGExplainer",
    "FoldRecipeSelection",
    "GroupedRecipeSelection",
    "KeepMaskFaithfulness",
    "MaskedForward",
    "PG_DEFAULT_EPOCHS",
    "PG_DEFAULT_LEARNING_RATE",
    "PG_DEFAULT_SAMPLING_BIAS",
    "PG_DEFAULT_TEMPERATURE",
    "PG_ENTROPY_COEFFICIENTS",
    "PG_SOURCE_SIZE_COEFFICIENTS",
    "PGExplainerConfig",
    "PGExplainerGridPoint",
    "PGTrainingBatch",
    "PGTrainingStep",
    "TargetLocalPGFit",
    "WeightedKeepMaskFaithfulness",
    "build_pgexplainer_grid",
    "compute_reference_edge_count",
    "evaluate_grouped_recipe_selection",
    "fit_target_local_pgexplainer",
    "group_weighted_mean",
    "prediction_preservation_loss",
]
