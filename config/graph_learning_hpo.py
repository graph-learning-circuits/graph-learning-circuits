"""Hyperparameter grids and training constants for the GCL configurations."""

from __future__ import annotations

import math
from itertools import product
from numbers import Integral, Real
from typing import Any

from config.study import load_study_manifest
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    GRAPH_REPRESENTATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    default_modular_pipeline_selection,
    feature_alignment_uses_feature_attention,
    require_executable_modular_pipeline_selection,
)

LINE_GRAPH_SUPPORTED_BACKENDS: tuple[str, ...] = (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
)
LINE_GRAPH_MAINTAINED_BACKENDS: tuple[str, ...] = (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
)
LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM = 16
LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT = 4
LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS = 1000
LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS = 100
LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS = 5
LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA = 0.0
LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE = 32768
LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS = 1
LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS = 8
LINE_GRAPH_FULLY_CONNECTED_MAX_CONTEXT_EDGES_PER_BATCH = 1_000_000
LINE_GRAPH_FULLY_CONNECTED_EVAL_CONTEXTS_PER_BATCH = 256

DAGFORMER_USE_BN_BY_CONNECTIVITY: dict[str, bool] = {
    GRAPH_CONNECTIVITY_OBSERVED: True,
    GRAPH_CONNECTIVITY_NO_EDGES: True,
    GRAPH_CONNECTIVITY_FULLY_CONNECTED: True,
}


def dagformer_use_bn_for_connectivity(graph_connectivity: str) -> bool:
    """Return whether DAGformer uses batch normalization for a graph connectivity."""
    try:
        return DAGFORMER_USE_BN_BY_CONNECTIVITY[str(graph_connectivity)]
    except KeyError as exc:
        raise ValueError(
            f"Unknown DAGformer graph connectivity {graph_connectivity!r}."
        ) from exc


_FEATURE_ATTENTION_ROLE_SLOTS: dict[str, int] = {
    GRAPH_REPRESENTATION_LINE_DIGRAPH: 6,
    GRAPH_REPRESENTATION_COMPONENT_GRAPH: 6,
}
STUDY_MANIFEST = load_study_manifest()


def require_line_graph_maintained_grouped_cv_schedule(
    *,
    max_steps: object,
    eval_every_steps: object,
    patience_evals: object,
    early_stopping_min_delta: object,
    surface: str,
) -> None:
    """Check the early stopping settings for grouped cross-validation."""
    for name, value in (
        ("max_steps", max_steps),
        ("eval_every_steps", eval_every_steps),
        ("patience_evals", patience_evals),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{surface} requires {name} to be a positive integer.")
    if (
        isinstance(early_stopping_min_delta, bool)
        or not isinstance(early_stopping_min_delta, Real)
        or not math.isfinite(float(early_stopping_min_delta))
        or float(early_stopping_min_delta) < 0.0
    ):
        raise ValueError(
            f"{surface} requires finite, non-negative early_stopping_min_delta."
        )


def require_line_graph_hpo_modular_selection(
    selection: ModularPipelineSelection,
) -> None:
    """Raise ValueError if the options of the GCL configuration cannot run."""
    require_executable_modular_pipeline_selection(
        selection, surface="hyperparameter search"
    )


LINE_GRAPH_TRAINER_CONFIG_KEYS: tuple[str, ...] = (
    "learning_rate",
    "weight_decay",
    "cases_per_step",
    "training_qkv_targets",
)


def validate_line_graph_backend(
    backend: str,
    *,
    surface: str,
    allow_disabled: bool = False,
) -> str:
    """Return the backend name after checking that it is supported and enabled."""
    resolved = str(backend).strip()
    if resolved not in LINE_GRAPH_SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown graph learning backend {backend!r}. "
            f"Expected one of {LINE_GRAPH_SUPPORTED_BACKENDS}."
        )
    if not allow_disabled and resolved not in LINE_GRAPH_MAINTAINED_BACKENDS:
        raise ValueError(f"Backend {resolved!r} is not enabled on the {surface}.")
    return resolved


def resolve_line_graph_hpo_profile(search_profile: str) -> str:
    """Return ``"full"`` after checking that ``search_profile`` is ``"full"``."""
    if str(search_profile).strip().lower() != "full":
        raise ValueError(
            f"search_profile must be 'full', got {search_profile!r}. "
            "Use the manifest profile to select hyperparameter settings."
        )
    return "full"


def line_graph_hpo_alignment_input_dim(
    modular_selection: ModularPipelineSelection | None = None,
) -> int | None:
    """Return the graph learner input width for feature attention, or ``None``."""
    resolved_modular_selection = (
        default_modular_pipeline_selection()
        if modular_selection is None
        else modular_selection
    )
    require_line_graph_hpo_modular_selection(resolved_modular_selection)
    if (
        resolved_modular_selection.feature_alignment
        != FEATURE_ALIGNMENT_FEATURE_ATTENTION
    ):
        return None
    if feature_alignment_uses_feature_attention(
        resolved_modular_selection.feature_alignment
    ):
        if resolved_modular_selection.feature_creation == FEATURE_CREATION_RAW:
            # A component node has three roles, and the edge readout concatenates six.
            role_slots = _FEATURE_ATTENTION_ROLE_SLOTS.get(
                resolved_modular_selection.graph_representation
            )
            if role_slots is not None:
                return role_slots * LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
        return None
    return None


def enumerate_hpo_configs(
    arm_name: str,
) -> list[dict[str, Any]]:
    """Return every hyperparameter setting of one GCL configuration in index order."""
    arm = STUDY_MANIFEST.arm(arm_name)
    grid = STUDY_MANIFEST.primary_grid(arm.grid)
    keys = tuple(sorted(grid))
    alignment_input_dim = line_graph_hpo_alignment_input_dim(arm.modular_selection)
    operator_config = {
        **STUDY_MANIFEST.hpo_config(arm),
        **STUDY_MANIFEST.operator_contract(arm).get("fixed_runtime_config", {}),
    }
    configs: list[dict[str, Any]] = []
    for values in product(*(grid[key] for key in keys)):
        config = dict(zip(keys, values, strict=True))
        config.update(
            {
                "backend": arm.grid,
                "cases_per_step": 1,
                **operator_config,
                "study_arm_name": arm.name,
                "training_qkv_targets": arm.training_qkv_targets,
            }
        )
        if arm.grid == GRAPH_LEARNING_DAGFORMER:
            config["use_bn"] = dagformer_use_bn_for_connectivity(
                arm.modular_selection.graph_connectivity
            )
        if alignment_input_dim is not None:
            config["alignment_input_dim"] = alignment_input_dim
        if feature_alignment_uses_feature_attention(
            arm.modular_selection.feature_alignment
        ):
            config.update(
                {
                    "feature_attention_role_dim": (
                        LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
                    ),
                    "feature_attention_num_layers": (
                        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
                    ),
                    "feature_attention_num_heads": (
                        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
                    ),
                }
            )
        config["max_context_edges_per_batch"] = (
            LINE_GRAPH_FULLY_CONNECTED_MAX_CONTEXT_EDGES_PER_BATCH
            if arm.modular_selection.graph_connectivity
            == GRAPH_CONNECTIVITY_FULLY_CONNECTED
            else 0
        )
        if arm.grid == GRAPH_LEARNING_DAGFORMER:
            config["fully_connected_eval_contexts_per_batch"] = (
                LINE_GRAPH_FULLY_CONNECTED_EVAL_CONTEXTS_PER_BATCH
                if arm.modular_selection.graph_connectivity
                == GRAPH_CONNECTIVITY_FULLY_CONNECTED
                else 0
            )
        configs.append(config)
    expected = len(STUDY_MANIFEST.primary_configs(arm.grid))
    if len(configs) != expected:
        raise ValueError(
            f"Expected {expected} hyperparameter settings for GCL configuration "
            f"{arm.name!r}, got {len(configs)}."
        )
    return configs


def split_line_graph_hpo_config(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a hyperparameter setting into backend and trainer settings."""
    trainer_config = {
        key: config[key] for key in LINE_GRAPH_TRAINER_CONFIG_KEYS if key in config
    }
    backend_config = {
        key: value
        for key, value in config.items()
        if key not in LINE_GRAPH_TRAINER_CONFIG_KEYS and key != "backend"
    }
    return backend_config, trainer_config
