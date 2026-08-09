"""Search spaces for the inductive line-graph experiment."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from numbers import Integral, Real
from typing import Any

from config.line_graph_log_study import load_log_study_manifest
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    default_modular_pipeline_selection,
    evaluate_modular_pipeline_selection,
    feature_alignment_uses_feature_attention,
)


LINE_GRAPH_HPO_PROFILES: tuple[str, ...] = ("smoke", "coarse", "full")
LINE_GRAPH_SUPPORTED_BACKENDS: tuple[str, ...] = (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
)
LINE_GRAPH_MAINTAINED_BACKENDS: tuple[str, ...] = (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
)
LINE_GRAPH_MAINTAINED_MODULAR_SELECTION = default_modular_pipeline_selection()
LINE_GRAPH_HPO_MODULAR_SELECTION = LINE_GRAPH_MAINTAINED_MODULAR_SELECTION.to_dict()
LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM = 16
LINE_GRAPH_FEATURE_ATTENTION_INPUT_DIM = 4 * LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT = 4
LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS = 1000
LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS = 50
LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS = 10
LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA = 0.0
LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE = 32768
LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS = 1
LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS = 8
LINE_GRAPH_COMPLETE_DAG_MAX_CONTEXT_EDGES_PER_BATCH = 1_000_000
LINE_GRAPH_COMPLETE_DAG_EVAL_CONTEXTS_PER_BATCH = 256
LINE_GRAPH_POST_HPO_N_SEEDS = 5
LINE_GRAPH_LOG_STUDY_MANIFEST = load_log_study_manifest()


def line_graph_log_projection_manifest(
    config: dict[str, Any],
) -> dict[str, object]:
    """Realize the canonical Candidate A projections for one LoG HPO row."""
    from mi.importance.training.line_graph_experiment import (
        candidate_a_projection_manifest_for_architecture,
    )

    return candidate_a_projection_manifest_for_architecture(
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
    )


def require_line_graph_maintained_grouped_cv_schedule(
    *,
    max_steps: object,
    eval_every_steps: object,
    patience_evals: object,
    early_stopping_min_delta: object,
    surface: str,
) -> None:
    """Fail closed unless maintained grouped-CV early stopping is well-defined."""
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


@dataclass(frozen=True)
class LineGraphHPOSelectionEntry:
    """One maintained modular-selection entry in the HPO launch catalog."""

    name: str
    modular_selection: ModularPipelineSelection

    @property
    def alignment_input_dim(self) -> int | None:
        return line_graph_hpo_alignment_input_dim(self.modular_selection)


def require_line_graph_hpo_modular_selection(
    selection: ModularPipelineSelection,
) -> None:
    """Fail closed outside active executable HPO selections."""
    compatibility = evaluate_modular_pipeline_selection(selection)
    if not compatibility.executable:
        reasons = "; ".join(compatibility.reasons) or "unknown incompatibility"
        raise ValueError(
            f"Modular pipeline selection {selection.to_dict()} is not executable "
            f"on the line-graph HPO runtime: {reasons}."
        )
    log_study_selection = any(
        arm.modular_selection == selection
        for arm in LINE_GRAPH_LOG_STUDY_MANIFEST.arms
    )
    if (
        selection not in _LINE_GRAPH_EXECUTABLE_HPO_SELECTION_KEY_SET
        and not log_study_selection
    ):
        raise ValueError(
            f"Modular pipeline selection {selection.to_dict()} is not part of "
            "the executable line-graph HPO catalog."
        )


def _require_maintained_hpo_modular_selection(
    selection: ModularPipelineSelection,
) -> None:
    """Fail closed outside active executable HPO selections."""
    require_line_graph_hpo_modular_selection(selection)


LINE_GRAPH_SHARED_GRIDS_BY_PROFILE: dict[str, dict[str, tuple[Any, ...]]] = {
    "smoke": {
        "learning_rate": (1e-3,),
        "weight_decay": (0.0,),
        "cases_per_step": (1,),
    },
    "coarse": {
        "learning_rate": (1e-4, 3e-4, 1e-3),
        "weight_decay": (0.0,),
        "cases_per_step": (1,),
    },
    "full": {
        "learning_rate": (1e-4, 3e-4, 1e-3),
        "weight_decay": (0.0, 1e-4),
        "cases_per_step": (1,),
    },
}


LINE_GRAPH_SHARED_GRID: dict[str, tuple[Any, ...]] = LINE_GRAPH_SHARED_GRIDS_BY_PROFILE["full"]


LINE_GRAPH_TRAINER_CONFIG_KEYS: tuple[str, ...] = (
    "learning_rate",
    "weight_decay",
    "cases_per_step",
)


LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE: dict[str, dict[str, dict[str, tuple[Any, ...]]]] = {
    "smoke": {
        GRAPH_LEARNING_DAGFORMER: {
            "top_k": (8,),
            "hidden_dim": (32,),
            "num_layers": (1,),
            "num_heads": (2,),
            "dropout": (0.1,),
            "use_bn": (True,),
            "use_gumbel": (True,),
            "max_context_edges_per_batch": (0,),
        },
        GRAPH_LEARNING_DIRGNN: {
            "top_k": (8,),
            "hidden_dim": (32,),
            "num_layers": (1,),
            "dropout": (0.1,),
            "max_contexts_per_batch": (1,),
        },
    },
    "coarse": {
        GRAPH_LEARNING_DAGFORMER: {
            "top_k": (4, 8, 16),
            "hidden_dim": (64,),
            "num_layers": (2,),
            "num_heads": (4,),
            "dropout": (0.1,),
            "use_bn": (True,),
            "use_gumbel": (True,),
            "max_context_edges_per_batch": (0,),
        },
        GRAPH_LEARNING_DIRGNN: {
            "top_k": (4, 8, 16),
            "hidden_dim": (64,),
            "num_layers": (2,),
            "dropout": (0.1,),
            "max_contexts_per_batch": (1,),
        },
    },
    "full": {
        GRAPH_LEARNING_DAGFORMER: {
            "top_k": (4, 8, 16),
            "hidden_dim": (64, 128),
            "num_layers": (2, 3),
            "num_heads": (4, 8),
            "dropout": (0.0, 0.1),
            "use_bn": (True,),
            "use_gumbel": (True,),
            "max_context_edges_per_batch": (0,),
        },
        GRAPH_LEARNING_DIRGNN: {
            "top_k": (4, 8, 16),
            "hidden_dim": (64, 128),
            # Widened for the SMPNN Pre-LN residual-scaling core, whose whole
            # point is deeper message passing without oversmoothing
            # (arXiv:2411.00835). Full profile only; smoke and coarse depth are
            # untouched.
            "num_layers": (2, 3, 4, 6),
            "dropout": (0.0, 0.1),
            "max_contexts_per_batch": (1,),
        },
    },
}


LINE_GRAPH_BACKEND_GRIDS: dict[str, dict[str, tuple[Any, ...]]] = LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"]


def default_line_graph_backends_csv(
    *,
    maintained_only: bool = True,
) -> str:
    """Return the default backend CSV for maintained or all-backend surfaces."""
    backends = (
        LINE_GRAPH_MAINTAINED_BACKENDS
        if maintained_only
        else LINE_GRAPH_SUPPORTED_BACKENDS
    )
    return ",".join(backends)


def validate_line_graph_backend(
    backend: str,
    *,
    surface: str,
    allow_disabled: bool = False,
) -> str:
    """Validate one backend name and optionally reject disabled maintained backends."""
    resolved = str(backend).strip()
    if resolved not in LINE_GRAPH_SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported line-graph backend {backend!r}. "
            f"Expected one of {LINE_GRAPH_SUPPORTED_BACKENDS}."
        )
    if not allow_disabled and resolved not in LINE_GRAPH_MAINTAINED_BACKENDS:
        raise ValueError(f"Backend {resolved!r} is not enabled on the {surface}.")
    return resolved


def parse_line_graph_backends(
    raw_backends: str | Sequence[str],
    *,
    surface: str,
    allow_disabled: bool = False,
) -> list[str]:
    """Parse, deduplicate, and validate one backend list."""
    items = (
        raw_backends.split(",")
        if isinstance(raw_backends, str)
        else list(raw_backends)
    )
    ordered: list[str] = []
    seen: set[str] = set()
    for item in items:
        resolved = str(item).strip()
        if not resolved or resolved in seen:
            continue
        validate_line_graph_backend(
            resolved,
            surface=surface,
            allow_disabled=allow_disabled,
        )
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


def line_graph_hpo_modular_selection_for_backend(
    selection: ModularPipelineSelection | None,
    *,
    backend: str,
) -> ModularPipelineSelection:
    """Return a backend-specific copy of one CLI modular selection."""

    resolved_backend = validate_line_graph_backend(
        backend,
        surface="line-graph HPO modular selection",
        allow_disabled=True,
    )
    resolved_selection = (
        default_modular_pipeline_selection() if selection is None else selection
    )
    if resolved_selection.graph_learning == resolved_backend:
        return resolved_selection
    return ModularPipelineSelection(
        feature_creation=resolved_selection.feature_creation,
        feature_alignment=resolved_selection.feature_alignment,
        graph_transformation=resolved_selection.graph_transformation,
        graph_learning=resolved_backend,
        graph_connectivity=resolved_selection.graph_connectivity,
    )


def resolve_line_graph_hpo_profile(search_profile: str) -> str:
    """Return a validated HPO profile name."""
    profile = str(search_profile).strip().lower()
    if profile not in LINE_GRAPH_HPO_PROFILES:
        raise ValueError(
            f"Unsupported line-graph HPO profile {search_profile!r}. "
            f"Expected one of {LINE_GRAPH_HPO_PROFILES}."
        )
    return profile


def line_graph_hpo_requires_complete_dag_memory_contract(
    modular_selection: ModularPipelineSelection | None = None,
) -> bool:
    """Return whether one HPO selection needs complete-DAG context chunking."""
    resolved_modular_selection = (
        default_modular_pipeline_selection()
        if modular_selection is None
        else modular_selection
    )
    _require_maintained_hpo_modular_selection(resolved_modular_selection)
    return (
        resolved_modular_selection.graph_learning == GRAPH_LEARNING_DAGFORMER
        and resolved_modular_selection.graph_connectivity
        == GRAPH_CONNECTIVITY_COMPLETE_DAG
    )


def merged_line_graph_hpo_grid(
    backend: str,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> dict[str, tuple[Any, ...]]:
    """Return the shared plus backend-specific search grid."""
    resolved_backend = validate_line_graph_backend(
        backend,
        surface="line-graph HPO configuration",
        allow_disabled=True,
    )
    profile = resolve_line_graph_hpo_profile(search_profile)
    backend_grids = LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE[profile]
    shared_grid = LINE_GRAPH_SHARED_GRIDS_BY_PROFILE[profile]
    if resolved_backend not in backend_grids:
        raise ValueError(f"Unsupported line-graph backend {backend!r}.")
    merged = {
        **shared_grid,
        **backend_grids[resolved_backend],
    }
    resolved_modular_selection = (
        line_graph_hpo_modular_selection_for_backend(
            default_modular_pipeline_selection(),
            backend=resolved_backend,
        )
        if modular_selection is None
        else modular_selection
    )
    _require_maintained_hpo_modular_selection(resolved_modular_selection)
    if resolved_modular_selection.graph_learning != resolved_backend:
        raise ValueError(
            "Line-graph HPO backend must match modular_selection.graph_learning; "
            f"backend={resolved_backend!r} "
            f"graph_learning={resolved_modular_selection.graph_learning!r}."
        )
    if line_graph_hpo_requires_complete_dag_memory_contract(
        resolved_modular_selection
    ):
        merged.update(
            {
                "dropout": (0.0,),
                "max_context_edges_per_batch": (
                    LINE_GRAPH_COMPLETE_DAG_MAX_CONTEXT_EDGES_PER_BATCH,
                ),
            }
        )
    if (
        profile == "smoke"
        and feature_alignment_uses_feature_attention(
            resolved_modular_selection.feature_alignment
        )
    ):
        merged.update(
            {
                "dropout": (0.0,),
            }
        )
    if (
        profile == "smoke"
        and feature_alignment_uses_feature_attention(
            resolved_modular_selection.feature_alignment
        )
        and resolved_modular_selection.feature_creation == FEATURE_CREATION_RAW
        and resolved_modular_selection.graph_transformation
        == GRAPH_TRANSFORMATION_HETEROGRAPH
    ):
        merged.update(
            {
                "hidden_dim": (32,),
                "num_layers": (1,),
                "num_heads": (2,),
            }
        )
    if (
        feature_alignment_uses_feature_attention(
            resolved_modular_selection.feature_alignment
        )
    ):
        merged.pop("top_k", None)
        resolved_alignment_input_dim = line_graph_hpo_alignment_input_dim(
            resolved_modular_selection
        )
        if resolved_alignment_input_dim is not None:
            merged["alignment_input_dim"] = (resolved_alignment_input_dim,)
        merged["feature_attention_role_dim"] = (
            LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
        )
        merged["feature_attention_num_layers"] = (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
        )
        merged["feature_attention_num_heads"] = (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
        )
    return merged


def count_line_graph_hpo_configs(
    backend: str,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> int:
    """Return the effective config count for one backend."""
    return len(
        enumerate_line_graph_hpo_configs(
            backend,
            search_profile=search_profile,
            modular_selection=modular_selection,
        )
    )


def _canonicalize_line_graph_hpo_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize one backend config before duplicate filtering."""
    return dict(config)


def line_graph_hpo_alignment_input_dim(
    modular_selection: ModularPipelineSelection | None = None,
) -> int | None:
    """Return the maintained graph-learner input width for one HPO surface."""
    resolved_modular_selection = (
        default_modular_pipeline_selection()
        if modular_selection is None
        else modular_selection
    )
    _require_maintained_hpo_modular_selection(resolved_modular_selection)
    if resolved_modular_selection.feature_alignment not in {
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    }:
        return None
    if feature_alignment_uses_feature_attention(
        resolved_modular_selection.feature_alignment
    ):
        if (
            resolved_modular_selection.feature_creation == FEATURE_CREATION_RAW
            and resolved_modular_selection.graph_transformation
            in {GRAPH_TRANSFORMATION_LINE_DIGRAPH, GRAPH_TRANSFORMATION_HETEROGRAPH}
        ):
            return 6 * LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
        return None
    return None


def line_graph_hpo_feature_attention_role_dim(
    modular_selection: ModularPipelineSelection | None = None,
) -> int | None:
    """Return the maintained per-role TabPFN feature-attention width."""
    resolved_modular_selection = (
        default_modular_pipeline_selection()
        if modular_selection is None
        else modular_selection
    )
    _require_maintained_hpo_modular_selection(resolved_modular_selection)
    if not feature_alignment_uses_feature_attention(
        resolved_modular_selection.feature_alignment
    ):
        return None
    return LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM


def _line_graph_feature_attention_hpo_entries(
    *,
    feature_alignment: str,
    graph_learning: str,
    name_prefix: str,
) -> tuple[LineGraphHPOSelectionEntry, ...]:
    return (
        LineGraphHPOSelectionEntry(
            name=f"{name_prefix}_raw_line_{graph_learning}",
            modular_selection=ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=feature_alignment,
                graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                graph_learning=graph_learning,
                graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
            ),
        ),
        LineGraphHPOSelectionEntry(
            name=f"{name_prefix}_raw_heterograph_{graph_learning}",
            modular_selection=ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=feature_alignment,
                graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
                graph_learning=graph_learning,
                graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
            ),
        ),
    )


_LINE_GRAPH_DAGFORMER_OBSERVED_HPO_SELECTION_ENTRIES: tuple[
    LineGraphHPOSelectionEntry,
    ...
] = _line_graph_feature_attention_hpo_entries(
    feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    graph_learning=GRAPH_LEARNING_DAGFORMER,
    name_prefix="feature_attention",
)

_LINE_GRAPH_DIRGNN_OBSERVED_HPO_SELECTION_ENTRIES: tuple[
    LineGraphHPOSelectionEntry,
    ...
] = _line_graph_feature_attention_hpo_entries(
    feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    graph_learning=GRAPH_LEARNING_DIRGNN,
    name_prefix="feature_attention",
)


def _selection_with_graph_connectivity(
    selection: ModularPipelineSelection,
    *,
    graph_connectivity: str,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=selection.feature_creation,
        feature_alignment=selection.feature_alignment,
        graph_transformation=selection.graph_transformation,
        graph_learning=selection.graph_learning,
        graph_connectivity=graph_connectivity,
    )


_LINE_GRAPH_DAGFORMER_MAINTAINED_HPO_SELECTION_ENTRIES: tuple[LineGraphHPOSelectionEntry, ...] = tuple(
    entry
    for observed_entry in _LINE_GRAPH_DAGFORMER_OBSERVED_HPO_SELECTION_ENTRIES
    for entry in (
        observed_entry,
        LineGraphHPOSelectionEntry(
            name=f"{observed_entry.name}_{GRAPH_CONNECTIVITY_NO_EDGES}",
            modular_selection=_selection_with_graph_connectivity(
                observed_entry.modular_selection,
                graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
            ),
        ),
        LineGraphHPOSelectionEntry(
            name=f"{observed_entry.name}_{GRAPH_CONNECTIVITY_COMPLETE_DAG}",
            modular_selection=_selection_with_graph_connectivity(
                observed_entry.modular_selection,
                graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
            ),
        ),
    )
)

_LINE_GRAPH_DIRGNN_COMPONENT_MAINTAINED_HPO_SELECTION_ENTRIES: tuple[
    LineGraphHPOSelectionEntry,
    ...
] = tuple(
    entry
    for observed_entry in _LINE_GRAPH_DIRGNN_OBSERVED_HPO_SELECTION_ENTRIES
    for entry in (
        observed_entry,
        LineGraphHPOSelectionEntry(
            name=f"{observed_entry.name}_{GRAPH_CONNECTIVITY_NO_EDGES}",
            modular_selection=_selection_with_graph_connectivity(
                observed_entry.modular_selection,
                graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
            ),
        ),
    )
)


LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES: tuple[LineGraphHPOSelectionEntry, ...] = (
    *_LINE_GRAPH_DAGFORMER_MAINTAINED_HPO_SELECTION_ENTRIES,
    *_LINE_GRAPH_DIRGNN_COMPONENT_MAINTAINED_HPO_SELECTION_ENTRIES,
)
LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES: tuple[
    LineGraphHPOSelectionEntry,
    ...,
] = tuple(
    entry
    for entry in LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES
    if evaluate_modular_pipeline_selection(entry.modular_selection).executable
)
_LINE_GRAPH_EXECUTABLE_HPO_SELECTION_KEY_SET = frozenset(
    entry.modular_selection for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
)
LINE_GRAPH_HPO_SELECTION_SUBSETS: dict[str, tuple[str, ...]] = {}


def line_graph_hpo_selection_subset_names(subset_name: str) -> tuple[str, ...]:
    """Return the canonical maintained HPO selection names for one subset."""
    try:
        return LINE_GRAPH_HPO_SELECTION_SUBSETS[subset_name]
    except KeyError as exc:
        known = tuple(sorted(LINE_GRAPH_HPO_SELECTION_SUBSETS))
        raise ValueError(
            f"Unknown line-graph HPO selection subset {subset_name!r}. "
            f"Expected one of {known}."
        ) from exc


def line_graph_hpo_selection_subset_entries(
    subset_name: str,
) -> tuple[LineGraphHPOSelectionEntry, ...]:
    """Resolve one named subset from the maintained HPO catalog."""
    names = line_graph_hpo_selection_subset_names(subset_name)
    entries_by_name: dict[str, LineGraphHPOSelectionEntry] = {}
    duplicate_names: set[str] = set()
    for entry in LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES:
        if entry.name in entries_by_name:
            duplicate_names.add(entry.name)
        entries_by_name[entry.name] = entry
    if duplicate_names:
        raise ValueError(
            "Maintained HPO catalog contains duplicate selection names: "
            f"{tuple(sorted(duplicate_names))}."
        )
    missing = tuple(name for name in names if name not in entries_by_name)
    if missing:
        raise ValueError(
            f"Selection subset {subset_name!r} references non-maintained "
            f"selection names: {missing}."
        )
    return tuple(entries_by_name[name] for name in names)


def enumerate_line_graph_hpo_configs(
    backend: str,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> list[dict[str, Any]]:
    """Return the deterministic effective search grid for one backend."""
    resolved_backend = validate_line_graph_backend(
        backend,
        surface="line-graph HPO configuration",
        allow_disabled=True,
    )
    merged = merged_line_graph_hpo_grid(
        resolved_backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    keys = tuple(sorted(merged))
    values = [tuple(merged[key]) for key in keys]
    resolved_modular_selection = line_graph_hpo_modular_selection_for_backend(
        modular_selection,
        backend=resolved_backend,
    )
    resolved_alignment_input_dim = line_graph_hpo_alignment_input_dim(
        resolved_modular_selection
    )
    configs: list[dict[str, Any]] = []
    seen_signatures: set[tuple[tuple[str, Any], ...]] = set()
    for combo in product(*values):
        config = _canonicalize_line_graph_hpo_config(
            dict(zip(keys, combo, strict=False))
        )
        config["backend"] = resolved_backend
        if feature_alignment_uses_feature_attention(
            resolved_modular_selection.feature_alignment
        ):
            config.pop("top_k", None)
            if resolved_alignment_input_dim is not None:
                config["alignment_input_dim"] = resolved_alignment_input_dim
        signature = tuple(sorted(config.items()))
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        configs.append(config)
    return configs


def get_line_graph_hpo_config(
    backend: str,
    config_idx: int,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> dict[str, Any]:
    """Return one deterministic config by index."""
    configs = enumerate_line_graph_hpo_configs(
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    if config_idx < 0 or config_idx >= len(configs):
        raise IndexError(
            f"Config index {config_idx} out of range for backend {backend!r} "
            f"(n_configs={len(configs)})."
        )
    return dict(configs[config_idx])


def enumerate_line_graph_log_hpo_configs(
    arm_name: str,
) -> list[dict[str, Any]]:
    """Enumerate one canonical LoG arm without changing generic HPO behavior."""
    arm = LINE_GRAPH_LOG_STUDY_MANIFEST.arm(arm_name)
    grid = LINE_GRAPH_LOG_STUDY_MANIFEST.primary_grid(arm.grid)
    keys = tuple(sorted(grid))
    alignment_input_dim = line_graph_hpo_alignment_input_dim(arm.modular_selection)
    operator_config = {
        **LINE_GRAPH_LOG_STUDY_MANIFEST.hpo_config(arm),
        **LINE_GRAPH_LOG_STUDY_MANIFEST.operator_contract(arm).get(
            "fixed_runtime_config", {}
        ),
    }
    arm_binding = LINE_GRAPH_LOG_STUDY_MANIFEST.arm_binding(arm)
    configs: list[dict[str, Any]] = []
    for values in product(*(grid[key] for key in keys)):
        config = _canonicalize_line_graph_hpo_config(
            dict(zip(keys, values, strict=True))
        )
        config.update(
            {
                "backend": arm.grid,
                "cases_per_step": 1,
                **operator_config,
                "log_study_manifest_sha256": (
                    LINE_GRAPH_LOG_STUDY_MANIFEST.file_sha256
                ),
                "log_study_arm_name": arm.name,
                "log_study_arm_sha256": arm.row_sha256,
                "log_study_operator_contract_sha256": arm_binding[
                    "operator_contract_sha256"
                ],
            }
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
        if arm.grid == GRAPH_LEARNING_DAGFORMER:
            config["max_context_edges_per_batch"] = (
                LINE_GRAPH_COMPLETE_DAG_MAX_CONTEXT_EDGES_PER_BATCH
                if arm.modular_selection.graph_connectivity
                == GRAPH_CONNECTIVITY_COMPLETE_DAG
                else 0
            )
            config["complete_dag_eval_contexts_per_batch"] = (
                LINE_GRAPH_COMPLETE_DAG_EVAL_CONTEXTS_PER_BATCH
                if arm.modular_selection.graph_connectivity
                == GRAPH_CONNECTIVITY_COMPLETE_DAG
                else 0
            )
            if arm.operator == "dagformer_candidate_a":
                projection = line_graph_log_projection_manifest(config)
                config["log_study_projection_manifest_sha256"] = projection[
                    "manifest_sha256"
                ]
        else:
            config["max_contexts_per_batch"] = 1
        configs.append(config)
    if len(configs) != LINE_GRAPH_LOG_STUDY_MANIFEST.rows_per_arm:
        raise ValueError(
            f"Canonical LoG arm {arm.name!r} must enumerate exactly 96 rows."
        )
    return configs


def split_line_graph_hpo_config(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split one HPO config into backend and trainer sub-configs."""
    trainer_config = {
        key: config[key]
        for key in LINE_GRAPH_TRAINER_CONFIG_KEYS
        if key in config
    }
    backend_config = {
        key: value
        for key, value in config.items()
        if key not in LINE_GRAPH_TRAINER_CONFIG_KEYS and key != "backend"
    }
    return backend_config, trainer_config


__all__ = [
    "LINE_GRAPH_BACKEND_GRIDS",
    "LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE",
    "LINE_GRAPH_HPO_PROFILES",
    "LINE_GRAPH_HPO_MODULAR_SELECTION",
    "LINE_GRAPH_HPO_SELECTION_SUBSETS",
    "LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES",
    "LINE_GRAPH_LOG_STUDY_MANIFEST",
    "LINE_GRAPH_MAINTAINED_BACKENDS",
    "LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES",
    "LINE_GRAPH_SUPPORTED_BACKENDS",
    "LINE_GRAPH_FEATURE_ATTENTION_INPUT_DIM",
    "LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM",
    "LINE_GRAPH_COMPLETE_DAG_EVAL_CONTEXTS_PER_BATCH",
    "LINE_GRAPH_COMPLETE_DAG_MAX_CONTEXT_EDGES_PER_BATCH",
    "LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS",
    "LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS",
    "LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA",
    "LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS",
    "LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT",
    "LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE",
    "LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS",
    "LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS",
    "LINE_GRAPH_SHARED_GRID",
    "LINE_GRAPH_SHARED_GRIDS_BY_PROFILE",
    "LINE_GRAPH_TRAINER_CONFIG_KEYS",
    "LINE_GRAPH_MAINTAINED_MODULAR_SELECTION",
    "LineGraphHPOSelectionEntry",
    "count_line_graph_hpo_configs",
    "default_line_graph_backends_csv",
    "enumerate_line_graph_log_hpo_configs",
    "enumerate_line_graph_hpo_configs",
    "get_line_graph_hpo_config",
    "line_graph_hpo_alignment_input_dim",
    "line_graph_hpo_feature_attention_role_dim",
    "line_graph_hpo_requires_complete_dag_memory_contract",
    "line_graph_hpo_modular_selection_for_backend",
    "line_graph_hpo_selection_subset_entries",
    "line_graph_hpo_selection_subset_names",
    "merged_line_graph_hpo_grid",
    "parse_line_graph_backends",
    "require_line_graph_maintained_grouped_cv_schedule",
    "require_line_graph_hpo_modular_selection",
    "resolve_line_graph_hpo_profile",
    "split_line_graph_hpo_config",
    "validate_line_graph_backend",
]
