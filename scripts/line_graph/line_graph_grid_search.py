"""Run one trial of the line-graph hyperparameter search, or aggregate a backend's grid."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import socket
import statistics
import sys
import time
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts.line_graph.feature_source import (
    FEATURE_SOURCE_RUNTIME,
    configure_runtime_feature_jax_platform_for_argv,
)

configure_runtime_feature_jax_platform_for_argv(
    sys.argv,
    default_feature_source=FEATURE_SOURCE_RUNTIME,
)

import numpy as np
import torch

from mi.file_io import atomic_write_json, sha256_file
from config.line_graph_hpo import (
    LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_MAINTAINED_BACKENDS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_LOG_STUDY_MANIFEST,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    count_line_graph_hpo_configs,
    default_line_graph_backends_csv,
    enumerate_line_graph_log_hpo_configs,
    enumerate_line_graph_hpo_configs,
    get_line_graph_hpo_config,
    line_graph_hpo_modular_selection_for_backend,
    line_graph_hpo_alignment_input_dim,
    parse_line_graph_backends,
    require_line_graph_maintained_grouped_cv_schedule,
    require_line_graph_hpo_modular_selection,
    resolve_line_graph_hpo_profile,
    split_line_graph_hpo_config,
    validate_line_graph_backend,
)
from config.line_graph_log_study import (
    LOG_HPO_PROFILE_NAMES,
    load_log_study_manifest,
    stable_json_sha256,
)
from mi.data.interpbench_program_analysis import (
    build_feature_bank_structural_program_split_manifest,
    build_staged_structural_program_split_manifest,
    default_structural_split_spec_path,
    load_structural_split_spec,
)
from mi.data.runtime_interpbench_feature_store import (
    select_runtime_interpbench_case_stores,
)
from mi.data.feature_bank import FeatureBankLayout
from mi.data.feature_bank import INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
from mi.data.line_graph_feature_bank import FeatureBankCaseStore, LineGraphSplit
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.graphs.connectivity_controls import (
    parse_persisted_graph_agnostic_flag,
    parse_persisted_graph_connectivity,
)
from mi.graphs.neuron_graph import (
    NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
    normalize_neuron_message_implementation,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_ALIGNMENT_TOP_K,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_CHOICES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    default_modular_pipeline_selection,
    evaluate_modular_pipeline_selection,
    feature_alignment_uses_feature_attention,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_modular_pipeline_selection,
    reject_persisted_svd_processing,
)
from mi.importance.training.dynamics_analysis import (
    render_hpo_dynamics_markdown,
    summarize_hpo_dynamics,
)
from mi.importance.training.line_graph_experiment import (
    CHECKPOINT_POLICY_CHOICES,
    CHECKPOINT_POLICY_NONE,
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    build_line_graph_backend,
    component_edge_pipeline_contract_matches_expected,
    configure_component_evaluation_context_edge_budget,
    create_line_graph_trainer,
    current_component_edge_pipeline_contract,
    line_graph_run_label,
    preflight_support_pool_contracts,
    prewarm_support_pool_caches,
    normalize_checkpoint_policy,
    resolve_support_pool_top_k,
    save_line_graph_run,
    select_case_stores,
    validate_store_metadata_compatibility,
)
from mi.importance.training.selection_metrics import (
    resolve_selection_metric_value,
    selection_metric_aliases,
    selection_metric_direction,
)
from mi.utils.run_tracking import (
    WandbConfig,
    build_run_tracker,
    default_run_provenance,
    parse_wandb_tags,
)
from mi.utils.memory_profile import profile_mark, profiled_stage
from mi.utils.paths import ensure_output_dir_allowed, get_data_dir
from mi.utils.progress import progress_stage
from scripts.line_graph.feature_source import (
    FEATURE_SOURCE_CHOICES,
    FEATURE_SOURCE_FEATURE_BANK,
    normalize_feature_source,
)
from scripts.line_graph.line_graph_eval_utils import (
    build_feature_bank_content_identity,
    build_runtime_interpbench_content_identity,
)
from scripts.line_graph.line_graph_hpo_utils import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
    SVD_RANK_SEMANTICS_SVD_RANK_K,
    SVD_RANK_SEMANTICS_TOP_K,
    require_grouped_structural_hpo_protocol as _require_grouped_structural_hpo_protocol,
    resolve_svd_rank_identity,
    resolve_svd_rank_semantics,
    validate_line_graph_hpo_selection_metadata,
    validate_line_graph_hpo_selection_row_config,
)
from scripts.line_graph.interpbench_case_selection import (
    default_staged_maintained_case_bank_and_structural_split,
    infer_interpbench_data_root,
    maintained_interpbench_structural_holdout_case_ids,
    resolve_maintained_interpbench_case_ids,
)
from scripts.line_graph.utils import (
    build_source_checkout_provenance,
    safe_method_name,
)
from scripts.summarize_profile_events import (
    annotate_profile_events_with_execution_phase,
    summarize_profile_events,
)


class MismatchedSuccessfulHPOResultError(ValueError):
    """Raised when an existing successful HPO result belongs to another contract."""


class SourceCheckoutMismatchError(ValueError):
    """Raised when the live worker checkout drifted from the frozen launch contract."""


@dataclass(frozen=True)
class LineGraphHPOCaseResolution:
    """Resolved maintained HPO case bank and grouped-CV split."""

    train_case_ids: list[str]
    val_case_ids: list[str]
    full_case_bank_ids: list[str]
    split_manifest: object | None = None


_ADDITIVE_FOLD_METRIC_KEYS = {
    "val_group_count",
    "val_case_count",
    "val_runtime_s",
    "val_support_load_s",
    "val_predict_s",
    "val_behavior_eval_s",
    "val_callback_build_s",
    "val_callbacks_built",
}

_MEAN_FROM_TOTAL_KEYS = {
    "val_support_load_mean_s": ("val_support_load_s", "val_case_count"),
    "val_predict_mean_s": ("val_predict_s", "val_case_count"),
    "val_behavior_eval_mean_s": ("val_behavior_eval_s", "val_case_count"),
    "val_callback_build_mean_s": ("val_callback_build_s", "val_case_count"),
}

_EVALUATION_CONTEXT_EDGE_BUDGET_PROVENANCE_KEYS = (
    "evaluation_max_context_edges_per_batch_requested",
    "evaluation_max_context_edges_per_batch_effective",
)


def _evaluation_context_edge_budget_provenance(
    payload: Mapping[str, object],
    *,
    surface: str,
) -> dict[str, int]:
    present = [
        key
        for key in _EVALUATION_CONTEXT_EDGE_BUDGET_PROVENANCE_KEYS
        if key in payload
    ]
    if not present:
        return {}
    if len(present) != len(_EVALUATION_CONTEXT_EDGE_BUDGET_PROVENANCE_KEYS):
        raise ValueError(f"{surface} has incomplete evaluation budget provenance.")
    resolved: dict[str, int] = {}
    for key in _EVALUATION_CONTEXT_EDGE_BUDGET_PROVENANCE_KEYS:
        value = payload[key]
        if type(value) is not int or value <= 0:
            raise ValueError(
                f"{surface} has invalid {key}={value!r}."
            )
        resolved[key] = value
    if (
        resolved["evaluation_max_context_edges_per_batch_requested"]
        != resolved["evaluation_max_context_edges_per_batch_effective"]
    ):
        raise ValueError(
            f"{surface} requested and effective evaluation budgets differ."
        )
    return resolved


def _try_finite_float(value: object) -> float | None:
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(resolved):
        return None
    return resolved


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_case_ids(raw_case_ids: str) -> list[str]:
    return [case_id.strip() for case_id in raw_case_ids.split(",") if case_id.strip()]


def _unique_case_ids(case_ids: Sequence[str]) -> list[str]:
    """Normalize one ordered case-id list while dropping duplicates and blanks."""
    seen: set[str] = set()
    ordered: list[str] = []
    for case_id in case_ids:
        resolved = str(case_id).strip()
        if not resolved or resolved in seen:
            continue
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


def _cli_modular_selection(
    args: argparse.Namespace,
    *,
    backend: str | None = None,
) -> ModularPipelineSelection:
    feature_creation = str(args.feature_creation)
    raw_backend = str(backend or getattr(args, "backend", "") or "").strip()
    if not raw_backend:
        requested_backends = [
            item.strip()
            for item in str(getattr(args, "backends", "") or "").split(",")
            if item.strip()
        ]
        raw_backend = (
            requested_backends[0]
            if len(requested_backends) == 1
            else GRAPH_LEARNING_DAGFORMER
        )
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=str(args.feature_alignment),
        graph_transformation=str(args.graph_transformation),
        graph_learning=raw_backend,
        graph_connectivity=str(
            getattr(args, "graph_connectivity", GRAPH_CONNECTIVITY_OBSERVED)
        ),
    )


def _coerce_optional_alignment_input_dim(value: object) -> int | None:
    if value in {None, "", 0, "0"}:
        return None
    try:
        resolved = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid alignment_input_dim={value!r}.") from exc
    if resolved <= 0:
        raise ValueError(
            f"Expected positive alignment_input_dim when provided, got {value!r}."
        )
    return resolved


def _resolve_evaluation_context_edge_budget(value: object) -> int | None:
    """Resolve an optional positive execution-only component evaluation budget."""
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError(
            "evaluation_max_context_edges_per_batch must be a literal integer, "
            "not a boolean or coercible value."
        )
    if value <= 0:
        raise ValueError(
            "evaluation_max_context_edges_per_batch must be positive when provided."
        )
    return value


def _resolve_maintained_hpo_counts(
    *,
    support_example_limit: object,
    validation_example_count: object,
    surface: str,
) -> tuple[int, int]:
    if support_example_limit in {None, ""}:
        resolved_support_example_limit = LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT
    else:
        if type(support_example_limit) is not int:
            raise ValueError(
                f"{surface} requires a literal positive integer "
                "support_example_limit, "
                f"got {support_example_limit!r}."
            )
        resolved_support_example_limit = support_example_limit
    if resolved_support_example_limit <= 0:
        raise ValueError(
            f"{surface} requires a positive support_example_limit, "
            f"got {support_example_limit!r}."
        )
    if resolved_support_example_limit != LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT:
        raise ValueError(
            f"{surface} requires support_example_limit="
            f"{LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT}, "
            f"got {resolved_support_example_limit}."
        )
    if validation_example_count in {None, ""}:
        resolved_validation_example_count = INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
    else:
        if type(validation_example_count) is not int:
            raise ValueError(
                f"{surface} requires a literal positive integer "
                "validation_example_count="
                f"{INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT}, "
                f"got {validation_example_count!r}."
            )
        resolved_validation_example_count = validation_example_count
    if resolved_validation_example_count <= 0:
        raise ValueError(f"{surface} validation_example_count must be positive.")
    if resolved_validation_example_count != INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT:
        raise ValueError(
            f"{surface} requires validation_example_count="
            f"{INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT}, "
            f"got {resolved_validation_example_count}."
        )
    return resolved_support_example_limit, resolved_validation_example_count


def _resolve_trial_feature_attention_max_batch_size(
    *,
    modular_selection: ModularPipelineSelection,
    feature_attention_max_batch_size: object,
    surface: str,
) -> int | None:
    """Resolve the maintained feature-attention item chunk size for HPO paths."""
    if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
        if feature_attention_max_batch_size not in {None, ""}:
            raise ValueError(
                f"{surface} feature_attention_max_batch_size is only valid for "
                "feature-attention selections."
            )
        return None
    if feature_attention_max_batch_size in {None, ""}:
        return LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    try:
        resolved = int(feature_attention_max_batch_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{surface} feature_attention_max_batch_size must be positive, "
            f"got {feature_attention_max_batch_size!r}."
        ) from exc
    if resolved <= 0:
        raise ValueError(
            f"{surface} feature_attention_max_batch_size must be positive, "
            f"got {feature_attention_max_batch_size!r}."
        )
    return resolved


def _resolve_protocol_feature_attention_int(
    *,
    modular_selection: ModularPipelineSelection,
    value: object,
    default: int,
    key: str,
) -> int | None:
    config_value = (
        default
        if feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        and value in {None, ""}
        else value
    )
    return _resolve_trial_feature_attention_int(
        config={key: config_value},
        modular_selection=modular_selection,
        key=key,
    )


def _resolve_requested_alignment_input_dim(
    *,
    modular_selection: ModularPipelineSelection,
    alignment_input_dim: int | None,
) -> int | None:
    requested_alignment_input_dim = _coerce_optional_alignment_input_dim(
        alignment_input_dim
    )
    default_alignment_input_dim = line_graph_hpo_alignment_input_dim(modular_selection)
    if (
        not feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        and requested_alignment_input_dim is not None
    ):
        raise ValueError(
            "alignment_input_dim is only valid for feature-attention line-graph HPO selections."
        )
    if (
        requested_alignment_input_dim is not None
        and default_alignment_input_dim is not None
        and requested_alignment_input_dim != default_alignment_input_dim
    ):
        raise ValueError(
            "The maintained line-graph HPO surface fixes alignment_input_dim per modular "
            "selection. "
            f"requested={requested_alignment_input_dim} "
            f"maintained={default_alignment_input_dim}."
        )
    resolved_alignment_input_dim = (
        default_alignment_input_dim
        if requested_alignment_input_dim is None
        else requested_alignment_input_dim
    )
    if (
        feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        and resolved_alignment_input_dim is None
    ):
        raise ValueError(
            "Feature-attention line-graph HPO requires a maintained alignment_input_dim."
        )
    return resolved_alignment_input_dim


def _resolve_trial_alignment_input_dim(
    *,
    config: Mapping[str, object],
    modular_selection: ModularPipelineSelection,
    requested_alignment_input_dim: int | None,
) -> int | None:
    config_alignment_input_dim = _coerce_optional_alignment_input_dim(
        config.get("alignment_input_dim")
    )
    if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
        if config_alignment_input_dim is not None:
            raise ValueError(
                "alignment_input_dim is only valid for feature-attention HPO configs."
            )
        if requested_alignment_input_dim is not None:
            raise ValueError(
                "alignment_input_dim is only valid for feature-attention line-graph HPO selections."
            )
        return None
    if (
        config_alignment_input_dim is not None
        and requested_alignment_input_dim is not None
        and config_alignment_input_dim != requested_alignment_input_dim
    ):
        raise ValueError(
            "The maintained line-graph HPO config does not match the requested "
            "alignment_input_dim. "
            f"requested={requested_alignment_input_dim} "
            f"config={config_alignment_input_dim}."
        )
    resolved_alignment_input_dim = (
        config_alignment_input_dim
        if config_alignment_input_dim is not None
        else requested_alignment_input_dim
    )
    if (
        feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        and resolved_alignment_input_dim is None
    ):
        raise ValueError(
            "Feature-attention line-graph HPO requires alignment_input_dim in the "
            "maintained study contract."
        )
    return resolved_alignment_input_dim


def _resolve_trial_feature_attention_int(
    *,
    config: Mapping[str, object],
    modular_selection: ModularPipelineSelection,
    key: str,
) -> int | None:
    if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
        if key in config and config[key] not in {None, ""}:
            raise ValueError(f"{key} is only valid for feature-attention HPO configs.")
        return None
    if key not in config:
        raise ValueError(f"Feature-attention HPO config is missing {key}.")
    try:
        resolved = int(config[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {key}={config[key]!r} in HPO config.") from exc
    if resolved <= 0:
        raise ValueError(f"Expected positive {key} in HPO config, got {config[key]!r}.")
    return resolved


def _requested_hpo_configs(
    *,
    backend: str,
    search_profile: str,
    modular_selection: ModularPipelineSelection,
    log_study_arm_name: str = "",
) -> list[dict[str, object]]:
    """Enumerate either the generic grid or one explicitly named LoG arm."""
    arm_name = str(log_study_arm_name).strip()
    if not arm_name:
        return enumerate_line_graph_hpo_configs(
            backend,
            search_profile=search_profile,
            modular_selection=modular_selection,
        )
    arm = LINE_GRAPH_LOG_STUDY_MANIFEST.arm(arm_name)
    if (
        search_profile != "full"
        or backend != arm.grid
        or modular_selection != arm.modular_selection
    ):
        raise ValueError(
            "Canonical LoG arm, backend, full profile, and modular selection "
            "must agree exactly."
        )
    return enumerate_line_graph_log_hpo_configs(arm.name)


def _requested_hpo_config(
    *,
    backend: str,
    config_idx: int,
    search_profile: str,
    modular_selection: ModularPipelineSelection,
    log_study_arm_name: str = "",
) -> dict[str, object]:
    configs = _requested_hpo_configs(
        backend=backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
        log_study_arm_name=log_study_arm_name,
    )
    if config_idx < 0 or config_idx >= len(configs):
        raise IndexError(
            f"Config index {config_idx} is outside the requested HPO grid "
            f"(n_configs={len(configs)})."
        )
    return dict(configs[config_idx])


def _build_line_graph_backend_from_hpo_config(
    *,
    backend: str,
    backend_config: Mapping[str, object],
    modular_selection: ModularPipelineSelection,
    resolved_alignment_input_dim: int | None,
    feature_attention_max_batch_size: int | None,
    feature_attention_role_dim: int | None,
    feature_attention_num_layers: int | None,
    feature_attention_num_heads: int | None,
    neuron_message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
):
    """Build an HPO backend while leaving inactive backend-specific keys optional."""
    canonical_arm = None
    if "log_study_arm_name" in backend_config:
        arm_name = backend_config["log_study_arm_name"]
        if type(arm_name) is not str:
            raise ValueError("Canonical LoG HPO config requires a literal arm name.")
        canonical_arm = LINE_GRAPH_LOG_STUDY_MANIFEST.arm(arm_name)
        if (
            canonical_arm.modular_selection != modular_selection
            or canonical_arm.grid != backend
        ):
            raise ValueError(
                "Canonical LoG HPO arm disagrees with its backend or modular selection."
            )
    if canonical_arm is not None:
        expected = {
            **LINE_GRAPH_LOG_STUDY_MANIFEST.hpo_config(canonical_arm),
            **LINE_GRAPH_LOG_STUDY_MANIFEST.operator_contract(canonical_arm).get(
                "fixed_runtime_config", {}
            ),
            "log_study_manifest_sha256": LINE_GRAPH_LOG_STUDY_MANIFEST.file_sha256,
            "log_study_arm_name": canonical_arm.name,
            "log_study_arm_sha256": canonical_arm.row_sha256,
            "log_study_operator_contract_sha256": (
                LINE_GRAPH_LOG_STUDY_MANIFEST.arm_binding(canonical_arm)[
                    "operator_contract_sha256"
                ]
            ),
        }
        missing = sorted(key for key in expected if key not in backend_config)
        contradictions = {
            key: {"expected": value, "observed": backend_config.get(key)}
            for key, value in expected.items()
            if key in backend_config
            and stable_json_sha256(backend_config[key]) != stable_json_sha256(value)
        }
        if missing or contradictions:
            raise ValueError(
                "Canonical LoG HPO config contradicts its manifest binding: "
                f"missing={missing} contradictions={contradictions}."
            )
        if canonical_arm.operator == "quadratic":
            factorized_fields = {
                "dagformer_random_feature_rank",
                "dagformer_projection_seed",
                "dagformer_numerical_stabilizer",
                "dagformer_tau",
                "log_study_projection_manifest_sha256",
            }
            contamination = sorted(factorized_fields.intersection(backend_config))
            if contamination:
                raise ValueError(
                    "Canonical quadratic LoG HPO config carries factorized fields: "
                    f"{contamination}."
                )
    setup = build_line_graph_backend(
        backend,
        hidden_dim=int(backend_config["hidden_dim"]),
        num_layers=int(backend_config["num_layers"]),
        num_heads=int(backend_config.get("num_heads", 1)),
        dropout=float(backend_config["dropout"]),
        use_bn=bool(backend_config.get("use_bn", True)),
        use_gumbel=bool(backend_config.get("use_gumbel", True)),
        dirgnn_convolution=str(
            backend_config.get("dirgnn_convolution", "graphconv")
        ),
        dagformer_attention_backend=str(
            backend_config.get("dagformer_attention_backend", "quadratic")
        ),
        dagformer_random_feature_rank=int(
            backend_config.get("dagformer_random_feature_rank", 30)
        ),
        dagformer_projection_seed=int(
            backend_config.get("dagformer_projection_seed", 0)
        ),
        dagformer_numerical_stabilizer=float(
            backend_config.get("dagformer_numerical_stabilizer", 1e-6)
        ),
        dagformer_tau=(
            float(backend_config["dagformer_tau"])
            if "dagformer_tau" in backend_config
            else None
        ),
        max_context_edges_per_batch=int(
            backend_config.get(
                "max_context_edges_per_batch",
                backend_config.get("max_contexts_per_batch", 0),
            )
        ),
        complete_dag_eval_contexts_per_batch=int(
            backend_config.get("complete_dag_eval_contexts_per_batch", 0)
        ),
        top_k=(
            int(backend_config["top_k"])
            if modular_selection.feature_alignment == FEATURE_ALIGNMENT_TOP_K
            and "top_k" in backend_config
            else None
        ),
        feature_alignment=modular_selection.feature_alignment,
        alignment_input_dim=resolved_alignment_input_dim,
        feature_attention_max_batch_size=feature_attention_max_batch_size,
        feature_attention_role_dim=feature_attention_role_dim,
        feature_attention_num_layers=feature_attention_num_layers,
        feature_attention_num_heads=feature_attention_num_heads,
        modular_selection=modular_selection,
    )
    if canonical_arm is not None and backend == GRAPH_LEARNING_DIRGNN:
        realized_contract = setup.dirgnn_operator_contract
        if not isinstance(realized_contract, Mapping):
            raise ValueError("Canonical LoG DirGNN setup lacks its operator contract.")
        expected_convolution = {
            "dirgnn": "graphconv",
            "dirgnn_gcn": "gcn",
            "dirgnn_sage": "sage",
            "dirgnn_gat": "gat",
        }[canonical_arm.operator]
        if (
            backend_config.get("dirgnn_convolution", "graphconv")
            != expected_convolution
        ):
            raise ValueError(
                "Canonical LoG DirGNN row contradicts its convolution operator."
            )
        semantic_contract = LINE_GRAPH_LOG_STUDY_MANIFEST.operator_contract(
            canonical_arm
        ).get("semantic_contract", {})
        if not isinstance(semantic_contract, Mapping):
            raise ValueError("Canonical LoG DirGNN semantic contract is malformed.")
        mismatches = {
            key: {
                "expected": value,
                "observed": realized_contract.get(key),
            }
            for key, value in semantic_contract.items()
            if realized_contract.get(key) != value
        }
        if mismatches:
            raise ValueError(
                "Realized DirGNN operator contradicts the canonical HPO row: "
                f"{mismatches}."
            )
    if canonical_arm is not None and backend == GRAPH_LEARNING_DAGFORMER:
        contract = setup.dagformer_operator_contract
        if not isinstance(contract, Mapping):
            raise ValueError("Canonical LoG DAGformer setup lacks its operator contract.")
        realized_model = getattr(setup.model, "graph_learner", setup.model)
        realized_config = getattr(realized_model, "config", None)
        if realized_config is None:
            realized_config = getattr(
                getattr(realized_model, "backbone", None),
                "config",
                None,
            )
        expected_runtime = LINE_GRAPH_LOG_STUDY_MANIFEST.operator_contract(
            canonical_arm
        )["fixed_runtime_config"]
        runtime_mismatches = {
            key: {"expected": value, "observed": getattr(realized_config, key, None)}
            for key, value in expected_runtime.items()
            if getattr(realized_config, key, None) != value
        }
        if runtime_mismatches:
            raise ValueError(
                "Realized DAGformer runtime contradicts the canonical HPO row: "
                f"{runtime_mismatches}."
            )
        if canonical_arm.operator == "dagformer_candidate_a":
            expected_realized = {
                "attention_backend": backend_config["dagformer_attention_backend"],
                "random_feature_rank": backend_config[
                    "dagformer_random_feature_rank"
                ],
                "projection_seed": backend_config["dagformer_projection_seed"],
                "numerical_stabilizer": backend_config[
                    "dagformer_numerical_stabilizer"
                ],
                "dagformer_tau": backend_config["dagformer_tau"],
                "use_bn": backend_config["use_bn"],
                "use_gumbel": backend_config["use_gumbel"],
                "rb_order": backend_config["rb_order"],
                "sat": backend_config["sat"],
                "use_edge_loss": backend_config["use_edge_loss"],
            }
        else:
            expected_realized = {
                "attention_backend": "quadratic",
                **LINE_GRAPH_LOG_STUDY_MANIFEST.operator_contract(canonical_arm)[
                    "semantic_contract"
                ],
                "random_feature_rank": None,
                "projection_seed": None,
                "numerical_stabilizer": None,
                "dagformer_tau": None,
                "projection_manifest": None,
                "launch_ready": True,
            }
        realized_mismatches = {
            key: {"expected": value, "observed": contract.get(key)}
            for key, value in expected_realized.items()
            if stable_json_sha256(contract.get(key)) != stable_json_sha256(value)
        }
        if realized_mismatches:
            raise ValueError(
                "Realized DAGformer operator contradicts the canonical HPO row: "
                f"{realized_mismatches}."
            )
        expected_projection_sha = backend_config.get(
            "log_study_projection_manifest_sha256"
        )
        projection = (
            contract.get("projection_manifest")
            if isinstance(contract, Mapping)
            else None
        )
        observed_projection_sha = (
            projection.get("manifest_sha256")
            if isinstance(projection, Mapping)
            else None
        )
        if (
            canonical_arm.operator == "dagformer_candidate_a"
            and observed_projection_sha != expected_projection_sha
        ):
            raise ValueError(
                "Realized Candidate A projection buffers contradict the HPO row."
            )
        if (
            canonical_arm.operator == "quadratic"
            and (
                expected_projection_sha is not None
                or observed_projection_sha is not None
            )
        ):
            raise ValueError(
                "Realized quadratic DAGformer unexpectedly carries projection buffers."
            )
    return setup


def _build_grouped_hpo_split_manifest(
    *,
    layout: FeatureBankLayout,
    case_ids: Sequence[str],
    split_spec: Mapping[str, object],
    n_folds: int | None = None,
):
    """Build the grouped-CV manifest against the staged held-out benchmark inventory."""
    resolved_case_ids = _unique_case_ids(case_ids)
    if not resolved_case_ids:
        raise ValueError("Grouped line-graph HPO requires at least one cached case.")
    benchmark_case_ids = maintained_interpbench_structural_holdout_case_ids(
        layout,
        split_spec=split_spec,
    )
    data_root = infer_interpbench_data_root(layout)
    split_manifest = build_feature_bank_structural_program_split_manifest(
        layout=layout,
        data_root=data_root,
        case_ids=(
            _unique_case_ids([*resolved_case_ids, *benchmark_case_ids])
            if benchmark_case_ids
            else list(resolved_case_ids)
        ),
        split_spec=split_spec,
        n_folds=n_folds,
        require_test_cases=True,
    )
    trainval_case_ids = set(_grouped_manifest_trainval_case_ids(split_manifest))
    inadmissible_case_ids = [
        case_id for case_id in resolved_case_ids if case_id not in trainval_case_ids
    ]
    if inadmissible_case_ids:
        raise ValueError(
            "Grouped line-graph HPO case bank is inconsistent with the maintained staged "
            "structural split. These requested cases are not admissible train/CV cases once "
            f"the sealed held-out benchmark inventory is restored: {inadmissible_case_ids}."
        )
    if benchmark_case_ids:
        observed_test_case_ids = [
            str(case_id) for case_id in getattr(split_manifest, "test_case_ids", ())
        ]
        expected_test_case_ids = [str(case_id) for case_id in benchmark_case_ids]
        if observed_test_case_ids != expected_test_case_ids:
            raise ValueError(
                "Grouped line-graph HPO resolved a held-out benchmark inventory that does not "
                "match the staged maintained contract. "
                f"expected={expected_test_case_ids} observed={observed_test_case_ids}."
            )
    return split_manifest


def _build_staged_hpo_split_manifest(
    *,
    case_ids: Sequence[str],
    split_spec: Mapping[str, object],
    require_curated_atb: bool,
    n_folds: int | None = None,
):
    """Build the grouped-CV manifest against staged artifacts without feature banks."""
    resolved_case_ids = _unique_case_ids(case_ids)
    if not resolved_case_ids:
        raise ValueError("Grouped line-graph HPO requires at least one staged case.")
    _resolved_case_bank, benchmark_split_manifest = (
        default_staged_maintained_case_bank_and_structural_split(
            include_ioi=False,
            require_curated_atb=bool(require_curated_atb),
            split_spec=split_spec,
            n_folds=n_folds,
        )
    )
    benchmark_case_ids = list(getattr(benchmark_split_manifest, "test_case_ids", ()))
    split_manifest = build_staged_structural_program_split_manifest(
        data_root=get_data_dir(),
        case_ids=(
            _unique_case_ids([*resolved_case_ids, *benchmark_case_ids])
            if benchmark_case_ids
            else list(resolved_case_ids)
        ),
        split_spec=split_spec,
        n_folds=n_folds,
        require_test_cases=True,
    )
    trainval_case_ids = set(_grouped_manifest_trainval_case_ids(split_manifest))
    inadmissible_case_ids = [
        case_id for case_id in resolved_case_ids if case_id not in trainval_case_ids
    ]
    if inadmissible_case_ids:
        raise ValueError(
            "Grouped line-graph HPO staged case bank is inconsistent with the "
            "maintained structural split. These requested cases are not admissible "
            f"train/CV cases: {inadmissible_case_ids}."
        )
    if benchmark_case_ids:
        observed_test_case_ids = [
            str(case_id) for case_id in getattr(split_manifest, "test_case_ids", ())
        ]
        expected_test_case_ids = [str(case_id) for case_id in benchmark_case_ids]
        if observed_test_case_ids != expected_test_case_ids:
            raise ValueError(
                "Grouped line-graph HPO resolved a staged held-out benchmark inventory "
                "that does not match the maintained contract. "
                f"expected={expected_test_case_ids} observed={observed_test_case_ids}."
            )
    return split_manifest


def _grouped_manifest_trainval_case_ids(split_manifest: object) -> list[str]:
    trainval_case_ids = _unique_case_ids(
        getattr(split_manifest, "trainval_case_ids", ())
    )
    if trainval_case_ids:
        return trainval_case_ids
    inferred_case_ids: list[str] = []
    for fold in getattr(split_manifest, "folds", ()):
        inferred_case_ids.extend(getattr(fold, "train_case_ids", ()))
        inferred_case_ids.extend(getattr(fold, "val_case_ids", ()))
    return _unique_case_ids(inferred_case_ids)


def _selected_hpo_fold_indices(
    split_manifest: object,
    fold_index: int | None,
) -> set[int] | None:
    if fold_index is None:
        return None
    selected_fold_indices = {int(fold_index)}
    available_fold_indices = {
        int(getattr(fold, "fold_index"))
        for fold in getattr(split_manifest, "folds", ())
    }
    if selected_fold_indices - available_fold_indices:
        raise ValueError(
            f"Requested fold_index={int(fold_index)} is not present in "
            f"the grouped-CV manifest folds {sorted(available_fold_indices)}."
        )
    return selected_fold_indices


def _stores_for_case_ids(
    all_stores: Mapping[str, FeatureBankCaseStore],
    case_ids: Sequence[str],
) -> dict[str, FeatureBankCaseStore]:
    return {case_id: all_stores[case_id] for case_id in _unique_case_ids(case_ids)}


def _store_slices_for_selected_hpo_folds(
    all_stores: Mapping[str, FeatureBankCaseStore],
    split_manifest: object,
    *,
    selected_fold_indices: set[int] | None,
) -> tuple[tuple[dict[str, FeatureBankCaseStore], tuple[LineGraphSplit, ...]], ...]:
    if selected_fold_indices is None:
        return ((dict(all_stores), (LineGraphSplit.TRAIN, LineGraphSplit.VAL)),)
    selected_train_case_ids: list[str] = []
    selected_val_case_ids: list[str] = []
    for fold in getattr(split_manifest, "folds", ()):
        if int(getattr(fold, "fold_index")) not in selected_fold_indices:
            continue
        selected_train_case_ids.extend(
            str(case_id) for case_id in getattr(fold, "train_case_ids", ())
        )
        selected_val_case_ids.extend(
            str(case_id) for case_id in getattr(fold, "val_case_ids", ())
        )
    slices: list[
        tuple[dict[str, FeatureBankCaseStore], tuple[LineGraphSplit, ...]]
    ] = []
    if selected_train_case_ids:
        slices.append(
            (
                _stores_for_case_ids(all_stores, selected_train_case_ids),
                (LineGraphSplit.TRAIN,),
            )
        )
    if selected_val_case_ids:
        slices.append(
            (
                _stores_for_case_ids(all_stores, selected_val_case_ids),
                (LineGraphSplit.VAL,),
            )
        )
    return tuple(slices)


def resolve_line_graph_hpo_case_ids(
    feature_bank_root: str | Path,
    *,
    train_case_ids: Sequence[str] | None = None,
    val_case_ids: Sequence[str] | None = None,
    require_curated_additional_tracrbench: bool = False,
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    structural_split_spec: str | Path = "",
) -> tuple[list[str], list[str]]:
    """Resolve the case sets for one HPO run.

    The maintained grouped-CV protocol starts from one pooled staged case bank
    and derives the sealed InterpBench test plus grouped train/val folds
    internally. The older train/val CLI shape survives here for compatibility,
    while the maintained study contract stays pinned to the repo-owned split
    card and the staged default bank. Explicit grouped-CV case overrides are
    rejected.
    """
    resolved_feature_source = normalize_feature_source(feature_source)
    resolved_train = _unique_case_ids(train_case_ids or [])
    resolved_val = _unique_case_ids(val_case_ids or [])
    if resolved_train or resolved_val:
        raise ValueError(
            "The maintained grouped structural CV HPO path takes its cases from "
            "the repo-owned split card and the default staged study bank. Pass "
            "no --train-case-ids and no --val-case-ids."
        )
    structural_split_spec_path = (
        Path(structural_split_spec)
        if str(structural_split_spec).strip()
        else default_structural_split_spec_path()
    )
    structural_split_spec_payload = load_structural_split_spec(structural_split_spec_path)
    if not resolved_train and resolved_feature_source == FEATURE_SOURCE_FEATURE_BANK:
        layout = FeatureBankLayout(Path(feature_bank_root))
        resolved_train = resolve_maintained_interpbench_case_ids(
            layout,
            raw_case_ids="",
            purpose="train",
            require_curated_atb=require_curated_additional_tracrbench,
            split_spec=structural_split_spec_payload,
        )
    elif not resolved_train:
        resolved_case_bank, split_manifest = (
            default_staged_maintained_case_bank_and_structural_split(
                include_ioi=False,
                require_curated_atb=require_curated_additional_tracrbench,
                split_spec=structural_split_spec_payload,
            )
        )
        trainval_case_ids = set(_grouped_manifest_trainval_case_ids(split_manifest))
        resolved_train = [
            case_id for case_id in resolved_case_bank if case_id in trainval_case_ids
        ]
    if not resolved_train:
        raise ValueError("No maintained staged cases selected for line-graph HPO.")
    return list(resolved_train), list(resolved_train)


def resolve_line_graph_hpo_case_resolution(
    feature_bank_root: str | Path,
    *,
    train_case_ids: Sequence[str] | None = None,
    val_case_ids: Sequence[str] | None = None,
    require_curated_additional_tracrbench: bool = False,
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    structural_split_spec: str | Path = "",
    n_folds: int | None = None,
) -> LineGraphHPOCaseResolution:
    """Resolve the maintained grouped-CV HPO case bank in one reusable object."""
    resolved_feature_source = normalize_feature_source(feature_source)
    resolved_train = _unique_case_ids(train_case_ids or [])
    resolved_val = _unique_case_ids(val_case_ids or [])
    if resolved_train or resolved_val:
        raise ValueError(
            "The maintained grouped structural CV HPO path takes its cases from "
            "the repo-owned split card and the default staged study bank. Pass "
            "no --train-case-ids and no --val-case-ids."
        )
    structural_split_spec_path = (
        Path(structural_split_spec)
        if str(structural_split_spec).strip()
        else default_structural_split_spec_path()
    )
    structural_split_spec_payload = load_structural_split_spec(structural_split_spec_path)
    if resolved_feature_source == FEATURE_SOURCE_RUNTIME:
        resolved_case_bank, split_manifest = (
            default_staged_maintained_case_bank_and_structural_split(
                include_ioi=False,
                require_curated_atb=require_curated_additional_tracrbench,
                split_spec=structural_split_spec_payload,
                n_folds=n_folds,
            )
        )
        trainval_case_ids = _grouped_manifest_trainval_case_ids(split_manifest)
        trainval_set = set(trainval_case_ids)
        resolved_train = [
            case_id for case_id in resolved_case_bank if case_id in trainval_set
        ]
        if not resolved_train:
            raise ValueError("No maintained staged cases selected for line-graph HPO.")
        if (
            n_folds is not None
            and (
                type(getattr(split_manifest, "n_folds", None)) is not int
                or split_manifest.n_folds != n_folds
            )
        ):
            raise ValueError(
                "Resolved HPO split fold count differs from the selected campaign profile."
            )
        return LineGraphHPOCaseResolution(
            train_case_ids=list(resolved_train),
            val_case_ids=list(resolved_train),
            full_case_bank_ids=list(resolved_train),
            split_manifest=split_manifest,
        )
    layout = FeatureBankLayout(Path(feature_bank_root))
    resolved_train = resolve_maintained_interpbench_case_ids(
        layout,
        raw_case_ids="",
        purpose="train",
        require_curated_atb=require_curated_additional_tracrbench,
        split_spec=structural_split_spec_payload,
    )
    if not resolved_train:
        raise ValueError("No maintained staged cases selected for line-graph HPO.")
    split_manifest = _build_grouped_hpo_split_manifest(
        layout=layout,
        case_ids=resolved_train,
        split_spec=structural_split_spec_payload,
        n_folds=n_folds,
    )
    if (
        n_folds is not None
        and (
            type(getattr(split_manifest, "n_folds", None)) is not int
            or split_manifest.n_folds != n_folds
        )
    ):
        raise ValueError(
            "Resolved HPO split fold count differs from the selected campaign profile."
        )
    return LineGraphHPOCaseResolution(
        train_case_ids=list(resolved_train),
        val_case_ids=list(resolved_train),
        full_case_bank_ids=list(resolved_train),
        split_manifest=split_manifest,
    )


def _summary_row_modular_selection(
    row: Mapping[str, object],
) -> ModularPipelineSelection | None:
    return parse_persisted_modular_pipeline_selection(
        row.get("modular_selection"),
        field_name="summary row modular_selection",
    )


def canonical_config_content_hash(config: Mapping[str, object]) -> str:
    """Return a stable SHA-256 hex digest of one config's canonical JSON content.

    Keys are serialized in sorted order so the digest is independent of dict
    insertion order, and non-JSON scalars fall back to their ``str`` form.
    """
    serialized = json.dumps(dict(config), sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _hpo_row_tie_break_key(row: Mapping[str, object]) -> tuple[int, str]:
    """Return the deterministic, order-independent HPO winner tie-break key.

    Selection-metric ties break first on the lowest ``config_idx``, then on the
    lowest canonical config-content hash. The hash is an enumeration-invariant
    backstop for a config-index collision, which a single enumerated grid never
    produces.
    """
    return (
        int(row["config_idx"]),
        canonical_config_content_hash(row.get("config", {})),
    )


def select_line_graph_hpo_config_indices(
    summary_path: str | Path,
    *,
    backend: str,
    top_k: int,
    require_complete: bool = True,
    modular_selection: ModularPipelineSelection | None = None,
    expected_protocol: Mapping[str, object] | None = None,
) -> list[int]:
    """Select the top-k config indices for one backend from an aggregated summary."""
    payload = json.loads(Path(summary_path).read_text())
    if "summaries" in payload:
        backend_summary = payload["summaries"].get(backend)
        if not isinstance(backend_summary, dict):
            raise KeyError(f"HPO summary {summary_path} does not contain backend {backend!r}.")
    else:
        backend_summary = payload
    rows = list(backend_summary.get("results", []))
    if require_complete:
        rows = [row for row in rows if row.get("is_complete") is True]
    rows = [
        row
        for row in rows
        if row.get("selection_metric_contract_ok") is True
        and _try_finite_float(row.get("mean_best_metric")) is not None
        and _try_finite_float(row.get("mean_best_step")) is not None
    ]
    if not rows:
        raise ValueError(
            f"HPO summary {summary_path} does not contain any selectable rows for backend {backend!r}."
        )
    for row in rows:
        validate_line_graph_hpo_selection_row_config(
            row,
            backend=backend,
            path=summary_path,
        )
        validate_line_graph_hpo_selection_metadata(
            row,
            surface=f"HPO summary {summary_path} backend {backend!r}",
            require_complete=require_complete,
        )
    if modular_selection is not None:
        observed_selections = {
            tuple(sorted(selection.to_dict().items()))
            for row in rows
            if (selection := _summary_row_modular_selection(row)) is not None
        }
        if not observed_selections:
            raise ValueError(
                "HPO summary "
                f"{summary_path} is missing modular_selection metadata for backend {backend!r}."
            )
        if observed_selections != {tuple(sorted(modular_selection.to_dict().items()))}:
            raise ValueError(
                "HPO summary "
                f"{summary_path} does not match the requested modular selection for "
                f"backend {backend!r}. "
                f"requested={modular_selection.to_dict()} "
                f"observed={[dict(items) for items in sorted(observed_selections)]}. "
                "Use a clean HPO root or a selection summary from the matching study."
            )
    direction = selection_metric_direction(
        str(backend_summary.get("selection_metric", "auroc"))
    )

    def _selection_sort_key(row: Mapping[str, object]) -> tuple[float, int, str]:
        # Sort ascending on every component so the winner sorts first: negate the
        # metric for a max objective (highest first) and keep it for a min
        # objective (lowest first), then break metric ties on the lowest
        # config_idx and the lowest canonical config-content hash.
        metric = float(row["mean_best_metric"])
        signed_metric = -metric if direction == "max" else metric
        return (signed_metric, *_hpo_row_tie_break_key(row))

    sorted_rows = sorted(rows, key=_selection_sort_key)
    if len(sorted_rows) < int(top_k):
        raise ValueError(
            f"HPO summary {summary_path} only contains {len(sorted_rows)} selectable rows for "
            f"backend {backend!r}, fewer than the requested top_k={int(top_k)}."
        )
    selected_rows = sorted_rows[: int(top_k)]
    if expected_protocol is not None:
        expected_science_identity = _hpo_protocol_science_identity(
            expected_protocol,
            config_specific_log_study=True,
        )
        mismatched_protocol_rows = []
        for row in selected_rows:
            row_protocol = row.get("protocol")
            try:
                matches = isinstance(
                    row_protocol,
                    Mapping,
                ) and _hpo_protocol_science_identity(
                    row_protocol,
                    config_specific_log_study=True,
                ) == expected_science_identity
            except ValueError:
                matches = False
            if not matches:
                mismatched_protocol_rows.append(row)
        if mismatched_protocol_rows:
            raise ValueError(
                "HPO summary "
                f"{summary_path} does not match the requested study protocol for "
                f"backend {backend!r}. Use a clean HPO root or a selection summary "
                "from the matching study contract."
            )
    missing_config_idx = [
        row for row in selected_rows
        if row.get("config_idx") in {None, ""}
    ]
    if missing_config_idx:
        raise ValueError(
            f"HPO summary {summary_path} is missing config_idx metadata for backend {backend!r}."
        )
    return [int(row["config_idx"]) for row in selected_rows]


def get_line_graph_hpo_paths(
    output_dir: Path,
    backend: str,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> dict[str, Path]:
    """Return canonical paths for one backend-specific HPO root.

    HPO output roots are selection-native: a root belongs to one modular
    selection, while result payloads and protocols carry the selection contract.
    The inner grid directory is named for the graph-learning backend alone, so
    monitoring and promotion never special-case feature-alignment variants.
    """
    profile = resolve_line_graph_hpo_profile(search_profile)
    root_dir = output_dir / "line_graph_hpo"
    if profile != "full":
        root_dir = root_dir / safe_method_name(profile)
    _ = modular_selection
    grid_dir = root_dir / safe_method_name(backend)
    return {
        "root_dir": root_dir,
        "grid_dir": grid_dir,
        "results_dir": grid_dir / "results",
        "fold_results_dir": grid_dir / "fold_results",
        "runs_dir": grid_dir / "runs",
        "best_config": grid_dir / "best_config.json",
        "summary": grid_dir / "summary.json",
    }


def _grid_result_path(results_dir: Path, config_idx: int, seed: int) -> Path:
    if seed == 0:
        return results_dir / f"config_{config_idx:03d}.json"
    return results_dir / f"config_{config_idx:03d}_seed{seed}.json"


def line_graph_hpo_result_path(
    output_dir: str | Path,
    backend: str,
    config_idx: int,
    seed: int,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> Path:
    """Return the canonical result path for one HPO trial."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    return _grid_result_path(paths["results_dir"], config_idx, seed)


def line_graph_hpo_fold_result_path(
    output_dir: str | Path,
    backend: str,
    config_idx: int,
    seed: int,
    fold_index: int,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> Path:
    """Return the canonical fold-shard result path for one HPO fold."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    return (
        paths["fold_results_dir"]
        / f"config_{int(config_idx):03d}_seed{int(seed)}_fold{int(fold_index):02d}.json"
    )


def line_graph_hpo_in_progress_path(
    output_dir: str | Path,
    backend: str,
    config_idx: int,
    seed: int,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> Path:
    """Return the canonical in-progress marker path for one HPO trial."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    return (
        paths["grid_dir"]
        / "_in_progress"
        / _grid_result_path(Path("."), config_idx, seed).name
    )


def line_graph_hpo_fold_in_progress_path(
    output_dir: str | Path,
    backend: str,
    config_idx: int,
    seed: int,
    fold_index: int,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> Path:
    """Return the canonical in-progress marker path for one HPO fold shard."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    return (
        paths["grid_dir"]
        / "_fold_in_progress"
        / f"config_{int(config_idx):03d}_seed{int(seed)}_fold{int(fold_index):02d}.json"
    )


def line_graph_hpo_fold_progress_path(
    output_dir: str | Path,
    backend: str,
    config_idx: int,
    seed: int,
    fold_index: int,
    *,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> Path:
    """Return the canonical live progress JSONL path for one HPO fold shard."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    return (
        paths["grid_dir"]
        / "_fold_progress"
        / f"config_{int(config_idx):03d}_seed{int(seed)}_fold{int(fold_index):02d}.jsonl"
    )


def line_graph_hpo_profile_jsonl_path(
    output_dir: str | Path,
    backend: str,
    config_idx: int,
    seed: int,
    *,
    fold_index: int | None = None,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
) -> Path:
    """Return the canonical structured profile JSONL path for one HPO worker."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    if fold_index is None:
        stem = _grid_result_path(Path("."), config_idx, seed).stem
    else:
        stem = f"config_{int(config_idx):03d}_seed{int(seed)}_fold{int(fold_index):02d}"
    return paths["grid_dir"] / "_profiles" / f"{stem}.jsonl"


def line_graph_hpo_wandb_run_name(
    backend: str,
    config_idx: int,
    seed: int,
    *,
    search_profile: str,
    modular_selection: ModularPipelineSelection | None,
    neuron_message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
) -> str:
    profile = resolve_line_graph_hpo_profile(search_profile)
    # The run label carried a neuron-operator suffix only for the factorized
    # message implementation, which left with the neuron selection.
    run_label = line_graph_run_label(
        backend,
        modular_selection=modular_selection,
    )
    return f"line-graph-hpo-{profile}-{run_label}-cfg{config_idx:03d}-seed{seed}"


_HPO_MARKER_CONTRACT_KEYS = (
    "protocol",
    "protocol_sha256",
    "config",
    "config_sha256",
)


def _existing_hpo_marker_contract_fields(marker_path: Path) -> dict[str, object]:
    try:
        payload = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, Mapping):
        return {}
    return {
        key: payload[key]
        for key in _HPO_MARKER_CONTRACT_KEYS
        if key in payload
    }


def write_line_graph_hpo_in_progress_marker(
    output_dir: str | Path,
    *,
    backend: str,
    search_profile: str = "full",
    config_idx: int,
    seed: int,
    modular_selection: ModularPipelineSelection | None = None,
    job_id: str | None = None,
    array_job_id: str | None = None,
    array_task_id: str | None = None,
    status: str = "running",
    extra: Mapping[str, object] | None = None,
) -> Path:
    """Atomically write one HPO-trial in-progress marker."""
    marker_path = line_graph_hpo_in_progress_path(
        output_dir,
        backend,
        config_idx,
        seed,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "backend": backend,
        "search_profile": search_profile,
        "config_idx": config_idx,
        "seed": seed,
        "modular_selection": (
            None if modular_selection is None else modular_selection.to_dict()
        ),
        "job_id": job_id if job_id is not None else os.environ.get("SLURM_JOB_ID", ""),
        "array_job_id": (
            array_job_id
            if array_job_id is not None
            else os.environ.get("SLURM_ARRAY_JOB_ID", "")
        ),
        "array_task_id": (
            array_task_id
            if array_task_id is not None
            else os.environ.get("SLURM_ARRAY_TASK_ID", "")
        ),
        "hostname": socket.gethostname(),
        "status": status,
        "updated_at_epoch_s": time.time(),
    }
    payload.update(_existing_hpo_marker_contract_fields(marker_path))
    if extra:
        payload.update(dict(extra))
    atomic_write_json(marker_path, payload)
    return marker_path


def write_line_graph_hpo_fold_in_progress_marker(
    output_dir: str | Path,
    *,
    backend: str,
    search_profile: str = "full",
    config_idx: int,
    seed: int,
    fold_index: int,
    modular_selection: ModularPipelineSelection | None = None,
    job_id: str | None = None,
    array_job_id: str | None = None,
    array_task_id: str | None = None,
    status: str = "running",
    extra: Mapping[str, object] | None = None,
) -> Path:
    """Atomically write one HPO fold-shard in-progress marker."""
    marker_path = line_graph_hpo_fold_in_progress_path(
        output_dir,
        backend,
        config_idx,
        seed,
        fold_index,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "backend": backend,
        "search_profile": search_profile,
        "config_idx": config_idx,
        "seed": seed,
        "fold_index": fold_index,
        "modular_selection": (
            None if modular_selection is None else modular_selection.to_dict()
        ),
        "job_id": job_id if job_id is not None else os.environ.get("SLURM_JOB_ID", ""),
        "array_job_id": (
            array_job_id
            if array_job_id is not None
            else os.environ.get("SLURM_ARRAY_JOB_ID", "")
        ),
        "array_task_id": (
            array_task_id
            if array_task_id is not None
            else os.environ.get("SLURM_ARRAY_TASK_ID", "")
        ),
        "hostname": socket.gethostname(),
        "status": status,
        "updated_at_epoch_s": time.time(),
    }
    payload.update(_existing_hpo_marker_contract_fields(marker_path))
    if extra:
        payload.update(dict(extra))
    atomic_write_json(marker_path, payload)
    return marker_path


def _append_line_graph_hpo_fold_progress_event(
    progress_path: Path,
    payload: Mapping[str, object],
) -> None:
    """Append one live HPO fold progress event for long-running diagnostics."""
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with progress_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), sort_keys=True) + "\n")


def _validation_progress_summary(metrics: Mapping[str, float]) -> dict[str, float]:
    """Return the timing and scale fields worth mirroring into live markers."""
    keys = (
        "val_runtime_s",
        "val_support_load_s",
        "val_support_load_mean_s",
        "val_predict_s",
        "val_predict_mean_s",
        "val_behavior_callback_wall_s",
        "val_behavior_callback_wall_mean_s",
        "val_behavior_eval_s",
        "val_behavior_eval_mean_s",
        "val_callback_build_s",
        "val_callback_build_mean_s",
        "val_callbacks_built",
        "val_case_count",
        "val_group_count",
        "val_selection_metric_value",
    )
    return {
        key: float(metrics[key])
        for key in keys
        if key in metrics and isinstance(metrics[key], (int, float))
    }


def _jsonable_payload(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_payload(item) for item in value]
    return str(value)


def _read_last_jsonl_event(
    path: Path | None,
    *,
    event: str | None = None,
) -> dict[str, object] | None:
    if path is None or not path.exists():
        return None
    last_event: dict[str, object] | None = None
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                if event is not None and payload.get("event") != event:
                    continue
                last_event = dict(payload)
    except OSError:
        return None
    return last_event


_CUDA_OOM_PATTERNS: tuple[tuple[str, str], ...] = (
    ("requested_gib", r"Tried to allocate\s+([0-9.]+)\s+GiB"),
    ("requested_mib", r"Tried to allocate\s+([0-9.]+)\s+MiB"),
    ("gpu_index", r"GPU\s+([0-9]+)"),
    ("total_capacity_gib", r"total capacity of\s+([0-9.]+)\s+GiB"),
    ("already_allocated_gib", r"([0-9.]+)\s+GiB is already allocated"),
    ("already_allocated_gib", r"([0-9.]+)\s+GiB is allocated by PyTorch"),
    ("free_gib", r"([0-9.]+)\s+GiB is free"),
    ("reserved_gib", r"([0-9.]+)\s+GiB is reserved"),
)


def _parse_cuda_oom_diagnostics(text: str) -> dict[str, object] | None:
    if "CUDA out of memory" not in text and "OutOfMemoryError" not in text:
        return None
    diagnostics: dict[str, object] = {"is_cuda_oom": True}
    for key, pattern in _CUDA_OOM_PATTERNS:
        match = re.search(pattern, text)
        if match is None:
            continue
        value = match.group(1)
        if key == "gpu_index":
            diagnostics[key] = int(value)
        else:
            diagnostics[key] = float(value)
    if "requested_mib" in diagnostics and "requested_gib" not in diagnostics:
        diagnostics["requested_gib"] = float(diagnostics["requested_mib"]) / 1024.0
    return diagnostics


def _slurm_identity_payload() -> dict[str, str]:
    keys = (
        "SLURM_JOB_ID",
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_JOB_NAME",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_GRES",
        "SLURM_GPUS",
        "SLURM_GPUS_ON_NODE",
    )
    return {
        key.lower(): value
        for key in keys
        for value in [os.environ.get(key, "")]
        if value
    }


def _cuda_device_observation(device: str) -> dict[str, object]:
    observation: dict[str, object] = {
        "requested_device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    if not torch.cuda.is_available():
        return observation
    try:
        torch_device = torch.device(device)
    except (RuntimeError, ValueError):
        torch_device = torch.device("cuda")
    if torch_device.type != "cuda":
        return observation
    try:
        device_index = torch_device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(int(device_index))
    except RuntimeError as exc:
        observation["device_error"] = str(exc)
        return observation
    observation.update(
        {
            "device_index": int(device_index),
            "name": props.name,
            "total_memory_gib": float(props.total_memory) / float(1024**3),
            "capability": f"{props.major}.{props.minor}",
        }
    )
    return observation


def _resource_request_payload(
    *,
    resource_class: str,
    partition: str,
    gres: str,
    mem: str,
    cpus: str,
) -> dict[str, str]:
    return {
        "resource_class": str(resource_class),
        "partition": str(partition),
        "gres": str(gres),
        "mem": str(mem),
        "cpus": str(cpus),
    }


def _profile_event_digest(event: Mapping[str, Any] | None) -> dict[str, object] | None:
    if event is None:
        return None
    digest = {
        "tag": event.get("tag"),
        "phase": event.get("phase"),
        "execution_phase": event.get("execution_phase"),
        "profile_id": event.get("profile_id"),
        "parent_profile_id": event.get("parent_profile_id"),
        "depth": event.get("depth"),
        "time_unix": event.get("time_unix"),
        "elapsed_s": event.get("elapsed_s"),
        "cpu_s": event.get("cpu_s"),
        "rss_gib": event.get("rss_gib"),
        "max_rss_gib": event.get("max_rss_gib"),
        "fields": event.get("fields"),
    }
    cuda = event.get("cuda")
    if isinstance(cuda, Mapping):
        alloc_values = [
            float(value)
            for key, value in cuda.items()
            if str(key).endswith("/alloc_gib") and isinstance(value, (int, float))
        ]
        peak_values = [
            float(value)
            for key, value in cuda.items()
            if str(key).endswith("/peak_alloc_gib") and isinstance(value, (int, float))
        ]
        if alloc_values:
            digest["cuda_alloc_gib"] = max(alloc_values)
        if peak_values:
            digest["cuda_peak_alloc_gib"] = max(peak_values)
    return {
        key: _jsonable_payload(value)
        for key, value in digest.items()
        if value is not None
    }


def _read_profile_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not path.exists():
        return events
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, Mapping):
                events.append(dict(payload))
    return events


def _optional_sha256_file(path: Path) -> str | None:
    try:
        return sha256_file(path)
    except OSError:
        return None


def _finalize_profile_artifact(
    *,
    profile_jsonl_path: Path,
    profile_summary_path: Path,
    enabled: bool,
) -> dict[str, object]:
    if not enabled:
        return {}
    payload: dict[str, object] = {
        "profile_jsonl_path": str(profile_jsonl_path),
        "profile_summary_path": str(profile_summary_path),
    }
    events = _read_profile_events(profile_jsonl_path)
    payload["profile_event_count"] = len(events)
    if not events:
        profile_summary_path.unlink(missing_ok=True)
        return payload
    if events:
        annotated_events = annotate_profile_events_with_execution_phase(events)
        summary = summarize_profile_events(annotated_events)
        summary["profile_jsonl_path"] = str(profile_jsonl_path)
        summary["profile_jsonl_sha256"] = _optional_sha256_file(profile_jsonl_path)
        atomic_write_json(profile_summary_path, summary)
        payload["profile_summary"] = {
            "event_count": int(summary.get("event_count", 0)),
            "duration_s": summary.get("duration_s"),
            "open_stage_count": int(summary.get("open_stage_count", 0)),
            "max_cuda_alloc_event": summary.get("max_cuda_alloc_event"),
            "max_cuda_peak_alloc_event": summary.get("max_cuda_peak_alloc_event"),
            "max_rss_event": summary.get("max_rss_event"),
            "stage_group_summaries": list(
                summary.get("stage_group_summaries") or []
            )[:20],
            "execution_phase_summaries": summary.get("execution_phase_summaries"),
            "execution_phase_tag_summaries": summary.get("execution_phase_tag_summaries"),
            "execution_phase_stage_group_summaries": summary.get(
                "execution_phase_stage_group_summaries"
            ),
            "cuda_device_summaries": list(
                summary.get("cuda_device_summaries") or []
            )[:20],
            "plan_summaries": list(summary.get("plan_summaries") or [])[:20],
            "open_stages": list(summary.get("open_stages") or [])[:20],
            "profile_jsonl_sha256": summary.get("profile_jsonl_sha256"),
        }
        payload["last_profile_event"] = _profile_event_digest(annotated_events[-1])
        last_exception_event = next(
            (
                event
                for event in reversed(annotated_events)
                if event.get("phase") == "exception"
            ),
            None,
        )
        if last_exception_event is not None:
            payload["last_profile_exception_event"] = _profile_event_digest(
                last_exception_event
            )
    return payload


def _apply_line_graph_hpo_profile_env(
    *,
    profile_jsonl_path: Path,
    profile_summary_path: Path | None = None,
    enabled: bool,
    stage_interval_s: float | None,
    truncate: bool = True,
) -> dict[str, str | None]:
    keys = (
        "MI_PROFILE_EVENTS",
        "MI_PROFILE_JSONL",
        "MI_PROFILE_PATH",
        "MI_PROFILE_STDOUT",
        "MI_PROFILE_STAGE_INTERVAL_S",
        "MI_PROFILE_MAX_DEPTH",
    )
    previous = {key: os.environ.get(key) for key in keys}
    if enabled:
        profile_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if truncate:
            profile_jsonl_path.unlink(missing_ok=True)
        if truncate and profile_summary_path is not None:
            profile_summary_path.unlink(missing_ok=True)
        os.environ["MI_PROFILE_EVENTS"] = "1"
        os.environ["MI_PROFILE_JSONL"] = str(profile_jsonl_path)
        os.environ.pop("MI_PROFILE_PATH", None)
        os.environ["MI_PROFILE_STDOUT"] = "0"
        if stage_interval_s is not None and float(stage_interval_s) > 0.0:
            os.environ["MI_PROFILE_STAGE_INTERVAL_S"] = str(float(stage_interval_s))
        else:
            os.environ.pop("MI_PROFILE_STAGE_INTERVAL_S", None)
    else:
        os.environ["MI_PROFILE_EVENTS"] = "0"
        os.environ["MI_PROFILE_STDOUT"] = "0"
        os.environ.pop("MI_PROFILE_JSONL", None)
        os.environ.pop("MI_PROFILE_PATH", None)
        os.environ.pop("MI_PROFILE_STAGE_INTERVAL_S", None)
        os.environ.pop("MI_PROFILE_MAX_DEPTH", None)
    return previous


def _restore_line_graph_hpo_profile_env(previous: Mapping[str, str | None]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _load_source_checkout_payload(path: str | Path) -> dict[str, object] | None:
    """Load an optional frozen source-checkout contract."""
    if not str(path).strip():
        return None
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected source-checkout JSON at {path} to be an object.")
    return dict(payload)


def _source_checkout_summary(payload: Mapping[str, object] | None) -> dict[str, object]:
    if not isinstance(payload, Mapping):
        return {}
    git_payload = payload.get("git")
    tree_payload = payload.get("source_tree_digest")
    summary: dict[str, object] = {}
    if isinstance(git_payload, Mapping):
        for key in ("available", "commit", "branch", "dirty"):
            if key in git_payload:
                summary[f"git_{key}"] = git_payload[key]
    if isinstance(tree_payload, Mapping) and "sha256" in tree_payload:
        summary["source_tree_sha256"] = tree_payload["sha256"]
    return summary


def _source_checkout_source_identity(payload: object) -> dict[str, object]:
    if not isinstance(payload, Mapping):
        return {}
    git_payload = payload.get("git")
    tree_payload = payload.get("source_tree_digest")
    identity: dict[str, object] = {}
    if isinstance(git_payload, Mapping):
        for key in ("available", "commit"):
            if key in git_payload:
                identity[f"git_{key}"] = git_payload[key]
    if isinstance(tree_payload, Mapping) and "sha256" in tree_payload:
        identity["source_tree_sha256"] = tree_payload["sha256"]
    return identity


def _require_source_checkout_matches(
    *,
    expected_source_checkout: object,
    observed_source_checkout: Mapping[str, object],
) -> None:
    """Fail fast when a worker no longer matches the frozen HPO launch checkout."""
    if not isinstance(expected_source_checkout, Mapping):
        raise SourceCheckoutMismatchError(
            "source-checkout mismatch: HPO protocol is missing a frozen "
            "source_checkout contract."
        )
    expected_identity = _source_checkout_source_identity(expected_source_checkout)
    observed_identity = _source_checkout_source_identity(observed_source_checkout)
    if (
        expected_identity.get("source_tree_sha256")
        and observed_identity == expected_identity
    ):
        return
    raise SourceCheckoutMismatchError(
        "source-checkout mismatch: live worker source identity no longer matches "
        "the frozen HPO launch source_checkout contract. "
        f"expected={_source_checkout_summary(expected_source_checkout)} "
        f"observed={_source_checkout_summary(observed_source_checkout)}"
    )


def _require_source_checkout_contracts_match(
    *,
    expected_source_checkout: object,
    observed_source_checkout: object,
    surface: str,
) -> None:
    """Fail when two persisted source-checkout contracts are not identical."""
    if not isinstance(expected_source_checkout, Mapping) or not isinstance(
        observed_source_checkout,
        Mapping,
    ):
        raise SourceCheckoutMismatchError(
            "source-checkout mismatch: "
            f"{surface} is missing an object-valued source_checkout contract."
        )
    if dict(expected_source_checkout) == dict(observed_source_checkout):
        return
    raise SourceCheckoutMismatchError(
        "source-checkout mismatch: "
        f"{surface} carries a different frozen source_checkout contract. "
        f"expected={_source_checkout_summary(expected_source_checkout)} "
        f"observed={_source_checkout_summary(observed_source_checkout)}"
    )


def _hpo_failure_digest(
    payload: Mapping[str, object],
    *,
    path: Path | None = None,
) -> dict[str, object]:
    keys = (
        "backend",
        "search_profile",
        "config_idx",
        "seed",
        "fold_index",
        "protocol",
        "source_checkout",
        "observed_source_checkout",
        "feature_source",
        "feature_bank_root",
        "feature_bank_identity",
        "full_case_bank_ids",
        "train_case_ids",
        "val_case_ids",
        "trainval_case_ids",
        "test_case_ids",
        "max_steps",
        "eval_every_steps",
        "patience_evals",
        "prewarm_support_cache",
        "support_example_limit",
        "validation_example_count",
        "runtime_feature_batch_size",
        "runtime_feature_device",
        "evaluation_max_context_edges_per_batch_requested",
        "evaluation_max_context_edges_per_batch_effective",
        "expected_n_seeds",
        "error_type",
        "error",
        "cuda_oom",
        "slurm",
        "resource_request",
        "gpu_observation",
        "result_path",
        "metrics_path",
        "validation_progress_path",
        "profile_jsonl_path",
        "profile_summary_path",
        "profile_event_count",
        "profile_summary",
        "last_validation_progress_event",
        "last_validation_case_event",
        "last_profile_event",
        "last_profile_exception_event",
        "failed_fold_count",
        "failed_folds",
    )
    digest = {
        key: _jsonable_payload(payload[key])
        for key in keys
        if key in payload
    }
    for nested_key in (
        "config",
        "backend_config",
        "trainer_config",
        "modular_selection",
        "alignment_input_dim",
        "feature_attention_max_batch_size",
        "feature_attention_role_dim",
        "feature_attention_num_layers",
        "feature_attention_num_heads",
        "support_example_limit",
        "validation_example_count",
    ):
        if nested_key in payload:
            digest[nested_key] = _jsonable_payload(payload[nested_key])
    if path is not None:
        digest["path"] = str(path)
    traceback_text = payload.get("traceback")
    if isinstance(traceback_text, str) and traceback_text:
        digest["traceback_tail"] = traceback_text[-2000:]
    return digest


def _collect_failed_hpo_result_digests(
    results_dir: Path,
    *,
    pattern: str = "config_*.json",
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    for path in sorted(results_dir.glob(pattern)):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, Mapping) and "error" in payload:
            failures.append(_hpo_failure_digest(payload, path=path))
    return failures


def _collect_backend_failed_hpo_digests(
    paths: Mapping[str, Path],
) -> list[dict[str, object]]:
    failures = _collect_failed_hpo_result_digests(paths["results_dir"])
    failures.extend(
        _collect_failed_hpo_result_digests(
            paths["fold_results_dir"],
            pattern="config_*_fold*.json",
        )
    )
    return failures


def _require_failed_hpo_digests_match_protocol(
    failed_results: Sequence[Mapping[str, object]],
    *,
    protocol: Mapping[str, object],
    root: Path,
    allow_config_specific_log_study: bool = False,
) -> None:
    mismatched: list[str] = []
    expected_science_identity = _hpo_protocol_science_identity(
        protocol,
        config_specific_log_study=allow_config_specific_log_study,
    )
    for payload in failed_results:
        observed_protocol = payload.get("protocol")
        try:
            protocol_matches = isinstance(
                observed_protocol,
                Mapping,
            ) and _hpo_protocol_science_identity(
                observed_protocol,
                config_specific_log_study=allow_config_specific_log_study,
            ) == expected_science_identity
        except ValueError:
            protocol_matches = False
        if not protocol_matches:
            mismatched.append(str(payload.get("path", "<unknown>")))
            continue
        if allow_config_specific_log_study and "log_study" in observed_protocol:
            observed_config = payload.get("config")
            observed_backend = payload.get("backend")
            try:
                if (
                    not isinstance(observed_config, Mapping)
                    or type(observed_backend) is not str
                ):
                    raise ValueError("Failed LoG result lacks config identity.")
                validate_line_graph_hpo_selection_row_config(
                    payload,
                    backend=observed_backend,
                    path=str(payload.get("path", "<unknown>")),
                )
                _validate_config_bound_log_study_protocol(
                    protocol=observed_protocol,
                    config=observed_config,
                    surface=(
                        "Failed HPO result at "
                        f"{payload.get('path', '<unknown>')}"
                    ),
                )
            except ValueError:
                mismatched.append(str(payload.get("path", "<unknown>")))
    if mismatched:
        raise ValueError(
            f"Failed HPO artifacts in {root} do not match the current grouped-CV "
            "study protocol. Use a clean HPO root or remove the mixed failures: "
            + ", ".join(mismatched)
        )


def _hpo_failed_config_indices(
    failed_results: Sequence[Mapping[str, object]],
) -> list[int]:
    indices: set[int] = set()
    for payload in failed_results:
        config_idx = payload.get("config_idx")
        if isinstance(config_idx, int):
            indices.add(int(config_idx))
        elif isinstance(config_idx, str) and config_idx.lstrip("-").isdigit():
            indices.add(int(config_idx))
        failed_folds = payload.get("failed_folds")
        if isinstance(failed_folds, Sequence) and not isinstance(failed_folds, (str, bytes)):
            for fold_payload in failed_folds:
                if not isinstance(fold_payload, Mapping):
                    continue
                fold_config_idx = fold_payload.get("config_idx")
                if isinstance(fold_config_idx, int):
                    indices.add(int(fold_config_idx))
                elif isinstance(fold_config_idx, str) and fold_config_idx.lstrip("-").isdigit():
                    indices.add(int(fold_config_idx))
    return sorted(indices)


def _hpo_error_config_state(payload: Mapping[str, object]) -> str:
    """Return the terminal state represented by one failed seed result."""
    state = payload.get("config_state")
    if state in {"failed", "incomplete"}:
        return str(state)
    if payload.get("error_type") in {
        "MissingFoldResults",
        "MissingSuccessfulFoldResults",
    }:
        return "incomplete"
    return "failed"


def _hpo_error_config_indices(
    failed_results: Sequence[Mapping[str, object]],
    *,
    state: str,
) -> list[int]:
    indices: set[int] = set()
    for payload in failed_results:
        if _hpo_error_config_state(payload) != state:
            continue
        config_idx = payload.get("config_idx")
        if isinstance(config_idx, int):
            indices.add(config_idx)
        elif isinstance(config_idx, str) and config_idx.lstrip("-").isdigit():
            indices.add(int(config_idx))
    return sorted(indices)


def _hpo_failed_config_details(
    failed_results: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Return deterministic config/fold/reason identities for terminal failures."""
    by_config: dict[int, dict[tuple[int | None, str, str], dict[str, object]]] = {}
    for payload in failed_results:
        if _hpo_error_config_state(payload) != "failed":
            continue
        config_idx = payload.get("config_idx")
        if isinstance(config_idx, str) and config_idx.lstrip("-").isdigit():
            config_idx = int(config_idx)
        if not isinstance(config_idx, int):
            continue
        nested = payload.get("failed_folds")
        failures = (
            [item for item in nested if isinstance(item, Mapping)]
            if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes))
            else []
        )
        if not failures:
            failures = [payload]
        config_failures = by_config.setdefault(config_idx, {})
        for failure in failures:
            fold_index = failure.get("fold_index")
            if isinstance(fold_index, str) and fold_index.lstrip("-").isdigit():
                fold_index = int(fold_index)
            if not isinstance(fold_index, int):
                fold_index = None
            error_type = str(
                failure.get(
                    "error_type",
                    payload.get("error_type", "HPOExecutionError"),
                )
            )
            error = str(
                failure.get(
                    "error",
                    payload.get("error", "HPO execution failed."),
                )
            )
            key = (fold_index, error_type, error)
            config_failures[key] = {
                "fold_index": fold_index,
                "error_type": error_type,
                "error": error,
                "is_cuda_oom": (
                    _hpo_failure_digest_has_cuda_oom(failure)
                    or _hpo_failure_digest_has_cuda_oom(payload)
                ),
            }
    return [
        {
            "config_idx": config_idx,
            "folds": [
                failures[key]
                for key in sorted(
                    failures,
                    key=lambda item: (
                        -1 if item[0] is None else item[0],
                        item[1],
                        item[2],
                    ),
                )
            ],
        }
        for config_idx, failures in sorted(by_config.items())
    ]


def _hpo_failure_digest_has_cuda_oom(payload: Mapping[str, object]) -> bool:
    cuda_oom = payload.get("cuda_oom")
    if isinstance(cuda_oom, Mapping) and bool(cuda_oom.get("is_cuda_oom")):
        return True
    if isinstance(cuda_oom, Mapping) and cuda_oom:
        return True
    failed_folds = payload.get("failed_folds")
    if isinstance(failed_folds, Sequence) and not isinstance(
        failed_folds,
        (str, bytes),
    ):
        return any(
            isinstance(fold_payload, Mapping)
            and _hpo_failure_digest_has_cuda_oom(fold_payload)
            for fold_payload in failed_folds
        )
    error_text = "\n".join(
        str(payload.get(key, ""))
        for key in ("error_type", "error", "traceback", "traceback_tail")
    )
    return "CUDA out of memory" in error_text or "OutOfMemoryError" in error_text


def _profile_artifacts_present(payload: Mapping[str, object]) -> bool:
    event_count = payload.get("profile_event_count")
    if not isinstance(event_count, int | float) or int(event_count) <= 0:
        return False
    profile_jsonl_path = payload.get("profile_jsonl_path")
    profile_summary_path = payload.get("profile_summary_path")
    if not isinstance(profile_jsonl_path, str) or not profile_jsonl_path:
        return False
    if not isinstance(profile_summary_path, str) or not profile_summary_path:
        return False
    jsonl_path = Path(profile_jsonl_path)
    summary_path = Path(profile_summary_path)
    if not jsonl_path.exists() or not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(summary, Mapping):
        return False
    summary_event_count = summary.get("event_count")
    if not isinstance(summary_event_count, int | float):
        return False
    if int(summary_event_count) != int(event_count):
        return False
    if summary.get("profile_jsonl_path") != str(jsonl_path):
        return False
    summary_sha256 = summary.get("profile_jsonl_sha256")
    if not isinstance(summary_sha256, str) or not summary_sha256:
        return False
    return summary_sha256 == _optional_sha256_file(jsonl_path)


def _refresh_line_graph_hpo_summaries(
    *,
    output_dir: str | Path,
    search_profile: str,
    backend: str,
    modular_selection: ModularPipelineSelection,
    expected_seeds: int | None = None,
    allow_errors: bool = False,
    log_study_arm_name: str = "",
    expected_config_indices: Sequence[int] | None = None,
) -> None:
    """Refresh backend-local and root HPO summaries after a trial result changes."""
    profile = resolve_line_graph_hpo_profile(search_profile)
    try:
        aggregate_line_graph_grid(
            backend=backend,
            output_dir=str(output_dir),
            search_profile=profile,
            modular_selection=modular_selection,
            expected_seeds=expected_seeds,
            log_study_arm_name=log_study_arm_name,
            expected_config_indices=expected_config_indices,
        )
    except ValueError:
        if not allow_errors:
            raise
    if str(log_study_arm_name).strip():
        return
    root_summary_backends = (
        LINE_GRAPH_MAINTAINED_BACKENDS
        if backend in LINE_GRAPH_MAINTAINED_BACKENDS
        else (backend,)
    )
    aggregate_all_line_graph_grids(
        backends=root_summary_backends,
        output_dir=str(output_dir),
        search_profile=profile,
        modular_selection=modular_selection,
        expected_seeds=expected_seeds,
    )


def _write_hpo_dynamics_outputs(
    *,
    root_dir: Path,
    summary: dict[str, object],
) -> None:
    """Write reusable HPO dynamics artifacts for one aggregated root."""
    dynamics_summary = summarize_hpo_dynamics(summary)
    atomic_write_json(root_dir / "dynamics_summary.json", dynamics_summary)
    (root_dir / "dynamics_summary.md").write_text(
        render_hpo_dynamics_markdown(dynamics_summary)
    )


def _build_hpo_protocol_payload(
    *,
    backend: str,
    search_profile: str,
    feature_bank_root: str | Path,
    feature_source: str,
    case_ids: Sequence[str],
    full_case_bank_ids: Sequence[str],
    test_case_ids: Sequence[str],
    feature_bank_identity: Mapping[str, object],
    selection_metric: str,
    n_folds: int,
    modular_selection: Mapping[str, object] | None,
    alignment_input_dim: int | None,
    feature_attention_max_batch_size: int | None,
    feature_attention_role_dim: int | None,
    feature_attention_num_layers: int | None,
    feature_attention_num_heads: int | None,
    max_steps: int,
    eval_every_steps: int,
    patience_evals: int,
    prewarm_support_cache: bool,
    support_example_limit: int | None,
    validation_example_count: int,
    structural_split_spec_path: str | Path,
    structural_split_spec_payload: Mapping[str, object],
    held_out_skeleton_ids: Sequence[str],
    source_checkout: Mapping[str, object] | None = None,
    early_stopping_min_delta: float = LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    neuron_message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
) -> dict[str, object]:
    """Build the protocol payload that must match for HPO-result reuse."""
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        surface="Maintained grouped-CV HPO protocol",
    )
    resolved_selection_metric = _require_supported_hpo_selection_metric(
        selection_metric,
        surface="Maintained grouped-CV HPO protocol",
    )
    resolved_modular_selection = parse_persisted_modular_pipeline_selection(
        modular_selection,
        field_name="protocol modular_selection",
    )
    if resolved_modular_selection is None:
        raise ValueError(
            "HPO protocol metadata requires a strict six-axis modular_selection."
        )
    resolved_neuron_message_implementation = (
        normalize_neuron_message_implementation(neuron_message_implementation)
    )
    if (
        resolved_neuron_message_implementation
        != NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT
    ):
        raise ValueError(
            "HPO protocol factorized neuron messages require the neuron-feature "
            "selection."
        )
    resolved_alignment_input_dim = _resolve_requested_alignment_input_dim(
        modular_selection=resolved_modular_selection,
        alignment_input_dim=alignment_input_dim,
    )
    (
        resolved_support_example_limit,
        resolved_validation_example_count,
    ) = _resolve_maintained_hpo_counts(
        support_example_limit=support_example_limit,
        validation_example_count=validation_example_count,
        surface="HPO protocol metadata",
    )
    serialized_modular_selection = (
        resolved_modular_selection.to_dict()
    )
    protocol_feature_attention_max_batch_size = (
        _resolve_trial_feature_attention_max_batch_size(
            modular_selection=resolved_modular_selection,
            feature_attention_max_batch_size=feature_attention_max_batch_size,
            surface="HPO protocol metadata",
        )
    )
    protocol_feature_attention_role_dim = _resolve_protocol_feature_attention_int(
        modular_selection=resolved_modular_selection,
        value=feature_attention_role_dim,
        default=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
        key="feature_attention_role_dim",
    )
    protocol_feature_attention_num_layers = _resolve_protocol_feature_attention_int(
        modular_selection=resolved_modular_selection,
        value=feature_attention_num_layers,
        default=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
        key="feature_attention_num_layers",
    )
    protocol_feature_attention_num_heads = _resolve_protocol_feature_attention_int(
        modular_selection=resolved_modular_selection,
        value=feature_attention_num_heads,
        default=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
        key="feature_attention_num_heads",
    )
    protocol_feature_attention_contract = None
    if feature_alignment_uses_feature_attention(
        resolved_modular_selection.feature_alignment
    ):
        protocol_feature_attention_contract = (
            FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        )
    resolved_source_checkout = (
        _jsonable_payload(source_checkout)
        if source_checkout is not None
        else build_source_checkout_provenance()
    )
    if not isinstance(resolved_source_checkout, Mapping):
        raise ValueError("HPO protocol source_checkout must be an object.")
    payload = {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "backend": str(backend),
        "search_profile": str(search_profile),
        "feature_source": normalize_feature_source(feature_source),
        "feature_bank_root": (
            ""
            if normalize_feature_source(feature_source) == FEATURE_SOURCE_RUNTIME
            else str(Path(feature_bank_root))
        ),
        "case_ids": list(case_ids),
        "full_case_bank_ids": [str(case_id) for case_id in full_case_bank_ids],
        "test_case_ids": [str(case_id) for case_id in test_case_ids],
        "feature_bank_identity": dict(feature_bank_identity),
        "selection_metric": resolved_selection_metric,
        "n_folds": int(n_folds),
        "modular_selection": serialized_modular_selection,
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": normalize_graph_connectivity(
            resolved_modular_selection.graph_connectivity
        ),
        "is_graph_agnostic_control": is_graph_agnostic_connectivity(
            resolved_modular_selection.graph_connectivity
        ),
        "alignment_input_dim": (
            None
            if resolved_alignment_input_dim is None
            else int(resolved_alignment_input_dim)
        ),
        "feature_attention_max_batch_size": protocol_feature_attention_max_batch_size,
        "feature_attention_role_dim": protocol_feature_attention_role_dim,
        "feature_attention_contract": protocol_feature_attention_contract,
        "feature_attention_num_layers": protocol_feature_attention_num_layers,
        "feature_attention_num_heads": protocol_feature_attention_num_heads,
        "max_steps": int(max_steps),
        "eval_every_steps": int(eval_every_steps),
        "patience_evals": int(patience_evals),
        "early_stopping_min_delta": float(early_stopping_min_delta),
        "prewarm_support_cache": bool(prewarm_support_cache),
        "support_example_limit": resolved_support_example_limit,
        "validation_example_count": resolved_validation_example_count,
        "structural_split_spec_path": str(Path(structural_split_spec_path)),
        "structural_split_spec_payload": dict(structural_split_spec_payload),
        "held_out_skeleton_ids": [str(skeleton_id) for skeleton_id in held_out_skeleton_ids],
        "source_checkout": dict(resolved_source_checkout),
    }
    return payload


def _serialize_hpo_modular_selection(
    modular_selection: ModularPipelineSelection | Mapping[str, object] | None,
) -> dict[str, object] | None:
    if modular_selection is None:
        return None
    if isinstance(modular_selection, ModularPipelineSelection):
        return modular_selection.to_dict()
    selection = parse_persisted_modular_pipeline_selection(
        modular_selection,
        field_name="HPO protocol modular_selection",
    )
    if selection is None:
        return None
    return selection.to_dict()


def build_line_graph_hpo_protocol(
    *,
    backend: str,
    search_profile: str,
    feature_bank_root: str | Path,
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    train_case_ids: Sequence[str],
    val_case_ids: Sequence[str],
    modular_selection: ModularPipelineSelection | Mapping[str, object] | None,
    alignment_input_dim: int | None,
    max_steps: int,
    eval_every_steps: int,
    patience_evals: int,
    prewarm_support_cache: bool,
    support_example_limit: int | None = None,
    validation_example_count: int = INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
    structural_split_spec: str | Path = "",
    require_curated_atb: bool = True,
    split_manifest: object | None = None,
    feature_bank_identity: Mapping[str, object] | None = None,
    full_case_bank_ids: Sequence[str] | None = None,
    source_checkout: Mapping[str, object] | None = None,
    early_stopping_min_delta: float = LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    n_folds: int | None = None,
    neuron_message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
) -> dict[str, object]:
    """Build the exact grouped-CV protocol recorded for one maintained HPO study."""
    profile = resolve_line_graph_hpo_profile(search_profile)
    resolved_feature_source = normalize_feature_source(feature_source)
    layout = (
        None
        if resolved_feature_source == FEATURE_SOURCE_RUNTIME
        else FeatureBankLayout(Path(feature_bank_root))
    )
    structural_split_spec_path = (
        Path(structural_split_spec)
        if str(structural_split_spec).strip()
        else default_structural_split_spec_path()
    )
    structural_split_spec_payload = load_structural_split_spec(structural_split_spec_path)
    held_out_skeleton_ids = tuple(
        str(skeleton_id)
        for skeleton_id in structural_split_spec_payload.get("held_out_skeleton_ids", [])
    )
    resolved_full_case_bank_ids = _unique_case_ids(
        full_case_bank_ids
        if full_case_bank_ids is not None
        else _resolved_hpo_bank_case_ids(
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
        )
    )
    resolved_split_manifest = (
        split_manifest
        if split_manifest is not None
        else (
            _build_staged_hpo_split_manifest(
                case_ids=resolved_full_case_bank_ids,
                split_spec=structural_split_spec_payload,
                require_curated_atb=require_curated_atb,
                n_folds=n_folds,
            )
            if resolved_feature_source == FEATURE_SOURCE_RUNTIME
            else _build_grouped_hpo_split_manifest(
                layout=layout,
                case_ids=resolved_full_case_bank_ids,
                split_spec=structural_split_spec_payload,
                n_folds=n_folds,
            )
        )
    )
    if (
        n_folds is not None
        and (
            type(getattr(resolved_split_manifest, "n_folds", None)) is not int
            or resolved_split_manifest.n_folds != n_folds
        )
    ):
        raise ValueError(
            "HPO split manifest fold count differs from the selected campaign profile."
        )
    held_out_skeleton_ids = tuple(
        getattr(resolved_split_manifest, "held_out_skeleton_ids", held_out_skeleton_ids)
    )
    trainval_case_ids = _grouped_manifest_trainval_case_ids(resolved_split_manifest)
    test_case_ids = list(getattr(resolved_split_manifest, "test_case_ids", ()))
    serialized_modular_selection = _serialize_hpo_modular_selection(modular_selection)
    resolved_modular_selection = parse_persisted_modular_pipeline_selection(
        serialized_modular_selection,
        field_name="HPO protocol modular_selection",
    )
    if resolved_modular_selection is None:
        raise ValueError(
            "HPO protocol metadata requires a strict six-axis modular_selection."
        )
    resolved_alignment_input_dim = _resolve_requested_alignment_input_dim(
        modular_selection=resolved_modular_selection,
        alignment_input_dim=alignment_input_dim,
    )
    (
        resolved_support_example_limit,
        resolved_validation_example_count,
    ) = _resolve_maintained_hpo_counts(
        support_example_limit=support_example_limit,
        validation_example_count=validation_example_count,
        surface="HPO protocol metadata",
    )
    resolved_feature_bank_identity = (
        dict(feature_bank_identity)
        if feature_bank_identity is not None
        else (
            build_runtime_interpbench_content_identity(
                case_ids=trainval_case_ids,
                train_support_size=resolved_support_example_limit,
                validation_example_count=resolved_validation_example_count,
            )
            if resolved_feature_source == FEATURE_SOURCE_RUNTIME
            else build_feature_bank_content_identity(
                layout,
                benchmark="interpbench",
                case_ids=trainval_case_ids,
            )
        )
    )
    return _build_hpo_protocol_payload(
        backend=backend,
        search_profile=profile,
        feature_bank_root=feature_bank_root,
        feature_source=resolved_feature_source,
        case_ids=trainval_case_ids,
        full_case_bank_ids=resolved_full_case_bank_ids,
        test_case_ids=test_case_ids,
        feature_bank_identity=resolved_feature_bank_identity,
        selection_metric="auroc",
        n_folds=resolved_split_manifest.n_folds,
        modular_selection=serialized_modular_selection,
        alignment_input_dim=resolved_alignment_input_dim,
        feature_attention_max_batch_size=feature_attention_max_batch_size,
        feature_attention_role_dim=feature_attention_role_dim,
        feature_attention_num_layers=feature_attention_num_layers,
        feature_attention_num_heads=feature_attention_num_heads,
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        prewarm_support_cache=prewarm_support_cache,
        support_example_limit=resolved_support_example_limit,
        validation_example_count=resolved_validation_example_count,
        structural_split_spec_path=structural_split_spec_path,
        structural_split_spec_payload=structural_split_spec_payload,
        held_out_skeleton_ids=held_out_skeleton_ids,
        source_checkout=source_checkout,
        neuron_message_implementation=neuron_message_implementation,
    )


def _require_supported_hpo_selection_metric(
    value: object,
    *,
    surface: str,
) -> str:
    """Resolve one exact, supported HPO selection-metric contract."""
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{surface} requires an exact selection_metric name.")
    try:
        direction = selection_metric_direction(value)
    except KeyError as exc:
        raise ValueError(
            f"{surface} has unsupported selection_metric={value!r}."
        ) from exc
    aliases = selection_metric_aliases(value)
    if direction not in {"max", "min"} or not aliases:
        raise ValueError(
            f"{surface} has an incomplete selection-metric contract for {value!r}."
        )
    return value


def _require_hpo_result_selection_metric(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    surface: str,
) -> str:
    """Require result and exact protocol selection-metric metadata to agree."""
    selection_metric = _require_supported_hpo_selection_metric(
        protocol.get("selection_metric"),
        surface=f"{surface} protocol",
    )
    if payload.get("selection_metric") != selection_metric:
        raise ValueError(
            f"{surface} selection_metric disagrees with its exact protocol; "
            f"result={payload.get('selection_metric')!r} "
            f"protocol={selection_metric!r}."
        )
    return selection_metric


def _payload_matches_hpo_protocol(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    config: Mapping[str, object] | None = None,
) -> bool:
    """Return whether one cached payload matches the requested HPO contract."""
    existing_protocol = payload.get("protocol")
    if not isinstance(existing_protocol, Mapping):
        return False
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="Requested HPO protocol",
        )
        _require_grouped_structural_hpo_protocol(
            existing_protocol,
            surface="Cached HPO protocol",
        )
    except ValueError:
        return False
    if dict(existing_protocol) != dict(protocol):
        return False
    if payload.get("selection_metric_contract_ok") is not True:
        return False
    try:
        _require_hpo_result_selection_metric(
            payload,
            protocol=protocol,
            surface="Cached HPO result",
        )
    except ValueError:
        return False
    if config is not None and payload.get("config") != dict(config):
        return False
    if not isinstance(payload.get("fold_runs"), list) or not payload.get("fold_runs"):
        return False
    metrics_path = str(payload.get("metrics_path", "")).strip()
    if not metrics_path or not Path(metrics_path).exists():
        return False
    for fold_run in payload["fold_runs"]:
        if not isinstance(fold_run, Mapping):
            return False
        fold_metrics_path = str(fold_run.get("metrics_path", "")).strip()
        if not fold_metrics_path or not Path(fold_metrics_path).exists():
            return False
    if not _hpo_result_graph_metadata_matches(payload):
        return False
    return True


def _strict_hpo_result_graph_metadata(
    payload: Mapping[str, object],
    *,
    surface: str,
) -> tuple[str, bool]:
    protocol = payload.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError(f"{surface} is missing a protocol payload.")
    result_selection = parse_persisted_modular_pipeline_selection(
        payload.get("modular_selection"),
        field_name=f"{surface} modular_selection",
    )
    if result_selection is None:
        raise ValueError(f"{surface} is missing modular_selection metadata.")
    protocol_selection = parse_persisted_modular_pipeline_selection(
        protocol.get("modular_selection"),
        field_name=f"{surface} protocol modular_selection",
    )
    if protocol_selection is None:
        raise ValueError(f"{surface} protocol is missing modular_selection metadata.")
    if protocol_selection.to_dict() != result_selection.to_dict():
        raise ValueError(
            f"{surface} modular_selection disagrees between result and protocol. "
            f"result={result_selection.to_dict()} protocol={protocol_selection.to_dict()}."
        )
    reject_persisted_svd_processing(
        protocol.get("svd_processing"),
        field_name=f"{surface} protocol svd_processing",
    )
    reject_persisted_svd_processing(
        payload.get("svd_processing"),
        field_name=f"{surface} svd_processing",
    )
    expected_alignment_input_dim = line_graph_hpo_alignment_input_dim(result_selection)
    protocol_alignment_input_dim = _coerce_optional_alignment_input_dim(
        protocol.get("alignment_input_dim")
    )
    result_alignment_input_dim = _coerce_optional_alignment_input_dim(
        payload.get("alignment_input_dim")
    )
    if expected_alignment_input_dim is None:
        if protocol_alignment_input_dim is not None:
            raise ValueError(
                f"{surface} protocol carries alignment_input_dim for a "
                "non-feature-attention selection."
            )
        if result_alignment_input_dim is not None:
            raise ValueError(
                f"{surface} carries alignment_input_dim for a "
                "non-feature-attention selection."
            )
    else:
        if protocol_alignment_input_dim != expected_alignment_input_dim:
            raise ValueError(
                f"{surface} protocol alignment_input_dim disagrees with "
                "the maintained modular-selection contract. "
                f"protocol={protocol_alignment_input_dim!r} "
                f"expected={expected_alignment_input_dim!r}."
            )
        if result_alignment_input_dim != expected_alignment_input_dim:
            raise ValueError(
                f"{surface} alignment_input_dim disagrees with the maintained "
                "modular-selection contract. "
                f"result={result_alignment_input_dim!r} "
                f"expected={expected_alignment_input_dim!r}."
            )
    protocol_support_limit, protocol_validation_count = _resolve_maintained_hpo_counts(
        support_example_limit=protocol.get("support_example_limit"),
        validation_example_count=protocol.get("validation_example_count"),
        surface=f"{surface} protocol metadata",
    )
    if "support_example_limit" in payload:
        result_support_limit, _ = _resolve_maintained_hpo_counts(
            support_example_limit=payload.get("support_example_limit"),
            validation_example_count=protocol_validation_count,
            surface=f"{surface} result metadata",
        )
        if result_support_limit != protocol_support_limit:
            raise ValueError(
                f"{surface} support_example_limit disagrees between result and protocol."
            )
    if "validation_example_count" in payload:
        _, result_validation_count = _resolve_maintained_hpo_counts(
            support_example_limit=protocol_support_limit,
            validation_example_count=payload.get("validation_example_count"),
            surface=f"{surface} result metadata",
        )
        if result_validation_count != protocol_validation_count:
            raise ValueError(
                f"{surface} validation_example_count disagrees between result and protocol."
            )
    protocol_graph_connectivity = parse_persisted_graph_connectivity(
        protocol.get("graph_connectivity"),
        field_name=f"{surface} protocol graph_connectivity",
    )
    result_graph_connectivity = parse_persisted_graph_connectivity(
        payload.get("graph_connectivity"),
        field_name=f"{surface} graph_connectivity",
    )
    expected_graph_connectivity = result_selection.graph_connectivity
    if result_graph_connectivity != expected_graph_connectivity:
        raise ValueError(
            f"{surface} graph_connectivity disagrees with modular_selection metadata. "
            f"row={result_graph_connectivity!r} "
            f"selection={expected_graph_connectivity!r}."
        )
    if protocol_graph_connectivity != expected_graph_connectivity:
        raise ValueError(
            f"{surface} protocol graph_connectivity disagrees with "
            "modular_selection metadata. "
            f"protocol={protocol_graph_connectivity!r} "
            f"selection={expected_graph_connectivity!r}."
        )
    protocol_graph_agnostic_control = parse_persisted_graph_agnostic_flag(
        protocol.get("is_graph_agnostic_control"),
        graph_connectivity=protocol_graph_connectivity,
        field_name=f"{surface} protocol is_graph_agnostic_control",
    )
    result_graph_agnostic_control = parse_persisted_graph_agnostic_flag(
        payload.get("is_graph_agnostic_control"),
        graph_connectivity=result_graph_connectivity,
        field_name=f"{surface} is_graph_agnostic_control",
    )
    if result_graph_agnostic_control != protocol_graph_agnostic_control:
        raise ValueError(
            f"{surface} graph-agnostic-control metadata disagrees between "
            "result and protocol."
        )
    return result_graph_connectivity, result_graph_agnostic_control


def _hpo_result_graph_metadata_matches(payload: Mapping[str, object]) -> bool:
    try:
        _strict_hpo_result_graph_metadata(payload, surface="HPO result")
    except ValueError:
        return False
    return True


def line_graph_hpo_result_matches_contract(
    payload: Mapping[str, object],
    *,
    backend: str,
    config_idx: int,
    seed: int,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    """Return whether one cached HPO result matches the exact requested study contract."""
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="Cached HPO result protocol",
        )
    except ValueError:
        return False
    if str(payload.get("backend", "")) != backend:
        return False
    observed_config_idx = payload.get("config_idx")
    if type(observed_config_idx) is not int or observed_config_idx != config_idx:
        return False
    observed_seed = payload.get("seed")
    if type(observed_seed) is not int or observed_seed != seed:
        return False
    if not _payload_matches_hpo_protocol(
        payload,
        protocol=protocol,
        config=config,
    ):
        return False
    try:
        _validate_grouped_cv_seed_result(
            payload,
            protocol=protocol,
            surface="Cached HPO seed result",
        )
    except ValueError:
        return False
    return True


def _hpo_protocol_science_identity(
    protocol: Mapping[str, object],
    *,
    config_specific_log_study: bool = False,
) -> dict[str, object]:
    """Return the cross-result science identity for one exact HPO protocol."""
    identity = dict(protocol)
    feature_bank_identity = identity.get("feature_bank_identity")
    runtime_identity = (
        protocol.get("feature_source") == FEATURE_SOURCE_RUNTIME
        or (
            isinstance(feature_bank_identity, Mapping)
            and feature_bank_identity.get("feature_source")
            == "runtime_interpbench"
        )
    )
    if runtime_identity:
        if not isinstance(feature_bank_identity, Mapping):
            raise ValueError("Runtime HPO protocol lacks a feature-bank identity.")
        expected_keys = {
            "identity_schema_version",
            "feature_source",
            "data_root",
            "benchmark",
            "runtime_pool_sizes",
            "runtime_support_contract",
            "runtime_code_hashes",
            "case_ids",
            "case_content_hashes",
            "case_file_hashes",
            "combined_sha256",
        }
        if (
            set(feature_bank_identity) != expected_keys
            or feature_bank_identity.get("identity_schema_version") != 2
            or feature_bank_identity.get("feature_source") != "runtime_interpbench"
            or feature_bank_identity.get("benchmark") != "interpbench"
        ):
            raise ValueError("Runtime HPO feature-bank identity has an invalid schema.")
        data_root = feature_bank_identity.get("data_root")
        case_ids = feature_bank_identity.get("case_ids")
        case_content_hashes = feature_bank_identity.get("case_content_hashes")
        runtime_pool_sizes = feature_bank_identity.get("runtime_pool_sizes")
        runtime_support_contract = feature_bank_identity.get(
            "runtime_support_contract"
        )
        runtime_code_hashes = feature_bank_identity.get("runtime_code_hashes")
        if (
            type(data_root) is not str
            or not data_root
            or not isinstance(case_ids, list)
            or not case_ids
            or any(type(case_id) is not str or not case_id for case_id in case_ids)
            or len(set(case_ids)) != len(case_ids)
            or not isinstance(case_content_hashes, Mapping)
            or set(case_content_hashes) != set(case_ids)
            or any(
                type(case_content_hashes[case_id]) is not str
                for case_id in case_ids
            )
            or not isinstance(runtime_pool_sizes, Mapping)
            or not isinstance(runtime_support_contract, Mapping)
            or not isinstance(runtime_code_hashes, Mapping)
        ):
            raise ValueError("Runtime HPO feature-bank identity has invalid content.")
        combined = hashlib.sha256()
        combined.update(data_root.encode("utf-8"))
        combined.update(b"\0interpbench\0runtime\0")
        combined.update(
            json.dumps(dict(runtime_pool_sizes), sort_keys=True).encode("utf-8")
        )
        combined.update(b"\0")
        combined.update(
            json.dumps(
                dict(runtime_support_contract),
                sort_keys=True,
            ).encode("utf-8")
        )
        combined.update(b"\0")
        combined.update(
            json.dumps(dict(runtime_code_hashes), sort_keys=True).encode("utf-8")
        )
        for case_id in case_ids:
            combined.update(b"\0")
            combined.update(case_id.encode("utf-8"))
            combined.update(b"\0")
            combined.update(str(case_content_hashes[case_id]).encode("utf-8"))
        if feature_bank_identity.get("combined_sha256") != combined.hexdigest():
            raise ValueError("Runtime HPO feature-bank identity has an invalid digest.")
        science_feature_bank_identity = dict(feature_bank_identity)
        science_feature_bank_identity.pop("data_root")
        science_feature_bank_identity.pop("combined_sha256")
        identity["feature_bank_identity"] = science_feature_bank_identity
    if config_specific_log_study:
        log_study = identity.get("log_study")
        if isinstance(log_study, Mapping):
            if identity.get("log_study_sha256") != stable_json_sha256(log_study):
                raise ValueError("HPO protocol has an invalid log-study digest.")
            campaign_log_study = dict(log_study)
            campaign_log_study.pop("projection_manifest_sha256", None)
            identity["log_study"] = campaign_log_study
            identity.pop("log_study_sha256", None)
    return identity


def line_graph_hpo_fold_result_matches_contract(
    payload: Mapping[str, object],
    *,
    backend: str,
    config_idx: int,
    seed: int,
    fold_index: int,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    """Return whether one cached fold-shard result matches the requested contract."""
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="Cached fold-shard HPO result protocol",
        )
    except ValueError:
        return False
    if str(payload.get("backend", "")) != backend:
        return False
    for key, expected in (
        ("config_idx", config_idx),
        ("seed", seed),
        ("fold_index", fold_index),
    ):
        observed = payload.get(key)
        if type(observed) is not int or observed != expected:
            return False
    existing_protocol = payload.get("protocol")
    if not isinstance(existing_protocol, Mapping):
        return False
    try:
        _require_grouped_structural_hpo_protocol(
            existing_protocol,
            surface="Cached fold-shard HPO result protocol",
        )
    except ValueError:
        return False
    if dict(existing_protocol) != dict(protocol):
        return False
    if payload.get("selection_metric_contract_ok") is not True:
        return False
    try:
        _require_hpo_result_selection_metric(
            payload,
            protocol=protocol,
            surface="Cached fold-shard HPO result",
        )
    except ValueError:
        return False
    if payload.get("config") != dict(config):
        return False
    if not _hpo_result_graph_metadata_matches(payload):
        return False
    fold_run = payload.get("fold_run")
    if not isinstance(fold_run, Mapping):
        return False
    try:
        for key in ("metrics_path", "best_step", "best_metric", "best_metrics"):
            _require_exact_persisted_field(
                payload,
                key=key,
                expected=fold_run.get(key),
                surface="Cached fold-shard HPO result",
            )
        fold_metrics, _ = _load_grouped_cv_fold_metrics(
            fold_run,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            expected_fold_index=fold_index,
            protocol=protocol,
            selection_metric=str(payload["selection_metric"]),
            surface="Cached fold-shard HPO result",
        )
        _require_exact_persisted_field(
            payload,
            key=COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
            expected=dict(
                fold_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]
            ),
            surface="Cached fold-shard HPO result",
        )
    except (KeyError, ValueError):
        return False
    return True


def _validate_results_dir_hpo_protocol(
    *,
    results_dir: Path,
    protocol: Mapping[str, object],
    config: Mapping[str, object] | None = None,
    ignore_path: Path | None = None,
) -> None:
    """Fail closed if one HPO root mixes incompatible successful study protocols."""
    _require_grouped_structural_hpo_protocol(
        protocol,
        surface="Requested HPO results-directory protocol",
    )
    if config is not None:
        _validate_config_bound_log_study_protocol(
            protocol=protocol,
            config=config,
            surface="Requested HPO results-directory protocol",
        )
    requested_science_identity = _hpo_protocol_science_identity(
        protocol,
        config_specific_log_study=True,
    )
    mismatched: list[str] = []
    ignored = ignore_path.resolve() if ignore_path is not None else None
    for path in sorted(results_dir.glob("config_*.json")):
        if ignored is not None and path.resolve() == ignored:
            continue
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, Mapping) or "error" in payload:
            continue
        if not _is_supported_hpo_result_payload(payload):
            mismatched.append(path.name)
            continue
        existing_protocol = payload.get("protocol")
        existing_config = payload.get("config")
        existing_backend = payload.get("backend")
        try:
            protocol_matches = isinstance(
                existing_protocol,
                Mapping,
            ) and _hpo_protocol_science_identity(
                existing_protocol,
                config_specific_log_study=True,
            ) == requested_science_identity
        except ValueError:
            protocol_matches = False
        if (
            not protocol_matches
            or not isinstance(existing_config, Mapping)
            or type(existing_backend) is not str
        ):
            mismatched.append(path.name)
            continue
        try:
            validate_line_graph_hpo_selection_row_config(
                payload,
                backend=existing_backend,
                path=path,
            )
            _validate_config_bound_log_study_protocol(
                protocol=existing_protocol,
                config=existing_config,
                surface=f"Successful HPO result at {path}",
            )
            if not _payload_matches_hpo_protocol(
                payload,
                protocol=existing_protocol,
                config=existing_config,
            ):
                raise ValueError("Successful HPO result does not match its protocol.")
            _validate_grouped_cv_seed_result(
                payload,
                protocol=existing_protocol,
                surface=f"Successful HPO result at {path}",
            )
        except ValueError:
            mismatched.append(path.name)
    if mismatched:
        raise ValueError(
            "Output directory already contains incompatible successful HPO results. "
            "Use a clean HPO root or remove the mixed results: "
            + ", ".join(mismatched)
        )


def _validate_config_bound_log_study_protocol(
    *,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
    surface: str,
) -> None:
    """Validate LoG protocol fields whose values are config-specific."""
    arm_name = config.get("log_study_arm_name")
    if arm_name is None:
        if "log_study" in protocol or "log_study_sha256" in protocol:
            raise ValueError(f"{surface} carries an unexpected LoG study contract.")
        return
    if type(arm_name) is not str or not arm_name:
        raise ValueError(f"{surface} requires a literal LoG arm name.")
    log_study = protocol.get("log_study")
    if not isinstance(log_study, Mapping):
        raise ValueError(f"{surface} is missing its LoG study contract.")
    if protocol.get("log_study_sha256") != stable_json_sha256(log_study):
        raise ValueError(f"{surface} has an invalid LoG study digest.")
    config_backend = config.get("backend")
    if type(config_backend) is not str or protocol.get("backend") != config_backend:
        raise ValueError(f"{surface} backend disagrees with its config.")
    manifest_binding = log_study.get("manifest")
    arm_binding = log_study.get("arm")
    if (
        not isinstance(manifest_binding, Mapping)
        or not isinstance(arm_binding, Mapping)
        or arm_binding.get("arm_name") != arm_name
    ):
        raise ValueError(f"{surface} LoG arm binding disagrees with its config.")
    expected_manifest_sha = config.get("log_study_manifest_sha256")
    expected_arm_sha = config.get("log_study_arm_sha256")
    expected_operator_sha = config.get("log_study_operator_contract_sha256")
    operator_contract = log_study.get("operator_contract")
    if (
        type(expected_manifest_sha) is not str
        or manifest_binding.get("manifest_sha256") != expected_manifest_sha
        or arm_binding.get("manifest_sha256") != expected_manifest_sha
        or type(expected_arm_sha) is not str
        or arm_binding.get("arm_sha256") != expected_arm_sha
        or type(expected_operator_sha) is not str
        or arm_binding.get("operator_contract_sha256") != expected_operator_sha
        or not isinstance(operator_contract, Mapping)
        or stable_json_sha256(operator_contract) != expected_operator_sha
    ):
        raise ValueError(f"{surface} LoG arm digests disagree with its config.")
    expected_projection_sha = config.get("log_study_projection_manifest_sha256")
    if config_backend == "dagformer":
        attention_backend = config.get("dagformer_attention_backend")
        if attention_backend == "factorized":
            if (
                type(expected_projection_sha) is not str
                or not re.fullmatch(r"[0-9a-f]{64}", expected_projection_sha)
                or log_study.get("projection_manifest_sha256")
                != expected_projection_sha
            ):
                raise ValueError(
                    f"{surface} projection-manifest digest disagrees with its config."
                )
            expected_tau = config.get("dagformer_tau")
            if (
                type(expected_tau) is not float
                or type(log_study.get("dagformer_tau")) is not float
                or log_study.get("dagformer_tau") != expected_tau
            ):
                raise ValueError(f"{surface} dagformer_tau disagrees with its config.")
        elif attention_backend == "quadratic":
            if (
                expected_projection_sha is not None
                or "projection_manifest_sha256" in log_study
                or "dagformer_tau" in config
                or "dagformer_tau" in log_study
            ):
                raise ValueError(
                    f"{surface} quadratic DAGformer carries factorized identity."
                )
        else:
            raise ValueError(f"{surface} has an unsupported DAGformer operator.")
    elif (
        expected_projection_sha is not None
        or "projection_manifest_sha256" in log_study
        or "dagformer_tau" in config
        or "dagformer_tau" in log_study
    ):
        raise ValueError(f"{surface} non-DAGformer row carries DAGformer identity.")


def _is_supported_hpo_result_payload(payload: Mapping[str, object]) -> bool:
    """Return whether one result payload belongs to the maintained grouped-CV protocol."""
    protocol = payload.get("protocol")
    if not isinstance(protocol, Mapping):
        return False
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="Successful HPO result protocol",
        )
    except ValueError:
        return False
    return True


def _is_better_hpo_row(
    candidate: dict[str, object],
    incumbent: dict[str, object] | None,
    *,
    selection_metric: str,
) -> bool:
    """Return whether one aggregated HPO row is better than the current incumbent.

    The comparison is a deterministic total order independent of iteration
    order: the selection metric decides in its direction, metric ties break on
    the lowest ``config_idx``, and the (practically unreachable) config_idx tie
    breaks on the lowest canonical config-content hash. The lowest-config_idx
    winner therefore holds without ascending-index iteration.
    """
    if incumbent is None:
        return True
    direction = selection_metric_direction(selection_metric)
    if direction not in {"max", "min"}:
        raise ValueError(
            f"Unsupported HPO selection direction {direction!r} for {selection_metric!r}."
        )
    candidate_metric = float(candidate["mean_best_metric"])
    incumbent_metric = float(incumbent["mean_best_metric"])
    if candidate_metric != incumbent_metric:
        if direction == "max":
            return candidate_metric > incumbent_metric
        return candidate_metric < incumbent_metric
    return _hpo_row_tie_break_key(candidate) < _hpo_row_tie_break_key(incumbent)


def _aggregate_metric_dicts(
    rows: Sequence[tuple[dict[str, float], float]],
) -> dict[str, float]:
    """Aggregate fold metric dicts with explicit positive weights."""
    if not rows:
        return {}
    keys = sorted({key for metrics, _weight in rows for key in metrics})
    aggregated: dict[str, float] = {}
    for key in keys:
        values = [
            (float(metrics[key]), float(weight))
            for metrics, weight in rows
            if key in metrics and float(weight) > 0.0
        ]
        if not values:
            continue
        if key in _ADDITIVE_FOLD_METRIC_KEYS:
            aggregated[key] = sum(value for value, _weight in values)
            continue
        weighted_sum = sum(value * weight for value, weight in values)
        total_weight = sum(weight for _value, weight in values)
        if total_weight > 0.0:
            aggregated[key] = weighted_sum / total_weight
    for mean_key, (total_key, count_key) in _MEAN_FROM_TOTAL_KEYS.items():
        total_value = aggregated.get(total_key)
        count_value = aggregated.get(count_key)
        if total_value is None or count_value is None or count_value <= 0.0:
            continue
        aggregated[mean_key] = float(total_value) / float(count_value)
    return aggregated


def _fold_group_count(diagnostics: Mapping[str, object] | None) -> float:
    if not isinstance(diagnostics, Mapping):
        raise ValueError(
            "Grouped-CV fold diagnostics must be a mapping with an explicit "
            "positive n_val_leakage_groups value."
        )
    if "n_val_exact_classes" in diagnostics:
        raise ValueError(
            "Grouped-CV fold diagnostics use stale exact-circuit vocabulary "
            "`n_val_exact_classes`; use `n_val_leakage_groups`."
        )
    if "n_val_leakage_groups" not in diagnostics:
        raise ValueError(
            "Grouped-CV fold diagnostics require explicit "
            "`n_val_leakage_groups`; legacy `n_val_groups` and implicit unit "
            "weights are not valid for protocol v12."
        )
    value = diagnostics["n_val_leakage_groups"]
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            "Grouped-CV n_val_leakage_groups must be finite and positive."
        )
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(
            "Grouped-CV n_val_leakage_groups must be finite and positive."
        )
    return resolved


_FATAL_CUDA_CONTEXT_PATTERNS = (
    "device-side assert",
    "device side assert",
    "illegal memory access",
    "cuda error",
    "cuda out of memory",
    "outofmemoryerror",
    "xid",
    "ecc",
)


def _is_fatal_cuda_context_failure(exc: BaseException) -> bool:
    """Return whether CUDA cleanup could mask or compound the primary failure."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(pattern in text for pattern in _FATAL_CUDA_CONTEXT_PATTERNS)


def _cleanup_grouped_cv_fold_state(
    *,
    device: str,
    setup: object | None = None,
    fatal_cuda_context: bool = False,
) -> None:
    if fatal_cuda_context:
        return
    model = getattr(setup, "model", None)
    if model is not None and str(device).startswith("cuda"):
        try:
            model.to("cpu")
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def _aggregate_history(
    histories: Sequence[Sequence[Mapping[str, object]]],
    *,
    weights: Sequence[float],
    expected_n_folds: int | None = None,
) -> list[dict[str, object]]:
    """Aggregate per-step metric histories across grouped-CV folds."""
    by_step: dict[int, list[tuple[Mapping[str, object], float]]] = {}
    for history, weight in zip(histories, weights):
        resolved_weight = float(weight)
        if resolved_weight <= 0.0:
            continue
        for item in history:
            if not isinstance(item, Mapping):
                continue
            step = int(item.get("step", 0))
            metrics = item.get("metrics", {})
            if not isinstance(metrics, Mapping):
                continue
            by_step.setdefault(step, []).append((metrics, resolved_weight))
    aggregated_history: list[dict[str, object]] = []
    for step in sorted(by_step):
        metrics_rows = [
            ({key: float(value) for key, value in metrics.items()}, weight)
            for metrics, weight in by_step[step]
        ]
        aggregated_history.append(
            {
                "step": step,
                "metrics": _aggregate_metric_dicts(metrics_rows),
                "n_folds_present": len(metrics_rows),
                "fold_weight_sum": sum(weight for _metrics, weight in by_step[step]),
                **(
                    {
                        "expected_n_folds": int(expected_n_folds),
                        "is_full_fold_coverage": len(metrics_rows) == int(expected_n_folds),
                    }
                    if expected_n_folds is not None
                    else {}
                ),
            }
        )
    return aggregated_history


def _require_case_id_list(value: object, *, surface: str) -> list[str]:
    """Return one literal persisted case-ID list."""
    if not isinstance(value, list) or any(
        type(case_id) is not str or not case_id for case_id in value
    ):
        raise ValueError(f"{surface} requires a literal list of non-empty case IDs.")
    return list(value)


def _resolve_aggregate_case_identities(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    surface: str,
) -> tuple[list[str], list[str]]:
    """Resolve protocol-first case identities and reject ambiguous duplicates."""

    def _resolve_identity(
        *,
        protocol_key: str,
        top_level_keys: Sequence[str],
    ) -> list[str]:
        def _require_nonempty_case_ids(value: object, *, location: str) -> list[str]:
            resolved = _require_case_id_list(value, surface=location)
            if not resolved:
                raise ValueError(f"{location} requires at least one case ID.")
            return resolved

        if protocol_key in protocol:
            canonical = _require_nonempty_case_ids(
                protocol[protocol_key],
                location=f"{surface} protocol {protocol_key}",
            )
        else:
            fallback_key = next(
                (key for key in top_level_keys if key in payload),
                None,
            )
            if fallback_key is None:
                raise ValueError(
                    f"{surface} is missing protocol {protocol_key} and all "
                    "supported top-level compatibility fields."
                )
            canonical = _require_nonempty_case_ids(
                payload[fallback_key],
                location=f"{surface} top-level {fallback_key}",
            )

        for key in top_level_keys:
            if key not in payload:
                continue
            observed = _require_nonempty_case_ids(
                payload[key],
                location=f"{surface} top-level {key}",
            )
            if observed != canonical:
                raise ValueError(
                    f"{surface} top-level {key} disagrees with the canonical "
                    f"{protocol_key} identity."
                )
        return canonical

    case_ids = _resolve_identity(
        protocol_key="case_ids",
        top_level_keys=(
            "case_ids",
            "trainval_case_ids",
            "train_case_ids",
            "val_case_ids",
        ),
    )
    full_case_bank_ids = _resolve_identity(
        protocol_key="full_case_bank_ids",
        top_level_keys=("full_case_bank_ids",),
    )
    return case_ids, full_case_bank_ids


def _require_exact_persisted_field(
    payload: Mapping[str, object],
    *,
    key: str,
    expected: object,
    surface: str,
) -> None:
    """Require exact persisted type and value equality for one contract field."""
    observed = payload.get(key)
    if type(observed) is not type(expected) or observed != expected:
        raise ValueError(
            f"{surface} has mismatched {key}; expected {expected!r}, "
            f"observed {observed!r}."
        )


def _require_grouped_cv_component_edge_pipeline_contract(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    modular_selection: ModularPipelineSelection,
    surface: str,
) -> dict[str, object]:
    """Require the exact pipeline contract selected by the grouped-CV config."""
    endpoint_pooling_value = protocol.get("endpoint_pooling")
    endpoint_combiner_value = protocol.get("endpoint_combiner")
    for key, value in (
        ("endpoint_pooling", endpoint_pooling_value),
        ("endpoint_combiner", endpoint_combiner_value),
    ):
        if value is not None and (type(value) is not str or not value):
            raise ValueError(
                f"{surface} protocol requires a literal non-empty {key} when set."
            )
    endpoint_pooling = (
        None if endpoint_pooling_value is None else str(endpoint_pooling_value)
    )
    endpoint_combiner = (
        None if endpoint_combiner_value is None else str(endpoint_combiner_value)
    )
    try:
        expected = current_component_edge_pipeline_contract(
            modular_selection,
            endpoint_pooling=endpoint_pooling,
            endpoint_combiner=endpoint_combiner,
        )
    except ValueError as exc:
        raise ValueError(
            f"{surface} protocol has invalid component-edge readout settings."
        ) from exc
    if not component_edge_pipeline_contract_matches_expected(
        payload,
        modular_selection=modular_selection,
        endpoint_pooling=endpoint_pooling,
        endpoint_combiner=endpoint_combiner,
    ):
        raise ValueError(
            f"{surface} has a missing or mismatched "
            f"{COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD}."
        )
    _require_exact_persisted_field(
        payload,
        key=COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
        expected=expected,
        surface=surface,
    )
    return expected


def _load_grouped_cv_fold_metrics(
    fold_run: Mapping[str, object],
    *,
    backend: str,
    config_idx: int,
    seed: int,
    expected_fold_index: int,
    protocol: Mapping[str, object],
    selection_metric: str,
    surface: str,
) -> tuple[dict[str, object], list[Mapping[str, object]]]:
    """Load one fold metrics artifact only after binding its full HPO contract."""
    (
        max_steps,
        eval_every_steps,
        patience_evals,
        early_stopping_min_delta,
    ) = _require_grouped_structural_hpo_protocol(
        protocol,
        surface=f"{surface} protocol",
    )
    _require_exact_persisted_field(
        protocol,
        key="backend",
        expected=backend,
        surface=f"{surface} protocol",
    )
    resolved_selection_metric = _require_supported_hpo_selection_metric(
        protocol.get("selection_metric"),
        surface=f"{surface} protocol",
    )
    if selection_metric != resolved_selection_metric:
        raise ValueError(
            f"{surface} selection_metric disagrees with its protocol; "
            f"requested={selection_metric!r} protocol={resolved_selection_metric!r}."
        )
    modular_selection = protocol.get("modular_selection")
    if not isinstance(modular_selection, Mapping):
        raise ValueError(f"{surface} protocol is missing modular_selection metadata.")
    serialized_modular_selection = dict(modular_selection)
    resolved_modular_selection = parse_persisted_modular_pipeline_selection(
        serialized_modular_selection,
        field_name=f"{surface} protocol modular_selection",
    )
    if resolved_modular_selection is None:
        raise ValueError(f"{surface} protocol is missing modular_selection metadata.")
    protocol_case_ids = _require_case_id_list(
        protocol.get("case_ids"),
        surface=f"{surface} protocol case_ids",
    )
    fold_index = fold_run.get("fold_index")
    if (
        type(fold_index) is not int
        or fold_index < 0
        or fold_index != expected_fold_index
    ):
        raise ValueError(
            f"{surface} fold_index disagrees with its enclosing fold; "
            f"expected={expected_fold_index!r} observed={fold_index!r}."
        )
    train_case_ids = _require_case_id_list(
        fold_run.get("train_case_ids"),
        surface=f"{surface} train_case_ids",
    )
    val_case_ids = _require_case_id_list(
        fold_run.get("val_case_ids"),
        surface=f"{surface} val_case_ids",
    )
    raw_metrics_path = fold_run.get("metrics_path")
    if type(raw_metrics_path) is not str or not raw_metrics_path.strip():
        raise ValueError(f"{surface} is missing its literal metrics_path.")
    metrics_path = Path(raw_metrics_path)
    if not metrics_path.is_file():
        raise ValueError(f"{surface} metrics artifact does not exist at {metrics_path}.")
    try:
        metrics_payload = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{surface} metrics artifact is unreadable at {metrics_path}.") from exc
    if not isinstance(metrics_payload, Mapping):
        raise ValueError(f"{surface} metrics artifact must contain a mapping.")
    metrics_payload = dict(metrics_payload)
    artifact_metrics_path = metrics_payload.get("metrics_path")
    if type(artifact_metrics_path) is not str or (
        Path(artifact_metrics_path).resolve() != metrics_path.resolve()
    ):
        raise ValueError(
            f"{surface} metrics artifact is not bound to its referenced path; "
            f"reference={metrics_path} artifact={artifact_metrics_path!r}."
        )
    for key, expected in (
        ("backend", backend),
        ("modular_selection", serialized_modular_selection),
        ("case_ids", train_case_ids),
    ):
        _require_exact_persisted_field(
            metrics_payload,
            key=key,
            expected=expected,
            surface=f"{surface} metrics artifact",
        )
    _require_grouped_cv_component_edge_pipeline_contract(
        metrics_payload,
        protocol=protocol,
        modular_selection=resolved_modular_selection,
        surface=f"{surface} metrics artifact",
    )
    trainer_config = metrics_payload.get("trainer_config")
    if not isinstance(trainer_config, Mapping):
        raise ValueError(f"{surface} metrics artifact is missing trainer_config.")
    embedded_protocol = trainer_config.get("protocol")
    if not isinstance(embedded_protocol, Mapping):
        raise ValueError(f"{surface} trainer_config is missing its exact protocol.")
    _require_grouped_structural_hpo_protocol(
        embedded_protocol,
        surface=f"{surface} trainer_config protocol",
    )
    if dict(embedded_protocol) != dict(protocol):
        raise ValueError(f"{surface} trainer_config protocol is stale or swapped.")
    for key, expected in (
        ("backend", backend),
        ("config_idx", config_idx),
        ("seed", seed),
        ("fold_index", fold_index),
        ("case_ids", protocol_case_ids),
        ("train_case_ids", train_case_ids),
        ("val_case_ids", val_case_ids),
        ("modular_selection", serialized_modular_selection),
        ("selection_metric", selection_metric),
        ("max_steps", max_steps),
        ("eval_every_steps", eval_every_steps),
        ("patience_evals", patience_evals),
        ("early_stopping_min_delta", early_stopping_min_delta),
    ):
        _require_exact_persisted_field(
            trainer_config,
            key=key,
            expected=expected,
            surface=f"{surface} trainer_config",
        )
    fold_best_step = fold_run.get("best_step")
    if (
        type(fold_best_step) is not int
        or fold_best_step <= 0
        or fold_best_step > max_steps
        or (fold_best_step != max_steps and fold_best_step % eval_every_steps != 0)
    ):
        raise ValueError(f"{surface} has an invalid scheduled fold best_step.")
    _require_exact_persisted_field(
        metrics_payload,
        key="best_step",
        expected=fold_best_step,
        surface=f"{surface} metrics artifact",
    )
    fold_best_metric = fold_run.get("best_metric")
    artifact_best_metric = metrics_payload.get("best_metric")
    for value in (fold_best_metric, artifact_best_metric):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"{surface} requires finite literal fold best_metric values.")
    if type(artifact_best_metric) is not type(fold_best_metric) or artifact_best_metric != fold_best_metric:
        raise ValueError(f"{surface} metrics artifact best_metric is stale or swapped.")
    fold_best_metrics = fold_run.get("best_metrics")
    artifact_best_metrics = metrics_payload.get("best_metrics")
    if not isinstance(fold_best_metrics, Mapping) or not isinstance(
        artifact_best_metrics, Mapping
    ):
        raise ValueError(f"{surface} requires fold best_metrics mappings.")
    if dict(artifact_best_metrics) != dict(fold_best_metrics):
        raise ValueError(f"{surface} metrics artifact best_metrics are stale or swapped.")
    validation_history = metrics_payload.get("validation_history")
    if not isinstance(validation_history, list) or not validation_history:
        raise ValueError(f"{surface} metrics artifact has no validation_history.")
    return metrics_payload, validation_history


def _select_grouped_cv_common_step(
    fold_runs: Sequence[Mapping[str, object]],
    *,
    backend: str,
    config_idx: int,
    seed: int,
    protocol: Mapping[str, object],
    selection_metric: str,
) -> tuple[int, float, dict[str, float]]:
    """Select one fold-covered validation step for grouped-CV duration."""
    (
        max_steps,
        eval_every_steps,
        patience_evals,
        early_stopping_min_delta,
    ) = _require_grouped_structural_hpo_protocol(
        protocol,
        surface="Grouped-CV common-step selection protocol",
    )
    if not fold_runs:
        raise ValueError("Grouped-CV step selection requires at least one fold run.")
    direction = selection_metric_direction(selection_metric)
    protocol_science_identity = _hpo_protocol_science_identity(protocol)
    histories: list[dict[int, Mapping[str, object]]] = []
    weights: list[float] = []
    fold_pipeline_contract: dict[str, object] | None = None
    for fold_position, fold_run in enumerate(fold_runs):
        fold_protocol = fold_run.get("protocol")
        if not isinstance(fold_protocol, Mapping):
            raise ValueError(
                "Grouped-CV step selection requires each fold run's exact protocol."
            )
        if _hpo_protocol_science_identity(
            fold_protocol,
        ) != protocol_science_identity:
            raise ValueError(
                "Grouped-CV fold protocols carry different science identities."
            )
        diagnostics = fold_run.get("diagnostics", {})
        weight = _fold_group_count(
            diagnostics if isinstance(diagnostics, Mapping) else {}
        )
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                "Grouped-CV fold validation weight must be finite and positive; "
                f"fold_position={fold_position} weight={weight!r}."
            )
        metrics_payload, validation_history = _load_grouped_cv_fold_metrics(
            fold_run,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            expected_fold_index=fold_position,
            protocol=fold_protocol,
            selection_metric=selection_metric,
            surface=f"Grouped-CV fold at position {fold_position}",
        )
        observed_pipeline_contract = dict(
            metrics_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]
        )
        if fold_pipeline_contract is None:
            fold_pipeline_contract = observed_pipeline_contract
        elif observed_pipeline_contract != fold_pipeline_contract:
            raise ValueError(
                "Grouped-CV fold component-edge pipeline contracts disagree."
            )

        metrics_by_step: dict[int, Mapping[str, object]] = {}
        observed_steps: list[int] = []
        best_metric = -math.inf if direction == "max" else math.inf
        stale_evals = 0
        patience_trigger_step: int | None = None
        for history_position, item in enumerate(validation_history):
            if not isinstance(item, Mapping):
                raise ValueError(
                    "Grouped-CV validation history entries must be mappings; "
                    f"fold_position={fold_position} history_position={history_position}."
                )
            raw_step = item.get("step")
            if isinstance(raw_step, bool) or not isinstance(raw_step, int):
                raise ValueError(
                    "Grouped-CV validation history contains an invalid step; "
                    f"fold_position={fold_position} history_position={history_position}."
                )
            step = raw_step
            if step <= 0 or (observed_steps and step <= observed_steps[-1]):
                raise ValueError(
                    "Grouped-CV validation history steps must be positive, unique, "
                    "and strictly increasing; "
                    f"fold_position={fold_position} step={step}."
                )
            if step > int(max_steps) or (
                step != int(max_steps) and step % int(eval_every_steps) != 0
            ):
                raise ValueError(
                    "Grouped-CV validation history step violates the evaluation schedule; "
                    f"fold_position={fold_position} step={step} "
                    f"max_steps={int(max_steps)} "
                    f"eval_every_steps={int(eval_every_steps)}."
                )
            metrics = item.get("metrics")
            if not isinstance(metrics, Mapping):
                raise ValueError(
                    "Grouped-CV validation history entry is missing metrics; "
                    f"fold_position={fold_position} step={step}."
                )
            metric_value = resolve_selection_metric_value(metrics, selection_metric)
            if metric_value is None or not math.isfinite(float(metric_value)):
                raise ValueError(
                    "Grouped-CV validation history is missing a finite selection metric; "
                    f"fold_position={fold_position} step={step} "
                    f"selection_metric={selection_metric!r}."
                )
            raw_snapshot_group_count = metrics.get("val_group_count")
            if (
                isinstance(raw_snapshot_group_count, bool)
                or not isinstance(raw_snapshot_group_count, Real)
            ):
                raise ValueError(
                    "Grouped-CV validation-history val_group_count must be a "
                    "finite, positive real number; "
                    f"fold_position={fold_position} step={step} "
                    f"val_group_count={raw_snapshot_group_count!r}."
                )
            snapshot_group_count = float(raw_snapshot_group_count)
            if not math.isfinite(snapshot_group_count) or snapshot_group_count <= 0.0:
                raise ValueError(
                    "Grouped-CV validation-history val_group_count must be a "
                    "finite, positive real number; "
                    f"fold_position={fold_position} step={step} "
                    f"val_group_count={raw_snapshot_group_count!r}."
                )
            if snapshot_group_count != weight:
                raise ValueError(
                    "Grouped-CV validation-history val_group_count must equal the "
                    "fold's explicit n_val_leakage_groups; "
                    f"fold_position={fold_position} step={step} "
                    f"val_group_count={metrics.get('val_group_count')!r} "
                    f"n_val_leakage_groups={weight!r}."
                )
            resolved_metric = float(metric_value)
            improved = (
                resolved_metric
                > best_metric + float(early_stopping_min_delta)
                if direction == "max"
                else resolved_metric
                < best_metric - float(early_stopping_min_delta)
            )
            if improved:
                best_metric = resolved_metric
                stale_evals = 0
            else:
                stale_evals += 1
            if stale_evals >= int(patience_evals):
                patience_trigger_step = step
                if history_position != len(validation_history) - 1:
                    raise ValueError(
                        "Grouped-CV validation history continues after patience first "
                        f"triggers; fold_position={fold_position} step={step}."
                    )
            observed_steps.append(step)
            metrics_by_step[step] = metrics

        terminal_step = observed_steps[-1]
        expected_steps = list(
            range(int(eval_every_steps), terminal_step + 1, int(eval_every_steps))
        )
        if terminal_step == int(max_steps) and (
            not expected_steps or expected_steps[-1] != terminal_step
        ):
            expected_steps.append(terminal_step)
        if observed_steps != expected_steps:
            raise ValueError(
                "Grouped-CV validation history must cover every scheduled evaluation "
                f"through its terminal step; fold_position={fold_position} "
                f"expected={expected_steps} observed={observed_steps}."
            )
        if terminal_step != int(max_steps) and patience_trigger_step is None:
            raise ValueError(
                "Grouped-CV validation history ended before max_steps without reaching "
                f"patience; fold_position={fold_position} terminal_step={terminal_step}."
            )
        histories.append(metrics_by_step)
        weights.append(weight)

    common_steps = set(histories[0])
    for history in histories[1:]:
        common_steps.intersection_update(history)
    if not common_steps:
        raise ValueError(
            "Grouped-CV validation histories have no common step with full fold coverage."
        )

    candidates: list[tuple[int, float, dict[str, float]]] = []
    total_weight = sum(weights)
    for step in sorted(common_steps):
        metrics_rows = [
            (
                {str(key): float(value) for key, value in history[step].items()},
                weight,
            )
            for history, weight in zip(histories, weights, strict=True)
        ]
        selected_values = [
            resolve_selection_metric_value(history[step], selection_metric)
            for history in histories
        ]
        if any(value is None for value in selected_values):  # pragma: no cover
            raise ValueError(
                "Grouped-CV validation history lost its validated selection metric."
            )
        metric_value = sum(
            float(value) * weight
            for value, weight in zip(selected_values, weights, strict=True)
            if value is not None
        ) / total_weight
        aggregated_metrics = _aggregate_metric_dicts(metrics_rows)
        for alias in selection_metric_aliases(selection_metric):
            aggregated_metrics[alias] = metric_value
        candidates.append((step, float(metric_value), aggregated_metrics))

    if direction == "max":
        return min(candidates, key=lambda candidate: (-candidate[1], candidate[0]))
    return min(candidates, key=lambda candidate: (candidate[1], candidate[0]))


def _require_selected_metric_mapping(
    observed: object,
    *,
    expected: Mapping[str, float],
    surface: str,
) -> dict[str, float]:
    """Require one complete finite metric mapping to match recomputed values."""
    if not isinstance(observed, Mapping) or set(observed) != set(expected):
        raise ValueError(
            f"{surface} keys do not match recomputed grouped-CV selected metrics."
        )
    resolved: dict[str, float] = {}
    for key, expected_value in expected.items():
        value = observed.get(key)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{surface} has non-numeric metric {key}={value!r}.")
        resolved_value = float(value)
        if not math.isfinite(resolved_value) or resolved_value != float(expected_value):
            raise ValueError(
                f"{surface} metric {key!r} disagrees with recomputation; "
                f"stored={value!r} recomputed={expected_value!r}."
            )
        resolved[str(key)] = resolved_value
    return resolved


def _validate_grouped_cv_seed_result(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    surface: str,
) -> tuple[int, float, dict[str, float]]:
    """Validate one seed result by recomputing selection from bound fold histories."""
    if payload.get("selection_metric_contract_ok") is not True:
        raise ValueError(
            f"{surface} is missing strict selection-metric contract metadata."
        )
    (
        max_steps,
        eval_every_steps,
        _patience_evals,
        _early_stopping_min_delta,
    ) = _require_grouped_structural_hpo_protocol(
        protocol,
        surface=f"{surface} protocol",
    )
    backend = payload.get("backend")
    if type(backend) is not str:
        raise ValueError(f"{surface} requires a literal backend.")
    _require_exact_persisted_field(
        protocol,
        key="backend",
        expected=backend,
        surface=f"{surface} protocol",
    )
    config_idx = payload.get("config_idx")
    seed = payload.get("seed")
    if type(config_idx) is not int or config_idx < 0:
        raise ValueError(f"{surface} requires a literal non-negative config_idx.")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"{surface} requires a literal non-negative seed.")
    selection_metric = _require_hpo_result_selection_metric(
        payload,
        protocol=protocol,
        surface=surface,
    )
    fold_runs = payload.get("fold_runs")
    if not isinstance(fold_runs, list) or not fold_runs or any(
        not isinstance(fold_run, Mapping) for fold_run in fold_runs
    ):
        raise ValueError(f"{surface} requires non-empty fold_runs mappings.")
    protocol_n_folds = protocol.get("n_folds")
    if type(protocol_n_folds) is not int or protocol_n_folds <= 0:
        raise ValueError(f"{surface} protocol requires literal positive n_folds.")
    _require_exact_persisted_field(
        payload,
        key="n_folds",
        expected=protocol_n_folds,
        surface=surface,
    )
    if len(fold_runs) != protocol_n_folds:
        raise ValueError(
            f"{surface} fold count disagrees with its protocol; "
            f"fold_runs={len(fold_runs)} n_folds={protocol_n_folds}."
        )
    observed_fold_indices = [fold_run.get("fold_index") for fold_run in fold_runs]
    if observed_fold_indices != list(range(protocol_n_folds)):
        raise ValueError(
            f"{surface} fold_runs must be ordered exactly by fold_index; "
            f"observed={observed_fold_indices}."
        )
    recomputed_step, recomputed_metric, recomputed_metrics = (
        _select_grouped_cv_common_step(
            fold_runs,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            protocol=protocol,
            selection_metric=selection_metric,
        )
    )
    stored_step = payload.get("best_step")
    if (
        type(stored_step) is not int
        or stored_step <= 0
        or stored_step > max_steps
        or (stored_step != max_steps and stored_step % eval_every_steps != 0)
    ):
        raise ValueError(f"{surface} requires a literal scheduled integer best_step.")
    if stored_step != recomputed_step:
        raise ValueError(
            f"{surface} best_step disagrees with fold-history recomputation; "
            f"stored={stored_step} recomputed={recomputed_step}."
        )
    stored_metric = payload.get("best_metric")
    if isinstance(stored_metric, bool) or not isinstance(stored_metric, Real):
        raise ValueError(f"{surface} requires a finite numeric best_metric.")
    resolved_stored_metric = float(stored_metric)
    if (
        not math.isfinite(resolved_stored_metric)
        or resolved_stored_metric != recomputed_metric
    ):
        raise ValueError(
            f"{surface} best_metric disagrees with fold-history recomputation; "
            f"stored={stored_metric!r} recomputed={recomputed_metric!r}."
        )
    _require_selected_metric_mapping(
        payload.get("best_metrics"),
        expected=recomputed_metrics,
        surface=f"{surface} best_metrics",
    )

    raw_metrics_path = payload.get("metrics_path")
    if type(raw_metrics_path) is not str or not raw_metrics_path.strip():
        raise ValueError(f"{surface} is missing its grouped metrics_path.")
    metrics_path = Path(raw_metrics_path)
    if not metrics_path.is_file():
        raise ValueError(f"{surface} grouped metrics artifact does not exist.")
    try:
        grouped_metrics = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{surface} grouped metrics artifact is unreadable.") from exc
    if not isinstance(grouped_metrics, Mapping):
        raise ValueError(f"{surface} grouped metrics artifact must contain a mapping.")
    grouped_metrics = dict(grouped_metrics)
    artifact_metrics_path = grouped_metrics.get("metrics_path")
    if type(artifact_metrics_path) is not str or (
        Path(artifact_metrics_path).resolve() != metrics_path.resolve()
    ):
        raise ValueError(f"{surface} grouped metrics artifact path binding is invalid.")
    protocol_modular_selection = parse_persisted_modular_pipeline_selection(
        protocol.get("modular_selection"),
        field_name=f"{surface} protocol modular_selection",
    )
    if protocol_modular_selection is None:
        raise ValueError(f"{surface} protocol is missing modular_selection metadata.")
    grouped_component_edge_pipeline_contract = (
        _require_grouped_cv_component_edge_pipeline_contract(
            grouped_metrics,
            protocol=protocol,
            modular_selection=protocol_modular_selection,
            surface=f"{surface} grouped metrics artifact",
        )
    )
    _require_exact_persisted_field(
        payload,
        key=COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
        expected=grouped_component_edge_pipeline_contract,
        surface=surface,
    )
    protocol_case_ids = _require_case_id_list(
        protocol.get("case_ids"),
        surface=f"{surface} protocol case_ids",
    )
    for key, expected in (
        ("backend", backend),
        ("case_ids", protocol_case_ids),
        ("protocol", dict(protocol)),
        ("best_step", recomputed_step),
        ("fold_runs", fold_runs),
    ):
        _require_exact_persisted_field(
            grouped_metrics,
            key=key,
            expected=expected,
            surface=f"{surface} grouped metrics artifact",
        )
    grouped_metric = grouped_metrics.get("best_metric")
    if (
        isinstance(grouped_metric, bool)
        or not isinstance(grouped_metric, Real)
        or not math.isfinite(float(grouped_metric))
        or float(grouped_metric) != recomputed_metric
    ):
        raise ValueError(
            f"{surface} grouped metrics artifact best_metric disagrees with recomputation."
        )
    _require_selected_metric_mapping(
        grouped_metrics.get("best_metrics"),
        expected=recomputed_metrics,
        surface=f"{surface} grouped metrics artifact best_metrics",
    )
    grouped_trainer_config = grouped_metrics.get("trainer_config")
    if not isinstance(grouped_trainer_config, Mapping):
        raise ValueError(f"{surface} grouped metrics artifact is missing trainer_config.")
    for key, expected in (
        ("backend", backend),
        ("config_idx", config_idx),
        ("seed", seed),
        ("case_ids", protocol_case_ids),
        ("modular_selection", dict(protocol["modular_selection"])),
        ("selection_metric", selection_metric),
        ("max_steps", protocol["max_steps"]),
        ("eval_every_steps", protocol["eval_every_steps"]),
        ("patience_evals", protocol["patience_evals"]),
        ("early_stopping_min_delta", protocol["early_stopping_min_delta"]),
        ("protocol", dict(protocol)),
    ):
        _require_exact_persisted_field(
            grouped_trainer_config,
            key=key,
            expected=expected,
            surface=f"{surface} grouped metrics trainer_config",
        )
    validation_history = grouped_metrics.get("validation_history")
    if not isinstance(validation_history, list):
        raise ValueError(f"{surface} grouped metrics validation_history is missing.")
    selected_history_rows = [
        item
        for item in validation_history
        if isinstance(item, Mapping) and item.get("step") == recomputed_step
    ]
    if len(selected_history_rows) != 1:
        raise ValueError(
            f"{surface} grouped metrics must contain exactly one selected history row."
        )
    selected_history_row = selected_history_rows[0]
    if (
        selected_history_row.get("is_full_fold_coverage") is not True
        or selected_history_row.get("n_folds_present") != protocol_n_folds
    ):
        raise ValueError(
            f"{surface} grouped selected history row lacks full fold coverage."
        )
    _require_selected_metric_mapping(
        selected_history_row.get("metrics"),
        expected=recomputed_metrics,
        surface=f"{surface} grouped selected history metrics",
    )
    return recomputed_step, recomputed_metric, recomputed_metrics


_HPO_RESERVED_NESTED_CONFIG_KEYS = frozenset(
    {
        "backend",
        "case_ids",
        "checkpoint_policy",
        "config_idx",
        "early_stopping_min_delta",
        "eval_every_steps",
        "expected_seeds",
        "feature_attention_contract",
        "feature_attention_max_batch_size",
        "feature_bank_identity",
        "feature_bank_root",
        "feature_metadata",
        "feature_source",
        "fold_index",
        "fold_seed",
        "full_case_bank_ids",
        "graph_connectivity",
        "held_out_skeleton_ids",
        "is_graph_agnostic_control",
        "max_steps",
        "modular_selection",
        "n_folds",
        "patience_evals",
        "prewarm_support_cache",
        "protocol",
        "run_label",
        "runtime_feature_batch_size",
        "runtime_feature_device",
        "search_profile",
        "seed",
        "selection_metric",
        "source_checkout",
        "structural_split_spec",
        "structural_split_spec_payload",
        "support_example_limit",
        "svd_processing",
        "telemetry_every_steps",
        "test_case_ids",
        "tracking",
        "train_case_ids",
        "trainval_case_ids",
        "validation_example_count",
        "val_case_ids",
        "val_group_ids",
    }
)


def _checked_hpo_nested_config_fields(
    payload: Mapping[str, object],
    *,
    surface: str,
) -> dict[str, object]:
    """Return nested HPO config fields that cannot shadow canonical metadata."""
    fields = dict(payload)
    reserved = sorted(set(fields) & _HPO_RESERVED_NESTED_CONFIG_KEYS)
    if reserved:
        raise ValueError(
            f"{surface} contains reserved HPO metadata keys: {reserved}."
        )
    return fields


def _write_grouped_cv_metrics_artifact(
    output_path: Path,
    *,
    fold_runs: Sequence[Mapping[str, object]],
    backend: str,
    case_ids: Sequence[str],
    best_step: int,
    best_metric: float,
    best_metrics: Mapping[str, float],
    final_loss: float,
    final_metrics: Mapping[str, float],
    trainer_config: Mapping[str, object],
    protocol: Mapping[str, object],
    tracking: Mapping[str, str],
) -> Path:
    """Write one aggregated grouped-CV metrics artifact for one seed."""
    output_path = output_path.resolve()
    resolved_trainer_config = dict(trainer_config)
    config_idx = resolved_trainer_config.get("config_idx")
    seed = resolved_trainer_config.get("seed")
    selection_metric = resolved_trainer_config.get("selection_metric")
    if type(config_idx) is not int or config_idx < 0:
        raise ValueError("Grouped-CV metrics require a literal non-negative config_idx.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Grouped-CV metrics require a literal non-negative seed.")
    if type(selection_metric) is not str:
        raise ValueError("Grouped-CV metrics require a literal selection_metric.")
    embedded_protocol = resolved_trainer_config.get("protocol")
    if embedded_protocol is not None and (
        not isinstance(embedded_protocol, Mapping)
        or dict(embedded_protocol) != dict(protocol)
    ):
        raise ValueError("Grouped-CV trainer_config contains a mismatched protocol.")
    resolved_trainer_config["protocol"] = dict(protocol)
    protocol_science_identity = _hpo_protocol_science_identity(protocol)
    fold_payloads: list[dict[str, Any]] = []
    fold_weights: list[float] = []
    fold_pipeline_contract: dict[str, object] | None = None
    for fold_position, fold_run in enumerate(fold_runs):
        fold_protocol = fold_run.get("protocol")
        if not isinstance(fold_protocol, Mapping):
            raise ValueError(
                "Grouped-CV metrics require each fold run's exact protocol."
            )
        if _hpo_protocol_science_identity(
            fold_protocol,
        ) != protocol_science_identity:
            raise ValueError(
                "Grouped-CV metrics fold protocols carry different science identities."
            )
        payload, _validation_history = _load_grouped_cv_fold_metrics(
            fold_run,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            expected_fold_index=fold_position,
            protocol=fold_protocol,
            selection_metric=selection_metric,
            surface=f"Grouped-CV metrics fold at position {fold_position}",
        )
        fold_payloads.append(payload)
        observed_pipeline_contract = dict(
            payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]
        )
        if fold_pipeline_contract is None:
            fold_pipeline_contract = observed_pipeline_contract
        elif observed_pipeline_contract != fold_pipeline_contract:
            raise ValueError(
                "Grouped-CV fold component-edge pipeline contracts disagree."
            )
        diagnostics = fold_run.get("diagnostics", {})
        fold_weights.append(_fold_group_count(diagnostics if isinstance(diagnostics, Mapping) else {}))
    if fold_pipeline_contract is None:
        raise ValueError("Grouped-CV metrics require at least one validated fold contract.")
    expected_n_folds = sum(1 for weight in fold_weights if float(weight) > 0.0)
    aggregated_train_history = _aggregate_history(
        [payload.get("train_history", []) for payload in fold_payloads],
        weights=fold_weights,
        expected_n_folds=expected_n_folds,
    )
    aggregated_validation_history = _aggregate_history(
        [payload.get("validation_history", []) for payload in fold_payloads],
        weights=fold_weights,
        expected_n_folds=expected_n_folds,
    )
    max_loss_len = max((len(payload.get("losses", [])) for payload in fold_payloads), default=0)
    losses: list[float] = []
    for index in range(max_loss_len):
        weighted_values = [
            (float(payload["losses"][index]), fold_weights[payload_index])
            for payload_index, payload in enumerate(fold_payloads)
            if index < len(payload.get("losses", [])) and fold_weights[payload_index] > 0.0
        ]
        if not weighted_values:
            continue
        weighted_sum = sum(value * weight for value, weight in weighted_values)
        total_weight = sum(weight for _value, weight in weighted_values)
        losses.append(weighted_sum / total_weight)
    artifact = {
        "backend": backend,
        "metrics_path": str(output_path),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: fold_pipeline_contract,
        "case_ids": list(case_ids),
        "protocol": dict(protocol),
        "trainer_config": resolved_trainer_config,
        "best_step": int(best_step),
        "best_metric": float(best_metric),
        "best_metrics": dict(best_metrics),
        "losses": losses,
        "fold_terminal_diagnostics_only": True,
        "final_loss": float(final_loss),
        "final_metrics": dict(final_metrics),
        "history_expected_n_folds": expected_n_folds,
        "train_history_last_full_coverage_step": max(
            (
                int(item["step"])
                for item in aggregated_train_history
                if item.get("is_full_fold_coverage") is True
            ),
            default=None,
        ),
        "validation_history_last_full_coverage_step": max(
            (
                int(item["step"])
                for item in aggregated_validation_history
                if item.get("is_full_fold_coverage") is True
            ),
            default=None,
        ),
        "train_history": aggregated_train_history,
        "validation_history": aggregated_validation_history,
        "fold_runs": list(fold_runs),
        **({"tracking": dict(tracking)} if tracking else {}),
    }
    atomic_write_json(output_path, artifact)
    return output_path


def _resolved_hpo_bank_case_ids(
    *,
    train_case_ids: Sequence[str],
    val_case_ids: Sequence[str],
) -> list[str]:
    """Return the one pooled case bank used for grouped CV."""
    resolved_train = _unique_case_ids(train_case_ids)
    resolved_val = _unique_case_ids(val_case_ids)
    if resolved_train and resolved_val and set(resolved_train) != set(resolved_val):
        raise ValueError(
            "Grouped structural CV expects one pooled case bank. "
            "Distinct train_case_ids and val_case_ids are not supported."
        )
    return resolved_train or resolved_val


def _payload_modular_selection(payload: Mapping[str, object]) -> ModularPipelineSelection | None:
    return parse_persisted_modular_pipeline_selection(
        payload.get("modular_selection"),
        field_name="result modular_selection",
    )


def _payload_svd_rank_identity(
    payload: Mapping[str, object],
    *,
    surface: str,
) -> tuple[str, int | None]:
    """Resolve one payload's path-aware SVD retained-rank identity.

    The rank source is chosen per semantics so a malformed payload cannot receive
    a plausible but wrong attribution. For ``top_k`` semantics the canonical
    enumerated ``config`` is the ground truth of the sweep, and any ``top_k`` the
    worker also embedded in ``backend_config`` must agree with it (fail closed on
    divergence). For ``svd_rank_k`` semantics the global-max retained rank ``G``
    exists only in the worker-persisted ``backend_config`` because it is baked at
    runtime from the training bank. ``rank_agnostic`` and ``none`` selections
    need no value at all.
    """
    selection = _payload_modular_selection(payload)
    if selection is None:
        raise ValueError(
            f"{surface} is missing modular_selection metadata required to "
            "attribute the SVD retained rank."
        )
    semantics = resolve_svd_rank_semantics(selection)
    if semantics == SVD_RANK_SEMANTICS_TOP_K:
        config = payload.get("config")
        if not isinstance(config, Mapping) or "top_k" not in config:
            raise ValueError(
                f"{surface} is missing the canonical config top_k required to "
                "attribute the dense retained rank."
            )
        _, value = resolve_svd_rank_identity(selection, config)
        backend_config = payload.get("backend_config")
        if isinstance(backend_config, Mapping) and "top_k" in backend_config:
            _, backend_value = resolve_svd_rank_identity(selection, backend_config)
            if backend_value != value:
                raise ValueError(
                    f"{surface} backend_config top_k={backend_value} disagrees "
                    f"with the canonical config top_k={value}."
                )
        return semantics, value
    if semantics == SVD_RANK_SEMANTICS_SVD_RANK_K:
        backend_config = payload.get("backend_config")
        if not isinstance(backend_config, Mapping):
            raise ValueError(
                f"{surface} is missing backend_config required to attribute the "
                "SPE global-max retained rank (svd_rank_k)."
            )
        return resolve_svd_rank_identity(selection, backend_config)
    return semantics, None


def run_line_graph_grid_point(
    *,
    backend: str,
    feature_bank_root: str,
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    runtime_feature_device: str = "cpu",
    runtime_feature_batch_size: int = 8,
    output_dir: str,
    train_case_ids: list[str],
    val_case_ids: list[str],
    search_profile: str = "full",
    config_idx: int,
    seed: int,
    device: str,
    alignment_input_dim: int | None,
    modular_selection: ModularPipelineSelection,
    max_steps: int,
    eval_every_steps: int,
    patience_evals: int,
    telemetry_every_steps: int,
    early_stopping_min_delta: float = LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    expected_seeds: int | None = None,
    prewarm_support_cache: bool = True,
    support_example_limit: int | None = None,
    validation_example_count: int = INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    require_curated_atb: bool = True,
    checkpoint_policy: str = CHECKPOINT_POLICY_NONE,
    structural_split_spec: str = "",
    wandb_mode: str = "disabled",
    wandb_project: str = "line-graph-circuit-learning",
    wandb_entity: str = "",
    wandb_group: str = "",
    wandb_tags: str = "",
    feature_attention_max_batch_size: int | None = None,
    fold_index: int | None = None,
    profile_events: bool = False,
    profile_stage_interval_s: float | None = None,
    preserve_existing_profile_events: bool = False,
    precomputed_split_manifest: object | None = None,
    precomputed_feature_bank_identity: Mapping[str, object] | None = None,
    precomputed_full_case_bank_ids: Sequence[str] | None = None,
    source_checkout: Mapping[str, object] | None = None,
    resource_class: str = "",
    resource_partition: str = "",
    resource_gres: str = "",
    resource_mem: str = "",
    resource_cpus: str = "",
    log_study_arm_name: str = "",
    log_hpo_profile: str = "full",
    neuron_message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
    evaluation_max_context_edges_per_batch: int | None = None,
) -> dict[str, object]:
    """Run one backend/config/seed grouped-CV HPO trial."""
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        surface="Maintained grouped-CV HPO trial",
    )
    profile = resolve_line_graph_hpo_profile(search_profile)
    resolved_feature_source = normalize_feature_source(feature_source)
    resolved_checkpoint_policy = normalize_checkpoint_policy(checkpoint_policy)
    resolved_neuron_message_implementation = (
        normalize_neuron_message_implementation(neuron_message_implementation)
    )
    resolved_evaluation_context_edge_budget = (
        _resolve_evaluation_context_edge_budget(
            evaluation_max_context_edges_per_batch
        )
    )
    if (
        resolved_evaluation_context_edge_budget is not None
        and modular_selection.graph_learning != GRAPH_LEARNING_DIRGNN
    ):
        raise ValueError(
            "evaluation_max_context_edges_per_batch applies only to component "
            "DirGNN validation."
        )
    evaluation_execution_fields = (
        {}
        if resolved_evaluation_context_edge_budget is None
        else {
            "evaluation_max_context_edges_per_batch_requested": (
                resolved_evaluation_context_edge_budget
            ),
            "evaluation_max_context_edges_per_batch_effective": (
                resolved_evaluation_context_edge_budget
            ),
        }
    )
    if (
        resolved_neuron_message_implementation
        != NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT
    ):
        raise ValueError(
            "Factorized neuron messages require a neuron-feature HPO selection."
        )
    requested_alignment_input_dim = _resolve_requested_alignment_input_dim(
        modular_selection=modular_selection,
        alignment_input_dim=alignment_input_dim,
    )
    support_example_limit, validation_example_count = _resolve_maintained_hpo_counts(
        support_example_limit=support_example_limit,
        validation_example_count=validation_example_count,
        surface="line-graph HPO trial",
    )
    arm_name = str(log_study_arm_name).strip()
    log_manifest = load_log_study_manifest(hpo_profile=log_hpo_profile)
    if not arm_name and log_manifest.hpo_profile_name != "full":
        raise ValueError(
            "A non-full LoG HPO profile requires --log-study-arm-name."
        )
    if arm_name and (
        seed != 0
        or expected_seeds != 1
        or fold_index not in {None, *log_manifest.grouped_fold_indices}
    ):
        raise ValueError(
            "Canonical LoG HPO requires seed 0, expected_seeds=1, and one of "
            f"the {log_manifest.fold_count} manifest-bound grouped folds."
        )
    selected_log_config_indices: tuple[int, ...] | None = None
    if arm_name:
        arm = log_manifest.arm(arm_name)
        selected_log_config_indices = log_manifest.selected_config_indices(arm.grid)
        if config_idx not in selected_log_config_indices:
            raise ValueError(
                f"Config index {config_idx} is not selected by LoG HPO profile "
                f"{log_manifest.hpo_profile_name!r} for backend {arm.grid!r}."
            )
    config = _requested_hpo_config(
        backend=backend,
        config_idx=config_idx,
        search_profile=profile,
        modular_selection=modular_selection,
        log_study_arm_name=arm_name,
    )
    resolved_alignment_input_dim = _resolve_trial_alignment_input_dim(
        config=config,
        modular_selection=modular_selection,
        requested_alignment_input_dim=requested_alignment_input_dim,
    )
    feature_attention_max_batch_size = _resolve_trial_feature_attention_max_batch_size(
        modular_selection=modular_selection,
        feature_attention_max_batch_size=feature_attention_max_batch_size,
        surface="line-graph HPO trial",
    )
    feature_attention_contract = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        if feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        else None
    )
    backend_config, trainer_config = split_line_graph_hpo_config(config)
    feature_attention_num_layers = _resolve_trial_feature_attention_int(
        config=backend_config,
        modular_selection=modular_selection,
        key="feature_attention_num_layers",
    )
    feature_attention_num_heads = _resolve_trial_feature_attention_int(
        config=backend_config,
        modular_selection=modular_selection,
        key="feature_attention_num_heads",
    )
    feature_attention_role_dim = _resolve_trial_feature_attention_int(
        config=backend_config,
        modular_selection=modular_selection,
        key="feature_attention_role_dim",
    )
    selection_metric = "auroc"
    output_path = Path(output_dir)
    paths = get_line_graph_hpo_paths(
        output_path,
        backend,
        search_profile=profile,
        modular_selection=modular_selection,
    )
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    paths["fold_results_dir"].mkdir(parents=True, exist_ok=True)
    paths["runs_dir"].mkdir(parents=True, exist_ok=True)
    result_path = (
        line_graph_hpo_fold_result_path(
            output_path,
            backend,
            config_idx,
            seed,
            int(fold_index),
            search_profile=profile,
            modular_selection=modular_selection,
        )
        if fold_index is not None
        else line_graph_hpo_result_path(
            output_path,
            backend,
            config_idx,
            seed,
            search_profile=profile,
            modular_selection=modular_selection,
        )
    )
    profile_jsonl_path = line_graph_hpo_profile_jsonl_path(
        output_path,
        backend,
        config_idx,
        seed,
        fold_index=fold_index,
        search_profile=profile,
        modular_selection=modular_selection,
    )
    profile_summary_path = profile_jsonl_path.with_suffix(".summary.json")
    profile_artifact_paths = {
        "profile_jsonl_path": str(profile_jsonl_path) if profile_events else "",
        "profile_summary_path": str(profile_summary_path) if profile_events else "",
    }
    resource_request = _resource_request_payload(
        resource_class=resource_class,
        partition=resource_partition,
        gres=resource_gres,
        mem=resource_mem,
        cpus=resource_cpus,
    )
    existing_probe: object | None = None
    if result_path.exists():
        try:
            existing_probe = json.loads(result_path.read_text())
        except json.JSONDecodeError:
            existing_probe = None
    _set_global_seed(seed)
    gpu_observation = _cuda_device_observation(device)
    run_context: dict[str, object] = {
        "backend": backend,
        "search_profile": profile,
        "config_idx": int(config_idx),
        "seed": int(seed),
        "fold_index": int(fold_index) if fold_index is not None else None,
        "config": config,
        "backend_config": backend_config,
        "trainer_config": trainer_config,
        "feature_source": resolved_feature_source,
        "feature_bank_root": str(feature_bank_root),
        "output_dir": str(output_path),
        "train_case_ids": list(train_case_ids),
        "val_case_ids": list(val_case_ids),
        "modular_selection": modular_selection.to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": normalize_graph_connectivity(
            modular_selection.graph_connectivity
        ),
        "is_graph_agnostic_control": is_graph_agnostic_connectivity(
            modular_selection.graph_connectivity
        ),
        "alignment_input_dim": resolved_alignment_input_dim,
        "requested_alignment_input_dim": requested_alignment_input_dim,
        "feature_attention_max_batch_size": feature_attention_max_batch_size,
        "feature_attention_contract": feature_attention_contract,
        "feature_attention_role_dim": feature_attention_role_dim,
        "feature_attention_num_layers": feature_attention_num_layers,
        "feature_attention_num_heads": feature_attention_num_heads,
        "max_steps": int(max_steps),
        "eval_every_steps": int(eval_every_steps),
        "patience_evals": int(patience_evals),
        "early_stopping_min_delta": float(early_stopping_min_delta),
        "prewarm_support_cache": bool(prewarm_support_cache),
        "support_example_limit": support_example_limit,
        "validation_example_count": validation_example_count,
        "runtime_feature_batch_size": int(runtime_feature_batch_size),
        "runtime_feature_device": str(runtime_feature_device),
        "expected_n_seeds": expected_seeds,
        "result_path": str(result_path),
        "profile_events": bool(profile_events),
        "profile_stage_interval_s": profile_stage_interval_s,
        "slurm": _slurm_identity_payload(),
        "resource_request": resource_request,
        "gpu_observation": gpu_observation,
        **evaluation_execution_fields,
        **profile_artifact_paths,
    }
    protected_existing_successful_result: dict[str, object] | None = None
    if isinstance(existing_probe, dict) and "error" not in existing_probe:
        if not profile_events or _profile_artifacts_present(existing_probe):
            protected_existing_successful_result = dict(existing_probe)
    profile_env = _apply_line_graph_hpo_profile_env(
        profile_jsonl_path=profile_jsonl_path,
        profile_summary_path=profile_summary_path,
        enabled=bool(profile_events) and protected_existing_successful_result is None,
        stage_interval_s=profile_stage_interval_s,
        truncate=not preserve_existing_profile_events,
    )
    marker_path = (
        write_line_graph_hpo_fold_in_progress_marker(
            output_path,
            backend=backend,
            search_profile=profile,
            config_idx=config_idx,
            seed=seed,
            fold_index=int(fold_index),
            modular_selection=modular_selection,
            extra=profile_artifact_paths,
        )
        if fold_index is not None
        else write_line_graph_hpo_in_progress_marker(
            output_path,
            backend=backend,
            search_profile=profile,
            config_idx=config_idx,
            seed=seed,
            modular_selection=modular_selection,
            extra=profile_artifact_paths,
        )
    )

    run_dir = paths["runs_dir"] / f"config_{config_idx:03d}_seed{seed}"
    tracker = None
    tracking: dict[str, str] = {}
    try:
        layout = (
            None
            if resolved_feature_source == FEATURE_SOURCE_RUNTIME
            else FeatureBankLayout(Path(feature_bank_root))
        )
        structural_split_spec_path = (
            Path(structural_split_spec)
            if str(structural_split_spec).strip()
            else default_structural_split_spec_path()
        )
        structural_split_spec_payload = load_structural_split_spec(structural_split_spec_path)
        held_out_skeleton_ids = tuple(
            str(skeleton_id)
            for skeleton_id in structural_split_spec_payload.get("held_out_skeleton_ids", [])
        )
        full_case_bank_ids = _unique_case_ids(
            precomputed_full_case_bank_ids
            if precomputed_full_case_bank_ids is not None
            else _resolved_hpo_bank_case_ids(
                train_case_ids=train_case_ids,
                val_case_ids=val_case_ids,
            )
        )
        if precomputed_split_manifest is not None:
            split_manifest = precomputed_split_manifest
            profile_mark_fields = {
                "backend": backend,
                "config_idx": config_idx,
                "seed": seed,
                "case_count": len(full_case_bank_ids),
                "precomputed": True,
            }
            profile_mark("line_graph_hpo split_manifest plan", **profile_mark_fields)
        else:
            with progress_stage(
                "line-graph HPO split manifest",
                details=f"backend={backend} config_idx={config_idx} seed={seed}",
            ):
                with profiled_stage(
                    "line_graph_hpo split_manifest",
                    fields={
                        "backend": backend,
                        "config_idx": config_idx,
                        "seed": seed,
                        "case_count": len(full_case_bank_ids),
                    },
                ):
                    split_manifest = (
                        _build_staged_hpo_split_manifest(
                            case_ids=full_case_bank_ids,
                            split_spec=structural_split_spec_payload,
                            require_curated_atb=require_curated_atb,
                            n_folds=(
                                log_manifest.fold_count if arm_name else None
                            ),
                        )
                        if resolved_feature_source == FEATURE_SOURCE_RUNTIME
                        else _build_grouped_hpo_split_manifest(
                            layout=layout,
                            case_ids=full_case_bank_ids,
                            split_spec=structural_split_spec_payload,
                            n_folds=(
                                log_manifest.fold_count if arm_name else None
                            ),
                        )
                    )
        held_out_skeleton_ids = tuple(
            getattr(split_manifest, "held_out_skeleton_ids", held_out_skeleton_ids)
        )
        trainval_case_ids = _grouped_manifest_trainval_case_ids(split_manifest)
        test_case_ids = list(getattr(split_manifest, "test_case_ids", ()))
        if precomputed_feature_bank_identity is not None:
            feature_bank_identity = dict(precomputed_feature_bank_identity)
            profile_mark(
                "line_graph_hpo feature_bank_identity plan",
                backend=backend,
                config_idx=config_idx,
                seed=seed,
                case_count=len(trainval_case_ids),
                precomputed=True,
            )
        else:
            with progress_stage(
                "line-graph HPO feature-bank identity",
                details=f"cases={len(trainval_case_ids)}",
            ):
                with profiled_stage(
                    "line_graph_hpo feature_bank_identity",
                    fields={
                        "backend": backend,
                        "config_idx": config_idx,
                        "seed": seed,
                        "case_count": len(trainval_case_ids),
                    },
                ):
                    feature_bank_identity = (
                        build_runtime_interpbench_content_identity(
                            case_ids=trainval_case_ids,
                            train_support_size=support_example_limit,
                            validation_example_count=validation_example_count,
                        )
                        if resolved_feature_source == FEATURE_SOURCE_RUNTIME
                        else build_feature_bank_content_identity(
                            layout,
                            benchmark="interpbench",
                            case_ids=trainval_case_ids,
                        )
                    )
        if "log_study_arm_name" in config:
            log_manifest.validate_runtime_data_identity(feature_bank_identity)
            log_manifest.validate_cv_manifest(
                split_manifest.to_dict(),
                protocol={
                    "case_ids": trainval_case_ids,
                    "test_case_ids": test_case_ids,
                    "held_out_skeleton_ids": list(held_out_skeleton_ids),
                },
                split_payload=structural_split_spec_payload,
            )
        protocol_modular_selection = modular_selection.to_dict()
        protocol = build_line_graph_hpo_protocol(
            backend=backend,
            search_profile=profile,
            feature_bank_root=feature_bank_root,
            feature_source=resolved_feature_source,
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
            modular_selection=protocol_modular_selection,
            alignment_input_dim=requested_alignment_input_dim,
            feature_attention_max_batch_size=feature_attention_max_batch_size,
            feature_attention_role_dim=feature_attention_role_dim,
            feature_attention_num_layers=feature_attention_num_layers,
            feature_attention_num_heads=feature_attention_num_heads,
            max_steps=max_steps,
            eval_every_steps=eval_every_steps,
            patience_evals=patience_evals,
            early_stopping_min_delta=early_stopping_min_delta,
            prewarm_support_cache=prewarm_support_cache,
            support_example_limit=support_example_limit,
            validation_example_count=validation_example_count,
            structural_split_spec=structural_split_spec_path,
            require_curated_atb=require_curated_atb,
            split_manifest=split_manifest,
            feature_bank_identity=feature_bank_identity,
            full_case_bank_ids=full_case_bank_ids,
            source_checkout=source_checkout,
            n_folds=log_manifest.fold_count if arm_name else None,
            neuron_message_implementation=(
                resolved_neuron_message_implementation
            ),
        )
        if "log_study_arm_name" in config:
            arm = log_manifest.arm(str(config["log_study_arm_name"]))
            if arm.modular_selection != modular_selection or arm.grid != backend:
                raise ValueError(
                    "Canonical LoG row does not match its backend and modular selection."
                )
            log_study_protocol: dict[str, object] = {
                "manifest": log_manifest.binding(),
                "arm": log_manifest.arm_binding(arm),
                "operator_contract": log_manifest.operator_contract(arm),
                "freeze": log_manifest.freeze_binding(),
                "evaluation_inventory": log_manifest.payload["evaluation_inventory"],
                "hpo_seed": seed,
                "grouped_fold_indices": list(log_manifest.grouped_fold_indices),
                "structural_split_manifest_sha256": stable_json_sha256(
                    split_manifest.to_dict()
                ),
                "selected_step_field": "selected_common_step",
            }
            if (
                backend == GRAPH_LEARNING_DAGFORMER
                and config.get("dagformer_attention_backend") == "factorized"
            ):
                projection_sha = config.get(
                    "log_study_projection_manifest_sha256"
                )
                if not isinstance(projection_sha, str) or len(projection_sha) != 64:
                    raise ValueError(
                        "Canonical DAGformer LoG row lacks its projection manifest hash."
                    )
                log_study_protocol.update(
                    {
                        "dagformer_tau": config.get("dagformer_tau"),
                        "projection_manifest_sha256": projection_sha,
                    }
                )
            protocol["log_study"] = log_study_protocol
            protocol["log_study_sha256"] = stable_json_sha256(log_study_protocol)
        run_context.update(
            {
                "protocol": protocol,
                "source_checkout": protocol.get("source_checkout", {}),
                "feature_bank_identity": feature_bank_identity,
                "full_case_bank_ids": list(full_case_bank_ids),
                "trainval_case_ids": list(trainval_case_ids),
                "test_case_ids": list(test_case_ids),
                "structural_split_spec": str(structural_split_spec_path),
                "held_out_skeleton_ids": list(held_out_skeleton_ids),
                "modular_selection": protocol_modular_selection,
            }
        )
        observed_source_checkout = build_source_checkout_provenance()
        run_context["observed_source_checkout"] = observed_source_checkout
        _require_source_checkout_matches(
            expected_source_checkout=protocol.get("source_checkout"),
            observed_source_checkout=observed_source_checkout,
        )
        if protected_existing_successful_result is not None:
            existing = protected_existing_successful_result
            if (
                isinstance(existing, dict)
                and "error" not in existing
                and (
                    line_graph_hpo_fold_result_matches_contract(
                        existing,
                        backend=backend,
                        config_idx=config_idx,
                        seed=seed,
                        fold_index=int(fold_index),
                        protocol=protocol,
                        config=config,
                    )
                    if fold_index is not None
                    else line_graph_hpo_result_matches_contract(
                        existing,
                        backend=backend,
                        config_idx=config_idx,
                        seed=seed,
                        protocol=protocol,
                        config=config,
                    )
                )
                and _evaluation_context_edge_budget_provenance(
                    existing,
                    surface="Existing HPO result",
                )
                == evaluation_execution_fields
            ):
                if fold_index is None:
                    _refresh_line_graph_hpo_summaries(
                        output_dir=output_path,
                        search_profile=profile,
                        backend=backend,
                        modular_selection=modular_selection,
                        expected_seeds=expected_seeds,
                        log_study_arm_name=arm_name,
                        expected_config_indices=selected_log_config_indices,
                    )
                return existing
            if isinstance(existing, dict) and "error" not in existing:
                raise MismatchedSuccessfulHPOResultError(
                    "Refusing to overwrite mismatched successful HPO result at "
                    f"{result_path}. Remove the stale result or use a clean HPO root."
                )
        _validate_results_dir_hpo_protocol(
            results_dir=paths["results_dir"],
            protocol=protocol,
            config=config,
        )
        with progress_stage(
            "line-graph HPO store selection",
            details=f"cases={len(trainval_case_ids)}",
        ):
            with profiled_stage(
                "line_graph_hpo store_selection",
                fields={
                    "backend": backend,
                    "config_idx": config_idx,
                    "seed": seed,
                    "case_count": len(trainval_case_ids),
                },
            ):
                all_stores = (
                    select_runtime_interpbench_case_stores(
                        trainval_case_ids,
                        batch_size=int(runtime_feature_batch_size),
                        materialize_device=str(runtime_feature_device),
                        train_support_size=support_example_limit,
                        val_support_size=support_example_limit,
                    )
                    if resolved_feature_source == FEATURE_SOURCE_RUNTIME
                    else select_case_stores(
                        layout,
                        benchmark="interpbench",
                        case_ids=trainval_case_ids,
                    )
                )
        # Path-aware SVD retained-rank identity for this run's persisted
        # payloads. Derived after any runtime rank baking (the SPE global-max
        # rank above) so every per-seed result carries the same attribution the
        # aggregated summary rows record. Downstream selection consumers read
        # these fields from the per-seed payloads directly.
        svd_rank_semantics, svd_rank_value = _payload_svd_rank_identity(
            run_context,
            surface=f"HPO run config_idx={config_idx} seed={seed} result payload",
        )
        run_context["svd_rank_semantics"] = svd_rank_semantics
        run_context["svd_rank_value"] = svd_rank_value
        selected_fold_indices = _selected_hpo_fold_indices(split_manifest, fold_index)
        selected_store_slices = _store_slices_for_selected_hpo_folds(
            all_stores,
            split_manifest,
            selected_fold_indices=selected_fold_indices,
        )
        train_preflight_store_slices: list[
            tuple[dict[str, FeatureBankCaseStore], tuple[LineGraphSplit, ...]]
        ] = []
        for stores, splits in selected_store_slices:
            train_splits = tuple(
                split for split in splits if split is LineGraphSplit.TRAIN
            )
            if train_splits:
                train_preflight_store_slices.append((stores, train_splits))
        preflight_store_slices = tuple(train_preflight_store_slices)
        preflight_case_ids = sorted(
            {
                case_id
                for stores, _splits in preflight_store_slices
                for case_id in stores
            }
        )
        with progress_stage(
            "line-graph HPO support preflight",
            details=f"cases={len(preflight_case_ids)}",
        ):
            with profiled_stage(
                "line_graph_hpo support_preflight",
                fields={
                    "backend": backend,
                    "config_idx": config_idx,
                    "seed": seed,
                    "case_count": len(preflight_case_ids),
                    "slice_count": len(preflight_store_slices),
                    "fold_index": int(fold_index) if fold_index is not None else None,
                    "splits": tuple(
                        split.value
                        for split in sorted(
                            {
                                split
                                for _stores, splits in preflight_store_slices
                                for split in splits
                            },
                            key=lambda split: split.value,
                        )
                    ),
                },
            ):
                for stores, splits in preflight_store_slices:
                    preflight_support_pool_contracts(
                        stores,
                        splits=splits,
                    )
        with profiled_stage(
            "line_graph_hpo preview_backend",
            fields={
                "backend": backend,
                "config_idx": config_idx,
                "seed": seed,
                "feature_alignment": modular_selection.feature_alignment,
                "graph_transformation": modular_selection.graph_transformation,
                "alignment_input_dim": resolved_alignment_input_dim,
            },
        ):
            preview_setup = _build_line_graph_backend_from_hpo_config(
                backend=backend,
                backend_config=backend_config,
                modular_selection=modular_selection,
                resolved_alignment_input_dim=resolved_alignment_input_dim,
                feature_attention_max_batch_size=feature_attention_max_batch_size,
                feature_attention_role_dim=feature_attention_role_dim,
                feature_attention_num_layers=feature_attention_num_layers,
                feature_attention_num_heads=feature_attention_num_heads,
                neuron_message_implementation=(
                    resolved_neuron_message_implementation
                ),
            )
            validate_store_metadata_compatibility(all_stores, setup=preview_setup)
        serialized_modular_selection = (
            None
            if preview_setup.modular_selection is None
            else preview_setup.modular_selection.to_dict()
        )
        run_label = line_graph_run_label(
            backend,
            modular_selection=modular_selection,
        )
        if serialized_modular_selection != protocol_modular_selection:
            raise ValueError(
                "Line-graph backend resolved a modular selection that does not match "
                "the requested HPO protocol."
            )
        feature_alignment_spec = getattr(preview_setup, "feature_alignment_spec", None)
        support_top_k = resolve_support_pool_top_k(
            feature_alignment_spec=feature_alignment_spec,
            top_k=(
                getattr(preview_setup, "top_k", None)
                if getattr(preview_setup, "top_k", None) is not None
                else backend_config.get("top_k")
            ),
        )
        if prewarm_support_cache:
            for stores, splits in selected_store_slices:
                prewarm_support_pool_caches(
                    stores,
                    splits=splits,
                    top_k=support_top_k,
                    feature_alignment_spec=feature_alignment_spec,
                    validation_interpbench_example_count=validation_example_count,
                    graph_connectivity=preview_setup.graph_connectivity,
                )

        fold_manifest_payload = split_manifest.to_dict()
        tracker = build_run_tracker(
            wandb_config=WandbConfig(
                project=wandb_project,
                entity=wandb_entity or None,
                group=wandb_group or None,
                job_type="line_graph_hpo",
                mode=wandb_mode,
                tags=parse_wandb_tags(wandb_tags),
                name=(
                    line_graph_hpo_wandb_run_name(
                        backend,
                        config_idx,
                        seed,
                        search_profile=profile,
                        modular_selection=modular_selection,
                        neuron_message_implementation=(
                            resolved_neuron_message_implementation
                        ),
                    )
                    + (
                        f"-fold{int(fold_index):02d}"
                        if fold_index is not None
                        else ""
                    )
                ),
            ),
            run_config={
                **_checked_hpo_nested_config_fields(
                    backend_config,
                    surface="HPO run backend_config",
                ),
                **_checked_hpo_nested_config_fields(
                    trainer_config,
                    surface="HPO run trainer_config",
                ),
                "backend": backend,
                "run_label": run_label,
                "config_idx": config_idx,
                "search_profile": profile,
                "seed": seed,
                "feature_bank_root": feature_bank_root,
                "feature_source": resolved_feature_source,
                "runtime_feature_device": str(runtime_feature_device),
                "runtime_feature_batch_size": int(runtime_feature_batch_size),
                "case_ids": trainval_case_ids,
                "full_case_bank_ids": full_case_bank_ids,
                "train_case_ids": trainval_case_ids,
                "val_case_ids": trainval_case_ids,
                "trainval_case_ids": trainval_case_ids,
                "test_case_ids": test_case_ids,
                "feature_bank_identity": feature_bank_identity,
                "n_folds": split_manifest.n_folds,
                "selection_metric": selection_metric,
                "protocol": protocol,
                "source_checkout": protocol.get("source_checkout", {}),
                "structural_split_spec": str(structural_split_spec_path),
                "structural_split_spec_payload": structural_split_spec_payload,
                "held_out_skeleton_ids": list(held_out_skeleton_ids),
                "modular_selection": serialized_modular_selection,
                "alignment_input_dim": resolved_alignment_input_dim,
                "feature_attention_num_layers": feature_attention_num_layers,
                "feature_attention_num_heads": feature_attention_num_heads,
                "max_steps": max_steps,
                "eval_every_steps": eval_every_steps,
                "patience_evals": patience_evals,
                "early_stopping_min_delta": float(early_stopping_min_delta),
                "telemetry_every_steps": telemetry_every_steps,
                "expected_seeds": expected_seeds,
                "checkpoint_policy": resolved_checkpoint_policy,
                "prewarm_support_cache": prewarm_support_cache,
                "support_example_limit": support_example_limit,
                "validation_example_count": validation_example_count,
                "feature_metadata": preview_setup.feature_metadata.to_metadata_dict(),
                **evaluation_execution_fields,
                **default_run_provenance(),
            },
        )
        tracking = dict(tracker.run_info())
        fold_runs: list[dict[str, object]] = []
        weighted_final_metrics: list[tuple[dict[str, float], float]] = []
        weighted_final_loss_sum = 0.0
        total_weight = 0.0

        case_to_validation_group = dict(split_manifest.case_to_leakage_group)
        for fold in split_manifest.folds:
            if (
                selected_fold_indices is not None
                and int(fold.fold_index) not in selected_fold_indices
            ):
                continue
            fold_seed = seed * 1000 + int(fold.fold_index)
            _set_global_seed(fold_seed)
            train_stores = None
            val_stores = None
            setup = None
            validation_fns = None
            trainer = None
            validation_group_ids = None
            result = None
            artifacts = None
            fold_progress_path = line_graph_hpo_fold_progress_path(
                output_path,
                backend,
                config_idx,
                seed,
                int(fold.fold_index),
                search_profile=profile,
                modular_selection=modular_selection,
            )
            fold_progress_path.unlink(missing_ok=True)
            validation_progress_count = 0
            validation_case_progress_count = 0

            def write_live_progress_marker(
                *,
                stage: str,
                extra: Mapping[str, object],
            ) -> None:
                live_extra = {
                    "stage": stage,
                    "active_fold_index": int(fold.fold_index),
                    "progress_path": str(fold_progress_path),
                    **profile_artifact_paths,
                    **dict(extra),
                }
                if fold_index is None:
                    write_line_graph_hpo_in_progress_marker(
                        output_path,
                        backend=backend,
                        search_profile=profile,
                        config_idx=config_idx,
                        seed=seed,
                        modular_selection=modular_selection,
                        status="running",
                        extra=live_extra,
                    )
                else:
                    write_line_graph_hpo_fold_in_progress_marker(
                        output_path,
                        backend=backend,
                        search_profile=profile,
                        config_idx=config_idx,
                        seed=seed,
                        fold_index=int(fold.fold_index),
                        modular_selection=modular_selection,
                        status="running",
                        extra=live_extra,
                    )

            write_live_progress_marker(stage="starting_fold", extra={})
            fatal_cuda_context = False
            try:
                train_stores = {
                    case_id: all_stores[case_id]
                    for case_id in fold.train_case_ids
                }
                val_stores = {
                    case_id: all_stores[case_id]
                    for case_id in fold.val_case_ids
                }
                with profiled_stage(
                    "line_graph_hpo fold build_backend",
                    fields={
                        "backend": backend,
                        "config_idx": config_idx,
                        "seed": seed,
                        "fold_index": int(fold.fold_index),
                    },
                ):
                    setup = _build_line_graph_backend_from_hpo_config(
                        backend=backend,
                        backend_config=backend_config,
                        modular_selection=modular_selection,
                        resolved_alignment_input_dim=resolved_alignment_input_dim,
                        feature_attention_max_batch_size=feature_attention_max_batch_size,
                        feature_attention_role_dim=feature_attention_role_dim,
                        feature_attention_num_layers=feature_attention_num_layers,
                        feature_attention_num_heads=feature_attention_num_heads,
                        neuron_message_implementation=(
                            resolved_neuron_message_implementation
                        ),
                    )
                    if resolved_evaluation_context_edge_budget is not None:
                        configure_component_evaluation_context_edge_budget(
                            setup,
                            max_context_edges_per_batch=(
                                resolved_evaluation_context_edge_budget
                            ),
                        )
                validate_store_metadata_compatibility(train_stores, setup=setup)
                validate_store_metadata_compatibility(val_stores, setup=setup)
                with profiled_stage(
                    "line_graph_hpo fold validation_callbacks",
                    fields={
                        "backend": backend,
                        "config_idx": config_idx,
                        "seed": seed,
                        "fold_index": int(fold.fold_index),
                        "val_case_count": len(fold.val_case_ids),
                        "enabled": False,
                        "reason": "hpo_selection_uses_direct_edge_metrics",
                    },
                ):
                    validation_fns = None
                with profiled_stage(
                    "line_graph_hpo fold create_trainer",
                    fields={
                        "backend": backend,
                        "config_idx": config_idx,
                        "seed": seed,
                        "fold_index": int(fold.fold_index),
                        "device": device,
                    },
                ):
                    trainer = create_line_graph_trainer(
                        setup,
                        device=device,
                        max_steps=max_steps,
                        learning_rate=float(trainer_config["learning_rate"]),
                        weight_decay=float(trainer_config["weight_decay"]),
                        cases_per_step=int(trainer_config["cases_per_step"]),
                        eval_every_steps=eval_every_steps,
                        patience_evals=patience_evals,
                        early_stopping_min_delta=early_stopping_min_delta,
                        selection_metric=selection_metric,
                        seed=fold_seed,
                        telemetry_every_steps=telemetry_every_steps,
                        support_example_limit=support_example_limit,
                        validation_interpbench_example_count=validation_example_count,
                        tracker=None,
                    )
                validation_group_ids = {
                    case_id: case_to_validation_group[case_id]
                    for case_id in fold.val_case_ids
                }

                def record_validation_progress(snapshot) -> None:
                    nonlocal validation_progress_count
                    validation_progress_count += 1
                    metrics = {
                        str(key): float(value)
                        for key, value in snapshot.metrics.items()
                    }
                    timing_summary = _validation_progress_summary(metrics)
                    event = {
                        "event": "validation",
                        "timestamp_epoch_s": time.time(),
                        "backend": backend,
                        "search_profile": profile,
                        "config_idx": int(config_idx),
                        "seed": int(seed),
                        "fold_index": int(fold.fold_index),
                        "validation_index": validation_progress_count,
                        "step": int(snapshot.step),
                        "timings": timing_summary,
                        "metrics": metrics,
                    }
                    _append_line_graph_hpo_fold_progress_event(
                        fold_progress_path,
                        event,
                    )
                    write_live_progress_marker(
                        stage="training",
                        extra={
                            "last_validation": {
                                "validation_index": validation_progress_count,
                                "step": int(snapshot.step),
                                "timings": timing_summary,
                            },
                        },
                    )

                def record_validation_case_progress(snapshot) -> None:
                    nonlocal validation_case_progress_count
                    validation_case_progress_count += 1
                    event = {
                        "event": "validation_case",
                        "timestamp_epoch_s": time.time(),
                        "backend": backend,
                        "search_profile": profile,
                        "config_idx": int(config_idx),
                        "seed": int(seed),
                        "fold_index": int(fold.fold_index),
                        "case_progress_index": validation_case_progress_count,
                        "step": int(snapshot.step),
                        "case_id": str(snapshot.case_id),
                        "case_index": int(snapshot.case_index),
                        "case_count": int(snapshot.case_count),
                        "phase": str(snapshot.phase),
                        "metrics": _jsonable_payload(dict(snapshot.metrics)),
                        "diagnostics": _jsonable_payload(dict(snapshot.diagnostics)),
                    }
                    _append_line_graph_hpo_fold_progress_event(
                        fold_progress_path,
                        event,
                    )
                    write_live_progress_marker(
                        stage="validation",
                        extra={
                            "last_validation_case": {
                                "case_progress_index": validation_case_progress_count,
                                "step": int(snapshot.step),
                                "case_id": str(snapshot.case_id),
                                "case_index": int(snapshot.case_index),
                                "case_count": int(snapshot.case_count),
                                "phase": str(snapshot.phase),
                                "diagnostics": _jsonable_payload(
                                    dict(snapshot.diagnostics)
                                ),
                            },
                        },
                    )

                with profiled_stage(
                    "line_graph_hpo fold train",
                    fields={
                        "backend": backend,
                        "config_idx": config_idx,
                        "seed": seed,
                        "fold_index": int(fold.fold_index),
                        "train_case_count": len(fold.train_case_ids),
                        "val_case_count": len(fold.val_case_ids),
                        "max_steps": max_steps,
                    },
                ):
                    result = trainer.train(
                        train_stores,
                        val_stores=val_stores,
                        validation_fns=validation_fns,
                        validation_group_ids=validation_group_ids,
                        validation_progress_callback=record_validation_progress,
                        validation_case_progress_callback=record_validation_case_progress,
                    )
                fold_val_group_ids = list(fold.val_group_ids)
                with profiled_stage(
                    "line_graph_hpo fold save_artifacts",
                    fields={
                        "backend": backend,
                        "config_idx": config_idx,
                        "seed": seed,
                        "fold_index": int(fold.fold_index),
                    },
                ):
                    artifacts = save_line_graph_run(
                        run_dir / f"fold_{fold.fold_index:02d}",
                        setup=setup,
                        result=result,
                        case_ids=fold.train_case_ids,
                        trainer_args={
                            **_checked_hpo_nested_config_fields(
                                backend_config,
                                surface="HPO fold backend_config",
                            ),
                            **_checked_hpo_nested_config_fields(
                                trainer_config,
                                surface="HPO fold trainer_config",
                            ),
                            "backend": backend,
                            "search_profile": profile,
                            "config_idx": config_idx,
                            "seed": seed,
                            "fold_index": fold.fold_index,
                            "fold_seed": fold_seed,
                            "case_ids": trainval_case_ids,
                            "train_case_ids": list(fold.train_case_ids),
                            "val_case_ids": list(fold.val_case_ids),
                            "val_group_ids": fold_val_group_ids,
                            "test_case_ids": test_case_ids,
                            "feature_bank_identity": feature_bank_identity,
                            "modular_selection": serialized_modular_selection,
                            "alignment_input_dim": resolved_alignment_input_dim,
                            "feature_attention_role_dim": feature_attention_role_dim,
                            "feature_attention_num_layers": feature_attention_num_layers,
                            "feature_attention_num_heads": feature_attention_num_heads,
                            "feature_attention_contract": feature_attention_contract,
                            "max_steps": max_steps,
                            "eval_every_steps": eval_every_steps,
                            "patience_evals": patience_evals,
                            "early_stopping_min_delta": float(
                                early_stopping_min_delta
                            ),
                            "protocol": dict(protocol),
                            "selection_metric": selection_metric,
                            "telemetry_every_steps": telemetry_every_steps,
                            "expected_seeds": expected_seeds,
                            "checkpoint_policy": resolved_checkpoint_policy,
                            "prewarm_support_cache": prewarm_support_cache,
                            "feature_attention_max_batch_size": (
                                feature_attention_max_batch_size
                            ),
                            "support_example_limit": support_example_limit,
                            "validation_example_count": validation_example_count,
                            "tracking": tracking,
                            "structural_split_spec": str(structural_split_spec_path),
                            "held_out_skeleton_ids": list(held_out_skeleton_ids),
                        },
                        checkpoint_policy=resolved_checkpoint_policy,
                    )
                fold_weight = _fold_group_count(fold.diagnostics)
                if not math.isfinite(fold_weight) or fold_weight <= 0.0:
                    raise ValueError(
                        "Grouped-CV fold validation weight must be finite and positive; "
                        f"fold_index={fold.fold_index} weight={fold_weight!r}."
                    )
                weighted_final_loss_sum += float(artifacts.final_loss) * fold_weight
                total_weight += fold_weight
                weighted_final_metrics.append((dict(artifacts.final_metrics), fold_weight))
                fold_payload = {
                    "fold_index": int(fold.fold_index),
                    "train_case_ids": list(fold.train_case_ids),
                    "val_case_ids": list(fold.val_case_ids),
                    "val_group_ids": fold_val_group_ids,
                    "diagnostics": dict(fold.diagnostics),
                    "protocol": dict(protocol),
                    "best_metric": float(artifacts.best_metric),
                    "best_step": int(artifacts.best_step),
                    "best_metrics": dict(artifacts.best_metrics),
                    "final_metrics": dict(artifacts.final_metrics),
                    "final_loss": float(artifacts.final_loss),
                    "checkpoint_path": artifacts.checkpoint_path,
                    "checkpoint_policy": getattr(
                        artifacts,
                        "checkpoint_policy",
                        resolved_checkpoint_policy,
                    ),
                    "checkpoint_saved": bool(
                        getattr(
                            artifacts,
                            "checkpoint_saved",
                            resolved_checkpoint_policy != CHECKPOINT_POLICY_NONE,
                        )
                    ),
                    "metrics_path": artifacts.metrics_path,
                    "validation_progress_path": str(fold_progress_path),
                    "profile_jsonl_path": str(profile_jsonl_path) if profile_events else "",
                    "profile_summary_path": (
                        str(profile_summary_path) if profile_events else ""
                    ),
                    **evaluation_execution_fields,
                }
                fold_runs.append(fold_payload)
                tracker.log_metrics(
                    {
                        "cv/fold_best_metric": float(artifacts.best_metric),
                        "cv/fold_best_step": float(artifacts.best_step),
                        "cv/fold_val_groups": _fold_group_count(fold.diagnostics),
                        "cv/fold_val_cases": float(
                            fold.diagnostics.get(
                                "n_val_cases",
                                fold.diagnostics.get("val_case_count", 0.0),
                            )
                        ),
                    },
                    step=int(fold.fold_index) + 1,
                )
                tracker.log_artifact(
                    artifacts.metrics_path,
                    name=f"{run_label}-cfg{config_idx:03d}-seed{seed}-fold{fold.fold_index:02d}-metrics",
                    artifact_type="metrics",
                )
            except BaseException as exc:
                fatal_cuda_context = _is_fatal_cuda_context_failure(exc)
                raise
            finally:
                _cleanup_grouped_cv_fold_state(
                    device=device,
                    setup=setup,
                    fatal_cuda_context=fatal_cuda_context,
                )
                train_stores = None
                val_stores = None
                setup = None
                validation_fns = None
                trainer = None
                validation_group_ids = None
                result = None
                artifacts = None

        component_edge_pipeline_contract = current_component_edge_pipeline_contract(
            modular_selection,
            endpoint_pooling=protocol.get("endpoint_pooling"),
            endpoint_combiner=protocol.get("endpoint_combiner"),
        )
        if fold_index is not None:
            if len(fold_runs) != 1:
                raise ValueError(
                    f"Expected exactly one fold result for fold_index={int(fold_index)}, "
                    f"got {len(fold_runs)}."
                )
            fold_payload = fold_runs[0]
            payload = {
                "backend": backend,
                "search_profile": profile,
                "config_idx": config_idx,
                "seed": seed,
                "fold_index": int(fold_index),
                "config": config,
                "backend_config": backend_config,
                "trainer_config": trainer_config,
                "case_ids": trainval_case_ids,
                "full_case_bank_ids": full_case_bank_ids,
                "train_case_ids": trainval_case_ids,
                "val_case_ids": trainval_case_ids,
                "trainval_case_ids": trainval_case_ids,
                "test_case_ids": test_case_ids,
                "feature_bank_identity": feature_bank_identity,
                "modular_selection": serialized_modular_selection,
                COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                    component_edge_pipeline_contract
                ),
                "svd_processing": protocol["svd_processing"],
                "svd_rank_semantics": svd_rank_semantics,
                "svd_rank_value": svd_rank_value,
                "graph_connectivity": protocol["graph_connectivity"],
                "is_graph_agnostic_control": protocol[
                    "is_graph_agnostic_control"
                ],
                "alignment_input_dim": resolved_alignment_input_dim,
                "feature_attention_max_batch_size": feature_attention_max_batch_size,
                "feature_attention_role_dim": feature_attention_role_dim,
                "feature_attention_contract": feature_attention_contract,
                "feature_attention_num_layers": feature_attention_num_layers,
                "feature_attention_num_heads": feature_attention_num_heads,
                "protocol": protocol,
                "source_checkout": protocol.get("source_checkout", {}),
                "selection_metric": selection_metric,
                "selection_metric_contract_ok": True,
                "expected_n_seeds": expected_seeds,
                "support_example_limit": support_example_limit,
                "validation_example_count": validation_example_count,
                "n_folds": split_manifest.n_folds,
                "cv_manifest": fold_manifest_payload,
                "fold_run": fold_payload,
                "best_metric": float(fold_payload["best_metric"]),
                "best_step": int(fold_payload["best_step"]),
                "best_metrics": dict(fold_payload["best_metrics"]),
                "final_metrics": dict(fold_payload["final_metrics"]),
                "final_loss": float(fold_payload["final_loss"]),
                "checkpoint_path": "",
                "checkpoint_policy": resolved_checkpoint_policy,
                "checkpoint_saved": False,
                "result_path": str(result_path),
                "metrics_path": str(fold_payload["metrics_path"]),
                "slurm": _slurm_identity_payload(),
                "resource_request": resource_request,
                "gpu_observation": gpu_observation,
                "profile_jsonl_path": str(profile_jsonl_path) if profile_events else "",
                "profile_summary_path": (
                    str(profile_summary_path) if profile_events else ""
                ),
                "tracking": tracking,
                "structural_split_spec": str(structural_split_spec_path),
                "structural_split_spec_payload": structural_split_spec_payload,
                "held_out_skeleton_ids": list(held_out_skeleton_ids),
                **evaluation_execution_fields,
            }
        else:
            if total_weight <= 0.0:
                raise ValueError("Grouped line-graph HPO did not produce any weighted fold metrics.")

            best_step, best_metric, aggregated_best_metrics = (
                _select_grouped_cv_common_step(
                    fold_runs,
                    backend=backend,
                    config_idx=config_idx,
                    seed=seed,
                    protocol=protocol,
                    selection_metric=selection_metric,
                )
            )
            # Per-fold terminal metrics and losses are diagnostics only.
            # HPO duration is selected from the exact common validation step above.
            aggregated_final_metrics = _aggregate_metric_dicts(weighted_final_metrics)
            final_loss = weighted_final_loss_sum / total_weight
            metrics_artifact_path = _write_grouped_cv_metrics_artifact(
                run_dir / "grouped_cv_metrics.json",
                fold_runs=fold_runs,
                backend=backend,
                case_ids=trainval_case_ids,
                best_step=best_step,
                best_metric=best_metric,
                best_metrics=aggregated_best_metrics,
                final_loss=final_loss,
                final_metrics=aggregated_final_metrics,
                trainer_config={
                    **_checked_hpo_nested_config_fields(
                        backend_config,
                        surface="grouped-CV backend_config",
                    ),
                    **_checked_hpo_nested_config_fields(
                        trainer_config,
                        surface="grouped-CV trainer_config",
                    ),
                    "backend": backend,
                    "search_profile": profile,
                    "config_idx": config_idx,
                    "seed": seed,
                    "case_ids": list(trainval_case_ids),
                    "test_case_ids": list(test_case_ids),
                    "feature_source": resolved_feature_source,
                    "feature_bank_identity": feature_bank_identity,
                    "n_folds": split_manifest.n_folds,
                    "selection_metric": selection_metric,
                    "modular_selection": serialized_modular_selection,
                    "alignment_input_dim": resolved_alignment_input_dim,
                    "feature_attention_role_dim": feature_attention_role_dim,
                    "feature_attention_num_layers": feature_attention_num_layers,
                    "feature_attention_num_heads": feature_attention_num_heads,
                    "feature_attention_contract": feature_attention_contract,
                    "max_steps": max_steps,
                    "eval_every_steps": eval_every_steps,
                    "patience_evals": patience_evals,
                    "early_stopping_min_delta": float(
                        early_stopping_min_delta
                    ),
                    "telemetry_every_steps": telemetry_every_steps,
                    "expected_seeds": expected_seeds,
                    "checkpoint_policy": resolved_checkpoint_policy,
                    "prewarm_support_cache": prewarm_support_cache,
                    "support_example_limit": support_example_limit,
                    "validation_example_count": validation_example_count,
                    "structural_split_spec": str(structural_split_spec_path),
                    "held_out_skeleton_ids": list(held_out_skeleton_ids),
                },
                protocol=protocol,
                tracking=tracking,
            )
            tracker.log_summary(
                {
                    "best_step": best_step,
                    "best_metric": best_metric,
                    "final_loss": final_loss,
                }
            )
            tracker.log_artifact(
                metrics_artifact_path,
                name=f"{run_label}-cfg{config_idx:03d}-seed{seed}-grouped-cv-metrics",
                artifact_type="metrics",
            )
            payload = {
                "backend": backend,
                "search_profile": profile,
                "config_idx": config_idx,
                "seed": seed,
                "config": config,
                "backend_config": backend_config,
                "trainer_config": trainer_config,
                "case_ids": trainval_case_ids,
                "full_case_bank_ids": full_case_bank_ids,
                "train_case_ids": trainval_case_ids,
                "val_case_ids": trainval_case_ids,
                "trainval_case_ids": trainval_case_ids,
                "test_case_ids": test_case_ids,
                "feature_source": resolved_feature_source,
                "feature_bank_identity": feature_bank_identity,
                "modular_selection": serialized_modular_selection,
                COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                    component_edge_pipeline_contract
                ),
                "svd_processing": protocol["svd_processing"],
                "svd_rank_semantics": svd_rank_semantics,
                "svd_rank_value": svd_rank_value,
                "graph_connectivity": protocol["graph_connectivity"],
                "is_graph_agnostic_control": protocol[
                    "is_graph_agnostic_control"
                ],
                "alignment_input_dim": resolved_alignment_input_dim,
                "feature_attention_max_batch_size": feature_attention_max_batch_size,
                "feature_attention_role_dim": feature_attention_role_dim,
                "feature_attention_contract": feature_attention_contract,
                "feature_attention_num_layers": feature_attention_num_layers,
                "feature_attention_num_heads": feature_attention_num_heads,
                "protocol": protocol,
                "source_checkout": protocol.get("source_checkout", {}),
                "selection_metric": selection_metric,
                "selection_metric_contract_ok": True,
                "expected_n_seeds": expected_seeds,
                "support_example_limit": support_example_limit,
                "validation_example_count": validation_example_count,
                "n_folds": split_manifest.n_folds,
                "cv_manifest": fold_manifest_payload,
                "fold_runs": fold_runs,
                "best_metric": float(best_metric),
                "best_step": int(best_step),
                "best_metrics": aggregated_best_metrics,
                "fold_terminal_diagnostics_only": True,
                "final_metrics": aggregated_final_metrics,
                "final_loss": float(final_loss),
                "checkpoint_path": "",
                "checkpoint_policy": resolved_checkpoint_policy,
                "checkpoint_saved": False,
                "result_path": str(result_path),
                "metrics_path": str(metrics_artifact_path),
                "slurm": _slurm_identity_payload(),
                "resource_request": resource_request,
                "gpu_observation": gpu_observation,
                "profile_jsonl_path": str(profile_jsonl_path) if profile_events else "",
                "profile_summary_path": (
                    str(profile_summary_path) if profile_events else ""
                ),
                "tracking": tracking,
                "structural_split_spec": str(structural_split_spec_path),
                "structural_split_spec_payload": structural_split_spec_payload,
                "held_out_skeleton_ids": list(held_out_skeleton_ids),
                **evaluation_execution_fields,
            }
    except MismatchedSuccessfulHPOResultError:
        raise
    except Exception as exc:
        import traceback

        traceback_text = traceback.format_exc()
        if protected_existing_successful_result is not None:
            raise MismatchedSuccessfulHPOResultError(
                "Refusing to overwrite mismatched successful HPO result at "
                f"{result_path} after trial setup failed before the existing result "
                "could be safely reused."
            ) from exc
        progress_path = fold_progress_path if "fold_progress_path" in locals() else None
        last_validation_progress_event = _read_last_jsonl_event(
            progress_path,
            event="validation",
        )
        last_validation_case_event = _read_last_jsonl_event(
            progress_path,
            event="validation_case",
        )
        error_text = f"{type(exc).__name__}: {exc}\n{traceback_text}"
        payload = {
            **run_context,
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "seed": seed,
            "fold_index": int(fold_index) if fold_index is not None else None,
            "config": config,
            "backend_config": backend_config,
            "trainer_config": trainer_config,
            "modular_selection": (
                modular_selection.to_dict()
                if "modular_selection" in locals()
                else None
            ),
            "alignment_input_dim": (
                resolved_alignment_input_dim
                if "resolved_alignment_input_dim" in locals()
                else requested_alignment_input_dim
            ),
            "feature_attention_max_batch_size": feature_attention_max_batch_size,
            "feature_attention_contract": (
                feature_attention_contract
                if "feature_attention_contract" in locals()
                else None
            ),
            "feature_attention_num_layers": (
                feature_attention_num_layers
                if "feature_attention_num_layers" in locals()
                else None
            ),
            "feature_attention_num_heads": (
                feature_attention_num_heads
                if "feature_attention_num_heads" in locals()
                else None
            ),
            "train_case_ids": train_case_ids,
            "val_case_ids": val_case_ids,
            "tracking": tracking,
            "result_path": str(result_path),
            "validation_progress_path": (
                str(progress_path) if progress_path is not None else ""
            ),
            "last_validation_progress_event": last_validation_progress_event,
            "last_validation_case_event": last_validation_case_event,
            "profile_jsonl_path": str(profile_jsonl_path) if profile_events else "",
            "profile_summary_path": (
                str(profile_summary_path) if profile_events else ""
            ),
            "slurm": _slurm_identity_payload(),
            "error_type": type(exc).__name__,
            "fatal_cuda_context": _is_fatal_cuda_context_failure(exc),
            "cuda_oom": _parse_cuda_oom_diagnostics(error_text),
            "error": str(exc),
            "traceback": traceback_text,
            **evaluation_execution_fields,
        }
        if "protocol" in locals():
            payload["protocol"] = protocol
    finally:
        if "payload" in locals():
            payload.update(
                _finalize_profile_artifact(
                    profile_jsonl_path=profile_jsonl_path,
                    profile_summary_path=profile_summary_path,
                    enabled=bool(profile_events),
                )
            )
        if tracker is not None:
            tracker.finish()
        marker_path.unlink(missing_ok=True)
        _restore_line_graph_hpo_profile_env(profile_env)

    atomic_write_json(result_path, payload)
    if fold_index is None:
        _refresh_line_graph_hpo_summaries(
            output_dir=output_path,
            search_profile=profile,
            backend=backend,
            modular_selection=modular_selection,
            expected_seeds=expected_seeds,
            allow_errors="error" in payload,
            log_study_arm_name=arm_name,
            expected_config_indices=selected_log_config_indices,
        )
    elif "error" in payload:
        aggregate_line_graph_hpo_fold_results(
            backend=backend,
            output_dir=str(output_path),
            search_profile=profile,
            config_idx=config_idx,
            seed=seed,
            modular_selection=modular_selection,
            expected_seeds=expected_seeds,
            log_study_arm_name=arm_name,
            log_hpo_profile=log_manifest.hpo_profile_name,
        )
    return payload


def aggregate_line_graph_hpo_fold_results(
    *,
    backend: str,
    output_dir: str,
    search_profile: str,
    config_idx: int,
    seed: int,
    modular_selection: ModularPipelineSelection,
    expected_seeds: int | None = None,
    source_checkout: Mapping[str, object] | None = None,
    log_study_arm_name: str = "",
    log_hpo_profile: str = "full",
) -> dict[str, object]:
    """Aggregate fold-shard HPO results into one canonical seed-level result."""
    profile = resolve_line_graph_hpo_profile(search_profile)
    output_path = Path(output_dir)
    arm_name = str(log_study_arm_name).strip()
    log_manifest = load_log_study_manifest(hpo_profile=log_hpo_profile)
    selected_log_config_indices: tuple[int, ...] | None = None
    if not arm_name and log_manifest.hpo_profile_name != "full":
        raise ValueError(
            "A non-full LoG HPO profile requires --log-study-arm-name."
        )
    if arm_name and (seed != 0 or expected_seeds != 1):
        raise ValueError("Canonical LoG fold aggregation requires seed 0.")
    if arm_name:
        arm = log_manifest.arm(arm_name)
        selected_log_config_indices = log_manifest.selected_config_indices(arm.grid)
        if config_idx not in selected_log_config_indices:
            raise ValueError(
                f"Config index {config_idx} is not selected by LoG HPO profile "
                f"{log_manifest.hpo_profile_name!r} for backend {arm.grid!r}."
            )
    config = _requested_hpo_config(
        backend=backend,
        config_idx=config_idx,
        search_profile=profile,
        modular_selection=modular_selection,
        log_study_arm_name=arm_name,
    )
    result_path = line_graph_hpo_result_path(
        output_path,
        backend,
        config_idx,
        seed,
        search_profile=profile,
        modular_selection=modular_selection,
    )
    marker_path = write_line_graph_hpo_in_progress_marker(
        output_path,
        backend=backend,
        search_profile=profile,
        config_idx=config_idx,
        seed=seed,
        modular_selection=modular_selection,
    )
    try:
        paths = get_line_graph_hpo_paths(
            output_path,
            backend,
            search_profile=profile,
            modular_selection=modular_selection,
        )
        fold_payloads: list[dict[str, object]] = []
        failed_fold_payloads: list[dict[str, object]] = []
        for path in sorted(
            paths["fold_results_dir"].glob(
                f"config_{int(config_idx):03d}_seed{int(seed)}_fold*.json"
            )
        ):
            payload = json.loads(path.read_text())
            if isinstance(payload, dict) and "error" in payload:
                failed_fold_payloads.append(_hpo_failure_digest(payload, path=path))
                continue
            if not isinstance(payload, dict):
                continue
            fold_payloads.append(payload)
        first_outcome = (
            fold_payloads[0] if fold_payloads else failed_fold_payloads[0]
            if failed_fold_payloads
            else None
        )
        if first_outcome is None:
            payload = {
                "backend": backend,
                "search_profile": profile,
                "config_idx": config_idx,
                "seed": seed,
                "config": config,
                "config_state": "incomplete",
                "selection_metric_contract_ok": False,
                "result_path": str(result_path),
                "successful_fold_count": 0,
                "failed_fold_count": 0,
                "failed_folds": [],
                "missing_folds": [],
                "error_type": "MissingFoldResults",
                "error": (
                    f"No fold-shard HPO results found for backend={backend!r} "
                    f"config_idx={config_idx} seed={seed}."
                ),
            }
            atomic_write_json(result_path, payload)
            _refresh_line_graph_hpo_summaries(
                output_dir=output_path,
                search_profile=profile,
                backend=backend,
                modular_selection=modular_selection,
                expected_seeds=expected_seeds,
                allow_errors=True,
                log_study_arm_name=arm_name,
                expected_config_indices=selected_log_config_indices,
            )
            return payload
        protocol = first_outcome.get("protocol")
        if not isinstance(protocol, Mapping):
            raise ValueError("Fold-shard HPO result is missing protocol metadata.")
        _validate_config_bound_log_study_protocol(
            protocol=protocol,
            config=config,
            surface="Fold-shard HPO protocol",
        )
        (
            protocol_max_steps,
            protocol_eval_every_steps,
            protocol_patience_evals,
            protocol_early_stopping_min_delta,
        ) = _require_grouped_structural_hpo_protocol(
            protocol,
            surface="Fold-shard HPO protocol",
        )
        selection_metric = _require_supported_hpo_selection_metric(
            protocol.get("selection_metric"),
            surface="Fold-shard HPO protocol",
        )
        protocol_science_identity = _hpo_protocol_science_identity(protocol)
        fold_outcomes = [*fold_payloads, *failed_fold_payloads]
        fold_evaluation_execution_fields = [
            _evaluation_context_edge_budget_provenance(
                fold_outcome,
                surface=(
                    "Fold-shard HPO outcome "
                    f"at position {fold_position}"
                ),
            )
            for fold_position, fold_outcome in enumerate(fold_outcomes)
        ]
        evaluation_execution_fields = (
            dict(fold_evaluation_execution_fields[0])
            if fold_evaluation_execution_fields
            else {}
        )
        if any(
            fields != evaluation_execution_fields
            for fields in fold_evaluation_execution_fields[1:]
        ):
            raise ValueError(
                "Fold-shard HPO results carry different evaluation context-edge "
                "budgets."
            )
        for fold_position, fold_payload in enumerate(fold_payloads):
            fold_protocol = fold_payload.get("protocol")
            try:
                protocol_matches = isinstance(
                    fold_protocol,
                    Mapping,
                ) and _hpo_protocol_science_identity(
                    fold_protocol,
                ) == protocol_science_identity
            except ValueError:
                protocol_matches = False
            if not protocol_matches:
                raise ValueError(
                    "Fold-shard HPO result protocols carry different science "
                    "identities."
                )
            _require_hpo_result_selection_metric(
                fold_payload,
                protocol=fold_protocol,
                surface=f"Fold-shard HPO result at position {fold_position}",
            )
        protocol_source_checkout = protocol.get("source_checkout")
        if (
            not isinstance(protocol_source_checkout, Mapping)
            or not _source_checkout_source_identity(protocol_source_checkout).get(
                "source_tree_sha256"
            )
        ):
            raise SourceCheckoutMismatchError(
                "source-checkout mismatch: fold-shard HPO protocols are missing "
                "an authenticated producer source_checkout."
            )
        producer_source_checkout = dict(protocol_source_checkout)
        if source_checkout is not None:
            _require_source_checkout_contracts_match(
                expected_source_checkout=source_checkout,
                observed_source_checkout=producer_source_checkout,
                surface="fold-shard HPO protocol",
            )
        for fold_payload in fold_payloads:
            _require_source_checkout_contracts_match(
                expected_source_checkout=producer_source_checkout,
                observed_source_checkout=fold_payload.get("source_checkout"),
                surface="fold-shard HPO result",
            )
        _require_failed_hpo_digests_match_protocol(
            failed_fold_payloads,
            protocol=protocol,
            root=paths["fold_results_dir"],
        )
        for failed_payload in failed_fold_payloads:
            _require_source_checkout_contracts_match(
                expected_source_checkout=producer_source_checkout,
                observed_source_checkout=failed_payload.get("source_checkout"),
                surface="failed fold-shard HPO result",
            )
        n_folds = int(first_outcome.get("n_folds", protocol.get("n_folds", 0)))
        if n_folds <= 0:
            raise ValueError("Fold-shard HPO result has invalid n_folds metadata.")
        failed_by_index: dict[int, dict[str, object]] = {}
        for failed_payload in failed_fold_payloads:
            if (
                failed_payload.get("backend") != backend
                or int(failed_payload.get("config_idx", -1)) != config_idx
                or int(failed_payload.get("seed", -1)) != seed
                or not isinstance(failed_payload.get("config"), Mapping)
                or dict(failed_payload["config"]) != config
            ):
                raise ValueError(
                    "Failed fold-shard HPO result does not match the requested "
                    "backend, config, or seed."
                )
            fold_index = int(failed_payload.get("fold_index", -1))
            if fold_index < 0 or fold_index >= n_folds:
                raise ValueError(
                    f"Failed fold-shard HPO result has invalid fold_index={fold_index}."
                )
            if fold_index in failed_by_index:
                raise ValueError(
                    f"Duplicate failed fold-shard HPO result for fold_index={fold_index}."
                )
            failed_by_index[fold_index] = failed_payload
        fold_by_index: dict[int, dict[str, object]] = {}
        for payload in fold_payloads:
            fold_index = int(payload.get("fold_index", -1))
            if fold_index in fold_by_index:
                raise ValueError(
                    f"Duplicate fold-shard HPO result for fold_index={fold_index}."
                )
            if fold_index in failed_by_index:
                raise ValueError(
                    "Fold-shard HPO result cannot be both successful and failed for "
                    f"fold_index={fold_index}."
                )
            fold_protocol = payload.get("protocol")
            if not isinstance(fold_protocol, Mapping) or not (
                line_graph_hpo_fold_result_matches_contract(
                    payload,
                    backend=backend,
                    config_idx=config_idx,
                    seed=seed,
                    fold_index=fold_index,
                    protocol=fold_protocol,
                    config=config,
                )
            ):
                raise ValueError(
                    f"Fold-shard HPO result for fold_index={fold_index} does not "
                    "match the requested study contract."
                )
            fold_by_index[fold_index] = payload
        observed_fold_indices = set(fold_by_index) | set(failed_by_index)
        missing_folds = sorted(set(range(n_folds)) - observed_fold_indices)
        if missing_folds:
            payload = {
                "backend": backend,
                "search_profile": profile,
                "config_idx": config_idx,
                "seed": seed,
                "config": config,
                "protocol": dict(protocol),
                "source_checkout": protocol.get("source_checkout", {}),
                "config_state": "incomplete",
                "selection_metric_contract_ok": False,
                "result_path": str(result_path),
                "n_folds": n_folds,
                "missing_folds": missing_folds,
                "successful_fold_count": len(fold_by_index),
                "successful_fold_indices": sorted(fold_by_index),
                "failed_fold_count": len(failed_by_index),
                "failed_folds": [
                    failed_by_index[index] for index in sorted(failed_by_index)
                ],
                "error_type": "MissingFoldResults",
                "error": (
                    "Cannot finalize grouped-CV HPO result because fold outcomes "
                    f"are missing: {missing_folds}."
                ),
                **evaluation_execution_fields,
            }
            atomic_write_json(result_path, payload)
            _refresh_line_graph_hpo_summaries(
                output_dir=output_path,
                search_profile=profile,
                backend=backend,
                modular_selection=modular_selection,
                expected_seeds=expected_seeds,
                allow_errors=True,
                log_study_arm_name=arm_name,
                expected_config_indices=selected_log_config_indices,
            )
            return payload
        if failed_by_index:
            payload = {
                "backend": backend,
                "search_profile": profile,
                "config_idx": config_idx,
                "seed": seed,
                "config": config,
                "protocol": dict(protocol),
                "source_checkout": protocol.get("source_checkout", {}),
                "config_state": "failed",
                "selection_metric_contract_ok": False,
                "result_path": str(result_path),
                "n_folds": n_folds,
                "missing_folds": [],
                "successful_fold_count": len(fold_by_index),
                "successful_fold_indices": sorted(fold_by_index),
                "failed_fold_count": len(failed_by_index),
                "failed_folds": [
                    failed_by_index[index] for index in sorted(failed_by_index)
                ],
                "error_type": "FailedFoldResults",
                "error": (
                    "Grouped-CV HPO configuration is ineligible because one or "
                    "more authenticated fold executions failed."
                ),
                **evaluation_execution_fields,
            }
            atomic_write_json(result_path, payload)
            _refresh_line_graph_hpo_summaries(
                output_dir=output_path,
                search_profile=profile,
                backend=backend,
                modular_selection=modular_selection,
                expected_seeds=expected_seeds,
                allow_errors=True,
                log_study_arm_name=arm_name,
                expected_config_indices=selected_log_config_indices,
            )
            return payload
        first_payload = fold_payloads[0]
        # The SVD retained-rank identity (top_k for the dense path, the global-max
        # rank G for SPE feature attention) is a property of the config and the
        # bank, so it must be identical across a seed's fold shards. The aggregated
        # seed payload forwards backend_config, from which the seed-level
        # aggregation derives the rank identity, so validate consistency here
        # rather than silently trusting one fold shard.
        fold_rank_identities = [
            _payload_svd_rank_identity(
                fold_payload,
                surface=(
                    "Fold-shard HPO result "
                    f"config_idx={config_idx} seed={seed} "
                    f"fold={fold_payload.get('fold_index')!r}"
                ),
            )
            for fold_payload in fold_payloads
        ]
        if any(
            identity != fold_rank_identities[0] for identity in fold_rank_identities
        ):
            raise ValueError(
                "Fold-shard HPO result SVD retained-rank identity differs across "
                f"folds for config_idx={config_idx} seed={seed}: "
                f"{fold_rank_identities}."
            )
        fold_pipeline_contracts = [
            fold_payload.get(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
            for fold_payload in fold_payloads
        ]
        if any(
            not isinstance(contract, Mapping)
            for contract in fold_pipeline_contracts
        ):
            raise ValueError(
                "Fold-shard HPO results are missing exact component-edge pipeline "
                f"contracts for config_idx={config_idx} seed={seed}."
            )
        component_edge_pipeline_contract = dict(fold_pipeline_contracts[0])
        if any(
            dict(contract) != component_edge_pipeline_contract
            for contract in fold_pipeline_contracts[1:]
        ):
            raise ValueError(
                "Fold-shard HPO result component-edge pipeline contracts differ "
                f"across folds for config_idx={config_idx} seed={seed}."
            )
        if result_path.exists():
            try:
                existing = json.loads(result_path.read_text())
            except json.JSONDecodeError:
                existing = None
            if isinstance(existing, Mapping) and "error" not in existing:
                if line_graph_hpo_result_matches_contract(
                    existing,
                    backend=backend,
                    config_idx=config_idx,
                    seed=seed,
                    protocol=protocol,
                    config=config,
                ) and _evaluation_context_edge_budget_provenance(
                    existing,
                    surface="Existing aggregated HPO result",
                ) == evaluation_execution_fields:
                    _refresh_line_graph_hpo_summaries(
                        output_dir=output_path,
                        search_profile=profile,
                        backend=backend,
                        modular_selection=modular_selection,
                        expected_seeds=expected_seeds,
                        log_study_arm_name=arm_name,
                        expected_config_indices=selected_log_config_indices,
                    )
                    return dict(existing)
                raise MismatchedSuccessfulHPOResultError(
                    "Refusing to overwrite mismatched successful HPO result at "
                    f"{result_path}. Remove the stale result or use a clean HPO root."
                )
        fold_runs: list[dict[str, object]] = []
        for index in range(n_folds):
            fold_run = dict(fold_by_index[index]["fold_run"])
            fold_run["protocol"] = dict(fold_by_index[index]["protocol"])
            fold_runs.append(fold_run)
        weighted_final_metrics: list[tuple[dict[str, float], float]] = []
        weighted_final_loss_sum = 0.0
        total_weight = 0.0
        for fold_run in fold_runs:
            diagnostics = fold_run.get("diagnostics", {})
            fold_weight = _fold_group_count(
                diagnostics if isinstance(diagnostics, Mapping) else {}
            )
            if not math.isfinite(fold_weight) or fold_weight <= 0.0:
                raise ValueError(
                    "Grouped-CV fold validation weight must be finite and positive; "
                    f"fold_index={fold_run.get('fold_index')!r} "
                    f"weight={fold_weight!r}."
                )
            weighted_final_loss_sum += float(fold_run["final_loss"]) * fold_weight
            total_weight += fold_weight
            weighted_final_metrics.append((dict(fold_run.get("final_metrics", {})), fold_weight))
        if total_weight <= 0.0:
            raise ValueError("Grouped line-graph HPO did not produce any weighted fold metrics.")
        best_step, best_metric, aggregated_best_metrics = (
            _select_grouped_cv_common_step(
                fold_runs,
                backend=backend,
                config_idx=config_idx,
                seed=seed,
                protocol=protocol,
                selection_metric=selection_metric,
            )
        )
        # Per-fold terminal metrics and losses are diagnostics only.
        # HPO duration is selected from the exact common validation step above.
        aggregated_final_metrics = _aggregate_metric_dicts(weighted_final_metrics)
        final_loss = weighted_final_loss_sum / total_weight
        run_dir = paths["runs_dir"] / f"config_{int(config_idx):03d}_seed{int(seed)}"
        metrics_artifact_path = _write_grouped_cv_metrics_artifact(
            run_dir / "grouped_cv_metrics.json",
            fold_runs=fold_runs,
            backend=backend,
            case_ids=first_payload["case_ids"],
            best_step=best_step,
            best_metric=best_metric,
            best_metrics=aggregated_best_metrics,
            final_loss=final_loss,
            final_metrics=aggregated_final_metrics,
            trainer_config={
                **_checked_hpo_nested_config_fields(
                    dict(first_payload.get("backend_config", {})),
                    surface="grouped-CV fold backend_config",
                ),
                **_checked_hpo_nested_config_fields(
                    dict(first_payload.get("trainer_config", {})),
                    surface="grouped-CV fold trainer_config",
                ),
                "backend": backend,
                "search_profile": profile,
                "config_idx": config_idx,
                "seed": seed,
                "case_ids": list(first_payload["case_ids"]),
                "test_case_ids": list(first_payload.get("test_case_ids", [])),
                "feature_bank_identity": first_payload.get("feature_bank_identity"),
                "n_folds": n_folds,
                "selection_metric": selection_metric,
                "modular_selection": first_payload.get("modular_selection"),
                "alignment_input_dim": first_payload.get("alignment_input_dim"),
                "feature_attention_num_layers": first_payload.get(
                    "feature_attention_num_layers"
                ),
                "feature_attention_num_heads": first_payload.get(
                    "feature_attention_num_heads"
                ),
                "max_steps": protocol_max_steps,
                "eval_every_steps": protocol_eval_every_steps,
                "patience_evals": protocol_patience_evals,
                "early_stopping_min_delta": protocol_early_stopping_min_delta,
                "expected_seeds": expected_seeds,
                "checkpoint_policy": first_payload.get("checkpoint_policy", CHECKPOINT_POLICY_NONE),
                "support_example_limit": first_payload.get("support_example_limit"),
                "validation_example_count": first_payload.get(
                    "validation_example_count",
                    dict(protocol).get("validation_example_count"),
                ),
                "structural_split_spec": first_payload.get("structural_split_spec", ""),
                "held_out_skeleton_ids": list(first_payload.get("held_out_skeleton_ids", [])),
            },
            protocol=protocol,
            tracking=dict(first_payload.get("tracking", {})),
        )
        payload: dict[str, object] = {
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "seed": seed,
            "config": config,
            "backend_config": dict(first_payload.get("backend_config", {})),
            "trainer_config": dict(first_payload.get("trainer_config", {})),
            "case_ids": list(first_payload["case_ids"]),
            "full_case_bank_ids": list(first_payload.get("full_case_bank_ids", [])),
            "train_case_ids": list(first_payload.get("train_case_ids", [])),
            "val_case_ids": list(first_payload.get("val_case_ids", [])),
            "trainval_case_ids": list(first_payload.get("trainval_case_ids", [])),
            "test_case_ids": list(first_payload.get("test_case_ids", [])),
            "feature_bank_identity": first_payload.get("feature_bank_identity"),
            "modular_selection": first_payload.get("modular_selection"),
            COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                component_edge_pipeline_contract
            ),
            "svd_processing": first_payload.get("svd_processing"),
            # The cross-fold-validated retained-rank identity (checked above to
            # be identical across this seed's fold shards).
            "svd_rank_semantics": fold_rank_identities[0][0],
            "svd_rank_value": fold_rank_identities[0][1],
            "graph_connectivity": first_payload.get("graph_connectivity"),
            "is_graph_agnostic_control": first_payload.get(
                "is_graph_agnostic_control"
            ),
            "alignment_input_dim": first_payload.get("alignment_input_dim"),
            "feature_attention_max_batch_size": first_payload.get("feature_attention_max_batch_size"),
            "feature_attention_contract": first_payload.get("feature_attention_contract"),
            "feature_attention_num_layers": first_payload.get(
                "feature_attention_num_layers"
            ),
            "feature_attention_num_heads": first_payload.get(
                "feature_attention_num_heads"
            ),
            "protocol": dict(protocol),
            "source_checkout": producer_source_checkout,
            "observed_source_checkout": producer_source_checkout,
            "selection_metric": selection_metric,
            "selection_metric_contract_ok": True,
            "config_state": "successful",
            "expected_n_seeds": expected_seeds,
            "support_example_limit": first_payload.get("support_example_limit"),
            "validation_example_count": first_payload.get(
                "validation_example_count",
                dict(protocol).get("validation_example_count"),
            ),
            "n_folds": n_folds,
            "cv_manifest": first_payload.get("cv_manifest", {}),
            "fold_runs": fold_runs,
            "successful_fold_count": n_folds,
            "successful_fold_indices": list(range(n_folds)),
            "failed_fold_count": 0,
            "failed_folds": [],
            "missing_folds": [],
            "best_metric": float(best_metric),
            "best_step": int(best_step),
            "best_metrics": aggregated_best_metrics,
            "fold_terminal_diagnostics_only": True,
            "final_metrics": aggregated_final_metrics,
            "final_loss": float(final_loss),
            "checkpoint_path": "",
            "checkpoint_policy": first_payload.get("checkpoint_policy", CHECKPOINT_POLICY_NONE),
            "checkpoint_saved": False,
            "result_path": str(result_path),
            "metrics_path": str(metrics_artifact_path),
            "resource_request": first_payload.get("resource_request", {}),
            "gpu_observation": first_payload.get("gpu_observation", {}),
            "tracking": dict(first_payload.get("tracking", {})),
            "structural_split_spec": first_payload.get("structural_split_spec", ""),
            "structural_split_spec_payload": first_payload.get(
                "structural_split_spec_payload",
                {},
            ),
            "held_out_skeleton_ids": list(first_payload.get("held_out_skeleton_ids", [])),
            **evaluation_execution_fields,
        }
        atomic_write_json(result_path, payload)
        _refresh_line_graph_hpo_summaries(
            output_dir=output_path,
            search_profile=profile,
            backend=backend,
            modular_selection=modular_selection,
            expected_seeds=expected_seeds,
            log_study_arm_name=arm_name,
            expected_config_indices=selected_log_config_indices,
        )
        return payload
    finally:
        marker_path.unlink(missing_ok=True)


def aggregate_line_graph_grid(
    *,
    backend: str,
    output_dir: str,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
    expected_seeds: int | None = None,
    require_complete_seeds: bool = False,
    log_study_arm_name: str = "",
    expected_config_indices: Sequence[int] | None = None,
) -> dict[str, object]:
    """Aggregate successful trials for one backend and select the best config."""
    profile = resolve_line_graph_hpo_profile(search_profile)
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=profile,
        modular_selection=modular_selection,
    )
    results_dir = paths["results_dir"]
    by_config: dict[int, list[dict[str, object]]] = {}
    failed_results: list[dict[str, object]] = []
    expected_protocol: dict[str, object] | None = None
    expected_science_identity: dict[str, object] | None = None
    for path in sorted(results_dir.glob("config_*.json")):
        payload = json.loads(path.read_text())
        if "error" in payload:
            failed_results.append(_hpo_failure_digest(payload, path=path))
            continue
        payload["_result_path"] = str(path)
        if not _is_supported_hpo_result_payload(payload):
            raise ValueError(
                f"Unsupported successful HPO result payload at {path}. "
                "Use a clean HPO root before aggregating maintained grouped-CV runs."
            )
        protocol = payload.get("protocol")
        if not isinstance(protocol, Mapping):
            raise ValueError(f"Successful HPO result at {path} is missing a protocol payload.")
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface=f"Successful HPO result at {path} protocol",
        )
        observed_config = payload.get("config")
        observed_backend = payload.get("backend")
        if not isinstance(observed_config, Mapping) or type(observed_backend) is not str:
            raise ValueError(f"Successful HPO result at {path} is missing config identity.")
        validate_line_graph_hpo_selection_row_config(
            payload,
            backend=observed_backend,
            path=path,
        )
        _validate_config_bound_log_study_protocol(
            protocol=protocol,
            config=observed_config,
            surface=f"Successful HPO result at {path}",
        )
        _require_hpo_result_selection_metric(
            payload,
            protocol=protocol,
            surface=f"Successful HPO result at {path}",
        )
        _strict_hpo_result_graph_metadata(
            payload,
            surface=f"Successful HPO result at {path}",
        )
        _validate_grouped_cv_seed_result(
            payload,
            protocol=protocol,
            surface=f"Successful HPO result at {path}",
        )
        science_identity = _hpo_protocol_science_identity(
            protocol,
            config_specific_log_study=True,
        )
        if expected_protocol is None:
            expected_protocol = dict(protocol)
            expected_science_identity = science_identity
        elif (
            expected_science_identity is None
            or science_identity != expected_science_identity
        ):
            raise ValueError(
                f"Mixed grouped-CV protocols detected in {results_dir}. "
                "Use a clean HPO root before aggregating maintained runs."
            )
        by_config.setdefault(int(payload["config_idx"]), []).append(payload)
    if expected_protocol is None and failed_results:
        failed_protocol = failed_results[0].get("protocol")
        if not isinstance(failed_protocol, Mapping):
            raise ValueError("Failed HPO result is missing its exact protocol.")
        _require_grouped_structural_hpo_protocol(
            failed_protocol,
            surface="Failed HPO result protocol",
        )
        expected_protocol = dict(failed_protocol)
    if expected_protocol is not None:
        _require_failed_hpo_digests_match_protocol(
            failed_results,
            protocol=expected_protocol,
            root=paths["grid_dir"],
            allow_config_specific_log_study=True,
        )

    failed_config_indices = _hpo_error_config_indices(
        failed_results,
        state="failed",
    )
    incomplete_result_config_indices = _hpo_error_config_indices(
        failed_results,
        state="incomplete",
    )
    failed_configs = _hpo_failed_config_details(failed_results)
    cuda_oom_failed_config_indices = _hpo_error_config_indices(
        [
            payload
            for payload in failed_results
            if _hpo_failure_digest_has_cuda_oom(payload)
        ],
        state="failed",
    )
    arm_name = str(log_study_arm_name).strip()
    requested_modular_selection = (
        modular_selection
        if modular_selection is not None
        else line_graph_hpo_modular_selection_for_backend(
            None,
            backend=backend,
        )
    )
    all_expected_configs = _requested_hpo_configs(
        backend=backend,
        search_profile=profile,
        modular_selection=requested_modular_selection,
        log_study_arm_name=arm_name,
    )
    if expected_config_indices is None:
        selected_config_indices = tuple(range(len(all_expected_configs)))
    else:
        selected_config_indices = tuple(int(index) for index in expected_config_indices)
        if (
            not selected_config_indices
            or selected_config_indices != tuple(sorted(set(selected_config_indices)))
            or any(
                index < 0 or index >= len(all_expected_configs)
                for index in selected_config_indices
            )
        ):
            raise ValueError(
                "Expected HPO config indices must be a nonempty, strictly increasing "
                "subset of the canonical grid."
            )
    expected_config_index_set = set(selected_config_indices)
    total_expected_configs = len(selected_config_indices)
    attempted_config_indices = sorted(
        set(failed_config_indices) | set(incomplete_result_config_indices)
    )
    unexpected_attempted_config_indices = sorted(
        set(attempted_config_indices) - expected_config_index_set
    )
    if unexpected_attempted_config_indices:
        raise ValueError(
            f"Observed failed HPO results for backend {backend!r} outside the "
            f"selected canonical config set: {unexpected_attempted_config_indices}."
        )

    if not by_config:
        missing_config_indices = sorted(
            (
                expected_config_index_set - set(attempted_config_indices)
            )
            | set(incomplete_result_config_indices)
        )
        selection_metadata = (
            {}
            if modular_selection is None
            else {
                "modular_selection": modular_selection.to_dict(),
                "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                "graph_connectivity": normalize_graph_connectivity(
                    modular_selection.graph_connectivity
                ),
                "is_graph_agnostic_control": (
                    modular_selection.is_graph_agnostic_control
                ),
            }
        )
        summary = {
            "backend": backend,
            "search_profile": profile,
            "selection_metric": "auroc",
            **selection_metadata,
            "n_configs": 0,
            "n_expected_configs": total_expected_configs,
            "n_missing_configs": len(missing_config_indices),
            "successful_config_count": 0,
            "failed_config_count": len(failed_config_indices),
            "incomplete_config_count": len(missing_config_indices),
            "observed_config_indices": [],
            "failed_config_indices": failed_config_indices,
            "incomplete_config_indices": missing_config_indices,
            "cuda_oom_failed_config_indices": cuda_oom_failed_config_indices,
            "attempted_config_indices": attempted_config_indices,
            "missing_config_indices": missing_config_indices,
            "expected_n_seeds": expected_seeds,
            "all_configs_complete": False,
            "all_configs_terminal": not missing_config_indices,
            "campaign_is_complete": False,
            "selection_is_complete": False,
            "results": [],
            "best_config": None,
            "failed_configs": failed_configs,
            "failed_result_count": len(failed_results),
            "failed_results": failed_results,
            "error": f"No successful HPO results found for backend {backend!r}.",
        }
        atomic_write_json(paths["summary"], summary)
        raise ValueError(f"No successful HPO results found for backend {backend!r}.")

    first_payload = next(iter(by_config.values()))[0]
    payload_modular_selection = _payload_modular_selection(first_payload)
    if modular_selection is not None:
        if payload_modular_selection is None:
            raise ValueError(
                "Successful HPO results are missing modular_selection metadata. "
                "Regenerate the maintained HPO study before aggregating it."
            )
        if payload_modular_selection.to_dict() != modular_selection.to_dict():
            raise ValueError(
                "Successful HPO results do not match the requested modular selection. "
                f"requested={modular_selection.to_dict()} "
                f"observed={payload_modular_selection.to_dict()}."
            )
        expected_modular_selection = modular_selection
    else:
        expected_modular_selection = payload_modular_selection
        if expected_modular_selection is None:
            raise ValueError(
                "Successful HPO results are missing modular_selection metadata. "
                "Regenerate the maintained HPO study before aggregating it."
    )
    expected_configs = _requested_hpo_configs(
        backend=backend,
        search_profile=profile,
        modular_selection=expected_modular_selection,
        log_study_arm_name=arm_name,
    )
    observed_config_indices = sorted(by_config)
    state_overlap = sorted(
        (set(observed_config_indices) & set(failed_config_indices))
        | (set(observed_config_indices) & set(incomplete_result_config_indices))
        | (set(failed_config_indices) & set(incomplete_result_config_indices))
    )
    if state_overlap:
        raise ValueError(
            "HPO configurations have conflicting successful, failed, or incomplete "
            f"states: {state_overlap}."
        )
    attempted_config_indices = sorted(
        set(observed_config_indices)
        | set(failed_config_indices)
        | set(incomplete_result_config_indices)
    )
    invalid_config_indices = sorted(
        set(attempted_config_indices) - expected_config_index_set
    )
    if invalid_config_indices:
        raise ValueError(
            f"Observed HPO results for backend {backend!r} include config_idx values "
            f"outside the selected canonical config set: {invalid_config_indices}. "
            "Use a clean HPO root before aggregating maintained runs."
        )
    missing_config_indices = sorted(
        (
            expected_config_index_set - set(attempted_config_indices)
        )
        | set(incomplete_result_config_indices)
    )
    if expected_protocol is None:  # pragma: no cover - guarded by nonempty by_config
        raise ValueError("Successful HPO results are missing their exact protocol.")
    selection_metric = _require_supported_hpo_selection_metric(
        expected_protocol.get("selection_metric"),
        surface="Aggregated HPO protocol",
    )
    summary_rows: list[dict[str, object]] = []
    best_row: dict[str, object] | None = None
    for config_idx, payloads in sorted(by_config.items()):
        expected_config = expected_configs[config_idx]
        for payload in payloads:
            observed_config = payload.get("config")
            if not isinstance(observed_config, Mapping) or dict(observed_config) != expected_config:
                payload_path = str(payload.get("_result_path", f"config_{config_idx:03d}.json"))
                raise ValueError(
                    f"Successful HPO result at {payload_path} no longer matches config_idx={config_idx} "
                    "in the current grouped-CV grid. Use a clean HPO root before aggregating maintained runs."
                )
        metrics = [float(payload["best_metric"]) for payload in payloads]
        best_steps = [float(payload["best_step"]) for payload in payloads]
        observed_seeds = [int(payload["seed"]) for payload in payloads]
        duplicate_seeds = sorted(
            seed for seed in set(observed_seeds) if observed_seeds.count(seed) > 1
        )
        if duplicate_seeds:
            raise ValueError(
                f"Observed duplicate HPO seed result(s) for backend {backend!r} "
                f"config_idx={config_idx}: {duplicate_seeds}. "
                "Use a clean HPO root before aggregating maintained runs."
            )
        mean_metric = sum(metrics) / len(metrics)
        std_metric = statistics.pstdev(metrics) if len(metrics) > 1 else 0.0
        mean_best_step = sum(best_steps) / len(best_steps)
        std_best_step = statistics.pstdev(best_steps) if len(best_steps) > 1 else 0.0
        is_log_study_row = "log_study_arm_name" in payloads[0].get("config", {})
        selected_common_step: int | None = None
        if is_log_study_row:
            if len(payloads) != 1 or sorted(observed_seeds) != [0] or expected_seeds != 1:
                raise ValueError(
                    "Canonical LoG promotion requires exactly HPO seed 0."
                )
            selected_common_step = int(payloads[0]["best_step"])
        is_complete = expected_seeds is None or set(observed_seeds) == set(range(expected_seeds))
        alignment_input_dim = payloads[0].get(
            "alignment_input_dim",
            payloads[0]["protocol"].get("alignment_input_dim"),
        )
        row_config = dict(payloads[0]["config"])
        if alignment_input_dim not in {None, "", 0, "0"}:
            row_config["alignment_input_dim"] = int(alignment_input_dim)
        feature_attention_num_layers = payloads[0].get(
            "feature_attention_num_layers",
            payloads[0]["protocol"].get("feature_attention_num_layers")
            if isinstance(payloads[0].get("protocol"), Mapping)
            else None,
        )
        feature_attention_num_heads = payloads[0].get(
            "feature_attention_num_heads",
            payloads[0]["protocol"].get("feature_attention_num_heads")
            if isinstance(payloads[0].get("protocol"), Mapping)
            else None,
        )
        feature_attention_role_dim = payloads[0].get(
            "feature_attention_role_dim",
            payloads[0]["protocol"].get("feature_attention_role_dim")
            if isinstance(payloads[0].get("protocol"), Mapping)
            else None,
        )
        protocol_payload = (
            payloads[0]["protocol"]
            if isinstance(payloads[0].get("protocol"), Mapping)
            else {}
        )
        graph_metadata = [
            _strict_hpo_result_graph_metadata(
                payload,
                surface=(
                    "Successful HPO result "
                    f"config_idx={config_idx} seed={payload.get('seed')!r}"
                ),
            )
            for payload in payloads
        ]
        graph_connectivity, is_graph_agnostic_control = graph_metadata[0]
        if any(metadata != graph_metadata[0] for metadata in graph_metadata):
            raise ValueError(
                "Successful HPO result graph metadata differs across seeds for "
                f"config_idx={config_idx}."
            )
        svd_rank_identities = [
            _payload_svd_rank_identity(
                payload,
                surface=(
                    "Successful HPO result "
                    f"config_idx={config_idx} seed={payload.get('seed')!r}"
                ),
            )
            for payload in payloads
        ]
        svd_rank_semantics, svd_rank_value = svd_rank_identities[0]
        if any(identity != svd_rank_identities[0] for identity in svd_rank_identities):
            raise ValueError(
                "Successful HPO result SVD retained-rank identity differs across "
                f"seeds for config_idx={config_idx}: {svd_rank_identities}."
            )
        component_edge_pipeline_contracts = [
            payload.get(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
            for payload in payloads
        ]
        if any(
            not isinstance(contract, Mapping)
            for contract in component_edge_pipeline_contracts
        ):
            raise ValueError(
                "Successful HPO results are missing exact component-edge pipeline "
                f"contracts for config_idx={config_idx}."
            )
        component_edge_pipeline_contract = dict(
            component_edge_pipeline_contracts[0]
        )
        if any(
            dict(contract) != component_edge_pipeline_contract
            for contract in component_edge_pipeline_contracts[1:]
        ):
            raise ValueError(
                "Successful HPO result component-edge pipeline contracts differ "
                f"across seeds for config_idx={config_idx}."
            )
        resolved_case_identities = [
            _resolve_aggregate_case_identities(
                payload,
                protocol=protocol_payload,
                surface=(
                    "Successful HPO result "
                    f"config_idx={config_idx} seed={payload.get('seed')!r}"
                ),
            )
            for payload in payloads
        ]
        case_ids, full_case_bank_ids = resolved_case_identities[0]
        if any(
            identities != resolved_case_identities[0]
            for identities in resolved_case_identities[1:]
        ):
            raise ValueError(
                "Successful HPO result case identities differ across seeds for "
                f"config_idx={config_idx}."
            )
        row = {
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "n_seeds": len(observed_seeds),
            "observed_seeds": sorted(observed_seeds),
            "expected_n_seeds": expected_seeds,
            "is_complete": is_complete,
            "selection_metric_contract_ok": True,
            "mean_best_metric": mean_metric,
            "std_best_metric": std_metric,
            "min_best_metric": min(metrics),
            "max_best_metric": max(metrics),
            "seed_metrics": metrics,
            "mean_best_step": mean_best_step,
            "std_best_step": std_best_step,
            "seed_best_steps": best_steps,
            "config": row_config,
            "alignment_input_dim": (
                None
                if alignment_input_dim in {None, "", 0, "0"}
                else int(alignment_input_dim)
            ),
            "support_example_limit": payloads[0].get(
                "support_example_limit",
                payloads[0]["protocol"].get("support_example_limit")
                if isinstance(payloads[0].get("protocol"), Mapping)
                else None,
            ),
            "validation_example_count": payloads[0].get(
                "validation_example_count",
                payloads[0]["protocol"].get("validation_example_count")
                if isinstance(payloads[0].get("protocol"), Mapping)
                else None,
            ),
            "protocol": (
                dict(payloads[0]["protocol"])
                if isinstance(payloads[0].get("protocol"), Mapping)
                else {}
            ),
            "feature_attention_max_batch_size": payloads[0].get(
                "feature_attention_max_batch_size",
                payloads[0]["protocol"].get("feature_attention_max_batch_size")
                if isinstance(payloads[0].get("protocol"), Mapping)
                else None,
            ),
            "feature_attention_contract": payloads[0].get(
                "feature_attention_contract",
                payloads[0]["protocol"].get("feature_attention_contract")
                if isinstance(payloads[0].get("protocol"), Mapping)
                else None,
            ),
            "feature_attention_role_dim": feature_attention_role_dim,
            "feature_attention_num_layers": feature_attention_num_layers,
            "feature_attention_num_heads": feature_attention_num_heads,
            "graph_connectivity": graph_connectivity,
            "is_graph_agnostic_control": is_graph_agnostic_control,
            "svd_processing": payloads[0]["svd_processing"],
            "svd_rank_semantics": svd_rank_semantics,
            "svd_rank_value": svd_rank_value,
            "modular_selection": dict(payloads[0]["modular_selection"]),
            COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                component_edge_pipeline_contract
            ),
            "case_ids": case_ids,
            "full_case_bank_ids": full_case_bank_ids,
            "train_case_ids": case_ids,
            "val_case_ids": case_ids,
            "trainval_case_ids": case_ids,
            "test_case_ids": payloads[0].get("test_case_ids", []),
            "feature_bank_identity": payloads[0].get(
                "feature_bank_identity",
                payloads[0]["protocol"].get("feature_bank_identity")
                if isinstance(payloads[0].get("protocol"), Mapping)
                else None,
            ),
            "source_checkout": payloads[0].get(
                "source_checkout",
                payloads[0]["protocol"].get("source_checkout")
                if isinstance(payloads[0].get("protocol"), Mapping)
                else None,
            ),
            "n_folds": int(payloads[0].get("n_folds", 1)),
            "runs": [
                {
                    "seed": payload["seed"],
                    "checkpoint_path": payload.get("checkpoint_path", ""),
                    "result_path": payload.get("result_path", ""),
                    "metrics_path": payload["metrics_path"],
                    "fold_metrics_paths": [
                        str(fold_run["metrics_path"])
                        for fold_run in payload.get("fold_runs", [])
                        if isinstance(fold_run, Mapping) and fold_run.get("metrics_path")
                    ],
                    "fold_runs": payload.get("fold_runs", []),
                    "best_metric": payload["best_metric"],
                    "best_step": payload["best_step"],
                    "resource_request": payload.get("resource_request", {}),
                    "gpu_observation": payload.get("gpu_observation", {}),
                }
                for payload in sorted(payloads, key=lambda item: int(item["seed"]))
            ],
        }
        if is_log_study_row:
            row["selected_common_step"] = selected_common_step
        validate_line_graph_hpo_selection_metadata(
            row,
            surface=f"aggregated HPO summary row backend={backend!r} config_idx={config_idx}",
            require_complete=False,
            require_current_source_checkout=False,
        )
        validate_line_graph_hpo_selection_row_config(
            row,
            backend=backend,
            path=paths["summary"],
        )
        summary_rows.append(row)
        if require_complete_seeds and not is_complete:
            continue
        if _is_better_hpo_row(
            row,
            best_row,
            selection_metric=selection_metric,
        ):
            best_row = row

    if best_row is None:
        raise ValueError(
            f"No seed-complete HPO results found for backend {backend!r} "
            f"with expected_seeds={expected_seeds}."
        )
    summary = {
        "backend": backend,
        "search_profile": profile,
        "selection_metric": selection_metric,
        "selection_metric_contract_ok": all(
            bool(row["selection_metric_contract_ok"]) for row in summary_rows
        ),
        "n_configs": len(summary_rows),
        "n_expected_configs": total_expected_configs,
        "n_missing_configs": len(missing_config_indices),
        "successful_config_count": len(summary_rows),
        "failed_config_count": len(failed_config_indices),
        "incomplete_config_count": len(missing_config_indices),
        "observed_config_indices": observed_config_indices,
        "failed_config_indices": failed_config_indices,
        "incomplete_config_indices": missing_config_indices,
        "cuda_oom_failed_config_indices": cuda_oom_failed_config_indices,
        "attempted_config_indices": attempted_config_indices,
        "missing_config_indices": missing_config_indices,
        "expected_n_seeds": expected_seeds,
        "all_configs_complete": (
            not missing_config_indices
            and not failed_config_indices
            and all(bool(row["is_complete"]) for row in summary_rows)
        ),
        "all_configs_terminal": not missing_config_indices,
        "campaign_is_complete": (
            not missing_config_indices
            and bool(summary_rows)
            and bool(best_row["is_complete"])
        ),
        "selection_is_complete": bool(best_row["is_complete"]),
        "results": summary_rows,
        "best_config": best_row,
        "failed_configs": failed_configs,
        "failed_result_count": len(failed_results),
        "failed_results": failed_results,
    }
    atomic_write_json(paths["summary"], summary)
    atomic_write_json(paths["best_config"], best_row)
    return summary


_LINE_GRAPH_EXECUTABLE_HPO_SELECTIONS: frozenset[ModularPipelineSelection] = frozenset(
    entry.modular_selection for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
)


def _line_graph_hpo_selection_is_executable(
    selection: ModularPipelineSelection,
) -> bool:
    """Return whether one selection is an executable line-graph HPO catalog entry.

    This is the boolean mirror of the fail-closed contract enforced by
    ``require_line_graph_hpo_modular_selection``: a selection qualifies only when
    ``evaluate_modular_pipeline_selection`` reports it executable and it is a
    member of the executable HPO catalog. Root-summary aggregation uses it to
    skip backend substitutions the runtime cannot execute -- ``dirgnn`` under a
    complete-DAG host study, for one, whose relation semantics are undefined --
    so the refusal never crashes a worker whose own payload already succeeded.
    """
    return (
        evaluate_modular_pipeline_selection(selection).executable
        and selection in _LINE_GRAPH_EXECUTABLE_HPO_SELECTIONS
    )


def aggregate_all_line_graph_grids(
    *,
    backends: Sequence[str],
    output_dir: str,
    search_profile: str = "full",
    modular_selection: ModularPipelineSelection | None = None,
    expected_seeds: int | None = None,
    require_complete_seeds: bool = False,
) -> dict[str, object]:
    """Aggregate all requested backends into one root HPO summary."""
    profile = resolve_line_graph_hpo_profile(search_profile)
    aggregation_targets: list[tuple[str, ModularPipelineSelection | None]] = []
    for backend in backends:
        backend_modular_selection = (
            None
            if modular_selection is None
            else line_graph_hpo_modular_selection_for_backend(
                modular_selection,
                backend=backend,
            )
        )
        if (
            backend_modular_selection is not None
            and not _line_graph_hpo_selection_is_executable(backend_modular_selection)
        ):
            # A host study only summarizes the backends whose substituted
            # selection the runtime can execute. Complete-DAG and neuron hosts
            # each have a single executable backend, so substituting the sibling
            # backend yields a non-executable selection. Skipping it at the
            # enumeration source keeps the root-summary refresh from crashing a
            # worker whose own payload already succeeded.
            continue
        aggregation_targets.append((backend, backend_modular_selection))
    if not aggregation_targets:
        raise ValueError(
            "aggregate_all_line_graph_grids found no executable backend for "
            f"backends={tuple(backends)} under modular_selection="
            f"{None if modular_selection is None else modular_selection.to_dict()}."
        )
    backend_summaries: dict[str, dict[str, object]] = {}
    for backend, backend_modular_selection in aggregation_targets:
        try:
            backend_summaries[backend] = aggregate_line_graph_grid(
                backend=backend,
                output_dir=output_dir,
                search_profile=profile,
                modular_selection=backend_modular_selection,
                expected_seeds=expected_seeds,
                require_complete_seeds=require_complete_seeds,
            )
        except ValueError as exc:
            paths = get_line_graph_hpo_paths(
                Path(output_dir),
                backend,
                search_profile=profile,
                modular_selection=backend_modular_selection,
            )
            failed_results = _collect_backend_failed_hpo_digests(paths)
            failed_config_indices = _hpo_failed_config_indices(failed_results)
            cuda_oom_failed_config_indices = _hpo_failed_config_indices(
                [
                    payload
                    for payload in failed_results
                    if _hpo_failure_digest_has_cuda_oom(payload)
                ]
            )
            attempted_config_indices = failed_config_indices
            try:
                total_expected_configs = count_line_graph_hpo_configs(
                    backend,
                    search_profile=profile,
                    modular_selection=backend_modular_selection,
                )
            except ValueError:
                # Defense in depth: this handler exists to synthesize a
                # failure-aware summary and must never re-raise. A selection the
                # runtime cannot enumerate has no expected-config count, so fall
                # back to the configs attempted.
                total_expected_configs = len(set(attempted_config_indices))
            missing_config_indices = sorted(
                set(range(total_expected_configs)) - set(attempted_config_indices)
            )
            selection_metadata = (
                {}
                if backend_modular_selection is None
                else {
                    "modular_selection": backend_modular_selection.to_dict(),
                    "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                    "graph_connectivity": normalize_graph_connectivity(
                        backend_modular_selection.graph_connectivity
                    ),
                    "is_graph_agnostic_control": (
                        backend_modular_selection.is_graph_agnostic_control
                    ),
                }
            )
            backend_summaries[backend] = {
                "backend": backend,
                "search_profile": profile,
                "selection_metric": "auroc",
                **selection_metadata,
                "n_configs": 0,
                "n_expected_configs": total_expected_configs,
                "n_missing_configs": len(missing_config_indices),
                "observed_config_indices": [],
                "failed_config_indices": failed_config_indices,
                "cuda_oom_failed_config_indices": cuda_oom_failed_config_indices,
                "attempted_config_indices": attempted_config_indices,
                "missing_config_indices": missing_config_indices,
                "expected_n_seeds": expected_seeds,
                "all_configs_complete": False,
                "selection_is_complete": False,
                "results": [],
                "best_config": None,
                "failed_result_count": len(failed_results),
                "failed_results": failed_results,
                "error": str(exc),
            }
    summary = {
        "search_profile": profile,
        "expected_n_seeds": expected_seeds,
        "backends": {
            backend: backend_summary["best_config"]
            for backend, backend_summary in backend_summaries.items()
        },
        "available_backends": [
            backend
            for backend, backend_summary in backend_summaries.items()
            if backend_summary["best_config"] is not None
        ],
        "study_complete_backends": [
            backend
            for backend, backend_summary in backend_summaries.items()
            if bool(backend_summary["all_configs_complete"])
        ],
        "complete_backends": [
            backend
            for backend, backend_summary in backend_summaries.items()
            if bool(backend_summary["all_configs_complete"])
        ],
        "selection_complete_backends": [
            backend
            for backend, backend_summary in backend_summaries.items()
            if bool(backend_summary["selection_is_complete"])
        ],
        "partial_backends": [
            backend
            for backend, backend_summary in backend_summaries.items()
            if backend_summary["best_config"] is not None
            and not bool(backend_summary["all_configs_complete"])
        ],
        "missing_backends": [
            backend
            for backend, backend_summary in backend_summaries.items()
            if backend_summary["best_config"] is None
        ],
        "summaries": backend_summaries,
    }
    root_backend, root_backend_modular_selection = aggregation_targets[0]
    root_dir = get_line_graph_hpo_paths(
        Path(output_dir),
        root_backend,
        search_profile=profile,
        modular_selection=root_backend_modular_selection,
    )["root_dir"]
    root_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root_dir / "summary.json", summary)
    _write_hpo_dynamics_outputs(root_dir=root_dir, summary=summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=str, default="")
    parser.add_argument("--backends", type=str, default=default_line_graph_backends_csv())
    parser.add_argument("--feature-bank-root", type=str, default="")
    parser.add_argument(
        "--feature-source",
        type=str,
        choices=FEATURE_SOURCE_CHOICES,
        default=FEATURE_SOURCE_RUNTIME,
        help=(
            "Feature source for HPO support episodes. "
            "'feature_bank' reads cached banks; 'runtime' materializes staged "
            "InterpBench artifacts in memory."
        ),
    )
    parser.add_argument(
        "--runtime-feature-device",
        type=str,
        default="cpu",
        help="Device used for runtime feature materialization when --feature-source=runtime.",
    )
    parser.add_argument(
        "--runtime-feature-batch-size",
        type=int,
        default=8,
        help="Prompt-pool batch size for runtime feature materialization.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--source-checkout-json",
        type=str,
        default="",
        help=(
            "Path to the frozen launch source-checkout contract written by "
            "the HPO orchestrator."
        ),
    )
    parser.add_argument("--search-profile", type=str, default="coarse")
    parser.add_argument(
        "--log-study-arm-name",
        type=str,
        default="",
        help="Run one named arm from the study manifest instead of the open grid.",
    )
    parser.add_argument(
        "--log-hpo-profile",
        choices=LOG_HPO_PROFILE_NAMES,
        default="full",
        help=(
            "Search profile to run. "
            "Config indices stay those of the full grid in every profile."
        ),
    )
    parser.add_argument("--train-case-ids", type=str, default="")
    parser.add_argument("--val-case-ids", type=str, default="")
    parser.add_argument(
        "--require-curated-atb",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--config-idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--fold-index",
        type=int,
        default=-1,
        help="Run only one grouped-CV fold shard when non-negative.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--feature-alignment",
        type=str,
        choices=(FEATURE_ALIGNMENT_FEATURE_ATTENTION,),
        default=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )
    parser.add_argument(
        "--alignment-input-dim",
        type=int,
        default=0,
        help="Fixed input width the feature-attention aligner maps every case to. Required.",
    )
    parser.add_argument(
        "--feature-attention-max-batch-size",
        type=int,
        default=0,
        help=(
            "Batch size for feature-attention chunking. "
            "Zero uses the built-in default."
        ),
    )
    parser.add_argument(
        "--feature-creation",
        type=str,
        choices=(FEATURE_CREATION_RAW,),
        default=FEATURE_CREATION_RAW,
    )
    parser.add_argument(
        "--graph-transformation",
        type=str,
        choices=(
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        ),
        default=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    )
    parser.add_argument(
        "--graph-connectivity",
        type=str,
        choices=GRAPH_CONNECTIVITY_CHOICES,
        default=GRAPH_CONNECTIVITY_OBSERVED,
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    )
    parser.add_argument(
        "--patience-evals",
        type=int,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    )
    parser.add_argument("--telemetry-every-steps", type=int, default=0)
    parser.add_argument("--expected-seeds", type=int, default=0)
    parser.add_argument(
        "--checkpoint-policy",
        type=str,
        choices=CHECKPOINT_POLICY_CHOICES,
        default=CHECKPOINT_POLICY_NONE,
        help=(
            "Model checkpoint saving policy for fold-local HPO runs. "
            "The default writes metrics only."
        ),
    )
    parser.add_argument(
        "--prewarm-support-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--support-example-limit",
        type=int,
        default=LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
        help=(
            "Cap on support examples loaded from each support pool."
        ),
    )
    parser.add_argument(
        "--validation-example-count",
        type=int,
        default=INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
        help=(
            "Examples sampled per validation case, with a fixed seed."
        ),
    )
    parser.add_argument(
        "--evaluation-max-context-edges-per-batch",
        type=int,
        default=None,
        help=(
            "Cap the edges per batch during component DirGNN validation. "
            "Omit to evaluate without a cap."
        ),
    )
    parser.add_argument(
        "--structural-split-spec",
        type=str,
        default="",
        help=(
            "Path to the structural split spec JSON. "
            "Defaults to the spec committed under config/."
        ),
    )
    parser.add_argument("--wandb-mode", type=str, default="disabled")
    parser.add_argument("--wandb-project", type=str, default="line-graph-circuit-learning")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-group", type=str, default="")
    parser.add_argument("--wandb-tags", type=str, default="")
    parser.add_argument("--resource-class", type=str, default="")
    parser.add_argument("--resource-partition", type=str, default="")
    parser.add_argument("--resource-gres", type=str, default="")
    parser.add_argument("--resource-mem", type=str, default="")
    parser.add_argument("--resource-cpus", type=str, default="")
    parser.add_argument(
        "--profile-events",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write deterministic MI_PROFILE_JSONL artifacts for each HPO worker.",
    )
    parser.add_argument(
        "--profile-stage-interval-s",
        type=float,
        default=0.0,
        help="Optional periodic structured-profile sample interval for long stages.",
    )
    parser.add_argument("--get-best", action="store_true")
    parser.add_argument("--aggregate-all", action="store_true")
    parser.add_argument(
        "--aggregate-fold-results",
        action="store_true",
        help="Aggregate completed fold shards into one seed-level HPO result.",
    )
    parser.add_argument("--list-configs", action="store_true")
    parser.add_argument("--require-complete-seeds", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every_steps,
        patience_evals=args.patience_evals,
        early_stopping_min_delta=args.early_stopping_min_delta,
        surface="Maintained HPO worker",
    )
    args.output_dir = str(
        ensure_output_dir_allowed(
            args.output_dir,
            surface="Maintained HPO worker",
        )
    )
    if str(args.backend).strip():
        validate_line_graph_backend(
            args.backend,
            surface="maintained line-graph HPO",
            allow_disabled=True,
        )
    backends = parse_line_graph_backends(
        args.backends,
        surface="line-graph HPO aggregation",
        allow_disabled=True,
    )
    cli_modular_selection = _cli_modular_selection(args)
    aggregation_modular_selection = cli_modular_selection
    require_line_graph_hpo_modular_selection(
        cli_modular_selection,
    )
    log_study_arm_name = str(args.log_study_arm_name).strip()
    log_manifest = load_log_study_manifest(hpo_profile=args.log_hpo_profile)
    if log_study_arm_name:
        arm = log_manifest.arm(log_study_arm_name)
        if (
            str(args.backend).strip() != arm.grid
            or cli_modular_selection != arm.modular_selection
            or str(args.search_profile) != "full"
            or int(args.seed) != 0
            or int(args.expected_seeds) != 1
        ):
            raise ValueError(
                "--log-study-arm-name requires its exact backend, modular selection, "
                "full profile, seed 0, and expected_seeds=1."
            )
        if args.aggregate_all:
            raise ValueError(
                "Canonical LoG arms aggregate independently; --aggregate-all is forbidden."
            )
    else:
        if log_manifest.hpo_profile_name != "full":
            raise ValueError(
                "--log-hpo-profile screening requires --log-study-arm-name."
            )
    resolved_alignment_input_dim = _resolve_requested_alignment_input_dim(
        modular_selection=cli_modular_selection,
        alignment_input_dim=int(args.alignment_input_dim),
    )
    if int(args.feature_attention_max_batch_size) < 0:
        raise ValueError("--feature-attention-max-batch-size must be non-negative.")
    if int(args.support_example_limit) <= 0:
        raise ValueError(
            "--support-example-limit must be positive for maintained line-graph HPO."
        )
    if int(args.validation_example_count) <= 0:
        raise ValueError("--validation-example-count must be positive.")
    if int(args.validation_example_count) != INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT:
        raise ValueError(
            "--validation-example-count must equal "
            f"{INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT} for maintained line-graph HPO."
        )
    if int(args.fold_index) < -1:
        raise ValueError("--fold-index must be -1 or non-negative.")
    selected_log_config_indices = (
        log_manifest.selected_config_indices(arm.grid)
        if log_study_arm_name
        else None
    )
    resolved_support_example_limit = int(args.support_example_limit)
    if args.list_configs:
        backend = validate_line_graph_backend(
            args.backend,
            surface="line-graph HPO config listing",
            allow_disabled=True,
        )
        requested_configs = _requested_hpo_configs(
            backend=backend,
            search_profile=resolve_line_graph_hpo_profile(args.search_profile),
            modular_selection=cli_modular_selection,
            log_study_arm_name=log_study_arm_name,
        )
        listed_configs = (
            requested_configs
            if selected_log_config_indices is None
            else [
                requested_configs[index]
                for index in selected_log_config_indices
            ]
        )
        payload = {
            "backend": backend,
            "search_profile": resolve_line_graph_hpo_profile(args.search_profile),
            "n_configs": len(listed_configs),
            "configs": listed_configs,
            "modular_selection": cli_modular_selection.to_dict(),
            "alignment_input_dim": resolved_alignment_input_dim,
        }
        if selected_log_config_indices is not None:
            payload["log_hpo_profile"] = log_manifest.profile_binding()
            payload["config_indices"] = list(selected_log_config_indices)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if args.get_best:
        backend = validate_line_graph_backend(
            args.backend,
            surface="line-graph HPO summary lookup",
            allow_disabled=True,
        )
        summary = aggregate_line_graph_grid(
            backend=backend,
            output_dir=args.output_dir,
            search_profile=args.search_profile,
            modular_selection=aggregation_modular_selection,
            expected_seeds=args.expected_seeds if args.expected_seeds > 0 else None,
            require_complete_seeds=args.require_complete_seeds,
            log_study_arm_name=log_study_arm_name,
            expected_config_indices=selected_log_config_indices,
        )
        print(
            f"Best line-graph HPO config for {backend}: "
            f"config_idx={summary['best_config']['config_idx']} "
            f"mean_best_metric={summary['best_config']['mean_best_metric']:.4f}"
        )
        return
    if args.aggregate_all:
        if not backends:
            raise ValueError("Expected at least one backend for --aggregate-all.")
        summary = aggregate_all_line_graph_grids(
            backends=backends,
            output_dir=args.output_dir,
            search_profile=args.search_profile,
            modular_selection=aggregation_modular_selection,
            expected_seeds=args.expected_seeds if args.expected_seeds > 0 else None,
            require_complete_seeds=args.require_complete_seeds,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    frozen_source_checkout = _load_source_checkout_payload(args.source_checkout_json)
    if args.aggregate_fold_results:
        backend = validate_line_graph_backend(
            args.backend,
            surface="maintained HPO fold aggregation",
            allow_disabled=True,
        )
        result = aggregate_line_graph_hpo_fold_results(
            backend=backend,
            output_dir=args.output_dir,
            search_profile=args.search_profile,
            config_idx=args.config_idx,
            seed=args.seed,
            modular_selection=cli_modular_selection,
            expected_seeds=args.expected_seeds if args.expected_seeds > 0 else None,
            source_checkout=frozen_source_checkout,
            log_study_arm_name=log_study_arm_name,
            log_hpo_profile=log_manifest.hpo_profile_name,
        )
        if "error" in result:
            raise SystemExit(result["error"])
        print(
            f"Aggregated line-graph HPO folds backend={backend} "
            f"config_idx={args.config_idx} seed={args.seed} "
            f"best_metric={float(result['best_metric']):.6f}"
        )
        return
    backend = validate_line_graph_backend(
        args.backend,
        surface="maintained HPO worker",
        allow_disabled=True,
    )
    fold_index = int(args.fold_index) if int(args.fold_index) >= 0 else None
    profile_stage_interval_s = (
        float(args.profile_stage_interval_s)
        if float(args.profile_stage_interval_s) > 0.0
        else None
    )
    preworker_profile_env = None
    preworker_profile_events_initialized = False
    if bool(args.profile_events):
        profile = resolve_line_graph_hpo_profile(args.search_profile)
        result_path = (
            line_graph_hpo_fold_result_path(
                Path(args.output_dir),
                backend,
                args.config_idx,
                args.seed,
                int(fold_index),
                search_profile=profile,
                modular_selection=cli_modular_selection,
            )
            if fold_index is not None
            else line_graph_hpo_result_path(
                Path(args.output_dir),
                backend,
                args.config_idx,
                args.seed,
                search_profile=profile,
                modular_selection=cli_modular_selection,
            )
        )
        existing_has_profile_artifacts = False
        if result_path.exists():
            try:
                existing_payload = json.loads(result_path.read_text())
            except json.JSONDecodeError:
                existing_payload = None
            existing_has_profile_artifacts = (
                isinstance(existing_payload, Mapping)
                and "error" not in existing_payload
                and _profile_artifacts_present(existing_payload)
            )
        profile_jsonl_path = line_graph_hpo_profile_jsonl_path(
            Path(args.output_dir),
            backend,
            args.config_idx,
            args.seed,
            fold_index=fold_index,
            search_profile=profile,
            modular_selection=cli_modular_selection,
        )
        profile_summary_path = profile_jsonl_path.with_suffix(".summary.json")
        if not existing_has_profile_artifacts:
            preworker_profile_env = _apply_line_graph_hpo_profile_env(
                profile_jsonl_path=profile_jsonl_path,
                profile_summary_path=profile_summary_path,
                enabled=True,
                stage_interval_s=profile_stage_interval_s,
                truncate=True,
            )
            preworker_profile_events_initialized = True
    try:
        preworker_depth_env = None
        if preworker_profile_events_initialized:
            preworker_depth_env = {
                "MI_PROFILE_MAX_DEPTH": os.environ.get("MI_PROFILE_MAX_DEPTH")
            }
            os.environ["MI_PROFILE_MAX_DEPTH"] = "1"
        with profiled_stage(
            "line_graph_hpo resolve case ids",
            fields={
                "feature_source": args.feature_source,
                "train_case_ids_explicit": bool(_parse_case_ids(args.train_case_ids)),
                "val_case_ids_explicit": bool(_parse_case_ids(args.val_case_ids)),
                "require_curated_atb": bool(args.require_curated_atb),
            },
        ):
            case_resolution = resolve_line_graph_hpo_case_resolution(
                args.feature_bank_root,
                train_case_ids=_parse_case_ids(args.train_case_ids),
                val_case_ids=_parse_case_ids(args.val_case_ids),
                require_curated_additional_tracrbench=args.require_curated_atb,
                feature_source=args.feature_source,
                structural_split_spec=args.structural_split_spec,
                n_folds=(
                    log_manifest.fold_count if log_study_arm_name else None
                ),
            )
            train_case_ids = case_resolution.train_case_ids
            val_case_ids = case_resolution.val_case_ids
    except Exception:
        if (
            preworker_profile_events_initialized
            and "profile_jsonl_path" in locals()
            and "profile_summary_path" in locals()
        ):
            _finalize_profile_artifact(
                profile_jsonl_path=profile_jsonl_path,
                profile_summary_path=profile_summary_path,
                enabled=True,
            )
        raise
    finally:
        if "preworker_depth_env" in locals() and preworker_depth_env is not None:
            _restore_line_graph_hpo_profile_env(preworker_depth_env)
        if preworker_profile_env is not None:
            _restore_line_graph_hpo_profile_env(preworker_profile_env)
    result = run_line_graph_grid_point(
        backend=backend,
        feature_bank_root=args.feature_bank_root,
        feature_source=args.feature_source,
        runtime_feature_device=args.runtime_feature_device,
        runtime_feature_batch_size=args.runtime_feature_batch_size,
        output_dir=args.output_dir,
        train_case_ids=train_case_ids,
        val_case_ids=val_case_ids,
        search_profile=args.search_profile,
        config_idx=args.config_idx,
        seed=args.seed,
        device=args.device,
        alignment_input_dim=resolved_alignment_input_dim,
        feature_attention_max_batch_size=(
            int(args.feature_attention_max_batch_size)
            if int(args.feature_attention_max_batch_size) > 0
            else (
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
                if feature_alignment_uses_feature_attention(
                    cli_modular_selection.feature_alignment
                )
                else None
            )
        ),
        modular_selection=cli_modular_selection,
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every_steps,
        patience_evals=args.patience_evals,
        telemetry_every_steps=args.telemetry_every_steps,
        early_stopping_min_delta=args.early_stopping_min_delta,
        expected_seeds=args.expected_seeds if args.expected_seeds > 0 else None,
        prewarm_support_cache=args.prewarm_support_cache,
        support_example_limit=resolved_support_example_limit,
        validation_example_count=int(args.validation_example_count),
        require_curated_atb=bool(args.require_curated_atb),
        checkpoint_policy=args.checkpoint_policy,
        structural_split_spec=args.structural_split_spec,
        wandb_mode=args.wandb_mode,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_group=args.wandb_group,
        wandb_tags=args.wandb_tags,
        fold_index=fold_index,
        profile_events=bool(args.profile_events),
        profile_stage_interval_s=profile_stage_interval_s,
        preserve_existing_profile_events=preworker_profile_events_initialized,
        evaluation_max_context_edges_per_batch=(
            args.evaluation_max_context_edges_per_batch
        ),
        precomputed_split_manifest=(
            case_resolution.split_manifest
            if "case_resolution" in locals()
            else None
        ),
        precomputed_full_case_bank_ids=(
            case_resolution.full_case_bank_ids
            if "case_resolution" in locals()
            else None
        ),
        source_checkout=frozen_source_checkout,
        resource_class=args.resource_class,
        resource_partition=args.resource_partition,
        resource_gres=args.resource_gres,
        resource_mem=args.resource_mem,
        resource_cpus=args.resource_cpus,
        log_study_arm_name=log_study_arm_name,
        log_hpo_profile=log_manifest.hpo_profile_name,
    )
    if "error" in result:
        raise SystemExit(result["error"])
    print(
        f"Completed line-graph HPO trial backend={backend} "
        f"config_idx={args.config_idx} seed={args.seed} "
        f"best_metric={float(result['best_metric']):.4f}"
    )


if __name__ == "__main__":
    main()
