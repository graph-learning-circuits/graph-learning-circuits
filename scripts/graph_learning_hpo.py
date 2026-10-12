"""Run grouped cross-validation for one hyperparameter setting and merge its folds."""

from __future__ import annotations

import functools
import gc
import json
import math
import random
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from mi.data.feature_source import (
    FEATURE_SOURCE_RUNTIME,
    configure_runtime_feature_jax_platform_for_argv,
)

configure_runtime_feature_jax_platform_for_argv(
    sys.argv,
    default_feature_source=FEATURE_SOURCE_RUNTIME,
)

import numpy as np
import torch

from config.graph_learning_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    STUDY_MANIFEST,
    dagformer_use_bn_for_connectivity,
    enumerate_hpo_configs,
    line_graph_hpo_alignment_input_dim,
    require_line_graph_hpo_modular_selection,
    require_line_graph_maintained_grouped_cv_schedule,
    resolve_line_graph_hpo_profile,
    split_line_graph_hpo_config,
)
from config.study import (
    evaluation_inventory_for_split,
    load_study_manifest,
)
from mi.data.feature_bank import (
    INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    FeatureBankLayout,
)
from mi.data.feature_bank_dataset import FeatureBankCaseStore, FeatureBankSplit
from mi.data.feature_source import (
    FEATURE_SOURCE_FEATURE_BANK,
    normalize_feature_source,
)
from mi.data.interpbench_case_selection import (
    default_staged_maintained_case_bank_and_structural_split,
    resolve_maintained_interpbench_case_ids,
)
from mi.data.interpbench_program_analysis import (
    load_structural_program_split_record,
    validate_structural_program_split_record,
)
from mi.data.runtime_interpbench_feature_store import (
    select_runtime_interpbench_case_stores,
)
from mi.evaluation.structural_selection import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    SAMPLED_STRUCTURAL_METRIC_SPEC,
    pipeline_metric,
    sampled_structural_metric_spec_is_compatible,
    select_pipeline,
    select_structural_step,
)
from mi.file_io import atomic_write_json
from mi.graphs.connectivity_controls import (
    parse_persisted_graph_agnostic_flag,
    parse_persisted_graph_connectivity,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.hpo.protocol import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
    validate_line_graph_hpo_selection_metadata,
    validate_line_graph_hpo_selection_row_config,
)
from mi.importance.hpo.protocol import (
    require_grouped_structural_hpo_protocol as _require_grouped_structural_hpo_protocol,
)
from mi.importance.modular_pipeline import (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_modular_pipeline_selection,
    reject_persisted_svd_processing,
)
from mi.importance.training.graph_learner import (
    CHECKPOINT_POLICY_TERMINAL,
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    build_line_graph_backend,
    build_official_interpbench_validation_callbacks,
    configure_component_evaluation_context_edge_budget,
    create_line_graph_trainer,
    current_component_edge_pipeline_contract,
    normalize_checkpoint_policy,
    preflight_support_pool_contracts,
    require_no_removed_dagformer_config_fields,
    save_line_graph_run,
    select_case_stores,
    validate_store_metadata_compatibility,
)
from mi.importance.training.selection_metrics import (
    resolve_selection_metric_value,
    selection_metric_aliases,
    selection_metric_direction,
)
from mi.utils.names import safe_method_name
from mi.utils.progress import progress_stage
from mi.utils.structural_splits import (
    active_structural_split_name,
    structural_split_record_identity,
)


class MismatchedSuccessfulHPOResultError(ValueError):
    """Raised when an existing successful result has different settings."""


LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC = dict(SAMPLED_STRUCTURAL_METRIC_SPEC)


@dataclass(frozen=True)
class LineGraphHPOCaseResolution:
    """Cross-validation cases and grouped cross-validation split."""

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
    "val_official_evaluation_s",
    "val_callback_build_s",
    "val_callbacks_built",
}

_MEAN_FROM_TOTAL_KEYS = {
    "val_support_load_mean_s": ("val_support_load_s", "val_case_count"),
    "val_predict_mean_s": ("val_predict_s", "val_case_count"),
    "val_official_evaluation_mean_s": (
        "val_official_evaluation_s",
        "val_case_count",
    ),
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
        key for key in _EVALUATION_CONTEXT_EDGE_BUDGET_PROVENANCE_KEYS if key in payload
    ]
    if not present:
        return {}
    if len(present) != len(_EVALUATION_CONTEXT_EDGE_BUDGET_PROVENANCE_KEYS):
        raise ValueError(
            f"{surface} must record both the requested and the effective "
            "evaluation_max_context_edges_per_batch."
        )
    resolved: dict[str, int] = {}
    for key in _EVALUATION_CONTEXT_EDGE_BUDGET_PROVENANCE_KEYS:
        value = payload[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{surface} has invalid {key}={value!r}.")
        resolved[key] = value
    if (
        resolved["evaluation_max_context_edges_per_batch_requested"]
        != resolved["evaluation_max_context_edges_per_batch_effective"]
    ):
        raise ValueError(
            f"{surface} has different requested and effective values of "
            "evaluation_max_context_edges_per_batch."
        )
    return resolved


def _same_declared_value(observed: object, expected: object) -> bool:
    """Compare configuration values without treating bools as integers."""
    if isinstance(observed, bool) != isinstance(expected, bool):
        return False
    return observed == expected


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unique_case_ids(case_ids: Sequence[str]) -> list[str]:
    """Return the stripped case IDs in order, without duplicates or empty entries."""
    seen: set[str] = set()
    ordered: list[str] = []
    for case_id in case_ids:
        resolved = str(case_id).strip()
        if not resolved or resolved in seen:
            continue
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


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
    """Read an optional limit on context edges per evaluation batch."""
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError(
            "Expected evaluation_max_context_edges_per_batch to be an int, "
            f"got {type(value).__name__}."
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
                f"{surface} requires a positive int "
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
                f"{surface} requires a positive int "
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
    *, feature_attention_max_batch_size: object, surface: str
) -> int:
    """Return feature_attention_max_batch_size, or the default when it is unset."""
    if feature_attention_max_batch_size in {None, ""}:
        return LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    try:
        resolved = int(feature_attention_max_batch_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{surface} feature_attention_max_batch_size must be positive, got {feature_attention_max_batch_size!r}."
        ) from exc
    if resolved <= 0:
        raise ValueError(
            f"{surface} feature_attention_max_batch_size must be positive, got {feature_attention_max_batch_size!r}."
        )
    return resolved


def _resolve_protocol_feature_attention_int(
    *, value: object, default: int, key: str
) -> int:
    config_value = default if value in {None, ""} else value
    return _resolve_trial_feature_attention_int(config={key: config_value}, key=key)


def _resolve_requested_alignment_input_dim(
    *,
    modular_selection: ModularPipelineSelection,
    alignment_input_dim: int | None,
) -> int:
    expected = line_graph_hpo_alignment_input_dim(modular_selection)
    requested = _coerce_optional_alignment_input_dim(alignment_input_dim)
    if requested is not None and requested != expected:
        raise ValueError(f"alignment_input_dim must equal {expected}, got {requested}.")
    return expected


def _resolve_trial_alignment_input_dim(
    *,
    config: Mapping[str, object],
    modular_selection: ModularPipelineSelection,
    requested_alignment_input_dim: int | None,
) -> int:
    expected = _resolve_requested_alignment_input_dim(
        modular_selection=modular_selection,
        alignment_input_dim=requested_alignment_input_dim,
    )
    recorded = _coerce_optional_alignment_input_dim(config.get("alignment_input_dim"))
    if recorded is not None and recorded != expected:
        raise ValueError(
            f"The hyperparameter setting's alignment_input_dim must equal {expected}, "
            f"got {recorded}."
        )
    return expected


def _resolve_trial_feature_attention_int(
    *, config: Mapping[str, object], key: str
) -> int:
    if key not in config:
        raise ValueError(f"The hyperparameter setting is missing {key}.")
    try:
        resolved = int(config[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid {key}={config[key]!r} in the hyperparameter setting."
        ) from exc
    if resolved <= 0:
        raise ValueError(
            f"Expected positive {key} in the hyperparameter setting, "
            f"got {config[key]!r}."
        )
    return resolved


def _requested_hpo_configs(
    *,
    backend: str,
    search_profile: str,
    modular_selection: ModularPipelineSelection,
    study_arm_name: str,
) -> list[dict[str, object]]:
    """Return the hyperparameter settings of one GCL configuration."""
    if not study_arm_name:
        raise ValueError("Hyperparameter search requires a GCL configuration name.")
    arm = STUDY_MANIFEST.arm(study_arm_name)
    if (
        search_profile != "full"
        or backend != arm.grid
        or modular_selection != arm.modular_selection
    ):
        raise ValueError(
            "Expected the 'full' search profile and the backend and modular_selection "
            "of the GCL configuration."
        )
    return enumerate_hpo_configs(arm.name)


def _requested_hpo_config(
    *,
    backend: str,
    config_idx: int,
    search_profile: str,
    modular_selection: ModularPipelineSelection,
    study_arm_name: str,
) -> dict[str, object]:
    configs = _requested_hpo_configs(
        backend=backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
        study_arm_name=study_arm_name,
    )
    if config_idx < 0 or config_idx >= len(configs):
        raise IndexError(
            f"Hyperparameter setting index {config_idx} is out of range for "
            f"{len(configs)} settings."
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
):
    """Build the graph learner for one hyperparameter setting.

    If the setting has a ``study_arm_name``, check the setting and the built model
    against the operator settings of that GCL configuration.
    """
    require_no_removed_dagformer_config_fields(
        backend_config,
        backend=backend,
        surface="The backend configuration",
    )
    canonical_arm = None
    if "study_arm_name" in backend_config:
        arm_name = backend_config["study_arm_name"]
        if type(arm_name) is not str:
            raise ValueError("study_arm_name must be a string.")
        canonical_arm = STUDY_MANIFEST.arm(arm_name)
        if (
            canonical_arm.modular_selection != modular_selection
            or canonical_arm.grid != backend
        ):
            raise ValueError(
                "The GCL configuration does not match the backend or modular_selection."
            )
    if canonical_arm is not None:
        expected = {
            **STUDY_MANIFEST.hpo_config(canonical_arm),
            **STUDY_MANIFEST.operator_contract(canonical_arm).get(
                "fixed_runtime_config", {}
            ),
            "study_arm_name": canonical_arm.name,
        }
        if canonical_arm.grid == GRAPH_LEARNING_DAGFORMER:
            expected["use_bn"] = dagformer_use_bn_for_connectivity(
                canonical_arm.modular_selection.graph_connectivity
            )
        missing = sorted(key for key in expected if key not in backend_config)
        contradictions = {
            key: {"expected": value, "observed": backend_config.get(key)}
            for key, value in expected.items()
            if key in backend_config
            and not _same_declared_value(backend_config[key], value)
        }
        if missing or contradictions:
            raise ValueError(
                "The hyperparameter setting does not match the operator settings "
                "of its GCL configuration: "
                f"missing={missing} contradictions={contradictions}."
            )
    setup = build_line_graph_backend(
        backend,
        hidden_dim=int(backend_config["hidden_dim"]),
        num_layers=int(backend_config["num_layers"]),
        num_heads=int(backend_config.get("num_heads", 1)),
        dropout=float(backend_config["dropout"]),
        use_bn=bool(backend_config.get("use_bn", True)),
        dirgnn_convolution=str(backend_config.get("dirgnn_convolution", "graphconv")),
        # This limit counts edges, and max_contexts_per_batch counts contexts.
        max_context_edges_per_batch=int(
            backend_config.get("max_context_edges_per_batch", 0)
        ),
        fully_connected_eval_contexts_per_batch=int(
            backend_config.get("fully_connected_eval_contexts_per_batch", 0)
        ),
        top_k=None,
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
            raise ValueError("The DirGNN model does not report its operator settings.")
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
                "dirgnn_convolution does not match the operator of the GCL "
                "configuration."
            )
        semantic_contract = STUDY_MANIFEST.operator_contract(canonical_arm).get(
            "semantic_contract", {}
        )
        if not isinstance(semantic_contract, Mapping):
            raise ValueError("The DirGNN semantic_contract must be a mapping.")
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
                "The built DirGNN operator does not match its GCL configuration: "
                f"{mismatches}."
            )
    if canonical_arm is not None and backend == GRAPH_LEARNING_DAGFORMER:
        contract = setup.dagformer_operator_contract
        if not isinstance(contract, Mapping):
            raise ValueError(
                "The DAGformer model does not report its operator settings."
            )
        realized_model = getattr(setup.model, "graph_learner", setup.model)
        realized_config = getattr(realized_model, "config", None)
        if realized_config is None:
            realized_config = getattr(
                getattr(realized_model, "backbone", None),
                "config",
                None,
            )
        expected_runtime = STUDY_MANIFEST.operator_contract(canonical_arm)[
            "fixed_runtime_config"
        ]
        expected_runtime = {
            **expected_runtime,
            "use_bn": dagformer_use_bn_for_connectivity(
                canonical_arm.modular_selection.graph_connectivity
            ),
        }
        runtime_mismatches = {
            key: {"expected": value, "observed": getattr(realized_config, key, None)}
            for key, value in expected_runtime.items()
            if getattr(realized_config, key, None) != value
        }
        if runtime_mismatches:
            raise ValueError(
                "The built DAGformer runtime settings do not match its GCL "
                "configuration: "
                f"{runtime_mismatches}."
            )
        expected_realized = STUDY_MANIFEST.operator_contract(canonical_arm)[
            "semantic_contract"
        ]
        realized_mismatches = {
            key: {"expected": value, "observed": contract.get(key)}
            for key, value in expected_realized.items()
            if not _same_declared_value(contract.get(key), value)
        }
        if realized_mismatches:
            raise ValueError(
                "The built DAGformer operator does not match its GCL configuration: "
                f"{realized_mismatches}."
            )
    return setup


def _validate_complete_hpo_split_manifest(split_manifest: object):
    """Check that a split record is valid for grouped cross-validation."""
    to_dict = getattr(split_manifest, "to_dict", None)
    if not callable(to_dict):
        raise ValueError("Hyperparameter search requires a split record.")
    record = to_dict()
    if not isinstance(record, Mapping):
        raise ValueError("The split record must serialize to a mapping.")
    return validate_structural_program_split_record(record)


def _load_complete_hpo_split_manifest():
    """Load and check the split record of the active split."""
    return _validate_complete_hpo_split_manifest(load_structural_program_split_record())


def _split_evaluation_inventory(manifest, split_manifest: object) -> dict[str, object]:
    """Return the held-out case list of a split record."""
    return evaluation_inventory_for_split(
        manifest,
        split_name=active_structural_split_name(),
        test_case_ids=list(getattr(split_manifest, "test_case_ids", ())),
        record_version=int(getattr(split_manifest, "version", 0)),
    )


@functools.cache
def _cached_split_evaluation_inventory(
    split_name: str,
) -> tuple[tuple[str, object], ...]:
    # The cache key is the split name, so each split record is loaded only once.
    inventory = _split_evaluation_inventory(
        STUDY_MANIFEST, _load_complete_hpo_split_manifest()
    )
    return tuple(sorted(inventory.items()))


def _active_split_evaluation_inventory() -> dict[str, object]:
    """Return the held-out case list of the active split."""
    return dict(_cached_split_evaluation_inventory(active_structural_split_name()))


def _require_complete_hpo_case_bank(
    case_ids: Sequence[str],
    *,
    split_manifest: object,
    surface: str,
) -> list[str]:
    """Check that the case IDs equal the cross-validation cases of the split record."""
    resolved_case_ids = _unique_case_ids(case_ids)
    expected_case_ids = _grouped_manifest_trainval_case_ids(split_manifest)
    if resolved_case_ids != expected_case_ids:
        raise ValueError(
            f"{surface} must list the cross-validation cases of the split "
            "record in order. "
            f"expected={expected_case_ids} observed={resolved_case_ids}."
        )
    return expected_case_ids


def _grouped_manifest_trainval_case_ids(split_manifest: object) -> list[str]:
    trainval_case_ids = _unique_case_ids(
        getattr(split_manifest, "trainval_case_ids", ())
    )
    if not trainval_case_ids:
        raise ValueError("The split record has no cross-validation cases.")
    return trainval_case_ids


def _selected_hpo_fold_indices(
    split_manifest: object,
    fold_index: int | None,
) -> set[int] | None:
    if fold_index is None:
        return None
    selected_fold_indices = {int(fold_index)}
    available_fold_indices = {
        int(fold.fold_index) for fold in getattr(split_manifest, "folds", ())
    }
    if selected_fold_indices - available_fold_indices:
        raise ValueError(
            f"Unknown fold_index={int(fold_index)}. "
            f"Expected one of: {sorted(available_fold_indices)}."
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
) -> tuple[tuple[dict[str, FeatureBankCaseStore], tuple[FeatureBankSplit, ...]], ...]:
    if selected_fold_indices is None:
        return ((dict(all_stores), (FeatureBankSplit.TRAIN, FeatureBankSplit.VAL)),)
    selected_train_case_ids: list[str] = []
    selected_val_case_ids: list[str] = []
    for fold in getattr(split_manifest, "folds", ()):
        if int(fold.fold_index) not in selected_fold_indices:
            continue
        selected_train_case_ids.extend(
            str(case_id) for case_id in getattr(fold, "train_case_ids", ())
        )
        selected_val_case_ids.extend(
            str(case_id) for case_id in getattr(fold, "val_case_ids", ())
        )
    slices: list[
        tuple[dict[str, FeatureBankCaseStore], tuple[FeatureBankSplit, ...]]
    ] = []
    if selected_train_case_ids:
        slices.append(
            (
                _stores_for_case_ids(all_stores, selected_train_case_ids),
                (FeatureBankSplit.TRAIN,),
            )
        )
    if selected_val_case_ids:
        slices.append(
            (
                _stores_for_case_ids(all_stores, selected_val_case_ids),
                (FeatureBankSplit.VAL,),
            )
        )
    return tuple(slices)


def resolve_line_graph_hpo_case_resolution(
    feature_bank_root: str | Path,
    *,
    train_case_ids: Sequence[str] | None = None,
    val_case_ids: Sequence[str] | None = None,
    require_curated_additional_tracrbench: bool = False,
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    n_folds: int | None = None,
) -> LineGraphHPOCaseResolution:
    """Return the cross-validation cases and the grouped cross-validation split."""
    resolved_feature_source = normalize_feature_source(feature_source)
    resolved_train = _unique_case_ids(train_case_ids or [])
    resolved_val = _unique_case_ids(val_case_ids or [])
    if resolved_train or resolved_val:
        raise ValueError(
            "Grouped cross-validation takes its cases from "
            "the split record. Pass "
            "no --train-case-ids and no --val-case-ids."
        )
    if resolved_feature_source == FEATURE_SOURCE_RUNTIME:
        resolved_case_bank, split_manifest = (
            default_staged_maintained_case_bank_and_structural_split(
                include_ioi=False,
                require_curated_atb=require_curated_additional_tracrbench,
            )
        )
        split_manifest = _validate_complete_hpo_split_manifest(split_manifest)
        trainval_case_ids = _grouped_manifest_trainval_case_ids(split_manifest)
        trainval_set = set(trainval_case_ids)
        resolved_train = [
            case_id for case_id in resolved_case_bank if case_id in trainval_set
        ]
        resolved_train = _require_complete_hpo_case_bank(
            resolved_train,
            split_manifest=split_manifest,
            surface="The runtime case list",
        )
        if n_folds is not None and (
            type(getattr(split_manifest, "n_folds", None)) is not int
            or split_manifest.n_folds != n_folds
        ):
            raise ValueError("The split record fold count differs from n_folds.")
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
    )
    if not resolved_train:
        raise ValueError("The feature bank has no cases for hyperparameter search.")
    split_manifest = _load_complete_hpo_split_manifest()
    resolved_train = _require_complete_hpo_case_bank(
        resolved_train,
        split_manifest=split_manifest,
        surface="The feature bank case list",
    )
    if n_folds is not None and (
        type(getattr(split_manifest, "n_folds", None)) is not int
        or split_manifest.n_folds != n_folds
    ):
        raise ValueError("The split record fold count differs from n_folds.")
    return LineGraphHPOCaseResolution(
        train_case_ids=list(resolved_train),
        val_case_ids=list(resolved_train),
        full_case_bank_ids=list(resolved_train),
        split_manifest=split_manifest,
    )


def get_line_graph_hpo_paths(
    output_dir: Path,
    backend: str,
    *,
    search_profile: str = "full",
) -> dict[str, Path]:
    """Return the output directories for one graph learning backend."""
    resolve_line_graph_hpo_profile(search_profile)
    root_dir = output_dir / "line_graph_hpo"
    grid_dir = root_dir / safe_method_name(backend)
    return {
        "root_dir": root_dir,
        "grid_dir": grid_dir,
        "results_dir": grid_dir / "results",
        "fold_results_dir": grid_dir / "fold_results",
        "runs_dir": grid_dir / "runs",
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
) -> Path:
    """Return the result path for one hyperparameter setting and seed."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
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
) -> Path:
    """Return the result path for one fold of a hyperparameter setting."""
    paths = get_line_graph_hpo_paths(
        Path(output_dir),
        backend,
        search_profile=search_profile,
    )
    return (
        paths["fold_results_dir"]
        / f"config_{int(config_idx):03d}_seed{int(seed)}_fold{int(fold_index):02d}.json"
    )


PEAK_MEMORY_FIELDS = ("peak_alloc_gib_max", "peak_reserved_gib_max")


def _run_peak_memory(
    fold_runs: Sequence[Mapping[str, object]],
) -> dict[str, float]:
    """Return the largest reported CUDA memory peak across folds."""
    peaks: dict[str, float] = {}
    for field_name in PEAK_MEMORY_FIELDS:
        values = [
            float(fold_run[field_name])
            for fold_run in fold_runs
            if isinstance(fold_run, Mapping)
            and isinstance(fold_run.get(field_name), (int, float))
            and not isinstance(fold_run.get(field_name), bool)
        ]
        if values:
            peaks[field_name] = max(values)
    return peaks


def _validate_failed_fold_protocols(
    failed_results: Sequence[Mapping[str, object]],
    *,
    protocol: Mapping[str, object],
    root: Path,
) -> None:
    expected = _hpo_protocol_science_identity(protocol)
    for payload in failed_results:
        observed = payload.get("protocol")
        if (
            not isinstance(observed, Mapping)
            or _hpo_protocol_science_identity(observed) != expected
        ):
            raise ValueError(
                f"Failed fold result {payload.get('path', root)} has a different "
                "grouped cross-validation protocol."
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
    split_identity_sha256: str,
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
    held_out_skeleton_ids: Sequence[str],
    early_stopping_min_delta: float = LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
) -> dict[str, object]:
    """Build the protocol that a saved result must match for reuse."""
    if prewarm_support_cache is not False:
        raise ValueError("Hyperparameter search requires prewarm_support_cache=False.")
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        surface="The grouped cross-validation protocol",
    )
    resolved_selection_metric = _require_supported_hpo_selection_metric(
        selection_metric, surface="The grouped cross-validation protocol"
    )
    if resolved_selection_metric != OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC:
        raise ValueError(
            "Hyperparameter search requires "
            f"selection_metric={OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC!r}."
        )
    resolved_modular_selection = parse_persisted_modular_pipeline_selection(
        modular_selection, field_name="protocol modular_selection"
    )
    if resolved_modular_selection is None:
        raise ValueError("The protocol requires modular_selection.")
    resolved_alignment_input_dim = _resolve_requested_alignment_input_dim(
        modular_selection=resolved_modular_selection,
        alignment_input_dim=alignment_input_dim,
    )
    resolved_support_example_limit, resolved_validation_example_count = (
        _resolve_maintained_hpo_counts(
            support_example_limit=support_example_limit,
            validation_example_count=validation_example_count,
            surface="The protocol",
        )
    )
    serialized_modular_selection = resolved_modular_selection.to_dict()
    protocol_feature_attention_max_batch_size = (
        _resolve_trial_feature_attention_max_batch_size(
            feature_attention_max_batch_size=feature_attention_max_batch_size,
            surface="The protocol",
        )
    )
    protocol_feature_attention_role_dim = _resolve_protocol_feature_attention_int(
        value=feature_attention_role_dim,
        default=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
        key="feature_attention_role_dim",
    )
    protocol_feature_attention_num_layers = _resolve_protocol_feature_attention_int(
        value=feature_attention_num_layers,
        default=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
        key="feature_attention_num_layers",
    )
    protocol_feature_attention_num_heads = _resolve_protocol_feature_attention_int(
        value=feature_attention_num_heads,
        default=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
        key="feature_attention_num_heads",
    )
    protocol_feature_attention_contract = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
    )
    if re.fullmatch("[0-9a-f]{64}", split_identity_sha256) is None:
        raise ValueError(
            "The protocol requires the SHA-256 identifier of the split record."
        )
    payload = {
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
        "backend": str(backend),
        "search_profile": str(search_profile),
        "feature_source": normalize_feature_source(feature_source),
        "feature_bank_root": ""
        if normalize_feature_source(feature_source) == FEATURE_SOURCE_RUNTIME
        else str(Path(feature_bank_root)),
        "case_ids": list(case_ids),
        "full_case_bank_ids": [str(case_id) for case_id in full_case_bank_ids],
        "test_case_ids": [str(case_id) for case_id in test_case_ids],
        "split_identity_sha256": split_identity_sha256,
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
        "alignment_input_dim": None
        if resolved_alignment_input_dim is None
        else int(resolved_alignment_input_dim),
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
        "held_out_skeleton_ids": [
            str(skeleton_id) for skeleton_id in held_out_skeleton_ids
        ],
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
        field_name="protocol modular_selection",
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
    split_manifest: object | None = None,
    full_case_bank_ids: Sequence[str] | None = None,
    early_stopping_min_delta: float = LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    n_folds: int | None = None,
) -> dict[str, object]:
    """Build the grouped cross-validation protocol recorded with each result."""
    profile = resolve_line_graph_hpo_profile(search_profile)
    resolved_feature_source = normalize_feature_source(feature_source)
    resolved_full_case_bank_ids = _unique_case_ids(
        full_case_bank_ids
        if full_case_bank_ids is not None
        else _resolved_hpo_bank_case_ids(
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
        )
    )
    resolved_split_manifest = (
        _validate_complete_hpo_split_manifest(split_manifest)
        if split_manifest is not None
        else _load_complete_hpo_split_manifest()
    )
    if n_folds is not None and (
        type(getattr(resolved_split_manifest, "n_folds", None)) is not int
        or resolved_split_manifest.n_folds != n_folds
    ):
        raise ValueError("The split record fold count differs from n_folds.")
    held_out_skeleton_ids = tuple(resolved_split_manifest.held_out_skeleton_ids)
    trainval_case_ids = _grouped_manifest_trainval_case_ids(resolved_split_manifest)
    resolved_full_case_bank_ids = _require_complete_hpo_case_bank(
        resolved_full_case_bank_ids,
        split_manifest=resolved_split_manifest,
        surface="The protocol case list",
    )
    test_case_ids = list(getattr(resolved_split_manifest, "test_case_ids", ()))
    split_identity_sha256 = str(
        getattr(resolved_split_manifest, "split_identity_sha256", "")
    )
    serialized_modular_selection = _serialize_hpo_modular_selection(modular_selection)
    resolved_modular_selection = parse_persisted_modular_pipeline_selection(
        serialized_modular_selection,
        field_name="protocol modular_selection",
    )
    if resolved_modular_selection is None:
        raise ValueError("The protocol requires modular_selection.")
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
        surface="The protocol",
    )
    return _build_hpo_protocol_payload(
        backend=backend,
        search_profile=profile,
        feature_bank_root=feature_bank_root,
        feature_source=resolved_feature_source,
        case_ids=trainval_case_ids,
        full_case_bank_ids=resolved_full_case_bank_ids,
        test_case_ids=test_case_ids,
        split_identity_sha256=split_identity_sha256,
        selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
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
        held_out_skeleton_ids=held_out_skeleton_ids,
    )


def _require_supported_hpo_selection_metric(
    value: object,
    *,
    surface: str,
) -> str:
    """Check that the selection metric is AUROC on InterpBench's promoted edges."""
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{surface} requires an exact selection_metric name.")
    if value != OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC:
        raise ValueError(
            f"{surface} requires selection_metric="
            f"{OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC!r}, got {value!r}."
        )
    try:
        direction = selection_metric_direction(value)
    except KeyError as exc:
        raise ValueError(
            f"{surface} has unsupported selection_metric={value!r}."
        ) from exc
    aliases = selection_metric_aliases(value)
    if direction != "max" or aliases != (value,):
        raise ValueError(
            f"{surface} requires {value!r} to be maximized and to have no aliases."
        )
    return value


def _require_hpo_result_selection_metric(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    surface: str,
) -> str:
    """Check that a result and its protocol name the same selection metric."""
    selection_metric = _require_supported_hpo_selection_metric(
        protocol.get("selection_metric"),
        surface=f"{surface} protocol",
    )
    if payload.get("selection_metric") != selection_metric:
        raise ValueError(
            f"{surface} selection_metric disagrees with its protocol. "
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
    """Return whether a saved result matches the requested protocol."""
    existing_protocol = payload.get("protocol")
    if not isinstance(existing_protocol, Mapping):
        return False
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="The requested protocol",
        )
        _require_grouped_structural_hpo_protocol(
            existing_protocol,
            surface="The saved protocol",
        )
    except ValueError:
        return False
    if _hpo_protocol_science_identity(
        existing_protocol
    ) != _hpo_protocol_science_identity(protocol):
        return False
    if payload.get("selection_metric_contract_ok") is not True:
        return False
    if "train_case_ids" in payload or "val_case_ids" in payload:
        return False
    try:
        _require_hpo_result_selection_metric(
            payload,
            protocol=protocol,
            surface="The saved result",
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
    return _hpo_result_graph_metadata_matches(payload)


def _strict_hpo_result_graph_metadata(
    payload: Mapping[str, object],
    *,
    surface: str,
) -> tuple[str, bool]:
    protocol = payload.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError(f"{surface} is missing its protocol.")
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
                f"{surface} protocol sets alignment_input_dim for a modular_selection "
                "without feature attention."
            )
        if result_alignment_input_dim is not None:
            raise ValueError(
                f"{surface} sets alignment_input_dim for a modular_selection "
                "without feature attention."
            )
    else:
        if protocol_alignment_input_dim != expected_alignment_input_dim:
            raise ValueError(
                f"{surface} protocol alignment_input_dim disagrees with "
                "modular_selection. "
                f"protocol={protocol_alignment_input_dim!r} "
                f"expected={expected_alignment_input_dim!r}."
            )
        if result_alignment_input_dim != expected_alignment_input_dim:
            raise ValueError(
                f"{surface} alignment_input_dim disagrees with the "
                "modular_selection. "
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
            f"result={result_graph_connectivity!r} "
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
            f"{surface} is_graph_agnostic_control disagrees between "
            "result and protocol."
        )
    return result_graph_connectivity, result_graph_agnostic_control


def _hpo_result_graph_metadata_matches(payload: Mapping[str, object]) -> bool:
    try:
        _strict_hpo_result_graph_metadata(payload, surface="The result")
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
    """Return whether a saved result matches the requested settings and protocol."""
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="The requested protocol",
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
    existing_protocol = payload.get("protocol")
    if not isinstance(existing_protocol, Mapping):
        return False
    try:
        _validate_grouped_cv_seed_result(
            payload,
            # Check the saved files against the protocol recorded with them.
            protocol=existing_protocol,
            surface="The saved result",
        )
    except ValueError:
        return False
    return True


def _hpo_protocol_science_identity(
    protocol: Mapping[str, object],
) -> dict[str, object]:
    """Return the protocol with a compatible ``validation_metric_spec`` replaced by the current one.

    A saved result can be reused only if this function returns the same protocol for it and for the requested run.
    """
    identity = dict(protocol)
    validation_metric_spec = identity.get("validation_metric_spec")
    if sampled_structural_metric_spec_is_compatible(validation_metric_spec):
        identity["validation_metric_spec"] = dict(SAMPLED_STRUCTURAL_METRIC_SPEC)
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
    """Return whether a saved fold result matches the requested setting and protocol."""
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="The requested protocol",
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
            surface="The saved fold result protocol",
        )
    except ValueError:
        return False
    if _hpo_protocol_science_identity(
        existing_protocol
    ) != _hpo_protocol_science_identity(protocol):
        return False
    if payload.get("selection_metric_contract_ok") is not True:
        return False
    if "train_case_ids" in payload or "val_case_ids" in payload:
        return False
    try:
        _require_hpo_result_selection_metric(
            payload,
            protocol=protocol,
            surface="The saved fold result",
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
        _require_current_hpo_validation_metric_spec(
            payload,
            surface="The saved fold result",
        )
        for key in (
            "metrics_path",
            "best_step",
            "best_metric",
            "best_metrics",
            "best_case_metrics",
            "validation_case_group_ids",
            "checkpoint_path",
            "checkpoint_policy",
            "checkpoint_saved",
            "terminal_checkpoint",
        ):
            _require_exact_persisted_field(
                payload,
                key=key,
                expected=fold_run.get(key),
                surface="The saved fold result",
            )
        fold_metrics, validation_history = _load_grouped_cv_fold_metrics(
            fold_run,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            expected_fold_index=fold_index,
            # Check the fold files against the protocol recorded with them.
            protocol=existing_protocol,
            selection_metric=str(payload["selection_metric"]),
            surface="The saved fold result",
        )
        _require_exact_persisted_field(
            payload,
            key=COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
            expected=dict(fold_metrics[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]),
            surface="The saved fold result",
        )
        selected_rows = [
            row
            for row in validation_history
            if isinstance(row, Mapping) and row.get("step") == fold_run.get("best_step")
        ]
        if len(selected_rows) != 1:
            raise ValueError(
                "The saved fold result must have exactly one validation history "
                "row at best_step."
            )
        selected_case_metrics, selected_group_ids = (
            _validation_case_metrics_from_history_row(
                selected_rows[0],
                val_case_ids=_require_case_id_list(
                    fold_run.get("val_case_ids"),
                    surface="The saved fold result val_case_ids",
                ),
                selection_metric=str(payload["selection_metric"]),
                surface="The saved fold result at best_step",
            )
        )
        for key, expected in (
            ("best_case_metrics", selected_case_metrics),
            ("validation_case_group_ids", selected_group_ids),
        ):
            _require_exact_persisted_field(
                fold_run,
                key=key,
                expected=expected,
                surface="The saved fold result",
            )
            _require_exact_persisted_field(
                fold_metrics,
                key=key,
                expected=expected,
                surface="The saved fold metrics file",
            )
        _require_fold_terminal_checkpoint(
            fold_run,
            expected_fold_index=fold_index,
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
    """Raise ValueError if a result directory has results of another protocol."""
    _require_grouped_structural_hpo_protocol(
        protocol,
        surface="The requested protocol",
    )
    if config is not None:
        _validate_config_bound_study_protocol(
            protocol=protocol,
            config=config,
            surface="The requested protocol",
        )
    requested_science_identity = _hpo_protocol_science_identity(protocol)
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
        protocol_matches = (
            isinstance(
                existing_protocol,
                Mapping,
            )
            and _hpo_protocol_science_identity(
                existing_protocol,
            )
            == requested_science_identity
        )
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
            _validate_config_bound_study_protocol(
                protocol=existing_protocol,
                config=existing_config,
                surface=f"The result at {path}",
            )
            if not _payload_matches_hpo_protocol(
                payload,
                protocol=existing_protocol,
                config=existing_config,
            ):
                raise ValueError("The result does not match its protocol.")
            _validate_grouped_cv_seed_result(
                payload,
                protocol=existing_protocol,
                surface=f"The result at {path}",
            )
        except ValueError:
            mismatched.append(path.name)
    if mismatched:
        raise ValueError(
            "The output directory has successful results from a different protocol. "
            "Use an empty output directory or remove these results: "
            + ", ".join(mismatched)
        )


def _validate_config_bound_study_protocol(
    *,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
    surface: str,
) -> None:
    """Check the study settings in a protocol against the GCL configuration."""
    require_no_removed_dagformer_config_fields(
        config,
        backend=config.get("backend"),
        surface=surface,
    )
    arm_name = config.get("study_arm_name")
    if arm_name is None:
        if "study" in protocol:
            raise ValueError(
                f"{surface} has study settings, but its hyperparameter setting "
                "names no GCL configuration."
            )
        return
    if type(arm_name) is not str or not arm_name:
        raise ValueError(f"{surface} requires study_arm_name to be a nonempty string.")
    study = protocol.get("study")
    if not isinstance(study, Mapping):
        raise ValueError(f"{surface} is missing its study settings.")
    config_backend = config.get("backend")
    if type(config_backend) is not str or protocol.get("backend") != config_backend:
        raise ValueError(
            f"{surface} backend disagrees with its hyperparameter setting."
        )
    if study.get("arm_name") != arm_name:
        raise ValueError(
            f"{surface} GCL configuration disagrees with its hyperparameter setting."
        )
    arm = STUDY_MANIFEST.arm(arm_name)
    if config_backend != arm.grid:
        raise ValueError(f"{surface} backend disagrees with its GCL configuration.")
    if study.get("manifest_id") != STUDY_MANIFEST.manifest_id:
        raise ValueError(f"{surface} names a different study manifest.")
    expected_operator_contract = STUDY_MANIFEST.operator_contract(arm)
    observed_operator_contract = study.get("operator_contract")
    if (
        not isinstance(observed_operator_contract, Mapping)
        or dict(observed_operator_contract) != expected_operator_contract
    ):
        raise ValueError(
            f"{surface} operator settings differ from its GCL configuration."
        )
    expected_operator_config = {
        **STUDY_MANIFEST.hpo_config(arm),
        **expected_operator_contract.get("fixed_runtime_config", {}),
    }
    if arm.grid == GRAPH_LEARNING_DAGFORMER:
        expected_operator_config["use_bn"] = dagformer_use_bn_for_connectivity(
            arm.modular_selection.graph_connectivity
        )
    contradictions = sorted(
        key
        for key, value in expected_operator_config.items()
        if not _same_declared_value(config.get(key), value)
    )
    if contradictions:
        raise ValueError(
            f"{surface} hyperparameter setting does not match the operator "
            "settings of its GCL configuration: "
            f"{contradictions}."
        )
    expected_study_fields = {
        "selected_step_field": "selected_common_step",
        "evaluation_inventory": _active_split_evaluation_inventory(),
        "grouped_fold_indices": list(STUDY_MANIFEST.grouped_fold_indices),
    }
    drifted_study_fields = sorted(
        key for key, value in expected_study_fields.items() if study.get(key) != value
    )
    if drifted_study_fields:
        raise ValueError(
            f"{surface} study settings differ from the study manifest: "
            f"{drifted_study_fields}."
        )
    hpo_seed = study.get("hpo_seed")
    if type(hpo_seed) is not int or hpo_seed not in STUDY_MANIFEST.hpo_seeds:
        raise ValueError(f"{surface} study settings name a seed outside the study.")


def _is_supported_hpo_result_payload(payload: Mapping[str, object]) -> bool:
    """Return whether a result records a valid grouped cross-validation protocol."""
    protocol = payload.get("protocol")
    if not isinstance(protocol, Mapping):
        return False
    try:
        _require_grouped_structural_hpo_protocol(
            protocol,
            surface="The result protocol",
        )
    except ValueError:
        return False
    return True


def _aggregate_metric_dicts(
    rows: Sequence[tuple[dict[str, float], float]],
) -> dict[str, float]:
    """Sum the fold counts and total times, and take weighted means of the other metrics.

    The function then recomputes each mean time from its total time and case count.
    """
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
            "The fold's diagnostics field must be a mapping with a positive n_val_leakage_groups."
        )
    if "n_val_exact_classes" in diagnostics:
        raise ValueError(
            "The fold's diagnostics field contains the unsupported key n_val_exact_classes. "
            "Use n_val_leakage_groups."
        )
    if "n_val_leakage_groups" not in diagnostics:
        raise ValueError("The fold's diagnostics field requires n_val_leakage_groups.")
    value = diagnostics["n_val_leakage_groups"]
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("n_val_leakage_groups must be finite and positive.")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError("n_val_leakage_groups must be finite and positive.")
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
    """Return True for CUDA out of memory errors and errors whose message matches a known fatal CUDA failure."""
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
    """Combine the fold metric histories step by step with ``_aggregate_metric_dicts``."""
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
                        "is_full_fold_coverage": len(metrics_rows)
                        == int(expected_n_folds),
                    }
                    if expected_n_folds is not None
                    else {}
                ),
            }
        )
    return aggregated_history


def _require_case_id_list(value: object, *, surface: str) -> list[str]:
    """Return a saved list of case IDs after checking that each is a nonempty string."""
    if not isinstance(value, list) or any(
        type(case_id) is not str or not case_id for case_id in value
    ):
        raise ValueError(f"{surface} requires a list of nonempty string case IDs.")
    return list(value)


def _resolve_aggregate_case_identities(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    surface: str,
) -> tuple[list[str], list[str]]:
    """Return the protocol case IDs after checking that the result has the same IDs."""
    case_ids = _require_case_id_list(
        protocol.get("case_ids"),
        surface=f"{surface} protocol case_ids",
    )
    full_case_bank_ids = _require_case_id_list(
        protocol.get("full_case_bank_ids"),
        surface=f"{surface} protocol full_case_bank_ids",
    )
    if not case_ids or not full_case_bank_ids:
        raise ValueError(
            f"{surface} protocol requires nonempty case_ids and full_case_bank_ids."
        )
    for key, expected in (
        ("case_ids", case_ids),
        ("trainval_case_ids", case_ids),
        ("full_case_bank_ids", full_case_bank_ids),
    ):
        _require_exact_persisted_field(
            payload,
            key=key,
            expected=expected,
            surface=surface,
        )
    if "train_case_ids" in payload or "val_case_ids" in payload:
        raise ValueError(f"{surface} must not contain train_case_ids or val_case_ids.")
    return case_ids, full_case_bank_ids


def _require_exact_persisted_field(
    payload: Mapping[str, object],
    *,
    key: str,
    expected: object,
    surface: str,
) -> None:
    """Check a saved field's type and value."""
    observed = payload.get(key)
    if type(observed) is not type(expected) or observed != expected:
        raise ValueError(
            f"{surface} has mismatched {key}. Expected {expected!r}, "
            f"observed {observed!r}."
        )


def _require_grouped_cv_component_edge_pipeline_contract(
    payload: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    surface: str,
) -> dict[str, object]:
    """Return the ``component_edge_pipeline_contract`` of a metrics file."""
    for key in ("endpoint_pooling", "endpoint_combiner"):
        value = protocol.get(key)
        if value is not None and (type(value) is not str or not value):
            raise ValueError(
                f"{surface} protocol requires {key} to be a nonempty string when set."
            )
    observed = payload.get(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    if not isinstance(observed, Mapping):
        raise ValueError(
            f"{surface} is missing {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD}."
        )
    return dict(observed)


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
    """Load a fold's metrics file after checking it against the protocol."""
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
            f"{surface} selection_metric disagrees with its protocol. "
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
    _require_current_hpo_validation_metric_spec(
        fold_run,
        surface=surface,
    )
    fold_index = fold_run.get("fold_index")
    if (
        type(fold_index) is not int
        or fold_index < 0
        or fold_index != expected_fold_index
    ):
        raise ValueError(
            f"{surface} has an unexpected fold_index. "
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
        raise ValueError(f"{surface} is missing metrics_path.")
    metrics_path = Path(raw_metrics_path)
    if not metrics_path.is_file():
        raise ValueError(f"{surface} metrics file does not exist at {metrics_path}.")
    try:
        metrics_payload = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{surface} metrics file is unreadable at {metrics_path}."
        ) from exc
    if not isinstance(metrics_payload, Mapping):
        raise ValueError(f"{surface} metrics file must contain a mapping.")
    metrics_payload = dict(metrics_payload)
    _require_current_hpo_validation_metric_spec(
        metrics_payload,
        surface=f"{surface} metrics file",
    )
    artifact_metrics_path = metrics_payload.get("metrics_path")
    if type(artifact_metrics_path) is not str or (
        Path(artifact_metrics_path).resolve() != metrics_path.resolve()
    ):
        raise ValueError(
            f"{surface} metrics file records a different metrics_path. "
            f"expected={metrics_path} observed={artifact_metrics_path!r}."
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
            surface=f"{surface} metrics file",
        )
    _require_grouped_cv_component_edge_pipeline_contract(
        metrics_payload,
        protocol=protocol,
        surface=f"{surface} metrics file",
    )
    trainer_config = metrics_payload.get("trainer_config")
    if not isinstance(trainer_config, Mapping):
        raise ValueError(f"{surface} metrics file is missing trainer_config.")
    _require_current_hpo_validation_metric_spec(
        trainer_config,
        surface=f"{surface} trainer_config",
    )
    embedded_protocol = trainer_config.get("protocol")
    if not isinstance(embedded_protocol, Mapping):
        raise ValueError(f"{surface} trainer_config is missing its protocol.")
    _require_grouped_structural_hpo_protocol(
        embedded_protocol,
        surface=f"{surface} trainer_config protocol",
    )
    if dict(embedded_protocol) != dict(protocol):
        raise ValueError(
            f"{surface} trainer_config protocol differs from the fold protocol."
        )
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
        or fold_best_step != max_steps
        or (fold_best_step != max_steps and fold_best_step % eval_every_steps != 0)
    ):
        raise ValueError(f"{surface} fold best_step must equal max_steps.")
    _require_exact_persisted_field(
        metrics_payload,
        key="best_step",
        expected=fold_best_step,
        surface=f"{surface} metrics file",
    )
    fold_best_metric = fold_run.get("best_metric")
    artifact_best_metric = metrics_payload.get("best_metric")
    for value in (fold_best_metric, artifact_best_metric):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{surface} requires finite numeric best_metric values.")
    if (
        type(artifact_best_metric) is not type(fold_best_metric)
        or artifact_best_metric != fold_best_metric
    ):
        raise ValueError(
            f"{surface} metrics file best_metric differs from the fold result."
        )
    fold_best_metrics = fold_run.get("best_metrics")
    artifact_best_metrics = metrics_payload.get("best_metrics")
    if not isinstance(fold_best_metrics, Mapping) or not isinstance(
        artifact_best_metrics, Mapping
    ):
        raise ValueError(f"{surface} requires fold best_metrics mappings.")
    if dict(artifact_best_metrics) != dict(fold_best_metrics):
        raise ValueError(
            f"{surface} metrics file best_metrics differ from the fold result."
        )
    for key in (
        "checkpoint_path",
        "checkpoint_policy",
        "checkpoint_saved",
    ):
        _require_exact_persisted_field(
            metrics_payload,
            key=key,
            expected=fold_run.get(key),
            surface=f"{surface} metrics file",
        )
    validation_history = metrics_payload.get("validation_history")
    if not isinstance(validation_history, list) or not validation_history:
        raise ValueError(f"{surface} metrics file has no validation_history.")
    for history_position, history_row in enumerate(validation_history):
        if not isinstance(history_row, Mapping):
            raise ValueError(
                f"{surface} validation history entry {history_position} "
                "must be a mapping."
            )
        _validation_case_metrics_from_history_row(
            history_row,
            val_case_ids=val_case_ids,
            selection_metric=selection_metric,
            surface=(f"{surface} validation history entry {history_position}"),
        )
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
    """Select a training step from the validation metrics averaged over all folds."""
    (
        max_steps,
        eval_every_steps,
        patience_evals,
        early_stopping_min_delta,
    ) = _require_grouped_structural_hpo_protocol(
        protocol,
        surface="The step selection protocol",
    )
    if not fold_runs:
        raise ValueError("Step selection requires at least one fold.")
    protocol_science_identity = _hpo_protocol_science_identity(protocol)
    histories: list[dict[int, Mapping[str, object]]] = []
    weights: list[float] = []
    fold_pipeline_contract: dict[str, object] | None = None
    for fold_position, fold_run in enumerate(fold_runs):
        fold_protocol = fold_run.get("protocol")
        if not isinstance(fold_protocol, Mapping):
            raise ValueError("Step selection requires the protocol of each fold.")
        if (
            _hpo_protocol_science_identity(
                fold_protocol,
            )
            != protocol_science_identity
        ):
            raise ValueError("The folds have different protocols.")
        diagnostics = fold_run.get("diagnostics", {})
        weight = _fold_group_count(
            diagnostics if isinstance(diagnostics, Mapping) else {}
        )
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                "The fold weight must be finite and positive. "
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
            surface=f"Fold at position {fold_position}",
        )
        observed_pipeline_contract = dict(
            metrics_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]
        )
        if fold_pipeline_contract is None:
            fold_pipeline_contract = observed_pipeline_contract
        elif observed_pipeline_contract != fold_pipeline_contract:
            raise ValueError(
                f"The folds have different {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD} "
                "values."
            )

        metrics_by_step: dict[int, Mapping[str, object]] = {}
        observed_steps: list[int] = []
        for history_position, item in enumerate(validation_history):
            if not isinstance(item, Mapping):
                raise ValueError(
                    "Validation history entries must be mappings. "
                    f"fold_position={fold_position} history_position={history_position}."
                )
            raw_step = item.get("step")
            if isinstance(raw_step, bool) or not isinstance(raw_step, int):
                raise ValueError(
                    "The validation history contains an invalid step. "
                    f"fold_position={fold_position} history_position={history_position}."
                )
            step = raw_step
            if step <= 0 or (observed_steps and step <= observed_steps[-1]):
                raise ValueError(
                    "Validation history steps must be positive, unique, "
                    "and strictly increasing. "
                    f"fold_position={fold_position} step={step}."
                )
            if step > int(max_steps) or (
                step != int(max_steps) and step % int(eval_every_steps) != 0
            ):
                raise ValueError(
                    "A validation history step is off the evaluation schedule. "
                    f"fold_position={fold_position} step={step} "
                    f"max_steps={int(max_steps)} "
                    f"eval_every_steps={int(eval_every_steps)}."
                )
            metrics = item.get("metrics")
            if not isinstance(metrics, Mapping):
                raise ValueError(
                    "A validation history entry is missing metrics. "
                    f"fold_position={fold_position} step={step}."
                )
            metric_value = resolve_selection_metric_value(metrics, selection_metric)
            if metric_value is None or not math.isfinite(float(metric_value)):
                raise ValueError(
                    "The validation history is missing a finite selection metric. "
                    f"fold_position={fold_position} step={step} "
                    f"selection_metric={selection_metric!r}."
                )
            raw_snapshot_group_count = metrics.get("val_group_count")
            if isinstance(raw_snapshot_group_count, bool) or not isinstance(
                raw_snapshot_group_count, Real
            ):
                raise ValueError(
                    "The validation history val_group_count must be a "
                    "finite, positive real number. "
                    f"fold_position={fold_position} step={step} "
                    f"val_group_count={raw_snapshot_group_count!r}."
                )
            snapshot_group_count = float(raw_snapshot_group_count)
            if not math.isfinite(snapshot_group_count) or snapshot_group_count <= 0.0:
                raise ValueError(
                    "The validation history val_group_count must be a "
                    "finite, positive real number. "
                    f"fold_position={fold_position} step={step} "
                    f"val_group_count={raw_snapshot_group_count!r}."
                )
            if snapshot_group_count != weight:
                raise ValueError(
                    "The validation history val_group_count must equal the "
                    "fold's n_val_leakage_groups. "
                    f"fold_position={fold_position} step={step} "
                    f"val_group_count={metrics.get('val_group_count')!r} "
                    f"n_val_leakage_groups={weight!r}."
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
                "The validation history must cover every scheduled evaluation "
                f"up to its last step. fold_position={fold_position} "
                f"expected={expected_steps} observed={observed_steps}."
            )
        if terminal_step != int(max_steps):
            raise ValueError("Each fold validation history must end at max_steps.")
        histories.append(metrics_by_step)
        weights.append(weight)

    common_steps = set(histories[0])
    for history in histories[1:]:
        common_steps.intersection_update(history)
    if not common_steps:
        raise ValueError("The fold validation histories have no step in common.")

    rows = []
    for step in sorted(common_steps):
        aggregated = _aggregate_metric_dicts(
            [
                (dict(history[step]), weight)
                for history, weight in zip(histories, weights, strict=True)
            ]
        )
        rows.append((step, aggregated))
    return select_structural_step(
        rows, patience_evals=patience_evals, min_delta=early_stopping_min_delta
    )


def _require_selected_metric_mapping(
    observed: object,
    *,
    expected: Mapping[str, float],
    surface: str,
) -> dict[str, float]:
    """Check that saved metrics equal the recomputed metrics."""
    if not isinstance(observed, Mapping) or set(observed) != set(expected):
        raise ValueError(f"{surface} keys differ from the recomputed metrics.")
    resolved: dict[str, float] = {}
    for key, expected_value in expected.items():
        value = observed.get(key)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{surface} has non-numeric metric {key}={value!r}.")
        resolved_value = float(value)
        if not math.isfinite(resolved_value) or resolved_value != float(expected_value):
            raise ValueError(
                f"{surface} metric {key!r} disagrees with recomputation. "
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
    """Check a merged result by recomputing the step selection from the folds."""
    if payload.get("selection_metric_contract_ok") is not True:
        raise ValueError(f"{surface} requires selection_metric_contract_ok=True.")
    _require_current_hpo_validation_metric_spec(payload, surface=surface)
    obsolete_checkpoint_fields = {
        "checkpoint_path",
        "checkpoint_policy",
        "checkpoint_saved",
        "train_case_ids",
        "val_case_ids",
    }.intersection(payload)
    if obsolete_checkpoint_fields:
        raise ValueError(
            f"{surface} contains fields that belong to single folds: "
            f"{sorted(obsolete_checkpoint_fields)}."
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
        raise ValueError(f"{surface} requires backend to be a string.")
    _require_exact_persisted_field(
        protocol,
        key="backend",
        expected=backend,
        surface=f"{surface} protocol",
    )
    config_idx = payload.get("config_idx")
    seed = payload.get("seed")
    if type(config_idx) is not int or config_idx < 0:
        raise ValueError(f"{surface} requires a non-negative int config_idx.")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"{surface} requires a non-negative int seed.")
    selection_metric = _require_hpo_result_selection_metric(
        payload,
        protocol=protocol,
        surface=surface,
    )
    fold_runs = payload.get("fold_runs")
    if (
        not isinstance(fold_runs, list)
        or not fold_runs
        or any(not isinstance(fold_run, Mapping) for fold_run in fold_runs)
    ):
        raise ValueError(f"{surface} requires non-empty fold_runs mappings.")
    protocol_n_folds = protocol.get("n_folds")
    if type(protocol_n_folds) is not int or protocol_n_folds <= 0:
        raise ValueError(f"{surface} protocol requires a positive int n_folds.")
    _require_exact_persisted_field(
        payload,
        key="n_folds",
        expected=protocol_n_folds,
        surface=surface,
    )
    if len(fold_runs) != protocol_n_folds:
        raise ValueError(
            f"{surface} fold count disagrees with its protocol. "
            f"fold_runs={len(fold_runs)} n_folds={protocol_n_folds}."
        )
    observed_fold_indices = [fold_run.get("fold_index") for fold_run in fold_runs]
    if observed_fold_indices != list(range(protocol_n_folds)):
        raise ValueError(
            f"{surface} fold_runs must be ordered exactly by fold_index. "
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
        raise ValueError(
            f"{surface} requires an int best_step on the evaluation schedule."
        )
    if stored_step != recomputed_step:
        raise ValueError(
            f"{surface} best_step disagrees with the fold histories. "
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
            f"{surface} best_metric disagrees with the fold histories. "
            f"stored={stored_metric!r} recomputed={recomputed_metric!r}."
        )
    _require_selected_metric_mapping(
        payload.get("best_metrics"),
        expected=recomputed_metrics,
        surface=f"{surface} best_metrics",
    )

    raw_metrics_path = payload.get("metrics_path")
    if type(raw_metrics_path) is not str or not raw_metrics_path.strip():
        raise ValueError(f"{surface} is missing metrics_path.")
    metrics_path = Path(raw_metrics_path)
    if not metrics_path.is_file():
        raise ValueError(f"{surface} merged metrics file does not exist.")
    try:
        grouped_metrics = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{surface} merged metrics file is unreadable.") from exc
    if not isinstance(grouped_metrics, Mapping):
        raise ValueError(f"{surface} merged metrics file must contain a mapping.")
    grouped_metrics = dict(grouped_metrics)
    _require_current_hpo_validation_metric_spec(
        grouped_metrics,
        surface=f"{surface} merged metrics file",
    )
    artifact_metrics_path = grouped_metrics.get("metrics_path")
    if type(artifact_metrics_path) is not str or (
        Path(artifact_metrics_path).resolve() != metrics_path.resolve()
    ):
        raise ValueError(
            f"{surface} merged metrics file records a different metrics_path."
        )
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
            surface=f"{surface} merged metrics file",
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
            surface=f"{surface} merged metrics file",
        )
    grouped_metric = grouped_metrics.get("best_metric")
    if (
        isinstance(grouped_metric, bool)
        or not isinstance(grouped_metric, Real)
        or not math.isfinite(float(grouped_metric))
        or float(grouped_metric) != recomputed_metric
    ):
        raise ValueError(
            f"{surface} merged metrics file best_metric disagrees with recomputation."
        )
    _require_selected_metric_mapping(
        grouped_metrics.get("best_metrics"),
        expected=recomputed_metrics,
        surface=f"{surface} merged metrics file best_metrics",
    )
    grouped_trainer_config = grouped_metrics.get("trainer_config")
    if not isinstance(grouped_trainer_config, Mapping):
        raise ValueError(f"{surface} merged metrics file is missing trainer_config.")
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
            surface=f"{surface} merged metrics trainer_config",
        )
    validation_history = grouped_metrics.get("validation_history")
    if not isinstance(validation_history, list):
        raise ValueError(f"{surface} merged metrics validation_history is missing.")
    selected_history_rows = [
        item
        for item in validation_history
        if isinstance(item, Mapping) and item.get("step") == recomputed_step
    ]
    if len(selected_history_rows) != 1:
        raise ValueError(
            f"{surface} merged metrics must have exactly one validation history "
            "row at best_step."
        )
    selected_history_row = selected_history_rows[0]
    if (
        selected_history_row.get("is_full_fold_coverage") is not True
        or selected_history_row.get("n_folds_present") != protocol_n_folds
    ):
        raise ValueError(
            f"{surface} merged validation history entry at best_step "
            "must cover all folds."
        )
    _require_selected_metric_mapping(
        selected_history_row.get("metrics"),
        expected=recomputed_metrics,
        surface=f"{surface} merged validation history metrics at best_step",
    )
    validation_case_results = _selected_grouped_cv_case_results(
        fold_runs,
        selected_step=recomputed_step,
        selected_pipeline=select_pipeline(recomputed_metrics),
        expected_case_ids=protocol_case_ids,
        selection_metric=selection_metric,
        backend=backend,
        config_idx=config_idx,
        seed=seed,
        protocol=protocol,
    )
    if (
        payload.get("selected_score_transform"),
        payload.get("selected_sampler"),
    ) != select_pipeline(recomputed_metrics):
        raise ValueError(
            f"{surface} selected_score_transform and selected_sampler differ from "
            "the recomputed selection."
        )
    fold_terminal_checkpoints = _fold_terminal_checkpoint_records(fold_runs)
    for key, expected in (
        ("validation_case_results", validation_case_results),
        ("fold_terminal_checkpoints", fold_terminal_checkpoints),
    ):
        _require_exact_persisted_field(
            payload,
            key=key,
            expected=expected,
            surface=surface,
        )
        _require_exact_persisted_field(
            grouped_metrics,
            key=key,
            expected=expected,
            surface=f"{surface} merged metrics file",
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
        "split_identity_sha256",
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
    """Return the configuration fields after checking that none is a reserved key."""
    fields = dict(payload)
    reserved = sorted(set(fields) & _HPO_RESERVED_NESTED_CONFIG_KEYS)
    if reserved:
        raise ValueError(f"{surface} contains reserved metadata keys: {reserved}.")
    return fields


def _require_current_hpo_validation_metric_spec(
    payload: Mapping[str, object],
    *,
    surface: str,
) -> None:
    """Check that the validation metric is AUROC on InterpBench's promoted edges."""
    observed = payload.get("validation_metric_spec")
    if not sampled_structural_metric_spec_is_compatible(observed):
        raise ValueError(
            f"{surface} requires a validation_metric_spec for AUROC on "
            "InterpBench's promoted edges."
        )


def _validation_case_metrics_from_history_row(
    history_row: Mapping[str, object],
    *,
    val_case_ids: Sequence[str],
    selection_metric: str,
    surface: str,
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Return the case metrics and group IDs from one validation history entry."""
    case_metrics = history_row.get("case_metrics")
    case_group_ids = history_row.get("case_group_ids")
    expected_case_ids = list(val_case_ids)
    if (
        not isinstance(case_metrics, Mapping)
        or not isinstance(case_group_ids, Mapping)
        or set(case_metrics) != set(expected_case_ids)
        or set(case_group_ids) != set(expected_case_ids)
    ):
        raise ValueError(
            f"{surface} must report every validation case and no other case."
        )
    resolved_metrics: dict[str, dict[str, float]] = {}
    resolved_groups: dict[str, str] = {}
    for case_id in expected_case_ids:
        raw_metrics = case_metrics[case_id]
        group_id = case_group_ids[case_id]
        if (
            not isinstance(raw_metrics, Mapping)
            or type(group_id) is not str
            or not group_id
        ):
            raise ValueError(f"{surface} contains a malformed case record.")
        metrics: dict[str, float] = {}
        for key, value in raw_metrics.items():
            if (
                type(key) is not str
                or not key
                or isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{surface} requires finite named case metrics.")
            metrics[key] = float(value)
        if set(metrics).isdisjoint({selection_metric}) or (
            resolve_selection_metric_value(metrics, selection_metric) is None
        ):
            raise ValueError(
                f"{surface} requires finite {selection_metric!r} for every case."
            )
        resolved_metrics[case_id] = metrics
        resolved_groups[case_id] = group_id
    return resolved_metrics, resolved_groups


def _selected_grouped_cv_fold_case_results(
    fold_run: Mapping[str, object],
    *,
    selected_step: int,
    selection_metric: str,
    expected_fold_index: int,
    backend: str,
    config_idx: int,
    seed: int,
    protocol: Mapping[str, object],
) -> list[dict[str, object]]:
    """Read each validation case's metrics at the selected training step."""
    metrics_payload, validation_history = _load_grouped_cv_fold_metrics(
        fold_run,
        backend=backend,
        config_idx=config_idx,
        seed=seed,
        expected_fold_index=expected_fold_index,
        protocol=protocol,
        selection_metric=selection_metric,
        surface=f"Fold {expected_fold_index}",
    )
    del metrics_payload
    fold_index = int(fold_run["fold_index"])
    selected_rows = [
        item
        for item in validation_history
        if isinstance(item, Mapping) and item.get("step") == selected_step
    ]
    if len(selected_rows) != 1:
        raise ValueError(
            "Each fold must have exactly one validation history entry at the "
            f"selected step. fold_index={fold_index} step={selected_step}."
        )
    selected_row = selected_rows[0]
    val_case_ids = _require_case_id_list(
        fold_run.get("val_case_ids"),
        surface=f"Fold {fold_index} val_case_ids",
    )
    case_metrics, case_group_ids = _validation_case_metrics_from_history_row(
        selected_row,
        val_case_ids=val_case_ids,
        selection_metric=selection_metric,
        surface=f"Fold {fold_index} at the selected step",
    )
    records: list[dict[str, object]] = []
    for case_id in val_case_ids:
        metrics = case_metrics[case_id]
        group_id = case_group_ids[case_id]
        records.append(
            {
                "fold_index": int(fold_index),
                "step": int(selected_step),
                "case_id": case_id,
                "validation_group_id": group_id,
                "metrics": metrics,
            }
        )
    return records


def _selected_grouped_cv_case_results(
    fold_runs: Sequence[Mapping[str, object]],
    *,
    selected_step: int,
    selected_pipeline: tuple[str, str],
    expected_case_ids: Sequence[str],
    selection_metric: str,
    backend: str,
    config_idx: int,
    seed: int,
    protocol: Mapping[str, object],
) -> list[dict[str, object]]:
    """Return the validation metrics at the selected step for every case."""
    records: list[dict[str, object]] = []
    observed_case_ids: set[str] = set()
    protocol_science_identity = _hpo_protocol_science_identity(protocol)
    for expected_fold_index, fold_run in enumerate(fold_runs):
        fold_protocol = fold_run.get("protocol")
        if not isinstance(fold_protocol, Mapping):
            raise ValueError("Each fold requires its protocol.")
        if _hpo_protocol_science_identity(fold_protocol) != protocol_science_identity:
            raise ValueError("The folds have different protocols.")
        fold_records = _selected_grouped_cv_fold_case_results(
            fold_run,
            selected_step=selected_step,
            selection_metric=selection_metric,
            expected_fold_index=expected_fold_index,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            # Check the fold files against the protocol recorded with them.
            protocol=fold_protocol,
        )
        for record in fold_records:
            case_id = str(record["case_id"])
            if case_id in observed_case_ids:
                raise ValueError(f"Case {case_id!r} appears in more than one fold.")
            records.append(record)
            observed_case_ids.add(case_id)
    expected = list(expected_case_ids)
    if len(set(expected)) != len(expected) or observed_case_ids != set(expected):
        raise ValueError(
            "The fold validation cases differ from the cross-validation cases."
        )

    for record in records:
        record["metrics"][selection_metric] = record["metrics"][
            pipeline_metric(*selected_pipeline)
        ]
    return records


def _require_fold_terminal_checkpoint(
    fold_run: Mapping[str, object],
    *,
    expected_fold_index: int,
) -> dict[str, object]:
    """Return a fold's terminal_checkpoint record after checking it."""
    checkpoint = fold_run.get("terminal_checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("A terminal_checkpoint mapping is required for every fold.")
    checkpoint_path = Path(str(checkpoint.get("path", "")))
    relative_path = checkpoint.get("output_relative_path")
    if (
        fold_run.get("fold_index") != expected_fold_index
        or fold_run.get("checkpoint_policy") != CHECKPOINT_POLICY_TERMINAL
        or fold_run.get("checkpoint_saved") is not True
        or fold_run.get("checkpoint_path") != str(checkpoint_path)
        or checkpoint.get("fold_index") != expected_fold_index
        or checkpoint.get("terminal_step") != fold_run.get("best_step")
        or checkpoint.get("terminal_metric") != fold_run.get("best_metric")
        or type(relative_path) is not str
        or not relative_path
        or Path(relative_path).is_absolute()
        or not checkpoint_path.is_file()
    ):
        raise ValueError(
            "The terminal_checkpoint record does not match its fold, "
            "or its file is missing."
        )
    return dict(checkpoint)


def _fold_terminal_checkpoint_records(
    fold_runs: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Return the checked terminal_checkpoint record of each fold."""
    return [
        _require_fold_terminal_checkpoint(
            fold_run,
            expected_fold_index=expected_fold_index,
        )
        for expected_fold_index, fold_run in enumerate(fold_runs)
    ]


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
    validation_case_results: Sequence[Mapping[str, object]],
    fold_terminal_checkpoints: Sequence[Mapping[str, object]],
) -> Path:
    """Write the merged metrics file of all folds."""
    output_path = output_path.resolve()
    resolved_trainer_config = dict(trainer_config)
    config_idx = resolved_trainer_config.get("config_idx")
    seed = resolved_trainer_config.get("seed")
    selection_metric = resolved_trainer_config.get("selection_metric")
    if type(config_idx) is not int or config_idx < 0:
        raise ValueError("The merged metrics require a non-negative int config_idx.")
    if type(seed) is not int or seed < 0:
        raise ValueError("The merged metrics require a non-negative int seed.")
    if type(selection_metric) is not str:
        raise ValueError("The merged metrics require a string selection_metric.")
    _require_current_hpo_validation_metric_spec(
        resolved_trainer_config, surface="The merged metrics trainer_config"
    )
    if selection_metric != OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC:
        raise ValueError(
            "The merged metrics require "
            f"selection_metric={OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC!r}."
        )
    embedded_protocol = resolved_trainer_config.get("protocol")
    if embedded_protocol is not None and (
        not isinstance(embedded_protocol, Mapping)
        or dict(embedded_protocol) != dict(protocol)
    ):
        raise ValueError("trainer_config contains a different protocol.")
    resolved_trainer_config["protocol"] = dict(protocol)
    expected_case_results = _selected_grouped_cv_case_results(
        fold_runs,
        selected_step=best_step,
        selected_pipeline=select_pipeline(best_metrics),
        expected_case_ids=case_ids,
        selection_metric=selection_metric,
        backend=backend,
        config_idx=config_idx,
        seed=seed,
        protocol=protocol,
    )
    expected_checkpoints = _fold_terminal_checkpoint_records(fold_runs)
    if [dict(item) for item in validation_case_results] != expected_case_results:
        raise ValueError(
            "validation_case_results differ from the recomputed case results."
        )
    if [dict(item) for item in fold_terminal_checkpoints] != expected_checkpoints:
        raise ValueError("fold_terminal_checkpoints differ from the fold records.")
    protocol_science_identity = _hpo_protocol_science_identity(protocol)
    fold_payloads: list[dict[str, Any]] = []
    fold_weights: list[float] = []
    fold_pipeline_contract: dict[str, object] | None = None
    for fold_position, fold_run in enumerate(fold_runs):
        fold_protocol = fold_run.get("protocol")
        if not isinstance(fold_protocol, Mapping):
            raise ValueError("The merged metrics require the protocol of each fold.")
        if _hpo_protocol_science_identity(fold_protocol) != protocol_science_identity:
            raise ValueError("The folds have different protocols.")
        payload, _validation_history = _load_grouped_cv_fold_metrics(
            fold_run,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            expected_fold_index=fold_position,
            protocol=fold_protocol,
            selection_metric=selection_metric,
            surface=f"Fold at position {fold_position}",
        )
        fold_payloads.append(payload)
        observed_pipeline_contract = dict(
            payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]
        )
        if fold_pipeline_contract is None:
            fold_pipeline_contract = observed_pipeline_contract
        elif observed_pipeline_contract != fold_pipeline_contract:
            raise ValueError(
                f"The folds have different {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD} "
                "values."
            )
        diagnostics = fold_run.get("diagnostics", {})
        fold_weights.append(
            _fold_group_count(diagnostics if isinstance(diagnostics, Mapping) else {})
        )
    if fold_pipeline_contract is None:
        raise ValueError("The merged metrics require at least one fold.")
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
    for row in aggregated_validation_history:
        if row.get("is_full_fold_coverage") is True:
            pipeline = select_pipeline(row["metrics"])
            row["metrics"][selection_metric] = row["metrics"][
                pipeline_metric(*pipeline)
            ]
    max_loss_len = max(
        (len(payload.get("losses", [])) for payload in fold_payloads), default=0
    )
    losses: list[float] = []
    for index in range(max_loss_len):
        weighted_values = [
            (float(payload["losses"][index]), fold_weights[payload_index])
            for payload_index, payload in enumerate(fold_payloads)
            if index < len(payload.get("losses", []))
            and fold_weights[payload_index] > 0.0
        ]
        if not weighted_values:
            continue
        weighted_sum = sum((value * weight for value, weight in weighted_values))
        total_weight = sum((weight for _value, weight in weighted_values))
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
        "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
        "validation_case_results": [dict(result) for result in validation_case_results],
        "fold_terminal_checkpoints": [
            dict(checkpoint) for checkpoint in fold_terminal_checkpoints
        ],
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
    }
    atomic_write_json(output_path, artifact)
    return output_path


def _resolved_hpo_bank_case_ids(
    *,
    train_case_ids: Sequence[str],
    val_case_ids: Sequence[str],
) -> list[str]:
    """Return the case IDs used for grouped cross-validation."""
    resolved_train = _unique_case_ids(train_case_ids)
    resolved_val = _unique_case_ids(val_case_ids)
    if resolved_train and resolved_val and set(resolved_train) != set(resolved_val):
        raise ValueError(
            "Grouped cross-validation requires train_case_ids and val_case_ids "
            "to name the same cases."
        )
    return resolved_train or resolved_val


def _payload_modular_selection(
    payload: Mapping[str, object],
) -> ModularPipelineSelection | None:
    return parse_persisted_modular_pipeline_selection(
        payload.get("modular_selection"),
        field_name="result modular_selection",
    )


def _validate_raw_feature_rank_metadata(
    payload: Mapping[str, object], *, surface: str
) -> None:
    """Check that a result uses a supported ``modular_selection`` and no SVD rank."""
    selection = _payload_modular_selection(payload)
    if selection is None:
        raise ValueError(f"{surface} is missing modular_selection metadata.")
    require_line_graph_hpo_modular_selection(selection)
    if (
        payload.get("svd_rank_semantics") not in (None, "none")
        or payload.get("svd_rank_value") is not None
    ):
        raise ValueError(
            f"{surface} requires svd_rank_semantics='none' and svd_rank_value=null."
        )


# A ``--memory-check`` run executes the full training code for one hyperparameter setting and
# stops after two validation evaluations, where memory use usually peaks.
MEMORY_CHECK_MAX_STEPS = 20
MEMORY_CHECK_EVAL_EVERY_STEPS = 10


def _finalize_grouped_cv_candidate(
    fold_runs: Sequence[Mapping[str, object]],
    *,
    metadata: Mapping[str, object],
    metrics_artifact_path: Path,
    metrics_trainer_config: Mapping[str, object],
) -> dict[str, object]:
    """Select the training step over all folds and write the merged metrics file."""
    backend = str(metadata["backend"])
    config_idx = int(metadata["config_idx"])
    seed = int(metadata["seed"])
    protocol = metadata["protocol"]
    case_ids = list(metadata["case_ids"])
    selection_metric = str(metadata["selection_metric"])
    weighted_final_metrics = []
    weighted_final_loss_sum = 0.0
    total_weight = 0.0
    for fold_run in fold_runs:
        diagnostics = fold_run.get("diagnostics", {})
        fold_weight = _fold_group_count(
            diagnostics if isinstance(diagnostics, Mapping) else {}
        )
        if not math.isfinite(fold_weight) or fold_weight <= 0.0:
            raise ValueError(
                "The fold weight must be finite and positive. "
                f"fold_index={fold_run.get('fold_index')!r} weight={fold_weight!r}."
            )
        weighted_final_loss_sum += float(fold_run["final_loss"]) * fold_weight
        total_weight += fold_weight
        weighted_final_metrics.append(
            (dict(fold_run.get("final_metrics", {})), fold_weight)
        )
    if total_weight <= 0.0:
        raise ValueError("No fold has a positive weight.")
    best_step, best_metric, best_metrics = _select_grouped_cv_common_step(
        fold_runs,
        backend=backend,
        config_idx=config_idx,
        seed=seed,
        protocol=protocol,
        selection_metric=selection_metric,
    )
    validation_case_results = _selected_grouped_cv_case_results(
        fold_runs,
        selected_step=best_step,
        selected_pipeline=select_pipeline(best_metrics),
        expected_case_ids=case_ids,
        selection_metric=selection_metric,
        backend=backend,
        config_idx=config_idx,
        seed=seed,
        protocol=protocol,
    )
    fold_terminal_checkpoints = _fold_terminal_checkpoint_records(fold_runs)
    final_metrics = _aggregate_metric_dicts(weighted_final_metrics)
    final_loss = weighted_final_loss_sum / total_weight
    metrics_path = _write_grouped_cv_metrics_artifact(
        metrics_artifact_path,
        fold_runs=fold_runs,
        backend=backend,
        case_ids=case_ids,
        best_step=best_step,
        best_metric=best_metric,
        best_metrics=best_metrics,
        final_loss=final_loss,
        final_metrics=final_metrics,
        validation_case_results=validation_case_results,
        fold_terminal_checkpoints=fold_terminal_checkpoints,
        trainer_config=dict(metrics_trainer_config),
        protocol=protocol,
    )
    return {
        **metadata,
        "fold_runs": list(fold_runs),
        **_run_peak_memory(fold_runs),
        "best_metric": float(best_metric),
        "best_step": int(best_step),
        "best_metrics": best_metrics,
        "selected_score_transform": select_pipeline(best_metrics)[0],
        "selected_sampler": select_pipeline(best_metrics)[1],
        "validation_case_results": validation_case_results,
        "fold_terminal_checkpoints": fold_terminal_checkpoints,
        "fold_terminal_diagnostics_only": True,
        "final_metrics": final_metrics,
        "final_loss": float(final_loss),
        "metrics_path": str(metrics_path),
    }


def _write_validation_score_vectors(
    *,
    validation_fns,
    snapshot,
    output_dir: Path,
    method_id: str,
    seed: int,
    producer: Mapping[str, object],
) -> None:
    """Write the raw logits that the validation callback computed at one step."""
    vectors = validation_fns.score_vectors
    if set(vectors) != set(snapshot.case_metrics):
        raise ValueError("Validation scores require complete case coverage.")
    records = []
    for case_id, vector in sorted(vectors.items()):
        records.append(
            {
                "case_id": case_id,
                "method_id": method_id,
                "seed": int(seed),
                "score_semantics": "keep_logit",
                "scores": vector.scores.tolist(),
                "ordered_edge_identities": list(vector.ordered_edge_identities),
                "producer": {
                    **producer,
                    "validation_group_id": snapshot.case_group_ids[case_id],
                },
            }
        )
    atomic_write_json(
        output_dir / f"step_{snapshot.step:04d}.json", records, allow_nan=False
    )


def _effective_validation_export_patience(
    patience_evals: int, eval_every_steps: int, export_step: int | None
) -> int:
    if export_step is None:
        return patience_evals
    return max(patience_evals, export_step // eval_every_steps + 1)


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
    support_example_limit: int | None = None,
    validation_example_count: int = INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    checkpoint_policy: str = CHECKPOINT_POLICY_TERMINAL,
    feature_attention_max_batch_size: int | None = None,
    fold_index: int | None = None,
    precomputed_split_manifest: object | None = None,
    precomputed_full_case_bank_ids: Sequence[str] | None = None,
    study_arm_name: str,
    hpo_profile: str = STUDY_MANIFEST.hpo_profile_name,
    evaluation_max_context_edges_per_batch: int | None = None,
    memory_check: bool = False,
    validation_score_export_step: int | None = None,
) -> dict[str, object]:
    """Run grouped cross-validation for one hyperparameter setting and seed.

    If ``fold_index`` is not None, run only that fold and write a fold result.

    """
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        surface="Grouped cross-validation",
    )
    if validation_score_export_step is not None and (
        validation_score_export_step <= 0
        or validation_score_export_step > max_steps
        or validation_score_export_step % eval_every_steps != 0
    ):
        raise ValueError(
            "validation_score_export_step must be on the evaluation schedule."
        )
    patience_evals = _effective_validation_export_patience(
        patience_evals, eval_every_steps, validation_score_export_step
    )
    profile = resolve_line_graph_hpo_profile(search_profile)
    resolved_feature_source = normalize_feature_source(feature_source)
    resolved_checkpoint_policy = normalize_checkpoint_policy(checkpoint_policy)
    if resolved_checkpoint_policy != CHECKPOINT_POLICY_TERMINAL:
        raise ValueError(
            f"Unsupported checkpoint_policy={resolved_checkpoint_policy!r}. "
            f"Expected {CHECKPOINT_POLICY_TERMINAL!r}."
        )
    resolved_evaluation_context_edge_budget = _resolve_evaluation_context_edge_budget(
        evaluation_max_context_edges_per_batch
    )
    if (
        resolved_evaluation_context_edge_budget is not None
        and modular_selection.graph_learning != GRAPH_LEARNING_DIRGNN
    ):
        raise ValueError(
            "evaluation_max_context_edges_per_batch applies only to DirGNN."
        )
    evaluation_execution_fields = (
        {}
        if resolved_evaluation_context_edge_budget is None
        else {
            "evaluation_max_context_edges_per_batch_requested": resolved_evaluation_context_edge_budget,
            "evaluation_max_context_edges_per_batch_effective": resolved_evaluation_context_edge_budget,
        }
    )
    requested_alignment_input_dim = _resolve_requested_alignment_input_dim(
        modular_selection=modular_selection, alignment_input_dim=alignment_input_dim
    )
    support_example_limit, validation_example_count = _resolve_maintained_hpo_counts(
        support_example_limit=support_example_limit,
        validation_example_count=validation_example_count,
        surface="Hyperparameter search",
    )
    arm_name = str(study_arm_name).strip()
    manifest = load_study_manifest(hpo_profile=hpo_profile)
    if (
        seed != 0
        or expected_seeds != 1
        or fold_index not in {None, *manifest.grouped_fold_indices}
    ):
        raise ValueError(
            "Hyperparameter search requires seed 0, expected_seeds=1, and a "
            f"fold_index that is None or one of the {manifest.fold_count} manifest folds."
        )
    arm = manifest.arm(arm_name)
    if config_idx not in manifest.selected_config_indices(arm.grid):
        raise ValueError(
            f"Hyperparameter setting {config_idx} is not in the hyperparameter "
            f"search profile {manifest.hpo_profile_name!r} for backend {arm.grid!r}."
        )
    config = _requested_hpo_config(
        backend=backend,
        config_idx=config_idx,
        search_profile=profile,
        modular_selection=modular_selection,
        study_arm_name=arm_name,
    )
    resolved_alignment_input_dim = _resolve_trial_alignment_input_dim(
        config=config,
        modular_selection=modular_selection,
        requested_alignment_input_dim=requested_alignment_input_dim,
    )
    feature_attention_max_batch_size = _resolve_trial_feature_attention_max_batch_size(
        feature_attention_max_batch_size=feature_attention_max_batch_size,
        surface="Hyperparameter search",
    )
    feature_attention_contract = FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
    backend_config, trainer_config = split_line_graph_hpo_config(config)
    feature_attention_num_layers = _resolve_trial_feature_attention_int(
        config=backend_config, key="feature_attention_num_layers"
    )
    feature_attention_num_heads = _resolve_trial_feature_attention_int(
        config=backend_config, key="feature_attention_num_heads"
    )
    feature_attention_role_dim = _resolve_trial_feature_attention_int(
        config=backend_config, key="feature_attention_role_dim"
    )
    selection_metric = OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC
    output_path = Path(output_dir)
    paths = get_line_graph_hpo_paths(
        output_path,
        backend,
        search_profile=profile,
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
        )
        if fold_index is not None
        else line_graph_hpo_result_path(
            output_path,
            backend,
            config_idx,
            seed,
            search_profile=profile,
        )
    )
    existing_probe: object | None = None
    if result_path.exists():
        try:
            existing_probe = json.loads(result_path.read_text())
        except json.JSONDecodeError:
            existing_probe = None
    _set_global_seed(seed)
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
        "prewarm_support_cache": False,
        "support_example_limit": support_example_limit,
        "validation_example_count": validation_example_count,
        "runtime_feature_batch_size": int(runtime_feature_batch_size),
        "runtime_feature_device": str(runtime_feature_device),
        "expected_n_seeds": expected_seeds,
        "result_path": str(result_path),
        **evaluation_execution_fields,
    }
    protected_existing_successful_result: dict[str, object] | None = None
    if isinstance(existing_probe, dict) and "error" not in existing_probe:
        protected_existing_successful_result = dict(existing_probe)
    run_dir = paths["runs_dir"] / f"config_{config_idx:03d}_seed{seed}"
    try:
        layout = (
            None
            if resolved_feature_source == FEATURE_SOURCE_RUNTIME
            else FeatureBankLayout(Path(feature_bank_root))
        )
        full_case_bank_ids = _unique_case_ids(
            precomputed_full_case_bank_ids
            if precomputed_full_case_bank_ids is not None
            else _resolved_hpo_bank_case_ids(
                train_case_ids=train_case_ids, val_case_ids=val_case_ids
            )
        )
        if precomputed_split_manifest is not None:
            split_manifest = _validate_complete_hpo_split_manifest(
                precomputed_split_manifest
            )
        else:
            with progress_stage(
                "hyperparameter search split record",
                details=f"backend={backend} config_idx={config_idx} seed={seed}",
            ):
                split_manifest = _load_complete_hpo_split_manifest()
        full_case_bank_ids = _require_complete_hpo_case_bank(
            full_case_bank_ids,
            split_manifest=split_manifest,
            surface="The run case list",
        )
        held_out_skeleton_ids = tuple(split_manifest.held_out_skeleton_ids)
        trainval_case_ids = _grouped_manifest_trainval_case_ids(split_manifest)
        test_case_ids = list(getattr(split_manifest, "test_case_ids", ()))
        split_identity_sha256 = str(
            getattr(split_manifest, "split_identity_sha256", "")
        )
        if "study_arm_name" in config:
            manifest.validate_cv_manifest(
                split_manifest.to_dict(),
                protocol={
                    "case_ids": trainval_case_ids,
                    "test_case_ids": test_case_ids,
                    "split_identity_sha256": split_identity_sha256,
                    "held_out_skeleton_ids": list(held_out_skeleton_ids),
                },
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
            prewarm_support_cache=False,
            support_example_limit=support_example_limit,
            validation_example_count=validation_example_count,
            split_manifest=split_manifest,
            full_case_bank_ids=full_case_bank_ids,
            n_folds=manifest.fold_count,
        )
        if "study_arm_name" in config:
            arm = manifest.arm(str(config["study_arm_name"]))
            if arm.modular_selection != modular_selection or arm.grid != backend:
                raise ValueError(
                    "The GCL configuration does not match the backend or "
                    "modular_selection."
                )
            protocol["study"] = {
                "manifest_id": manifest.manifest_id,
                "arm_name": arm.name,
                "operator_contract": manifest.operator_contract(arm),
                "evaluation_inventory": _split_evaluation_inventory(
                    manifest, split_manifest
                ),
                "hpo_seed": seed,
                "grouped_fold_indices": list(manifest.grouped_fold_indices),
                "selected_step_field": "selected_common_step",
            }
        run_context.update(
            {
                "protocol": protocol,
                "full_case_bank_ids": list(full_case_bank_ids),
                "trainval_case_ids": list(trainval_case_ids),
                "test_case_ids": list(test_case_ids),
                "held_out_skeleton_ids": list(held_out_skeleton_ids),
                "modular_selection": protocol_modular_selection,
            }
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
                and (
                    _evaluation_context_edge_budget_provenance(
                        existing, surface="The existing result"
                    )
                    == evaluation_execution_fields
                )
            ):
                return existing
            if isinstance(existing, dict) and "error" not in existing:
                raise MismatchedSuccessfulHPOResultError(
                    f"Refusing to overwrite the successful result at {result_path}, "
                    "which has different settings. Remove it or use an empty "
                    "output directory."
                )
        _validate_results_dir_hpo_protocol(
            results_dir=paths["results_dir"], protocol=protocol, config=config
        )
        with progress_stage(
            "hyperparameter search case stores",
            details=f"cases={len(trainval_case_ids)}",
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
                    layout, benchmark="interpbench", case_ids=trainval_case_ids
                )
            )
        run_context["svd_rank_semantics"] = "none"
        run_context["svd_rank_value"] = None
        selected_fold_indices = _selected_hpo_fold_indices(split_manifest, fold_index)
        selected_store_slices = _store_slices_for_selected_hpo_folds(
            all_stores, split_manifest, selected_fold_indices=selected_fold_indices
        )
        train_preflight_store_slices: list[
            tuple[dict[str, FeatureBankCaseStore], tuple[FeatureBankSplit, ...]]
        ] = []
        for stores, splits in selected_store_slices:
            train_splits = tuple(
                split for split in splits if split is FeatureBankSplit.TRAIN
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
            "hyperparameter search support example check",
            details=f"cases={len(preflight_case_ids)}",
        ):
            for stores, splits in preflight_store_slices:
                preflight_support_pool_contracts(stores, splits=splits)
        serialized_modular_selection = protocol_modular_selection
        fold_manifest_payload = split_manifest.to_dict()
        case_to_validation_group = dict(split_manifest.case_to_leakage_group)
        common_trainer_config = {
            **_checked_hpo_nested_config_fields(
                backend_config, surface="The fold backend_config"
            ),
            **_checked_hpo_nested_config_fields(
                trainer_config, surface="The fold trainer_config"
            ),
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "seed": seed,
            "modular_selection": serialized_modular_selection,
            "alignment_input_dim": resolved_alignment_input_dim,
            "feature_attention_role_dim": feature_attention_role_dim,
            "feature_attention_num_layers": feature_attention_num_layers,
            "feature_attention_num_heads": feature_attention_num_heads,
            "feature_attention_contract": feature_attention_contract,
            "max_steps": max_steps,
            "eval_every_steps": eval_every_steps,
            "patience_evals": patience_evals,
            "early_stopping_min_delta": float(early_stopping_min_delta),
            "selection_metric": selection_metric,
            "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
            "telemetry_every_steps": telemetry_every_steps,
            "expected_seeds": expected_seeds,
            "checkpoint_policy": resolved_checkpoint_policy,
            "prewarm_support_cache": False,
            "support_example_limit": support_example_limit,
            "validation_example_count": validation_example_count,
            "held_out_skeleton_ids": list(held_out_skeleton_ids),
        }

        def run_fold(fold) -> dict[str, object]:
            """Train one fold and save its checkpoint and validation records."""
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
            exported_validation_scores = False
            fatal_cuda_context = False
            try:
                train_stores = {
                    case_id: all_stores[case_id] for case_id in fold.train_case_ids
                }
                val_stores = {
                    case_id: all_stores[case_id] for case_id in fold.val_case_ids
                }
                setup = _build_line_graph_backend_from_hpo_config(
                    backend=backend,
                    backend_config=backend_config,
                    modular_selection=modular_selection,
                    resolved_alignment_input_dim=resolved_alignment_input_dim,
                    feature_attention_max_batch_size=feature_attention_max_batch_size,
                    feature_attention_role_dim=feature_attention_role_dim,
                    feature_attention_num_layers=feature_attention_num_layers,
                    feature_attention_num_heads=feature_attention_num_heads,
                )
                if setup.modular_selection.to_dict() != protocol_modular_selection:
                    raise ValueError(
                        "The model's modular_selection does not match the protocol."
                    )
                if resolved_evaluation_context_edge_budget is not None:
                    configure_component_evaluation_context_edge_budget(
                        setup,
                        max_context_edges_per_batch=resolved_evaluation_context_edge_budget,
                    )
                validate_store_metadata_compatibility(train_stores, setup=setup)
                validate_store_metadata_compatibility(val_stores, setup=setup)
                validation_fns = build_official_interpbench_validation_callbacks(
                    val_stores, device=device
                )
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
                    training_qkv_targets=str(
                        trainer_config.get("training_qkv_targets", "pooled")
                    ),
                )
                validation_group_ids = {
                    case_id: case_to_validation_group[case_id]
                    for case_id in fold.val_case_ids
                }

                def record_validation_progress(snapshot) -> None:
                    nonlocal exported_validation_scores
                    if (
                        validation_score_export_step is None
                        or snapshot.step == validation_score_export_step
                    ):
                        _write_validation_score_vectors(
                            validation_fns=validation_fns,
                            snapshot=snapshot,
                            output_dir=output_path
                            / "validation_scores"
                            / f"c{config_idx:02d}"
                            / f"fold_{fold.fold_index:02d}",
                            method_id=study_arm_name,
                            seed=seed,
                            producer={
                                "split_name": active_structural_split_name(),
                                "split_identity_sha256": split_identity_sha256,
                                "selected_config_idx": config_idx,
                                "validation_step": snapshot.step,
                                "replay_max_steps": max_steps,
                                "patience_evals": patience_evals,
                                "fold_index": fold.fold_index,
                                "fold_seed": fold_seed,
                                "train_case_ids": list(fold.train_case_ids),
                                "val_case_ids": list(fold.val_case_ids),
                            },
                        )
                        exported_validation_scores = True

                result = trainer.train(
                    train_stores,
                    val_stores=val_stores,
                    validation_fns=validation_fns,
                    validation_group_ids=validation_group_ids,
                    select_validation_checkpoint=False,
                    validation_progress_callback=record_validation_progress,
                )
                if validation_score_export_step is not None and (
                    not exported_validation_scores
                ):
                    raise RuntimeError(
                        "LineGraphTrainer did not evaluate validation_score_export_step."
                    )
                fold_val_group_ids = list(fold.val_group_ids)
                artifacts = save_line_graph_run(
                    run_dir / f"fold_{fold.fold_index:02d}",
                    setup=setup,
                    result=result,
                    case_ids=fold.train_case_ids,
                    trainer_args={
                        **common_trainer_config,
                        "fold_index": fold.fold_index,
                        "fold_seed": fold_seed,
                        "case_ids": trainval_case_ids,
                        "train_case_ids": list(fold.train_case_ids),
                        "val_case_ids": list(fold.val_case_ids),
                        "val_group_ids": fold_val_group_ids,
                        "test_case_ids": test_case_ids,
                        "protocol": dict(protocol),
                        "feature_attention_max_batch_size": feature_attention_max_batch_size,
                    },
                    checkpoint_policy=resolved_checkpoint_policy,
                )
                fold_weight = _fold_group_count(fold.diagnostics)
                if not math.isfinite(fold_weight) or fold_weight <= 0.0:
                    raise ValueError(
                        "The fold weight must be finite and positive. "
                        f"fold_index={fold.fold_index} weight={fold_weight!r}."
                    )
                checkpoint_policy = artifacts.checkpoint_policy
                checkpoint_saved = artifacts.checkpoint_saved
                checkpoint_path = Path(str(artifacts.checkpoint_path)).resolve()
                if (
                    checkpoint_policy != CHECKPOINT_POLICY_TERMINAL
                    or not checkpoint_saved
                    or (not checkpoint_path.is_file())
                ):
                    raise ValueError(
                        "No checkpoint of the last step was saved for "
                        f"fold_index={fold.fold_index}."
                    )
                try:
                    checkpoint_relative_path = checkpoint_path.relative_to(
                        output_path.resolve()
                    ).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        "The fold checkpoint is outside the output directory."
                    ) from exc
                terminal_checkpoint = {
                    "fold_index": int(fold.fold_index),
                    "path": str(checkpoint_path),
                    "output_relative_path": checkpoint_relative_path,
                    "terminal_step": int(artifacts.best_step),
                    "terminal_metric": float(artifacts.best_metric),
                }
                fold_payload = {
                    "fold_index": int(fold.fold_index),
                    "fold_seed": int(fold_seed),
                    "train_case_ids": list(fold.train_case_ids),
                    "val_case_ids": list(fold.val_case_ids),
                    "val_group_ids": fold_val_group_ids,
                    "diagnostics": dict(fold.diagnostics),
                    "protocol": dict(protocol),
                    "best_metric": float(artifacts.best_metric),
                    "best_step": int(artifacts.best_step),
                    "best_metrics": dict(artifacts.best_metrics),
                    "best_case_metrics": {
                        str(case_id): dict(metrics)
                        for case_id, metrics in artifacts.best_case_metrics.items()
                    },
                    "final_metrics": dict(artifacts.final_metrics),
                    "final_case_metrics": {
                        str(case_id): dict(metrics)
                        for case_id, metrics in artifacts.final_case_metrics.items()
                    },
                    "validation_case_group_ids": {
                        str(case_id): str(group_id)
                        for case_id, group_id in artifacts.validation_case_group_ids.items()
                    },
                    "peak_alloc_gib_max": float(artifacts.peak_alloc_gib_max),
                    "peak_reserved_gib_max": float(artifacts.peak_reserved_gib_max),
                    "validation_metric_spec": dict(
                        LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC
                    ),
                    "final_loss": float(artifacts.final_loss),
                    "checkpoint_path": artifacts.checkpoint_path,
                    "checkpoint_policy": checkpoint_policy,
                    "checkpoint_saved": checkpoint_saved,
                    "terminal_checkpoint": terminal_checkpoint,
                    "metrics_path": artifacts.metrics_path,
                    **evaluation_execution_fields,
                }
                return fold_payload
            except BaseException as exc:
                fatal_cuda_context = _is_fatal_cuda_context_failure(exc)
                raise
            finally:
                _cleanup_grouped_cv_fold_state(
                    device=device, setup=setup, fatal_cuda_context=fatal_cuda_context
                )

        fold_runs = [
            run_fold(fold)
            for fold in split_manifest.folds
            if not (
                selected_fold_indices is not None
                and int(fold.fold_index) not in selected_fold_indices
            )
        ]
        component_edge_pipeline_contract = current_component_edge_pipeline_contract(
            modular_selection,
        )
        common_result_metadata = {
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "seed": seed,
            "config": config,
            "backend_config": backend_config,
            "trainer_config": trainer_config,
            "case_ids": trainval_case_ids,
            "full_case_bank_ids": full_case_bank_ids,
            "trainval_case_ids": trainval_case_ids,
            "test_case_ids": test_case_ids,
            "modular_selection": serialized_modular_selection,
            "svd_processing": protocol["svd_processing"],
            "svd_rank_semantics": "none",
            "svd_rank_value": None,
            "graph_connectivity": protocol["graph_connectivity"],
            "is_graph_agnostic_control": protocol["is_graph_agnostic_control"],
            "alignment_input_dim": resolved_alignment_input_dim,
            "feature_attention_max_batch_size": feature_attention_max_batch_size,
            "feature_attention_role_dim": feature_attention_role_dim,
            "feature_attention_contract": feature_attention_contract,
            "feature_attention_num_layers": feature_attention_num_layers,
            "feature_attention_num_heads": feature_attention_num_heads,
            "protocol": protocol,
            "selection_metric": selection_metric,
            "selection_metric_contract_ok": True,
            "expected_n_seeds": expected_seeds,
            "support_example_limit": support_example_limit,
            "validation_example_count": validation_example_count,
            "n_folds": split_manifest.n_folds,
            "cv_manifest": fold_manifest_payload,
            "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
            "result_path": str(result_path),
            "held_out_skeleton_ids": list(held_out_skeleton_ids),
        }
        if fold_index is not None:
            if len(fold_runs) != 1:
                raise ValueError(
                    f"Expected exactly one fold result for fold_index={int(fold_index)}, got {len(fold_runs)}."
                )
            fold_payload = fold_runs[0]
            payload = {
                **common_result_metadata,
                "fold_index": int(fold_index),
                COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: component_edge_pipeline_contract,
                "fold_run": fold_payload,
                "best_metric": float(fold_payload["best_metric"]),
                "best_step": int(fold_payload["best_step"]),
                "best_metrics": dict(fold_payload["best_metrics"]),
                "best_case_metrics": dict(fold_payload["best_case_metrics"]),
                "final_metrics": dict(fold_payload["final_metrics"]),
                "final_case_metrics": dict(fold_payload["final_case_metrics"]),
                "validation_case_group_ids": dict(
                    fold_payload["validation_case_group_ids"]
                ),
                "final_loss": float(fold_payload["final_loss"]),
                "checkpoint_path": str(fold_payload["checkpoint_path"]),
                "checkpoint_policy": fold_payload["checkpoint_policy"],
                "checkpoint_saved": fold_payload["checkpoint_saved"],
                "terminal_checkpoint": fold_payload["terminal_checkpoint"],
                "metrics_path": str(fold_payload["metrics_path"]),
                **evaluation_execution_fields,
            }
        else:
            payload = _finalize_grouped_cv_candidate(
                fold_runs,
                metadata={
                    **common_result_metadata,
                    "feature_source": resolved_feature_source,
                    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: component_edge_pipeline_contract,
                    "memory_check": bool(memory_check),
                    **evaluation_execution_fields,
                },
                metrics_artifact_path=run_dir / "grouped_cv_metrics.json",
                metrics_trainer_config={
                    **common_trainer_config,
                    "case_ids": list(trainval_case_ids),
                    "test_case_ids": list(test_case_ids),
                    "feature_source": resolved_feature_source,
                    "n_folds": split_manifest.n_folds,
                },
            )
    except MismatchedSuccessfulHPOResultError:
        raise
    except Exception as exc:
        import traceback

        traceback_text = traceback.format_exc()
        if protected_existing_successful_result is not None:
            raise MismatchedSuccessfulHPOResultError(
                f"Refusing to overwrite the successful result at {result_path} "
                "because setup failed before the result could be checked."
            ) from exc
        payload = {
            **run_context,
            "error_type": type(exc).__name__,
            "fatal_cuda_context": _is_fatal_cuda_context_failure(exc),
            "error": str(exc),
            "traceback": traceback_text,
        }
    atomic_write_json(result_path, payload)
    if fold_index is not None and "error" in payload:
        aggregate_line_graph_hpo_fold_results(
            backend=backend,
            output_dir=str(output_path),
            search_profile=profile,
            config_idx=config_idx,
            seed=seed,
            modular_selection=modular_selection,
            expected_seeds=expected_seeds,
            study_arm_name=arm_name,
            hpo_profile=manifest.hpo_profile_name,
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
    study_arm_name: str,
    hpo_profile: str = STUDY_MANIFEST.hpo_profile_name,
) -> dict[str, object]:
    """Merge the fold results of one hyperparameter setting and write the result."""
    profile = resolve_line_graph_hpo_profile(search_profile)
    output_path = Path(output_dir)
    arm_name = str(study_arm_name).strip()
    manifest = load_study_manifest(hpo_profile=hpo_profile)
    if seed != 0 or expected_seeds != 1:
        raise ValueError("Merging fold results requires seed 0 and expected_seeds=1.")
    arm = manifest.arm(arm_name)
    if config_idx not in manifest.selected_config_indices(arm.grid):
        raise ValueError(
            f"Hyperparameter setting {config_idx} is not in the hyperparameter "
            f"search profile {manifest.hpo_profile_name!r} for backend {arm.grid!r}."
        )
    config = _requested_hpo_config(
        backend=backend,
        config_idx=config_idx,
        search_profile=profile,
        modular_selection=modular_selection,
        study_arm_name=arm_name,
    )
    result_path = line_graph_hpo_result_path(
        output_path,
        backend,
        config_idx,
        seed,
        search_profile=profile,
    )
    paths = get_line_graph_hpo_paths(
        output_path,
        backend,
        search_profile=profile,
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
            failed_fold_payloads.append({**payload, "path": str(path)})
            continue
        if not isinstance(payload, dict):
            continue
        fold_payloads.append(payload)
    first_outcome = (
        fold_payloads[0]
        if fold_payloads
        else failed_fold_payloads[0]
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
                f"No fold results found for backend={backend!r} "
                f"config_idx={config_idx} seed={seed}."
            ),
        }
        atomic_write_json(result_path, payload)
        return payload
    recorded_protocol = first_outcome.get("protocol")
    if not isinstance(recorded_protocol, Mapping):
        raise ValueError("The fold result is missing its protocol.")
    _validate_config_bound_study_protocol(
        protocol=recorded_protocol, config=config, surface="The fold result protocol"
    )
    _require_grouped_structural_hpo_protocol(
        recorded_protocol, surface="The fold result protocol"
    )
    protocol = _hpo_protocol_science_identity(recorded_protocol)
    (
        protocol_max_steps,
        protocol_eval_every_steps,
        protocol_patience_evals,
        protocol_early_stopping_min_delta,
    ) = _require_grouped_structural_hpo_protocol(
        protocol, surface="The fold result protocol"
    )
    selection_metric = _require_supported_hpo_selection_metric(
        protocol.get("selection_metric"), surface="The fold result protocol"
    )
    protocol_science_identity = _hpo_protocol_science_identity(protocol)
    fold_outcomes = [*fold_payloads, *failed_fold_payloads]
    fold_evaluation_execution_fields = [
        _evaluation_context_edge_budget_provenance(
            fold_outcome, surface=f"Fold result at position {fold_position}"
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
            "The fold results have different values of "
            "evaluation_max_context_edges_per_batch."
        )
    for fold_position, fold_payload in enumerate(fold_payloads):
        fold_protocol = fold_payload.get("protocol")
        protocol_matches = (
            isinstance(fold_protocol, Mapping)
            and _hpo_protocol_science_identity(fold_protocol)
            == protocol_science_identity
        )
        if not protocol_matches:
            raise ValueError("The fold results have different protocols.")
        _require_hpo_result_selection_metric(
            fold_payload,
            protocol=fold_protocol,
            surface=f"Fold result at position {fold_position}",
        )
    _validate_failed_fold_protocols(
        failed_fold_payloads, protocol=protocol, root=paths["fold_results_dir"]
    )
    n_folds = int(first_outcome.get("n_folds", protocol.get("n_folds", 0)))
    if n_folds <= 0:
        raise ValueError("The fold result has an invalid n_folds.")
    failed_by_index: dict[int, dict[str, object]] = {}
    for failed_payload in failed_fold_payloads:
        if (
            failed_payload.get("backend") != backend
            or int(failed_payload.get("config_idx", -1)) != config_idx
            or int(failed_payload.get("seed", -1)) != seed
            or (not isinstance(failed_payload.get("config"), Mapping))
            or (dict(failed_payload["config"]) != config)
        ):
            raise ValueError(
                "A failed fold result does not match the requested backend, "
                "hyperparameter setting, or seed."
            )
        fold_index = int(failed_payload.get("fold_index", -1))
        if fold_index < 0 or fold_index >= n_folds:
            raise ValueError(
                f"A failed fold result has invalid fold_index={fold_index}."
            )
        if fold_index in failed_by_index:
            raise ValueError(
                f"Duplicate failed fold result for fold_index={fold_index}."
            )
        failed_by_index[fold_index] = failed_payload
    fold_by_index: dict[int, dict[str, object]] = {}
    for payload in fold_payloads:
        fold_index = int(payload.get("fold_index", -1))
        if fold_index in fold_by_index:
            raise ValueError(f"Duplicate fold result for fold_index={fold_index}.")
        if fold_index in failed_by_index:
            raise ValueError(
                f"fold_index={fold_index} has both a successful and a failed result."
            )
        fold_protocol = payload.get("protocol")
        if not isinstance(
            fold_protocol, Mapping
        ) or not line_graph_hpo_fold_result_matches_contract(
            payload,
            backend=backend,
            config_idx=config_idx,
            seed=seed,
            fold_index=fold_index,
            protocol=fold_protocol,
            config=config,
        ):
            raise ValueError(
                f"The fold result for fold_index={fold_index} does not match the "
                "requested settings."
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
                "Cannot merge the fold results because these folds are missing: "
                f"{missing_folds}."
            ),
            **evaluation_execution_fields,
        }
        atomic_write_json(result_path, payload)
        return payload
    if failed_by_index:
        payload = {
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "seed": seed,
            "config": config,
            "protocol": dict(protocol),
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
                "The hyperparameter setting cannot be selected because at least "
                "one fold failed."
            ),
            **evaluation_execution_fields,
        }
        atomic_write_json(result_path, payload)
        return payload
    first_payload = fold_payloads[0]
    for fold_payload in fold_payloads:
        _validate_raw_feature_rank_metadata(
            fold_payload,
            surface=(
                f"Fold result config_idx={config_idx} seed={seed} "
                f"fold={fold_payload.get('fold_index')!r}"
            ),
        )
    fold_pipeline_contracts = [
        fold_payload.get(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
        for fold_payload in fold_payloads
    ]
    if any(not isinstance(contract, Mapping) for contract in fold_pipeline_contracts):
        raise ValueError(
            f"Some fold results are missing {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD} "
            f"for config_idx={config_idx} seed={seed}."
        )
    component_edge_pipeline_contract = dict(fold_pipeline_contracts[0])
    if any(
        dict(contract) != component_edge_pipeline_contract
        for contract in fold_pipeline_contracts[1:]
    ):
        raise ValueError(
            f"The fold results have different {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD} "
            f"values for config_idx={config_idx} seed={seed}."
        )
    if result_path.exists():
        try:
            existing = json.loads(result_path.read_text())
        except json.JSONDecodeError:
            existing = None
        if isinstance(existing, Mapping) and "error" not in existing:
            if (
                line_graph_hpo_result_matches_contract(
                    existing,
                    backend=backend,
                    config_idx=config_idx,
                    seed=seed,
                    protocol=protocol,
                    config=config,
                )
                and _evaluation_context_edge_budget_provenance(
                    existing, surface="The existing merged result"
                )
                == evaluation_execution_fields
            ):
                return dict(existing)
            raise MismatchedSuccessfulHPOResultError(
                f"Refusing to overwrite the successful result at {result_path}, "
                "which has different settings. Remove it or use an empty "
                "output directory."
            )
    fold_runs: list[dict[str, object]] = []
    for index in range(n_folds):
        fold_run = dict(fold_by_index[index]["fold_run"])
        fold_run["protocol"] = dict(fold_by_index[index]["protocol"])
        fold_runs.append(fold_run)
    run_dir = paths["runs_dir"] / f"config_{int(config_idx):03d}_seed{int(seed)}"
    payload = _finalize_grouped_cv_candidate(
        fold_runs,
        metadata={
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "seed": seed,
            "config": config,
            "backend_config": dict(first_payload.get("backend_config", {})),
            "trainer_config": dict(first_payload.get("trainer_config", {})),
            "case_ids": list(first_payload["case_ids"]),
            "full_case_bank_ids": list(first_payload.get("full_case_bank_ids", [])),
            "trainval_case_ids": list(first_payload["trainval_case_ids"]),
            "test_case_ids": list(first_payload.get("test_case_ids", [])),
            "modular_selection": first_payload.get("modular_selection"),
            COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: component_edge_pipeline_contract,
            "svd_processing": first_payload.get("svd_processing"),
            "svd_rank_semantics": "none",
            "svd_rank_value": None,
            "graph_connectivity": first_payload.get("graph_connectivity"),
            "is_graph_agnostic_control": first_payload.get("is_graph_agnostic_control"),
            "alignment_input_dim": first_payload.get("alignment_input_dim"),
            "feature_attention_max_batch_size": first_payload.get(
                "feature_attention_max_batch_size"
            ),
            "feature_attention_contract": first_payload.get(
                "feature_attention_contract"
            ),
            "feature_attention_num_layers": first_payload.get(
                "feature_attention_num_layers"
            ),
            "feature_attention_num_heads": first_payload.get(
                "feature_attention_num_heads"
            ),
            "protocol": dict(protocol),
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
            "successful_fold_count": n_folds,
            "successful_fold_indices": list(range(n_folds)),
            "failed_fold_count": 0,
            "failed_folds": [],
            "missing_folds": [],
            "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
            "result_path": str(result_path),
            "held_out_skeleton_ids": list(
                first_payload.get("held_out_skeleton_ids", [])
            ),
            **evaluation_execution_fields,
        },
        metrics_artifact_path=run_dir / "grouped_cv_metrics.json",
        metrics_trainer_config={
            **_checked_hpo_nested_config_fields(
                dict(first_payload.get("backend_config", {})),
                surface="The fold backend_config",
            ),
            **_checked_hpo_nested_config_fields(
                dict(first_payload.get("trainer_config", {})),
                surface="The fold trainer_config",
            ),
            "backend": backend,
            "search_profile": profile,
            "config_idx": config_idx,
            "seed": seed,
            "case_ids": list(first_payload["case_ids"]),
            "test_case_ids": list(first_payload.get("test_case_ids", [])),
            "n_folds": n_folds,
            "selection_metric": selection_metric,
            "validation_metric_spec": dict(LINE_GRAPH_HPO_VALIDATION_METRIC_SPEC),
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
            "checkpoint_policy": first_payload["checkpoint_policy"],
            "support_example_limit": first_payload.get("support_example_limit"),
            "validation_example_count": first_payload.get(
                "validation_example_count",
                dict(protocol).get("validation_example_count"),
            ),
            "held_out_skeleton_ids": list(
                first_payload.get("held_out_skeleton_ids", [])
            ),
        },
    )
    atomic_write_json(result_path, payload)
    return payload


def validated_candidate_row(
    result_path: str | Path,
    *,
    manifest,
    arm_name: str,
    config_idx: int,
    seed: int,
) -> dict[str, object]:
    """Check a merged result and return its selection record for final training."""
    path = Path(result_path)
    arm = manifest.arm(arm_name)
    if config_idx not in manifest.selected_config_indices(arm.grid):
        raise ValueError(
            "The hyperparameter setting index is outside the hyperparameter "
            "search profile."
        )
    if seed != 0 or manifest.hpo_seeds != (0,):
        raise ValueError(
            "Selection for final training requires seed 0 as the only "
            "hyperparameter search seed."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or "error" in payload:
        raise ValueError(f"The result at {path} is not a successful result.")
    surface = f"The result at {path}"
    for key, value in {
        "backend": arm.grid,
        "config_idx": config_idx,
        "seed": seed,
        "n_folds": manifest.fold_count,
    }.items():
        _require_exact_persisted_field(
            payload, key=key, expected=value, surface=surface
        )
    config = payload.get("config")
    protocol = payload.get("protocol")
    if not isinstance(config, Mapping) or not isinstance(protocol, Mapping):
        raise ValueError(f"{surface} requires config and protocol mappings.")
    _require_exact_persisted_field(
        protocol,
        key="split_identity_sha256",
        expected=structural_split_record_identity(active_structural_split_name()),
        surface=f"{surface} protocol",
    )
    if config.get("study_arm_name") != arm.name:
        raise ValueError(f"{surface} names a different GCL configuration.")
    if payload.get("modular_selection") != arm.modular_selection.to_dict():
        raise ValueError(
            f"{surface} modular_selection differs from its GCL configuration."
        )

    _require_grouped_structural_hpo_protocol(protocol, surface=f"{surface} protocol")
    validate_line_graph_hpo_selection_row_config(payload, backend=arm.grid, path=path)
    _validate_config_bound_study_protocol(
        protocol=protocol, config=config, surface=surface
    )
    _require_hpo_result_selection_metric(payload, protocol=protocol, surface=surface)
    graph_connectivity, is_control = _strict_hpo_result_graph_metadata(
        payload, surface=surface
    )
    best_step, best_metric, _ = _validate_grouped_cv_seed_result(
        payload, protocol=protocol, surface=surface
    )
    _validate_raw_feature_rank_metadata(payload, surface=surface)
    case_ids, full_case_bank_ids = _resolve_aggregate_case_identities(
        payload, protocol=protocol, surface=surface
    )
    row_config = dict(config)
    alignment_input_dim = payload.get(
        "alignment_input_dim", protocol.get("alignment_input_dim")
    )
    if alignment_input_dim not in {None, "", 0, "0"}:
        row_config["alignment_input_dim"] = int(alignment_input_dim)
    row = {
        "backend": arm.grid,
        "search_profile": "full",
        "config_idx": config_idx,
        "n_seeds": 1,
        "observed_seeds": [seed],
        "expected_n_seeds": 1,
        "is_complete": True,
        "selection_metric_contract_ok": True,
        "mean_best_metric": best_metric,
        "std_best_metric": 0.0,
        "min_best_metric": best_metric,
        "max_best_metric": best_metric,
        "seed_metrics": [best_metric],
        "mean_best_step": float(best_step),
        "std_best_step": 0.0,
        "seed_best_steps": [float(best_step)],
        "selected_common_step": best_step,
        "selected_score_transform": payload["selected_score_transform"],
        "selected_sampler": payload["selected_sampler"],
        "config": row_config,
        "protocol": dict(protocol),
        **{
            key: payload.get(key, protocol.get(key))
            for key in (
                "alignment_input_dim",
                "support_example_limit",
                "validation_example_count",
                "feature_attention_max_batch_size",
                "feature_attention_contract",
                "feature_attention_role_dim",
                "feature_attention_num_layers",
                "feature_attention_num_heads",
            )
        },
        "graph_connectivity": graph_connectivity,
        "is_graph_agnostic_control": is_control,
        "svd_processing": payload["svd_processing"],
        "svd_rank_semantics": "none",
        "svd_rank_value": None,
        "modular_selection": dict(payload["modular_selection"]),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: dict(
            payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD]
        ),
        "case_ids": case_ids,
        "full_case_bank_ids": full_case_bank_ids,
        "trainval_case_ids": case_ids,
        "test_case_ids": payload.get("test_case_ids", []),
        "n_folds": manifest.fold_count,
        "runs": [
            {
                "seed": seed,
                "result_path": str(path),
                "metrics_path": payload["metrics_path"],
                "fold_metrics_paths": [
                    fold["metrics_path"] for fold in payload["fold_runs"]
                ],
                "fold_runs": payload["fold_runs"],
                **{
                    key: float(payload[key])
                    for key in PEAK_MEMORY_FIELDS
                    if isinstance(payload.get(key), (int, float))
                    and not isinstance(payload.get(key), bool)
                },
                **{
                    key: payload[key]
                    for key in (
                        "validation_metric_spec",
                        "validation_case_results",
                        "fold_terminal_checkpoints",
                        "best_metric",
                        "best_step",
                    )
                },
            }
        ],
    }
    validate_line_graph_hpo_selection_metadata(
        row, surface=surface, require_complete=True
    )
    validate_line_graph_hpo_selection_row_config(row, backend=arm.grid, path=path)
    return row
