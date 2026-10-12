"""Validate hyperparameter search records and read the selected training settings."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from config.graph_learning_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    STUDY_MANIFEST,
    dagformer_use_bn_for_connectivity,
    require_line_graph_hpo_modular_selection,
    require_line_graph_maintained_grouped_cv_schedule,
)
from mi.data.feature_bank import INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
from mi.data.feature_source import (
    FEATURE_SOURCE_FEATURE_BANK,
    normalize_feature_source,
)
from mi.data.interpbench_program_analysis import (
    load_structural_program_split_record,
)
from mi.evaluation.structural_selection import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    PIPELINES,
    SAMPLED_STRUCTURAL_METRIC_SPEC,
    sampled_structural_metric_spec_is_compatible,
)
from mi.graphs.connectivity_controls import (
    parse_persisted_graph_agnostic_flag,
    parse_persisted_graph_connectivity,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.modular_pipeline import (
    GRAPH_LEARNING_DAGFORMER,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    default_modular_pipeline_selection,
    feature_alignment_uses_feature_attention,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_modular_pipeline_selection,
    reject_persisted_svd_processing,
)
from mi.importance.training.graph_learner import (
    CHECKPOINT_POLICY_BEST,
    CHECKPOINT_POLICY_NONE,
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    line_graph_artifact_payload_matches,
    line_graph_metrics_artifact_matches,
    normalize_checkpoint_policy,
    require_no_removed_dagformer_config_fields,
)

GROUPED_STRUCTURAL_HPO_PROTOCOL = {
    "name": "grouped_structural_cv",
    "version": 14,
    "prewarm_support_cache": False,
    "benchmark": "interpbench",
    "split_relation": (
        "normalized_program_template_or_exact_circuit_or_role_preserving_"
        "isomorphism_or_shared_structural_skeleton_or_behavioral_equivalence_group"
    ),
    "heldout_test": (
        "fixed_16_case_sealed_test_with_all_related_development_cases_excluded"
    ),
    "selection_metric": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    "validation_metric_spec": dict(SAMPLED_STRUCTURAL_METRIC_SPEC),
    "train_support_scope": "support_example_limit",
    "validation_support_scope": "sampled_eval",
    "validation_example_count": INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    "validation_sampling": "interpbench_get_clean_data_max_samples",
    "duration_selection_tie_break": "earliest_common_step",
    "fold_stopping": "fixed_max_steps",
    "duration_stopping": "patience_on_global_pipeline_maximum",
    "checkpoint_scope": "terminal_fold_diagnostic",
}


def require_grouped_structural_hpo_protocol(
    protocol: Mapping[str, object],
    *,
    surface: str,
) -> tuple[int, int, int, float]:
    """Check a grouped cross-validation protocol and return its early stopping settings."""
    if not isinstance(protocol, Mapping):
        raise ValueError(
            f"{surface} requires a grouped cross-validation protocol mapping."
        )
    for key, expected in GROUPED_STRUCTURAL_HPO_PROTOCOL.items():
        observed = protocol.get(key)
        if key == "validation_metric_spec":
            if sampled_structural_metric_spec_is_compatible(observed):
                continue
            raise ValueError(
                f"{surface} requires the validation_metric_spec for AUROC on "
                f"InterpBench's promoted edges, got {observed!r}."
            )
        if type(observed) is not type(expected) or observed != expected:
            raise ValueError(
                f"{surface} requires {key}={expected!r}, got {observed!r}."
            )
    split_identity_sha256 = protocol.get("split_identity_sha256")
    if (
        type(split_identity_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", split_identity_sha256) is None
    ):
        raise ValueError(
            f"{surface} requires split_identity_sha256 to be the lowercase "
            "SHA-256 hex digest of the split record."
        )
    max_steps = protocol.get("max_steps")
    eval_every_steps = protocol.get("eval_every_steps")
    patience_evals = protocol.get("patience_evals")
    early_stopping_min_delta = protocol.get("early_stopping_min_delta")
    for key, observed in (
        ("max_steps", max_steps),
        ("eval_every_steps", eval_every_steps),
        ("patience_evals", patience_evals),
    ):
        if type(observed) is not int:
            raise ValueError(f"{surface} requires {key} to be an int.")
    if type(early_stopping_min_delta) is not float:
        raise ValueError(f"{surface} requires early_stopping_min_delta to be a float.")
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        surface=surface,
    )
    return (
        max_steps,
        eval_every_steps,
        patience_evals,
        float(early_stopping_min_delta),
    )


_LINE_GRAPH_RUN_HPARAM_KEYS = (
    "learning_rate",
    "weight_decay",
    "cases_per_step",
    "top_k",
    "hidden_dim",
    "num_layers",
    "num_heads",
    "dropout",
    "use_bn",
    "max_context_edges_per_batch",
    "fully_connected_eval_contexts_per_batch",
    "feature_attention_num_layers",
    "feature_attention_num_heads",
    "feature_attention_role_dim",
    "training_qkv_targets",
)


def _coerce_optional_positive_int(
    *,
    value: object,
    key: str,
    path: str | Path | None = None,
    backend: str | None = None,
) -> int | None:
    if value in (None, "", 0, "0"):
        return None
    try:
        resolved = int(value)
    except (TypeError, ValueError) as exc:
        location = "" if path is None else f" {path}"
        backend_label = "" if backend is None else f" for backend {backend!r}"
        raise ValueError(
            f"Invalid {key}={value!r} in selection record{location}{backend_label}."
        ) from exc
    if resolved <= 0:
        location = "" if path is None else f" {path}"
        backend_label = "" if backend is None else f" for backend {backend!r}"
        raise ValueError(
            f"Expected positive {key} in selection record{location}{backend_label}, "
            f"got {value!r}."
        )
    return resolved


def validate_line_graph_hpo_selection_row_config(
    selection_row: Mapping[str, object], *, backend: str, path: str | Path
) -> None:
    """Check a selection record's ``config`` and, if it sets ``study_arm_name``, its backend and study metadata against the study manifest."""
    require_no_removed_dagformer_config_fields(
        selection_row,
        backend=backend,
        surface=f"Selection record {path} for backend {backend!r}",
    )
    config = selection_row.get("config")
    if not isinstance(config, Mapping):
        raise ValueError(
            f"Selection record {path} for backend {backend!r} does not contain a config mapping."
        )
    study_arm_name = config.get("study_arm_name")
    protocol = selection_row.get("protocol")
    study = protocol.get("study") if isinstance(protocol, Mapping) else None
    if study_arm_name is None:
        if study is not None:
            raise ValueError(
                f"Selection record {path} for backend {backend!r} has protocol.study but no config.study_arm_name."
            )
    else:
        if type(study_arm_name) is not str or not study_arm_name:
            raise ValueError(
                f"Selection record {path} for backend {backend!r} requires config.study_arm_name to be a non-empty string."
            )
        if not isinstance(study, Mapping):
            raise ValueError(
                f"Selection record {path} for backend {backend!r} is missing protocol.study."
            )
        arm = STUDY_MANIFEST.arm(study_arm_name)
        expected_operator_contract = STUDY_MANIFEST.operator_contract(arm)
        if (
            backend != arm.grid
            or config.get("backend") != arm.grid
            or study.get("manifest_id") != STUDY_MANIFEST.manifest_id
            or (study.get("arm_name") != arm.name)
            or (not isinstance(study.get("operator_contract"), Mapping))
            or (dict(study["operator_contract"]) != expected_operator_contract)
        ):
            raise ValueError(
                f"Selection record {path} for backend {backend!r} does not match its GCL configuration or operator settings in the study manifest."
            )
    if selection_row.get("config_idx") in {None, ""}:
        return
    try:
        int(selection_row["config_idx"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Selection record {path} for backend {backend!r} has invalid config_idx={selection_row.get('config_idx')!r}."
        ) from exc
    resolve_line_graph_hpo_modular_selection(selection_row)
    resolve_line_graph_hpo_alignment_input_dim(selection_row)


def resolve_line_graph_hpo_max_steps(selection_row: Mapping[str, object]) -> int:
    """Return the selected training duration in steps."""
    selected_common_step = selection_row.get("selected_common_step")
    if type(selected_common_step) is not int or selected_common_step <= 0:
        raise ValueError(
            "Final training requires a positive integer selected_common_step."
        )
    return selected_common_step


def resolve_line_graph_hpo_protocol(
    selection_row: Mapping[str, object] | None,
) -> dict[str, object]:
    """Return the grouped cross-validation protocol of a selection record."""
    if selection_row is None:
        raise ValueError(
            "Expected a selection record with grouped cross-validation protocol metadata."
        )
    protocol = selection_row.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError("Selection record is missing protocol metadata.")
    return dict(protocol)


def resolve_line_graph_hpo_modular_selection(
    selection_row: Mapping[str, object] | None,
) -> ModularPipelineSelection:
    """Return the ``modular_selection`` recorded in a selection record."""
    if selection_row is None:
        return default_modular_pipeline_selection()
    candidates: list[ModularPipelineSelection] = []
    top_level = parse_persisted_modular_pipeline_selection(
        selection_row.get("modular_selection"),
        field_name="selection record modular_selection",
    )
    if top_level is not None:
        candidates.append(top_level)
    protocol = selection_row.get("protocol")
    if isinstance(protocol, Mapping):
        protocol_selection = parse_persisted_modular_pipeline_selection(
            protocol.get("modular_selection"),
            field_name="protocol modular_selection",
        )
        if protocol_selection is not None:
            candidates.append(protocol_selection)
    if candidates:
        distinct = {
            tuple(sorted(candidate.to_dict().items())) for candidate in candidates
        }
        if len(distinct) != 1:
            raise ValueError(
                "Selection record has conflicting modular_selection values in the "
                "record and in its protocol."
            )
        require_line_graph_hpo_modular_selection(candidates[0])
        return candidates[0]
    raise ValueError("Selection record is missing modular_selection metadata.")


def _parse_persisted_hpo_modular_selection(
    payload: object,
    *,
    surface: str,
    location: str,
) -> ModularPipelineSelection:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{surface} {location} metadata is missing modular_selection.")
    try:
        selection = parse_persisted_modular_pipeline_selection(
            payload,
            field_name=f"{location} modular_selection",
        )
    except ValueError as exc:
        raise ValueError(f"{surface} {exc}") from exc
    if selection is None:
        raise ValueError(f"{surface} {location} metadata is missing modular_selection.")
    return selection


def validate_line_graph_hpo_selection_metadata(
    selection_row: Mapping[str, object] | None,
    *,
    surface: str,
    require_complete: bool = True,
) -> None:
    """Check that a selection record has complete and consistent protocol metadata."""
    if selection_row is None:
        raise ValueError(
            f"{surface} requires a selection record with protocol metadata."
        )
    if require_complete and selection_row.get("is_complete") is not True:
        raise ValueError(
            f"{surface} requires a selection record with is_complete=True."
        )
    if selection_row.get("selection_metric_contract_ok") is not True:
        raise ValueError(f"{surface} requires selection_metric_contract_ok=True.")
    protocol = resolve_line_graph_hpo_protocol(selection_row)
    require_grouped_structural_hpo_protocol(
        protocol, surface=f"{surface} grouped cross-validation protocol metadata"
    )
    if (
        selection_row.get("selected_score_transform"),
        selection_row.get("selected_sampler"),
    ) not in PIPELINES:
        raise ValueError(
            f"{surface} requires a supported selected_score_transform and "
            "selected_sampler."
        )
    row_selection = _parse_persisted_hpo_modular_selection(
        selection_row.get("modular_selection"),
        surface=surface,
        location="selection record",
    )
    require_line_graph_hpo_modular_selection(row_selection)
    protocol_selection = _parse_persisted_hpo_modular_selection(
        protocol.get("modular_selection"), surface=surface, location="protocol"
    )
    require_line_graph_hpo_modular_selection(protocol_selection)
    if protocol_selection.to_dict() != row_selection.to_dict():
        raise ValueError(
            f"{surface} modular_selection disagrees between record and protocol. record={row_selection.to_dict()} protocol={protocol_selection.to_dict()}."
        )
    endpoint_pooling = protocol.get("endpoint_pooling")
    endpoint_combiner = protocol.get("endpoint_combiner")
    for key, value in (
        ("endpoint_pooling", endpoint_pooling),
        ("endpoint_combiner", endpoint_combiner),
    ):
        if key in protocol and (type(value) is not str or not value.strip()):
            raise ValueError(
                f"{surface} protocol metadata requires {key} to be a non-empty string."
            )
    observed_component_edge_pipeline_contract = selection_row.get(
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD
    )
    if not isinstance(observed_component_edge_pipeline_contract, Mapping):
        raise ValueError(
            f"{surface} selection record metadata is missing {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD}."
        )
    expected_graph_connectivity = normalize_graph_connectivity(
        row_selection.graph_connectivity
    )
    resolve_line_graph_hpo_alignment_input_dim(selection_row)
    if "svd_processing" not in selection_row:
        raise ValueError(
            f"{surface} selection record metadata is missing svd_processing."
        )
    reject_persisted_svd_processing(
        selection_row.get("svd_processing"),
        field_name=f"{surface} selection record svd_processing",
    )
    if "svd_processing" not in protocol:
        raise ValueError(f"{surface} protocol metadata is missing svd_processing.")
    reject_persisted_svd_processing(
        protocol.get("svd_processing"), field_name=f"{surface} protocol svd_processing"
    )
    if "graph_connectivity" not in selection_row:
        raise ValueError(
            f"{surface} selection record metadata is missing graph_connectivity."
        )
    row_graph_connectivity = parse_persisted_graph_connectivity(
        selection_row.get("graph_connectivity"),
        field_name="selection record graph_connectivity",
    )
    if "is_graph_agnostic_control" not in selection_row:
        raise ValueError(
            f"{surface} selection record metadata is missing is_graph_agnostic_control."
        )
    if row_graph_connectivity != expected_graph_connectivity:
        raise ValueError(
            f"{surface} graph_connectivity disagrees between the record field and the record modular_selection. record={row_graph_connectivity!r} selection={expected_graph_connectivity!r}."
        )
    parse_persisted_graph_agnostic_flag(
        selection_row.get("is_graph_agnostic_control"),
        graph_connectivity=expected_graph_connectivity,
        field_name="selection record is_graph_agnostic_control",
    )
    if "graph_connectivity" not in protocol:
        raise ValueError(f"{surface} protocol metadata is missing graph_connectivity.")
    observed_graph_connectivity = parse_persisted_graph_connectivity(
        protocol.get("graph_connectivity")
    )
    if "is_graph_agnostic_control" not in protocol:
        raise ValueError(
            f"{surface} protocol metadata is missing is_graph_agnostic_control."
        )
    if observed_graph_connectivity != expected_graph_connectivity:
        raise ValueError(
            f"{surface} graph_connectivity disagrees between record and protocol. record={expected_graph_connectivity!r} protocol={observed_graph_connectivity!r}."
        )
    parse_persisted_graph_agnostic_flag(
        protocol.get("is_graph_agnostic_control"),
        graph_connectivity=expected_graph_connectivity,
    )
    observed_support_limit = _coerce_optional_positive_int(
        value=protocol.get("support_example_limit"), key="support_example_limit"
    )
    if observed_support_limit is None:
        raise ValueError(
            f"{surface} protocol metadata is missing support_example_limit."
        )
    if observed_support_limit != LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT:
        raise ValueError(
            f"{surface} expected protocol support_example_limit={LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT!r}, got {observed_support_limit!r}."
        )
    row_support_limit = _coerce_optional_positive_int(
        value=selection_row.get("support_example_limit"), key="support_example_limit"
    )
    if (
        "support_example_limit" in selection_row
        and row_support_limit != observed_support_limit
    ):
        raise ValueError(
            f"{surface} support_example_limit disagrees between record and protocol."
        )
    observed_validation_count = _coerce_optional_positive_int(
        value=protocol.get("validation_example_count"), key="validation_example_count"
    )
    if observed_validation_count is None:
        raise ValueError(
            f"{surface} protocol metadata is missing validation_example_count."
        )
    if observed_validation_count != INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT:
        raise ValueError(
            f"{surface} expected protocol validation_example_count={INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT!r}, got {observed_validation_count!r}."
        )
    row_validation_count = _coerce_optional_positive_int(
        value=selection_row.get("validation_example_count"),
        key="validation_example_count",
    )
    if (
        "validation_example_count" in selection_row
        and row_validation_count != observed_validation_count
    ):
        raise ValueError(
            f"{surface} validation_example_count disagrees between record and protocol."
        )
    if protocol.get("train_support_scope") != "support_example_limit":
        raise ValueError(
            f"{surface} protocol must record train_support_scope='support_example_limit'."
        )
    if protocol.get("validation_support_scope") != "sampled_eval":
        raise ValueError(
            f"{surface} protocol must record validation_support_scope='sampled_eval'."
        )
    if (
        protocol.get("feature_attention_contract")
        != FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
    ):
        raise ValueError(
            f"{surface} protocol metadata has an unsupported feature_attention_contract."
        )
    for key in (
        "feature_attention_max_batch_size",
        "feature_attention_role_dim",
        "feature_attention_num_layers",
        "feature_attention_num_heads",
    ):
        if _coerce_optional_positive_int(value=protocol.get(key), key=key) is None:
            raise ValueError(
                f"{surface} protocol metadata is missing {key} for feature attention."
            )
    if selection_row.get("svd_rank_semantics") != "none":
        raise ValueError(
            f"{surface} svd_rank_semantics disagrees with the record modular_selection. Expected 'none'."
        )
    if "svd_rank_value" not in selection_row:
        raise ValueError(
            f"{surface} selection record metadata is missing svd_rank_value."
        )
    if selection_row["svd_rank_value"] is not None:
        raise ValueError(f"{surface} svd_rank_value must be null for raw features.")


def line_graph_runtime_contract_fields(
    *,
    modular_selection: ModularPipelineSelection,
    alignment_input_dim: int | None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
) -> dict[str, object]:
    """Return the GCL configuration settings to record with a training run."""
    require_line_graph_hpo_modular_selection(modular_selection)
    resolved_alignment_input_dim = _coerce_optional_positive_int(
        value=alignment_input_dim, key="alignment_input_dim"
    )
    if resolved_alignment_input_dim is None:
        raise ValueError("Expected a positive alignment_input_dim.")
    resolved_feature_attention_num_layers = (
        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
        if feature_attention_num_layers is None
        else int(feature_attention_num_layers)
    )
    resolved_feature_attention_role_dim = (
        LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
        if feature_attention_role_dim is None
        else int(feature_attention_role_dim)
    )
    resolved_feature_attention_num_heads = (
        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
        if feature_attention_num_heads is None
        else int(feature_attention_num_heads)
    )
    resolved_feature_attention_contract = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
    )
    return {
        "feature_creation": str(modular_selection.feature_creation),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "feature_alignment": str(modular_selection.feature_alignment),
        "graph_representation": str(modular_selection.graph_representation),
        "graph_learning": str(modular_selection.graph_learning),
        "graph_connectivity": normalize_graph_connectivity(
            modular_selection.graph_connectivity
        ),
        "is_graph_agnostic_control": is_graph_agnostic_connectivity(
            modular_selection.graph_connectivity
        ),
        "alignment_input_dim": None
        if resolved_alignment_input_dim is None
        else int(resolved_alignment_input_dim),
        "feature_attention_contract": resolved_feature_attention_contract,
        "feature_attention_role_dim": resolved_feature_attention_role_dim,
        "feature_attention_num_layers": resolved_feature_attention_num_layers,
        "feature_attention_num_heads": resolved_feature_attention_num_heads,
        "modular_selection": modular_selection.to_dict(),
    }


def resolve_line_graph_hpo_alignment_input_dim(
    selection_row: Mapping[str, object] | None,
) -> int | None:
    """Return the alignment_input_dim recorded in a selection record, or None."""
    if selection_row is None:
        return None
    candidates: list[int] = []
    for candidate in (
        selection_row.get("alignment_input_dim"),
        selection_row.get("config", {}).get("alignment_input_dim")
        if isinstance(selection_row.get("config"), Mapping)
        else None,
        selection_row.get("protocol", {}).get("alignment_input_dim")
        if isinstance(selection_row.get("protocol"), Mapping)
        else None,
    ):
        resolved = _coerce_optional_positive_int(
            value=candidate,
            key="alignment_input_dim",
        )
        if resolved is not None:
            candidates.append(resolved)
    if not candidates:
        return None
    distinct = sorted(set(candidates))
    if len(distinct) != 1:
        raise ValueError(
            f"Selection record has conflicting alignment_input_dim values: {distinct}."
        )
    return distinct[0]


def resolve_line_graph_hpo_feature_attention_role_dim(
    selection_row: Mapping[str, object] | None,
) -> int | None:
    """Return the feature_attention_role_dim recorded in a selection record."""
    if selection_row is None:
        return None
    resolve_line_graph_hpo_modular_selection(selection_row)
    candidates: list[int] = []
    for candidate in (
        selection_row.get("feature_attention_role_dim"),
        selection_row.get("config", {}).get("feature_attention_role_dim")
        if isinstance(selection_row.get("config"), Mapping)
        else None,
        selection_row.get("protocol", {}).get("feature_attention_role_dim")
        if isinstance(selection_row.get("protocol"), Mapping)
        else None,
    ):
        resolved = _coerce_optional_positive_int(
            value=candidate, key="feature_attention_role_dim"
        )
        if resolved is not None:
            candidates.append(resolved)
    if not candidates:
        raise ValueError("Selection record is missing feature_attention_role_dim.")
    distinct = sorted(set(candidates))
    if len(distinct) != 1:
        raise ValueError(
            f"Selection record has conflicting feature_attention_role_dim values: {distinct}."
        )
    return distinct[0]


def resolve_line_graph_hpo_support_example_limit(
    *,
    selection_row: Mapping[str, object] | None,
    cli_support_example_limit: int | None,
    surface: str,
) -> int | None:
    """Return the support example limit after checking it against the selection record."""
    cli_limit = _coerce_optional_positive_int(
        value=cli_support_example_limit,
        key="support_example_limit",
    )
    if selection_row is None:
        return cli_limit
    candidates: list[int] = []
    for candidate in (
        selection_row.get("support_example_limit"),
        selection_row.get("protocol", {}).get("support_example_limit")
        if isinstance(selection_row.get("protocol"), Mapping)
        else None,
    ):
        resolved = _coerce_optional_positive_int(
            value=candidate,
            key="support_example_limit",
        )
        if resolved is not None:
            candidates.append(resolved)
    hpo_limit: int | None = None
    if candidates:
        distinct = sorted(set(candidates))
        if len(distinct) != 1:
            raise ValueError(
                "Selection record has conflicting support_example_limit values: "
                f"{distinct}."
            )
        hpo_limit = distinct[0]
    if cli_limit is not None and cli_limit != hpo_limit:
        raise ValueError(
            f"{surface} support_example_limit does not match the selection record. "
            f"cli={cli_limit} record={hpo_limit}."
        )
    return hpo_limit if hpo_limit is not None else cli_limit


def resolve_line_graph_hpo_feature_attention_max_batch_size(
    *,
    selection_row: Mapping[str, object] | None,
    cli_feature_attention_max_batch_size: int | None,
    surface: str,
) -> int | None:
    """Return the feature attention batch size after checking it against the selection record."""
    cli_batch_size = _coerce_optional_positive_int(
        value=cli_feature_attention_max_batch_size,
        key="feature_attention_max_batch_size",
    )
    if selection_row is None:
        return cli_batch_size
    candidates: list[int] = []
    protocol = selection_row.get("protocol")
    resolve_line_graph_hpo_modular_selection(selection_row)
    for candidate in (
        selection_row.get("feature_attention_max_batch_size"),
        protocol.get("feature_attention_max_batch_size")
        if isinstance(protocol, Mapping)
        else None,
    ):
        resolved = _coerce_optional_positive_int(
            value=candidate, key="feature_attention_max_batch_size"
        )
        if resolved is not None:
            candidates.append(resolved)
    hpo_batch_size: int | None = None
    if candidates:
        distinct = sorted(set(candidates))
        if len(distinct) != 1:
            raise ValueError(
                f"Selection record has conflicting feature_attention_max_batch_size values: {distinct}."
            )
        hpo_batch_size = distinct[0]
    if cli_batch_size is not None and cli_batch_size != hpo_batch_size:
        raise ValueError(
            f"{surface} feature_attention_max_batch_size does not match the selection record. cli={cli_batch_size} record={hpo_batch_size}."
        )
    return hpo_batch_size if hpo_batch_size is not None else cli_batch_size


def _resolve_line_graph_hpo_feature_attention_int(
    *,
    selection_row: Mapping[str, object] | None,
    cli_value: int | None,
    key: str,
    surface: str,
) -> int | None:
    cli_resolved = _coerce_optional_positive_int(value=cli_value, key=key)
    if selection_row is None:
        return cli_resolved
    protocol = selection_row.get("protocol")
    selection = resolve_line_graph_hpo_modular_selection(selection_row)
    candidates: list[int] = []
    config = selection_row.get("config")
    for candidate in (
        selection_row.get(key),
        config.get(key) if isinstance(config, Mapping) else None,
        protocol.get(key) if isinstance(protocol, Mapping) else None,
    ):
        resolved = _coerce_optional_positive_int(value=candidate, key=key)
        if resolved is not None:
            candidates.append(resolved)
    if selection is not None and not feature_alignment_uses_feature_attention(
        selection.feature_alignment
    ):
        if cli_resolved is not None or candidates:
            raise ValueError(f"{surface} {key} requires feature attention alignment.")
        return None
    hpo_value: int | None = None
    if candidates:
        distinct = sorted(set(candidates))
        if len(distinct) != 1:
            raise ValueError(
                f"Selection record has conflicting {key} values: {distinct}."
            )
        hpo_value = distinct[0]
    if cli_resolved is not None and cli_resolved != hpo_value:
        raise ValueError(
            f"{surface} {key} does not match the selection record. "
            f"cli={cli_resolved} record={hpo_value}."
        )
    return hpo_value if hpo_value is not None else cli_resolved


def resolve_line_graph_hpo_feature_attention_aligner_hparams(
    *,
    selection_row: Mapping[str, object] | None,
    cli_feature_attention_num_layers: int | None,
    cli_feature_attention_num_heads: int | None,
    surface: str,
) -> tuple[int | None, int | None]:
    """Return the number of layers and heads of TabPFN feature attention."""
    num_layers = _resolve_line_graph_hpo_feature_attention_int(
        selection_row=selection_row,
        cli_value=cli_feature_attention_num_layers,
        key="feature_attention_num_layers",
        surface=surface,
    )
    num_heads = _resolve_line_graph_hpo_feature_attention_int(
        selection_row=selection_row,
        cli_value=cli_feature_attention_num_heads,
        key="feature_attention_num_heads",
        surface=surface,
    )
    if selection_row is None:
        return (num_layers, num_heads)
    selection = resolve_line_graph_hpo_modular_selection(selection_row)
    if selection is not None and (num_layers is None or num_heads is None):
        raise ValueError(
            f"{surface} selection record is missing explicit feature_attention_num_layers or feature_attention_num_heads."
        )
    return (num_layers, num_heads)


def _resolve_hpo_inventory(
    *,
    selection_row: Mapping[str, object],
    protocol: Mapping[str, object],
    key: str,
    surface: str,
    label: str,
) -> list[str]:
    """Return a case list recorded in a selection record and its protocol."""
    candidates: list[list[str]] = []
    for source_label, payload in (
        ("protocol", protocol.get(key)),
        ("selection record", selection_row.get(key)),
    ):
        if payload is None:
            continue
        if not isinstance(payload, list):
            raise ValueError(f"{surface} expected a list for {source_label} {key}.")
        candidates.append([str(item) for item in payload])
    if not candidates:
        raise ValueError(
            f"{surface} selection record is missing {key} in both the record and "
            "its protocol."
        )
    distinct = {tuple(candidate) for candidate in candidates}
    if len(distinct) != 1:
        raise ValueError(
            f"{surface} recorded {label} case list disagrees between the protocol "
            "and the selection record."
        )
    return candidates[0]


def validate_line_graph_hpo_study_contract(
    *,
    selection_row: Mapping[str, object] | None,
    feature_bank_root: str | Path,
    case_ids: Sequence[str],
    surface: str,
    support_example_limit: int | None = None,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    full_case_bank_ids: Sequence[str] | None = None,
    held_out_case_ids: Sequence[str] | None = None,
) -> None:
    """Check command line settings against the settings recorded in a selection record."""
    if selection_row is None:
        return
    protocol = resolve_line_graph_hpo_protocol(selection_row)
    require_grouped_structural_hpo_protocol(
        protocol,
        surface=f"{surface} grouped cross-validation protocol metadata",
    )

    resolved_feature_source = normalize_feature_source(feature_source)
    observed_feature_source = normalize_feature_source(
        str(protocol.get("feature_source", FEATURE_SOURCE_FEATURE_BANK))
    )
    if observed_feature_source != resolved_feature_source:
        raise ValueError(
            f"{surface} feature_source does not match the selection record. "
            f"cli={resolved_feature_source} record={observed_feature_source}."
        )

    row_selection = resolve_line_graph_hpo_modular_selection(selection_row)
    protocol_selection = _parse_persisted_hpo_modular_selection(
        protocol.get("modular_selection"),
        surface=surface,
        location="protocol",
    )
    if protocol_selection.to_dict() != row_selection.to_dict():
        raise ValueError(
            f"{surface} modular_selection differs between the selection record and its "
            f"protocol. record={row_selection.to_dict()} "
            f"protocol={protocol_selection.to_dict()}."
        )
    observed_feature_bank_root = str(protocol.get("feature_bank_root", ""))
    if resolved_feature_source == FEATURE_SOURCE_FEATURE_BANK:
        expected_feature_bank_root = str(Path(feature_bank_root))
        if observed_feature_bank_root != expected_feature_bank_root:
            raise ValueError(
                f"{surface} feature_bank_root does not match the selection record. "
                f"cli={expected_feature_bank_root} record={observed_feature_bank_root}."
            )
    elif observed_feature_bank_root not in {"", "."}:
        raise ValueError(
            f"{surface} expected no feature_bank_root for this feature source, "
            f"got {observed_feature_bank_root!r}."
        )
    expected_support_limit = _coerce_optional_positive_int(
        value=support_example_limit,
        key="support_example_limit",
    )
    observed_support_limit = _coerce_optional_positive_int(
        value=protocol.get("support_example_limit"),
        key="support_example_limit",
    )
    if (
        protocol.get("train_support_scope") == "support_example_limit"
        and observed_support_limit is None
    ):
        raise ValueError(
            f"{surface} selection record sets train_support_scope="
            "'support_example_limit' but is missing support_example_limit."
        )
    if observed_support_limit != expected_support_limit:
        raise ValueError(
            f"{surface} support_example_limit does not match the selection record. "
            f"cli={expected_support_limit} record={observed_support_limit}."
        )
    expected_feature_attention_batch_size = _coerce_optional_positive_int(
        value=feature_attention_max_batch_size,
        key="feature_attention_max_batch_size",
    )
    observed_feature_attention_batch_size = _coerce_optional_positive_int(
        value=protocol.get("feature_attention_max_batch_size"),
        key="feature_attention_max_batch_size",
    )
    if (
        feature_alignment_uses_feature_attention(protocol_selection.feature_alignment)
        and observed_feature_attention_batch_size
        != expected_feature_attention_batch_size
    ):
        raise ValueError(
            f"{surface} feature_attention_max_batch_size does not match the selection record. "
            f"cli={expected_feature_attention_batch_size} "
            f"record={observed_feature_attention_batch_size}."
        )
    expected_feature_attention_contract = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        if feature_alignment_uses_feature_attention(
            protocol_selection.feature_alignment
        )
        else None
    )
    observed_feature_attention_contract = protocol.get("feature_attention_contract")
    if observed_feature_attention_contract != expected_feature_attention_contract:
        raise ValueError(
            f"{surface} feature_attention_contract does not match the selection record. "
            f"expected={expected_feature_attention_contract!r} "
            f"record={observed_feature_attention_contract!r}."
        )
    expected_feature_attention_role_dim = _coerce_optional_positive_int(
        value=feature_attention_role_dim,
        key="feature_attention_role_dim",
    )
    if (
        feature_alignment_uses_feature_attention(protocol_selection.feature_alignment)
        and expected_feature_attention_role_dim is None
    ):
        raise ValueError(
            f"{surface} requires feature_attention_role_dim for feature attention."
        )
    observed_feature_attention_role_dim = _coerce_optional_positive_int(
        value=protocol.get("feature_attention_role_dim"),
        key="feature_attention_role_dim",
    )
    expected_feature_attention_num_layers = _coerce_optional_positive_int(
        value=feature_attention_num_layers,
        key="feature_attention_num_layers",
    )
    observed_feature_attention_num_layers = _coerce_optional_positive_int(
        value=protocol.get("feature_attention_num_layers"),
        key="feature_attention_num_layers",
    )
    expected_feature_attention_num_heads = _coerce_optional_positive_int(
        value=feature_attention_num_heads,
        key="feature_attention_num_heads",
    )
    observed_feature_attention_num_heads = _coerce_optional_positive_int(
        value=protocol.get("feature_attention_num_heads"),
        key="feature_attention_num_heads",
    )
    if feature_alignment_uses_feature_attention(protocol_selection.feature_alignment):
        if observed_feature_attention_role_dim != expected_feature_attention_role_dim:
            raise ValueError(
                f"{surface} feature_attention_role_dim does not match the selection "
                f"record. cli={expected_feature_attention_role_dim} "
                f"record={observed_feature_attention_role_dim}."
            )
        if (
            observed_feature_attention_num_layers
            != expected_feature_attention_num_layers
        ):
            raise ValueError(
                f"{surface} feature_attention_num_layers does not match the selection "
                f"record. cli={expected_feature_attention_num_layers} "
                f"record={observed_feature_attention_num_layers}."
            )
        if observed_feature_attention_num_heads != expected_feature_attention_num_heads:
            raise ValueError(
                f"{surface} feature_attention_num_heads does not match the selection "
                f"record. cli={expected_feature_attention_num_heads} "
                f"record={observed_feature_attention_num_heads}."
            )
    expected_case_ids = [str(case_id) for case_id in case_ids]
    observed_case_ids = _resolve_hpo_inventory(
        selection_row=selection_row,
        protocol=protocol,
        key="case_ids",
        surface=surface,
        label="cross-validation",
    )
    if [str(case_id) for case_id in observed_case_ids] != expected_case_ids:
        raise ValueError(
            f"{surface} case_ids do not match the selection record. "
            f"cli={expected_case_ids} record={observed_case_ids}."
        )
    expected_full_case_bank_ids = [
        str(case_id)
        for case_id in (
            full_case_bank_ids if full_case_bank_ids is not None else case_ids
        )
    ]
    observed_full_case_bank_ids = _resolve_hpo_inventory(
        selection_row=selection_row,
        protocol=protocol,
        key="full_case_bank_ids",
        surface=surface,
        label="full",
    )
    if observed_full_case_bank_ids != expected_full_case_bank_ids:
        raise ValueError(
            f"{surface} full_case_bank_ids do not match the selection record. "
            f"cli={expected_full_case_bank_ids} record={observed_full_case_bank_ids}."
        )
    split_manifest = load_structural_program_split_record()
    if expected_case_ids != list(split_manifest.trainval_case_ids):
        raise ValueError(
            f"{surface} cross-validation cases differ from the split record."
        )
    if protocol.get("split_identity_sha256") != split_manifest.split_identity_sha256:
        raise ValueError(
            f"{surface} split_identity_sha256 differs from the split record."
        )
    observed_test_case_ids = _resolve_hpo_inventory(
        selection_row=selection_row,
        protocol=protocol,
        key="test_case_ids",
        surface=surface,
        label="held-out",
    )
    expected_test_case_ids = list(split_manifest.test_case_ids)
    if observed_test_case_ids != expected_test_case_ids:
        raise ValueError(f"{surface} held-out cases differ from the split record.")
    if protocol.get("held_out_skeleton_ids") != list(
        split_manifest.held_out_skeleton_ids
    ):
        raise ValueError(f"{surface} held-out skeletons differ from the split record.")
    if (
        held_out_case_ids is not None
        and [str(case_id) for case_id in held_out_case_ids] != expected_test_case_ids
    ):
        raise ValueError(
            f"{surface} requested held-out cases differ from the split record."
        )


# Default values for hyperparameters that a backend's grid does not include.
_LINE_GRAPH_RUN_HPARAM_DEFAULTS = {
    "top_k": None,
    "num_heads": 4,
    "use_bn": True,
    "training_qkv_targets": "pooled",
    "max_context_edges_per_batch": 0,
    "fully_connected_eval_contexts_per_batch": 0,
    "feature_attention_role_dim": LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    "feature_attention_num_layers": LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    "feature_attention_num_heads": LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
}


def line_graph_train_metrics_artifact_matches(
    path: str | Path,
    *,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
) -> bool:
    """Return whether a saved metrics file matches the requested run settings."""
    return line_graph_metrics_artifact_matches(
        path,
        backend=backend,
        case_ids=case_ids,
        modular_selection=modular_selection,
        feature_alignment_spec=feature_alignment_spec,
        hpo_selection=hpo_selection,
        trainer_contract=trainer_contract,
        expected_dagformer_operator_contract=expected_dagformer_operator_contract,
        validate_trainer_config=True,
    )


def line_graph_checkpoint_artifact_matches(
    path: str | Path,
    *,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
) -> bool:
    """Return whether a saved checkpoint matches the requested run settings."""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return False
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        return False
    return line_graph_artifact_payload_matches(
        payload,
        backend=backend,
        case_ids=case_ids,
        modular_selection=modular_selection,
        feature_alignment_spec=feature_alignment_spec,
        hpo_selection=hpo_selection,
        trainer_contract=trainer_contract,
        expected_dagformer_operator_contract=expected_dagformer_operator_contract,
        checkpoint=True,
    )


def assert_line_graph_run_artifacts_reusable(
    *,
    checkpoint_path: str | Path,
    metrics_path: str | Path,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
    checkpoint_policy: str = CHECKPOINT_POLICY_BEST,
    surface: str,
) -> None:
    """Raise ValueError if existing run outputs do not match the requested run."""
    resolved_checkpoint_path = Path(checkpoint_path)
    resolved_metrics_path = Path(metrics_path)
    resolved_checkpoint_policy = normalize_checkpoint_policy(checkpoint_policy)
    checkpoint_exists = resolved_checkpoint_path.exists()
    metrics_exists = resolved_metrics_path.exists()
    if (
        resolved_checkpoint_policy != CHECKPOINT_POLICY_NONE
        and checkpoint_exists != metrics_exists
    ):
        raise ValueError(
            f"{surface} found an incomplete set of run files at "
            f"{resolved_checkpoint_path.parent}. Remove the stale checkpoint and metrics files or "
            "use a clean output directory."
        )
    if resolved_checkpoint_policy == CHECKPOINT_POLICY_NONE and checkpoint_exists:
        raise ValueError(
            f"{surface} expected only metrics under the checkpoint policy but found "
            f"a model checkpoint at {resolved_checkpoint_path}. Remove the stale files "
            "or use a clean output directory."
        )
    if not metrics_exists:
        return
    if not line_graph_train_metrics_artifact_matches(
        resolved_metrics_path,
        backend=backend,
        case_ids=case_ids,
        modular_selection=modular_selection,
        feature_alignment_spec=feature_alignment_spec,
        hpo_selection=hpo_selection,
        trainer_contract=trainer_contract,
        expected_dagformer_operator_contract=expected_dagformer_operator_contract,
    ):
        raise ValueError(
            f"{surface} refuses to overwrite mismatched existing run files at "
            f"{resolved_metrics_path}. Remove the stale files or use a clean output directory."
        )
    if resolved_checkpoint_policy == CHECKPOINT_POLICY_NONE:
        return
    if not line_graph_checkpoint_artifact_matches(
        resolved_checkpoint_path,
        backend=backend,
        case_ids=case_ids,
        modular_selection=modular_selection,
        feature_alignment_spec=feature_alignment_spec,
        hpo_selection=hpo_selection,
        trainer_contract=trainer_contract,
        expected_dagformer_operator_contract=expected_dagformer_operator_contract,
    ):
        raise ValueError(
            f"{surface} refuses to overwrite mismatched existing checkpoint files at "
            f"{resolved_checkpoint_path}. Remove the stale files or use a clean output directory."
        )


def resolve_line_graph_hpo_run_hparams(
    selection_row: Mapping[str, object],
) -> dict[str, object]:
    """Return the training hyperparameters of a selection record, with defaults for missing keys."""
    config = selection_row["config"]
    hparams = {
        key: config[key] if key in config else _LINE_GRAPH_RUN_HPARAM_DEFAULTS[key]
        for key in _LINE_GRAPH_RUN_HPARAM_KEYS
    }
    return normalize_line_graph_run_hparams(
        hparams,
        modular_selection=resolve_line_graph_hpo_modular_selection(selection_row),
    )


def normalize_line_graph_run_hparams(
    run_hparams: Mapping[str, object], *, modular_selection: ModularPipelineSelection
) -> dict[str, object]:
    """Return training hyperparameters with the values that ``modular_selection`` fixes."""
    require_line_graph_hpo_modular_selection(modular_selection)
    normalized = dict(run_hparams)
    if modular_selection.graph_learning == GRAPH_LEARNING_DAGFORMER:
        normalized["use_bn"] = dagformer_use_bn_for_connectivity(
            modular_selection.graph_connectivity
        )
    normalized["top_k"] = None
    if normalized.get("feature_attention_role_dim") in {None, "", 0, "0"}:
        normalized["feature_attention_role_dim"] = LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
    if normalized.get("feature_attention_num_layers") in {None, "", 0, "0"}:
        normalized["feature_attention_num_layers"] = (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
        )
    if normalized.get("feature_attention_num_heads") in {None, "", 0, "0"}:
        normalized["feature_attention_num_heads"] = (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
        )
    return normalized
