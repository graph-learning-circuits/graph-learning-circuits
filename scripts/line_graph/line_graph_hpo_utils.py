"""Shared helpers for applying line-graph HPO selections to train runs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path

import torch

from mi.artifact_lock import artifact_lock_is_valid_or_absent
from config.line_graph_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    LINE_GRAPH_LOG_STUDY_MANIFEST,
    enumerate_line_graph_log_hpo_configs,
    get_line_graph_hpo_config,
    require_line_graph_maintained_grouped_cv_schedule,
    require_line_graph_hpo_modular_selection,
    validate_line_graph_backend,
)
from mi.data.feature_bank import FeatureBankLayout
from mi.data.feature_bank import INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
from mi.data.interpbench_program_analysis import (
    default_structural_split_spec_path,
    load_structural_split_spec,
)
from mi.graphs.connectivity_controls import (
    parse_persisted_graph_agnostic_flag,
    parse_persisted_graph_connectivity,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_TOP_K,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    default_modular_pipeline_selection,
    feature_alignment_uses_feature_attention,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_modular_pipeline_selection,
    reject_persisted_svd_processing,
)
from mi.importance.training.line_graph_experiment import (
    CHECKPOINT_POLICY_BEST,
    CHECKPOINT_POLICY_NONE,
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    DAGFORMER_OPERATOR_CONTRACT_FIELD,
    component_edge_pipeline_contract_matches_expected,
    current_component_edge_pipeline_contract,
    dagformer_operator_contract_is_compatible,
    dirgnn_operator_contract_is_compatible,
    line_graph_metrics_artifact_matches,
    normalize_checkpoint_policy,
    require_factorized_operator_launch_ready,
)
from scripts.line_graph.feature_source import (
    FEATURE_SOURCE_FEATURE_BANK,
    FEATURE_SOURCE_RUNTIME,
    normalize_feature_source,
)
from scripts.line_graph.line_graph_eval_utils import (
    build_feature_bank_content_identity,
    build_runtime_interpbench_content_identity,
)
from scripts.line_graph.utils import build_source_checkout_provenance


GROUPED_STRUCTURAL_HPO_PROTOCOL = {
    "name": "grouped_structural_cv",
    "version": 12,
    "benchmark": "interpbench",
    "split_relation": "normalized_program_template_or_exact_circuit_or_role_preserving_isomorphic_group",
    "heldout_test": "interpbench_original_structural_skeletons",
    "train_support_scope": "support_example_limit",
    "validation_support_scope": "sampled_eval",
    "validation_example_count": INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    "validation_sampling": "interpbench_get_clean_data_max_samples",
    "duration_selection_tie_break": "earliest_common_step",
}


def require_grouped_structural_hpo_protocol(
    protocol: Mapping[str, object],
    *,
    surface: str,
) -> tuple[int, int, int, float]:
    """Validate the literal maintained grouped-CV protocol and schedule."""
    if not isinstance(protocol, Mapping):
        raise ValueError(f"{surface} requires a grouped-CV protocol mapping.")
    for key, expected in GROUPED_STRUCTURAL_HPO_PROTOCOL.items():
        observed = protocol.get(key)
        if type(observed) is not type(expected) or observed != expected:
            raise ValueError(
                f"{surface} requires {key}={expected!r}; observed {observed!r}."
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
            raise ValueError(f"{surface} requires literal integer {key} metadata.")
    if type(early_stopping_min_delta) is not float:
        raise ValueError(
            f"{surface} requires literal floating-point "
            "early_stopping_min_delta metadata."
        )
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


LINE_GRAPH_HPO_OVERRIDE_KEYS = (
    "learning_rate",
    "weight_decay",
    "cases_per_step",
    "top_k",
    "hidden_dim",
    "num_layers",
    "num_heads",
    "dropout",
    "use_bn",
    "use_gumbel",
    "max_context_edges_per_batch",
    "complete_dag_eval_contexts_per_batch",
    "max_contexts_per_batch",
    "feature_attention_num_layers",
    "feature_attention_num_heads",
    "feature_attention_role_dim",
)


_STRUCTURAL_SPLIT_DIAGNOSTIC_KEYS = frozenset({"protocol_counts"})


def _structural_split_contract_payload(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Return the split-card fields that define the experiment contract."""
    return {
        str(key): value
        for key, value in payload.items()
        if key not in _STRUCTURAL_SPLIT_DIAGNOSTIC_KEYS
    }


def _coerce_finite_float(*, value: object, key: str, path: str | Path, backend: str) -> None:
    try:
        resolved = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} has invalid {key}={value!r}."
        ) from exc
    if not math.isfinite(resolved):
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} has non-finite {key}={value!r}."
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
            f"Invalid {key}={value!r} in HPO selection{location}{backend_label}."
        ) from exc
    if resolved <= 0:
        location = "" if path is None else f" {path}"
        backend_label = "" if backend is None else f" for backend {backend!r}"
        raise ValueError(
            f"Expected positive {key} in HPO selection{location}{backend_label}, "
            f"got {value!r}."
        )
    return resolved


def _coerce_optional_nonnegative_int(
    *,
    value: object,
    key: str,
) -> int | None:
    if value in (None, ""):
        return None
    try:
        resolved = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a non-negative integer, got {value!r}.") from exc
    if resolved < 0:
        raise ValueError(f"{key} must be non-negative, got {value!r}.")
    return resolved


def _source_tree_sha256(
    payload: Mapping[str, object],
    *,
    source_label: str,
    surface: str,
) -> str:
    """Return the recorded source-tree digest from one HPO metadata payload."""
    source_checkout = payload.get("source_checkout")
    if not isinstance(source_checkout, Mapping):
        raise ValueError(
            f"{surface} cannot replay the selected HPO study because the "
            f"{source_label} metadata is missing source_checkout."
        )
    source_tree_digest = source_checkout.get("source_tree_digest")
    if not isinstance(source_tree_digest, Mapping):
        raise ValueError(
            f"{surface} cannot replay the selected HPO study because the "
            f"{source_label} source_checkout is missing source_tree_digest."
        )
    digest = source_tree_digest.get("sha256")
    if not isinstance(digest, str) or not digest:
        raise ValueError(
            f"{surface} cannot replay the selected HPO study because the "
            f"{source_label} source_tree_digest is missing sha256."
        )
    return digest


def _validate_hpo_source_checkout(
    *,
    selection_row: Mapping[str, object],
    protocol: Mapping[str, object],
    surface: str,
    require_current_source_checkout: bool = True,
) -> None:
    """Fail closed when HPO metadata was produced by a different source tree."""
    protocol_digest = _source_tree_sha256(
        protocol,
        source_label="protocol",
        surface=surface,
    )
    row_digest = _source_tree_sha256(
        selection_row,
        source_label="selection row",
        surface=surface,
    )
    if row_digest != protocol_digest:
        raise ValueError(
            f"{surface} source_checkout disagrees between the selection row and "
            "the protocol payload."
        )
    row_source_checkout = selection_row.get("source_checkout")
    protocol_source_checkout = protocol.get("source_checkout")
    if not isinstance(row_source_checkout, Mapping) or not isinstance(
        protocol_source_checkout,
        Mapping,
    ):
        raise ValueError(
            f"{surface} source_checkout metadata must be object-valued in both "
            "the selection row and the protocol payload."
        )
    if dict(row_source_checkout) != dict(protocol_source_checkout):
        raise ValueError(
            f"{surface} source_checkout disagrees between the selection row and "
            "the protocol payload."
        )
    if not require_current_source_checkout:
        return
    current_checkout = build_source_checkout_provenance()
    current_digest = _source_tree_sha256(
        {"source_checkout": current_checkout},
        source_label="current checkout",
        surface=surface,
    )
    if current_digest != protocol_digest:
        raise ValueError(
            f"{surface} source tree does not match the selected HPO study. "
            f"current={current_digest} hpo={protocol_digest}."
        )


def _normalize_selection_row_mapping(
    selection: object,
    *,
    path: str | Path,
    backend: str,
    source_label: str,
) -> dict[str, object]:
    if not isinstance(selection, Mapping):
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} does not contain one "
            f"best-config mapping at {source_label}."
        )
    return dict(selection)


def load_line_graph_hpo_selection(
    path: str | Path,
    *,
    backend: str,
    require_complete: bool = True,
) -> dict[str, object]:
    """Load one backend-specific best-config mapping from an HPO JSON artifact."""
    return dict(
        load_line_graph_hpo_selection_row(
            path,
            backend=backend,
            require_complete=require_complete,
        )["config"]
    )


def line_graph_hpo_summary_payload_backends(
    payload: object,
    *,
    path: str | Path,
) -> list[str]:
    """Infer the backend list represented by one loaded HPO summary payload."""

    if not isinstance(payload, Mapping):
        raise ValueError(f"HPO summary {path} must contain a JSON object.")
    raw_backends: list[str] = []
    summaries = payload.get("summaries")
    if isinstance(summaries, Mapping):
        raw_backends.extend(str(backend) for backend in summaries)
    backends_payload = payload.get("backends")
    if isinstance(backends_payload, Mapping):
        raw_backends.extend(str(backend) for backend in backends_payload)
    elif isinstance(backends_payload, Sequence) and not isinstance(
        backends_payload,
        (str, bytes),
    ):
        raw_backends.extend(str(backend) for backend in backends_payload)
    backend = payload.get("backend")
    if isinstance(backend, str) and backend.strip():
        raw_backends.append(backend)
    best_config = payload.get("best_config")
    if isinstance(best_config, Mapping):
        best_backend = best_config.get("backend")
        if isinstance(best_backend, str) and best_backend.strip():
            raw_backends.append(best_backend)
    if not raw_backends:
        raise ValueError(
            f"Could not infer a line-graph backend from HPO summary {path}."
        )
    ordered: list[str] = []
    seen: set[str] = set()
    for raw_backend in raw_backends:
        resolved = validate_line_graph_backend(
            raw_backend,
            surface=f"HPO summary {path}",
            allow_disabled=True,
        )
        if resolved in seen:
            continue
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


def line_graph_hpo_summary_backends(path: str | Path) -> list[str]:
    """Infer the backend list represented by one HPO summary artifact."""

    return line_graph_hpo_summary_payload_backends(
        json.loads(Path(path).read_text()),
        path=path,
    )


def load_line_graph_hpo_selection_row(
    path: str | Path,
    *,
    backend: str,
    require_complete: bool = True,
    require_current_source_checkout: bool = True,
) -> dict[str, object]:
    """Load one backend-specific best-config row from an HPO JSON artifact."""
    payload = json.loads(Path(path).read_text())
    selection: dict[str, object]
    summaries = payload.get("summaries")
    backends_payload = payload.get("backends")
    if isinstance(summaries, Mapping) or isinstance(backends_payload, Mapping):
        backend_summary = None
        if isinstance(summaries, Mapping):
            backend_summary = summaries.get(backend)
            if backend_summary is None:
                raise KeyError(f"HPO summary {path} does not contain backend {backend!r}.")
            if not isinstance(backend_summary, Mapping):
                raise ValueError(
                    f"HPO summary {path} for backend {backend!r} does not contain one "
                    "backend summary mapping."
                )
        top_level_selection = (
            backends_payload.get(backend)
            if isinstance(backends_payload, Mapping)
            else None
        )
        summary_best_config = (
            backend_summary.get("best_config")
            if isinstance(backend_summary, Mapping)
            else None
        )
        if summary_best_config is not None:
            selection = _normalize_selection_row_mapping(
                summary_best_config,
                path=path,
                backend=backend,
                source_label="summaries[backend].best_config",
            )
            if top_level_selection is not None:
                top_level_row = _normalize_selection_row_mapping(
                    top_level_selection,
                    path=path,
                    backend=backend,
                    source_label="backends[backend]",
                )
                if top_level_row != selection:
                    raise ValueError(
                        f"HPO summary {path} for backend {backend!r} has stale or inconsistent "
                        "best-config rows between backends[backend] and "
                        "summaries[backend].best_config."
                    )
        elif top_level_selection is not None:
            if isinstance(backend_summary, Mapping):
                raise ValueError(
                    f"HPO summary {path} for backend {backend!r} is missing "
                    "summaries[backend].best_config even though backends[backend] is present. "
                    "Regenerate the maintained root summary before promoting it."
                )
            selection = _normalize_selection_row_mapping(
                top_level_selection,
                path=path,
                backend=backend,
                source_label="backends[backend]",
            )
        else:
            raise ValueError(
                f"HPO summary {path} for backend {backend!r} does not contain one "
                "best-config mapping."
            )
    elif payload.get("best_config") is not None:
        selection = _normalize_selection_row_mapping(
            payload.get("best_config"),
            path=path,
            backend=backend,
            source_label="payload.best_config",
        )
        selection_is_complete = payload.get("selection_is_complete")
        if selection_is_complete is not None and bool(selection_is_complete) != bool(
            selection.get("is_complete")
        ):
            raise ValueError(
                f"HPO summary {path} for backend {backend!r} has inconsistent "
                "selection completeness metadata between payload.selection_is_complete and "
                "payload.best_config.is_complete."
            )
    else:
        selection = _normalize_selection_row_mapping(
            payload,
            path=path,
            backend=backend,
            source_label="payload",
        )

    selected_backend = selection.get("backend")
    if selected_backend not in {None, backend}:
        raise ValueError(
            f"HPO selection {path} is for backend {selected_backend!r}, not {backend!r}."
        )
    if require_complete and selection.get("is_complete") is not True:
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} is not seed-complete."
        )
    if selection.get("selection_metric_contract_ok") is not True:
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} is missing strict "
            "selection-metric contract metadata. Regenerate the maintained HPO "
            "summary before promoting or replaying it."
        )
    for key in ("mean_best_metric", "mean_best_step"):
        value = selection.get(key)
        if value is None:
            continue
        _coerce_finite_float(value=value, key=key, path=path, backend=backend)
    config = selection.get("config")
    if not isinstance(config, Mapping):
        raise ValueError(f"HPO selection {path} does not contain a config mapping.")
    if "log_study_arm_name" in config:
        selected_common_step = selection.get("selected_common_step")
        if (
            type(selected_common_step) is not int
            or selected_common_step <= 0
        ):
            raise ValueError(
                f"Canonical LoG selection {path} requires a positive integer "
                "selected_common_step from grouped CV."
            )
    validate_line_graph_hpo_selection_row_config(
        selection,
        backend=backend,
        path=path,
    )
    validate_line_graph_hpo_selection_metadata(
        selection,
        surface=f"HPO selection {path} for backend {backend!r}",
        require_complete=require_complete,
        require_current_source_checkout=require_current_source_checkout,
    )
    return dict(selection)


def validate_line_graph_hpo_selection_row_config(
    selection_row: Mapping[str, object],
    *,
    backend: str,
    path: str | Path,
) -> None:
    """Revalidate one HPO summary row against the current backend grid."""
    if selection_row.get("config_idx") in {None, ""}:
        return
    try:
        config_idx = int(selection_row["config_idx"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} has invalid "
            f"config_idx={selection_row.get('config_idx')!r}."
        ) from exc
    protocol = selection_row.get("protocol")
    search_profile = (
        str(protocol.get("search_profile", "full"))
        if isinstance(protocol, Mapping)
        else "full"
    )
    modular_selection = resolve_line_graph_hpo_modular_selection(selection_row)
    observed_config = selection_row.get("config")
    if not isinstance(observed_config, Mapping):
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} does not contain a config mapping."
        )
    log_study_arm_name = observed_config.get("log_study_arm_name")
    if log_study_arm_name is None:
        # The canonical LoG branch below rejects an out-of-range index with a
        # ValueError, and this is a public aggregation surface, so the generic
        # branch must not let the getter's IndexError escape to a caller that
        # cannot tell the two rejections apart.
        try:
            expected_config = dict(
                get_line_graph_hpo_config(
                    backend,
                    config_idx,
                    search_profile=search_profile,
                    modular_selection=modular_selection,
                )
            )
        except IndexError as exc:
            raise ValueError(
                f"HPO selection {path} for backend {backend!r} names "
                f"config_idx={config_idx}, which is out of range for the current "
                f"{search_profile!r} grid: {exc}"
            ) from exc
    else:
        arm = LINE_GRAPH_LOG_STUDY_MANIFEST.arm(str(log_study_arm_name))
        if (
            backend != arm.grid
            or modular_selection != arm.modular_selection
            or search_profile != "full"
        ):
            raise ValueError(
                "Canonical LoG selection arm, backend, full profile, and modular "
                "selection disagree."
            )
        configs = enumerate_line_graph_log_hpo_configs(arm.name)
        if config_idx < 0 or config_idx >= len(configs):
            raise ValueError(
                f"Canonical LoG selection config_idx={config_idx} is out of range."
            )
        expected_config = dict(configs[config_idx])
    alignment_input_dim = resolve_line_graph_hpo_alignment_input_dim(selection_row)
    if alignment_input_dim is not None:
        if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
            raise ValueError(
                f"HPO selection {path} for backend {backend!r} carries "
                "alignment_input_dim for a non-feature-attention selection."
            )
        expected_config["alignment_input_dim"] = alignment_input_dim
    if dict(observed_config) != expected_config:
        raise ValueError(
            f"HPO selection {path} for backend {backend!r} no longer matches "
            f"config_idx={config_idx} in the current {search_profile!r} grid. "
            "Regenerate the maintained HPO summary before promoting or replaying it."
        )


def resolve_line_graph_hpo_max_steps(
    selection_row: Mapping[str, object] | None,
    *,
    default_max_steps: int,
) -> int:
    """Resolve the promoted train schedule from one HPO selection row."""
    resolved_default_max_steps = int(default_max_steps)
    if selection_row is None:
        return resolved_default_max_steps
    selected_common_step = selection_row.get("selected_common_step")
    config = selection_row.get("config")
    is_log_study = isinstance(config, Mapping) and "log_study_arm_name" in config
    if is_log_study and selected_common_step is not None:
        if type(selected_common_step) is not int or selected_common_step <= 0:
            raise ValueError("selected_common_step must be a positive integer.")
        return selected_common_step
    if is_log_study:
        raise ValueError(
            "Canonical LoG promotion requires selected_common_step and never "
            "derives duration by rounding mean_best_step."
        )
    if selection_row.get("mean_best_step") is None:
        return resolved_default_max_steps
    best_step = selection_row.get("mean_best_step")
    _coerce_finite_float(
        value=best_step,
        key="mean_best_step",
        path="<selection_row>",
        backend=str(selection_row.get("backend", "")),
    )
    return max(1, int(round(float(best_step))))


def resolve_line_graph_hpo_protocol(
    selection_row: Mapping[str, object] | None,
) -> dict[str, object]:
    """Return the strict grouped-CV protocol payload from one HPO selection row."""
    if selection_row is None:
        raise ValueError(
            "Expected one HPO selection row with grouped-CV protocol metadata."
        )
    protocol = selection_row.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError(
            "HPO selection is missing protocol metadata. "
            "Regenerate the maintained HPO summary before promoting or replaying it."
        )
    return dict(protocol)


def resolve_line_graph_hpo_modular_selection(
    selection_row: Mapping[str, object] | None,
) -> ModularPipelineSelection:
    """Resolve the maintained modular selection carried by one HPO selection row."""
    if selection_row is None:
        return default_modular_pipeline_selection()
    candidates: list[ModularPipelineSelection] = []
    top_level = parse_persisted_modular_pipeline_selection(
        selection_row.get("modular_selection"),
        field_name="selection row modular_selection",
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
            tuple(sorted(candidate.to_dict().items()))
            for candidate in candidates
        }
        if len(distinct) != 1:
            raise ValueError(
                "HPO selection carries conflicting modular_selection values between "
                "the selection row and the protocol payload."
            )
        return candidates[0]
    raise ValueError(
        "HPO selection is missing modular_selection metadata. "
        "Regenerate the maintained HPO summary before promoting or replaying it."
    )


def _parse_persisted_hpo_modular_selection(
    payload: object,
    *,
    surface: str,
    location: str,
) -> ModularPipelineSelection:
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"{surface} {location} metadata is missing modular_selection."
        )
    try:
        selection = parse_persisted_modular_pipeline_selection(
            payload,
            field_name=f"{location} modular_selection",
        )
    except ValueError as exc:
        raise ValueError(
            f"{surface} {exc}"
        ) from exc
    if selection is None:
        raise ValueError(
            f"{surface} {location} metadata is missing modular_selection."
        )
    return selection


SVD_RANK_SEMANTICS_TOP_K = "top_k"
SVD_RANK_SEMANTICS_SVD_RANK_K = "svd_rank_k"
SVD_RANK_SEMANTICS_RANK_AGNOSTIC = "rank_agnostic"
SVD_RANK_SEMANTICS_NONE = "none"
SVD_RANK_SEMANTICS_CHOICES = (
    SVD_RANK_SEMANTICS_TOP_K,
    SVD_RANK_SEMANTICS_SVD_RANK_K,
    SVD_RANK_SEMANTICS_RANK_AGNOSTIC,
    SVD_RANK_SEMANTICS_NONE,
)
# The two semantics that fix a concrete retained rank and therefore carry a
# positive-integer ``svd_rank_value``; the others carry ``None``.
_SVD_RANK_SEMANTICS_WITH_VALUE = frozenset(
    {SVD_RANK_SEMANTICS_TOP_K, SVD_RANK_SEMANTICS_SVD_RANK_K}
)
# The backend-config entry that holds each fixed-rank value.
_SVD_RANK_SEMANTICS_BACKEND_CONFIG_KEY = {
    SVD_RANK_SEMANTICS_TOP_K: "top_k",
    SVD_RANK_SEMANTICS_SVD_RANK_K: "svd_rank_k",
}


def resolve_svd_rank_semantics(modular_selection: ModularPipelineSelection) -> str:
    """Return the path-aware SVD retained-rank semantics for one modular selection.

    The value classifies whether the selected feature-alignment module fixes (or
    declines to fix) the retained SVD rank of the positional-encoding features, so
    an aggregated HPO row records an auditable rank identity.

    Two of the four declared semantics are reachable here:

    - ``"top_k"``: the dense top-k alignment fixes the retained rank to the swept
      ``top_k`` (its dense feature width is ``4 * top_k``).
    - ``"none"``: every other supported path carries no SVD rank.

    ``"svd_rank_k"`` and ``"rank_agnostic"`` name encoders this code does not
    build. Their constants stay declared so that a persisted rank identity
    carrying either token parses and is rejected by name.
    """
    if modular_selection is None:
        raise ValueError(
            "Cannot resolve SVD rank semantics without a modular selection."
        )
    feature_alignment = str(modular_selection.feature_alignment)
    if feature_alignment == FEATURE_ALIGNMENT_TOP_K:
        return SVD_RANK_SEMANTICS_TOP_K
    return SVD_RANK_SEMANTICS_NONE


def resolve_svd_rank_identity(
    modular_selection: ModularPipelineSelection,
    backend_config: Mapping[str, object],
) -> tuple[str, int | None]:
    """Return the ``(semantics, value)`` SVD retained-rank identity for one row.

    ``value`` is the concrete retained rank for the two fixed-rank semantics and
    ``None`` for the rank-agnostic and no-SVD semantics:

    - ``"top_k"`` -> ``int(backend_config["top_k"])``.
    - ``"svd_rank_k"`` -> ``int(backend_config["svd_rank_k"])`` (the global-max
      retained rank ``G`` baked into the SPE feature-attention backend config).
    - ``"rank_agnostic"`` / ``"none"`` -> ``None`` (no fixed rank is read).

    The fixed-rank value is read fail-closed: a missing, non-integer, or
    non-positive backend-config entry raises rather than silently attributing an
    unknown rank.
    """
    semantics = resolve_svd_rank_semantics(modular_selection)
    if semantics not in _SVD_RANK_SEMANTICS_WITH_VALUE:
        return semantics, None
    key = _SVD_RANK_SEMANTICS_BACKEND_CONFIG_KEY[semantics]
    return semantics, _require_positive_backend_config_int(
        backend_config, key=key, semantics=semantics
    )


def _require_positive_backend_config_int(
    backend_config: Mapping[str, object],
    *,
    key: str,
    semantics: str,
) -> int:
    if not isinstance(backend_config, Mapping):
        raise ValueError(
            f"SVD rank semantics {semantics!r} requires a backend_config mapping "
            f"carrying a positive integer {key!r}."
        )
    value = backend_config.get(key)
    if value in (None, "", 0, "0"):
        raise ValueError(
            f"SVD rank semantics {semantics!r} requires a positive integer "
            f"backend_config[{key!r}], got {value!r}."
        )
    try:
        resolved = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"SVD rank semantics {semantics!r} requires an integer "
            f"backend_config[{key!r}], got {value!r}."
        ) from exc
    if resolved <= 0:
        raise ValueError(
            f"SVD rank semantics {semantics!r} requires a positive "
            f"backend_config[{key!r}], got {resolved!r}."
        )
    return resolved


def validate_line_graph_hpo_selection_metadata(
    selection_row: Mapping[str, object] | None,
    *,
    surface: str,
    require_complete: bool = True,
    require_current_source_checkout: bool = True,
) -> None:
    """Validate the strict maintained HPO metadata that can be replayed safely."""
    if selection_row is None:
        raise ValueError(
            f"{surface} requires one HPO selection row with maintained protocol metadata."
        )
    if require_complete and selection_row.get("is_complete") is not True:
        raise ValueError(
            f"{surface} requires a seed-complete maintained HPO selection."
        )
    if selection_row.get("selection_metric_contract_ok") is not True:
        raise ValueError(
            f"{surface} requires strict selection-metric contract metadata."
        )
    protocol = resolve_line_graph_hpo_protocol(selection_row)
    require_grouped_structural_hpo_protocol(
        protocol,
        surface=f"{surface} grouped-CV protocol metadata",
    )

    row_selection = _parse_persisted_hpo_modular_selection(
        selection_row.get("modular_selection"),
        surface=surface,
        location="selection row",
    )
    require_line_graph_hpo_modular_selection(
        row_selection,
    )
    protocol_selection = _parse_persisted_hpo_modular_selection(
        protocol.get("modular_selection"),
        surface=surface,
        location="protocol",
    )
    require_line_graph_hpo_modular_selection(
        protocol_selection,
    )
    if protocol_selection.to_dict() != row_selection.to_dict():
        raise ValueError(
            f"{surface} modular_selection disagrees between row and protocol. "
            f"row={row_selection.to_dict()} protocol={protocol_selection.to_dict()}."
        )
    endpoint_pooling = protocol.get("endpoint_pooling")
    endpoint_combiner = protocol.get("endpoint_combiner")
    for key, value in (
        ("endpoint_pooling", endpoint_pooling),
        ("endpoint_combiner", endpoint_combiner),
    ):
        if key in protocol and (type(value) is not str or not value.strip()):
            raise ValueError(
                f"{surface} protocol metadata requires literal non-empty {key}."
            )
    try:
        expected_component_edge_pipeline_contract = (
            current_component_edge_pipeline_contract(
                row_selection,
                endpoint_pooling=endpoint_pooling,
                endpoint_combiner=endpoint_combiner,
            )
        )
    except ValueError as exc:
        raise ValueError(
            f"{surface} protocol component-edge settings are invalid for its "
            "modular_selection."
        ) from exc
    observed_component_edge_pipeline_contract = selection_row.get(
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD
    )
    if not isinstance(observed_component_edge_pipeline_contract, Mapping):
        raise ValueError(
            f"{surface} selection row metadata is missing "
            f"{COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD}."
        )
    if (
        dict(observed_component_edge_pipeline_contract)
        != expected_component_edge_pipeline_contract
        or not component_edge_pipeline_contract_matches_expected(
            selection_row,
            modular_selection=row_selection,
            endpoint_pooling=endpoint_pooling,
            endpoint_combiner=endpoint_combiner,
        )
    ):
        raise ValueError(
            f"{surface} selection row {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD} "
            "does not exactly match its grouped-CV protocol and modular_selection."
        )
    expected_graph_connectivity = normalize_graph_connectivity(
        row_selection.graph_connectivity
    )
    observed_alignment_input_dim = resolve_line_graph_hpo_alignment_input_dim(
        selection_row
    )
    if (
        observed_alignment_input_dim is not None
        and not feature_alignment_uses_feature_attention(row_selection.feature_alignment)
    ):
        raise ValueError(
            f"{surface} carries alignment_input_dim for a non-feature-attention selection."
        )
    if "svd_processing" not in selection_row:
        raise ValueError(
            f"{surface} selection row metadata is missing svd_processing."
        )
    reject_persisted_svd_processing(
        selection_row.get("svd_processing"),
        field_name=f"{surface} selection row svd_processing",
    )
    if "svd_processing" not in protocol:
        raise ValueError(f"{surface} protocol metadata is missing svd_processing.")
    reject_persisted_svd_processing(
        protocol.get("svd_processing"),
        field_name=f"{surface} protocol svd_processing",
    )
    if "graph_connectivity" not in selection_row:
        raise ValueError(
            f"{surface} selection row metadata is missing graph_connectivity."
        )
    row_graph_connectivity = parse_persisted_graph_connectivity(
        selection_row.get("graph_connectivity"),
        field_name="selection row graph_connectivity",
    )
    if "is_graph_agnostic_control" not in selection_row:
        raise ValueError(
            f"{surface} selection row metadata is missing is_graph_agnostic_control."
        )
    if row_graph_connectivity != expected_graph_connectivity:
        raise ValueError(
            f"{surface} graph_connectivity disagrees between row field and "
            "row modular_selection. "
            f"row={row_graph_connectivity!r} selection={expected_graph_connectivity!r}."
        )
    parse_persisted_graph_agnostic_flag(
        selection_row.get("is_graph_agnostic_control"),
        graph_connectivity=expected_graph_connectivity,
        field_name="selection row is_graph_agnostic_control",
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
            f"{surface} graph_connectivity disagrees between row and protocol. "
            f"row={expected_graph_connectivity!r} protocol={observed_graph_connectivity!r}."
        )
    parse_persisted_graph_agnostic_flag(
        protocol.get("is_graph_agnostic_control"),
        graph_connectivity=expected_graph_connectivity,
    )
    _validate_hpo_source_checkout(
        selection_row=selection_row,
        protocol=protocol,
        surface=surface,
        require_current_source_checkout=require_current_source_checkout,
    )

    observed_support_limit = _coerce_optional_positive_int(
        value=protocol.get("support_example_limit"),
        key="support_example_limit",
    )
    if observed_support_limit is None:
        raise ValueError(
            f"{surface} protocol metadata is missing support_example_limit."
        )
    if observed_support_limit != LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT:
        raise ValueError(
            f"{surface} protocol support_example_limit is not maintained. "
            f"expected={LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT!r} "
            f"observed={observed_support_limit!r}."
        )
    row_support_limit = _coerce_optional_positive_int(
        value=selection_row.get("support_example_limit"),
        key="support_example_limit",
    )
    if "support_example_limit" in selection_row and row_support_limit != observed_support_limit:
        raise ValueError(
            f"{surface} support_example_limit disagrees between row and protocol."
        )
    observed_validation_count = _coerce_optional_positive_int(
        value=protocol.get("validation_example_count"),
        key="validation_example_count",
    )
    if observed_validation_count is None:
        raise ValueError(
            f"{surface} protocol metadata is missing validation_example_count."
        )
    if observed_validation_count != INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT:
        raise ValueError(
            f"{surface} protocol validation_example_count is not maintained. "
            f"expected={INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT!r} "
            f"observed={observed_validation_count!r}."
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
            f"{surface} validation_example_count disagrees between row and protocol."
        )
    if protocol.get("train_support_scope") != "support_example_limit":
        raise ValueError(
            f"{surface} protocol must record train_support_scope='support_example_limit'."
        )
    if protocol.get("validation_support_scope") != "sampled_eval":
        raise ValueError(
            f"{surface} protocol must record validation_support_scope='sampled_eval'."
        )

    if feature_alignment_uses_feature_attention(row_selection.feature_alignment):
        if (
            protocol.get("feature_attention_contract")
            != FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        ):
            raise ValueError(
                f"{surface} protocol metadata is missing the maintained feature-attention contract."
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
    else:
        for key in (
            "feature_attention_contract",
            "feature_attention_max_batch_size",
            "feature_attention_role_dim",
            "feature_attention_num_layers",
            "feature_attention_num_heads",
        ):
            if protocol.get(key) not in {None, "", 0, "0"}:
                raise ValueError(
                    f"{surface} protocol carries feature-attention metadata for a non-feature-attention selection."
                )

    # Path-aware SVD retained-rank attribution. Checked last so that rows failing
    # an earlier required-field contract still fail on that earlier contract.
    expected_svd_rank_semantics = resolve_svd_rank_semantics(row_selection)
    if "svd_rank_semantics" not in selection_row:
        raise ValueError(
            f"{surface} selection row metadata is missing svd_rank_semantics."
        )
    row_svd_rank_semantics = selection_row.get("svd_rank_semantics")
    if row_svd_rank_semantics != expected_svd_rank_semantics:
        raise ValueError(
            f"{surface} svd_rank_semantics disagrees with the row modular_selection. "
            f"row={row_svd_rank_semantics!r} expected={expected_svd_rank_semantics!r}."
        )
    if "svd_rank_value" not in selection_row:
        raise ValueError(
            f"{surface} selection row metadata is missing svd_rank_value; the "
            "field must be present explicitly (null for the rank-agnostic and "
            "no-SVD semantics)."
        )
    row_svd_rank_value = _coerce_optional_positive_int(
        value=selection_row.get("svd_rank_value"),
        key="svd_rank_value",
    )
    if expected_svd_rank_semantics in _SVD_RANK_SEMANTICS_WITH_VALUE:
        if row_svd_rank_value is None:
            raise ValueError(
                f"{surface} svd_rank_value must be a positive integer for "
                f"svd_rank_semantics={expected_svd_rank_semantics!r}."
            )
    elif row_svd_rank_value is not None:
        raise ValueError(
            f"{surface} svd_rank_value must be null for "
            f"svd_rank_semantics={expected_svd_rank_semantics!r}."
        )
    if expected_svd_rank_semantics == SVD_RANK_SEMANTICS_TOP_K:
        # The canonical enumerated config is the ground truth of the dense
        # retained rank, so the recorded value must equal the config's top_k.
        row_config = selection_row.get("config")
        config_top_k = (
            row_config.get("top_k") if isinstance(row_config, Mapping) else None
        )
        try:
            config_top_k_value = int(config_top_k)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            config_top_k_value = None
        if config_top_k_value is None:
            raise ValueError(
                f"{surface} selection row config is missing the integer top_k "
                "required to verify the recorded svd_rank_value."
            )
        if config_top_k_value != row_svd_rank_value:
            raise ValueError(
                f"{surface} svd_rank_value={row_svd_rank_value} disagrees with "
                f"the canonical config top_k={config_top_k_value}."
            )


def line_graph_hpo_selection_has_strict_metadata(
    selection_row: Mapping[str, object] | None,
    *,
    surface: str,
    require_complete: bool = True,
    require_current_source_checkout: bool = True,
) -> bool:
    """Return whether one HPO row carries the strict maintained replay metadata."""
    try:
        validate_line_graph_hpo_selection_metadata(
            selection_row,
            surface=surface,
            require_complete=require_complete,
            require_current_source_checkout=require_current_source_checkout,
        )
    except (TypeError, ValueError):
        return False
    return True


def line_graph_runtime_contract_fields(
    *,
    modular_selection: ModularPipelineSelection,
    alignment_input_dim: int | None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
) -> dict[str, object]:
    """Serialize the exact runtime modular contract for persisted train or compare metadata."""
    resolved_alignment_input_dim = _coerce_optional_positive_int(
        value=alignment_input_dim,
        key="alignment_input_dim",
    )
    if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
        if resolved_alignment_input_dim is not None:
            raise ValueError(
                "alignment_input_dim is only valid for feature-attention selections."
            )
        resolved_alignment_input_dim = None
    elif resolved_alignment_input_dim is None:
        raise ValueError(
            "Feature-attention runtime contracts require a positive alignment_input_dim."
        )
    resolved_feature_attention_num_layers = (
        None
        if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        else (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            if feature_attention_num_layers is None
            else int(feature_attention_num_layers)
        )
    )
    resolved_feature_attention_role_dim = (
        None
        if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        else (
            LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
            if feature_attention_role_dim is None
            else int(feature_attention_role_dim)
        )
    )
    resolved_feature_attention_num_heads = (
        None
        if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        else (
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            if feature_attention_num_heads is None
            else int(feature_attention_num_heads)
        )
    )
    resolved_feature_attention_contract = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        if feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        else None
    )
    return {
        "feature_creation": str(modular_selection.feature_creation),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "feature_alignment": str(modular_selection.feature_alignment),
        "graph_transformation": str(modular_selection.graph_transformation),
        "graph_learning": str(modular_selection.graph_learning),
        "graph_connectivity": normalize_graph_connectivity(
            modular_selection.graph_connectivity
        ),
        "is_graph_agnostic_control": is_graph_agnostic_connectivity(
            modular_selection.graph_connectivity
        ),
        "alignment_input_dim": (
            None
            if resolved_alignment_input_dim is None
            else int(resolved_alignment_input_dim)
        ),
        "feature_attention_contract": resolved_feature_attention_contract,
        "feature_attention_role_dim": resolved_feature_attention_role_dim,
        "feature_attention_num_layers": resolved_feature_attention_num_layers,
        "feature_attention_num_heads": resolved_feature_attention_num_heads,
        "modular_selection": modular_selection.to_dict(),
    }


def resolve_line_graph_hpo_alignment_input_dim(
    selection_row: Mapping[str, object] | None,
) -> int | None:
    """Resolve one strict alignment_input_dim from an HPO selection row."""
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
            "HPO selection carries conflicting alignment_input_dim values: "
            f"{distinct}."
        )
    return distinct[0]


def resolve_line_graph_hpo_feature_attention_role_dim(
    selection_row: Mapping[str, object] | None,
) -> int | None:
    """Resolve one strict feature_attention_role_dim from an HPO selection row."""
    if selection_row is None:
        return None
    modular_selection = resolve_line_graph_hpo_modular_selection(selection_row)
    if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
        return None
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
            value=candidate,
            key="feature_attention_role_dim",
        )
        if resolved is not None:
            candidates.append(resolved)
    if not candidates:
        raise ValueError(
            "HPO selection is missing feature_attention_role_dim. "
            "Regenerate the maintained HPO summary before promotion or replay."
        )
    distinct = sorted(set(candidates))
    if len(distinct) != 1:
        raise ValueError(
            "HPO selection carries conflicting feature_attention_role_dim values: "
            f"{distinct}."
        )
    return distinct[0]


def resolve_line_graph_hpo_support_example_limit(
    *,
    selection_row: Mapping[str, object] | None,
    cli_support_example_limit: int | None,
    surface: str,
) -> int | None:
    """Resolve the optional support-example limit from CLI and HPO metadata."""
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
                "HPO selection carries conflicting support_example_limit values: "
                f"{distinct}."
            )
        hpo_limit = distinct[0]
    if cli_limit is not None and cli_limit != hpo_limit:
        raise ValueError(
            f"{surface} support_example_limit does not match the selected HPO study. "
            f"cli={cli_limit} hpo={hpo_limit}."
        )
    return hpo_limit if hpo_limit is not None else cli_limit


def resolve_line_graph_hpo_feature_attention_max_batch_size(
    *,
    selection_row: Mapping[str, object] | None,
    cli_feature_attention_max_batch_size: int | None,
    surface: str,
) -> int | None:
    """Resolve the optional feature-attention independent-item batch size."""
    cli_batch_size = _coerce_optional_positive_int(
        value=cli_feature_attention_max_batch_size,
        key="feature_attention_max_batch_size",
    )
    if selection_row is None:
        return cli_batch_size
    candidates: list[int] = []
    protocol = selection_row.get("protocol")
    selection = resolve_line_graph_hpo_modular_selection(selection_row)
    if (
        selection is not None
        and not feature_alignment_uses_feature_attention(selection.feature_alignment)
    ):
        polluted_values: list[int] = []
        for candidate in (
            selection_row.get("feature_attention_max_batch_size"),
            protocol.get("feature_attention_max_batch_size")
            if isinstance(protocol, Mapping)
            else None,
        ):
            resolved = _coerce_optional_positive_int(
                value=candidate,
                key="feature_attention_max_batch_size",
            )
            if resolved is not None:
                polluted_values.append(resolved)
        if cli_batch_size is not None or polluted_values:
            raise ValueError(
                f"{surface} feature_attention_max_batch_size is only valid for "
                "feature-attention HPO studies."
            )
        return None
    for candidate in (
        selection_row.get("feature_attention_max_batch_size"),
        protocol.get("feature_attention_max_batch_size")
        if isinstance(protocol, Mapping)
        else None,
    ):
        resolved = _coerce_optional_positive_int(
            value=candidate,
            key="feature_attention_max_batch_size",
        )
        if resolved is not None:
            candidates.append(resolved)
    hpo_batch_size: int | None = None
    if candidates:
        distinct = sorted(set(candidates))
        if len(distinct) != 1:
            raise ValueError(
                "HPO selection carries conflicting feature_attention_max_batch_size values: "
                f"{distinct}."
            )
        hpo_batch_size = distinct[0]
    if cli_batch_size is not None and cli_batch_size != hpo_batch_size:
        raise ValueError(
            f"{surface} feature_attention_max_batch_size does not match the selected "
            f"HPO study. cli={cli_batch_size} hpo={hpo_batch_size}."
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
    if (
        selection is not None
        and not feature_alignment_uses_feature_attention(selection.feature_alignment)
    ):
        if cli_resolved is not None or candidates:
            raise ValueError(
                f"{surface} {key} is only valid for feature-attention HPO studies."
            )
        return None
    hpo_value: int | None = None
    if candidates:
        distinct = sorted(set(candidates))
        if len(distinct) != 1:
            raise ValueError(
                f"HPO selection carries conflicting {key} values: {distinct}."
            )
        hpo_value = distinct[0]
    if cli_resolved is not None and cli_resolved != hpo_value:
        raise ValueError(
            f"{surface} {key} does not match the selected HPO study. "
            f"cli={cli_resolved} hpo={hpo_value}."
        )
    return hpo_value if hpo_value is not None else cli_resolved


def resolve_line_graph_hpo_feature_attention_aligner_hparams(
    *,
    selection_row: Mapping[str, object] | None,
    cli_feature_attention_num_layers: int | None,
    cli_feature_attention_num_heads: int | None,
    surface: str,
) -> tuple[int | None, int | None]:
    """Resolve strict TabPFN-backed feature-attention aligner hyperparameters."""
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
        return num_layers, num_heads
    selection = resolve_line_graph_hpo_modular_selection(selection_row)
    if (
        selection is not None
        and feature_alignment_uses_feature_attention(selection.feature_alignment)
        and (num_layers is None or num_heads is None)
    ):
        raise ValueError(
            f"{surface} cannot replay the selected feature-attention HPO study because "
            "the summary is missing explicit feature_attention_num_layers or "
            "feature_attention_num_heads."
        )
    return num_layers, num_heads


def _resolve_hpo_inventory(
    *,
    selection_row: Mapping[str, object],
    protocol: Mapping[str, object],
    key: str,
    surface: str,
    label: str,
) -> list[str]:
    """Resolve one strict inventory list from the HPO row and protocol payloads."""
    candidates: list[list[str]] = []
    for source_label, payload in (
        ("protocol", protocol.get(key)),
        ("selection row", selection_row.get(key)),
    ):
        if payload is None:
            continue
        if not isinstance(payload, list):
            raise ValueError(
                f"{surface} cannot replay the selected HPO study because the "
                f"{source_label} {key} field is not a list."
            )
        candidates.append([str(item) for item in payload])
    if not candidates:
        raise ValueError(
            f"{surface} cannot replay the selected HPO study because the summary is missing "
            f"{key} in its protocol payload or selection row."
        )
    distinct = {tuple(candidate) for candidate in candidates}
    if len(distinct) != 1:
        raise ValueError(
            f"{surface} cannot replay the selected HPO study because the recorded {label} "
            "inventory disagrees between the protocol payload and the selection row."
        )
    return candidates[0]


def _runtime_feature_identity_matches_parent_data_contract(
    observed: Mapping[str, object],
    expected: Mapping[str, object],
) -> bool:
    """Compare runtime identities while ignoring checkout- and job-local fields."""
    observed_payload = dict(observed)
    expected_payload = dict(expected)
    for payload in (observed_payload, expected_payload):
        payload.pop("data_root", None)
        payload.pop("runtime_code_hashes", None)
        payload.pop("combined_sha256", None)
    return observed_payload == expected_payload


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
    feature_source_identity: Mapping[str, object] | None = None,
    structural_split_spec_path: str | Path | None = None,
    structural_split_spec_payload: Mapping[str, object] | None = None,
    full_case_bank_ids: Sequence[str] | None = None,
    held_out_case_ids: Sequence[str] | None = None,
    require_current_source_checkout: bool = True,
) -> None:
    """Fail closed when a runtime surface drifts from the recorded HPO study contract."""
    if selection_row is None:
        return
    protocol = resolve_line_graph_hpo_protocol(selection_row)
    require_grouped_structural_hpo_protocol(
        protocol,
        surface=f"{surface} grouped-CV protocol metadata",
    )

    resolved_feature_source = normalize_feature_source(feature_source)
    observed_feature_source = normalize_feature_source(
        str(protocol.get("feature_source", FEATURE_SOURCE_FEATURE_BANK))
    )
    if observed_feature_source != resolved_feature_source:
        raise ValueError(
            f"{surface} feature_source does not match the selected HPO study. "
            f"cli={resolved_feature_source} hpo={observed_feature_source}."
        )

    row_selection = resolve_line_graph_hpo_modular_selection(selection_row)
    protocol_selection = _parse_persisted_hpo_modular_selection(
        protocol.get("modular_selection"),
        surface=surface,
        location="protocol",
    )
    if protocol_selection.to_dict() != row_selection.to_dict():
        raise ValueError(
            f"{surface} modular_selection does not match the selected HPO study. "
            f"row={row_selection.to_dict()} protocol={protocol_selection.to_dict()}."
        )
    _validate_hpo_source_checkout(
        selection_row=selection_row,
        protocol=protocol,
        surface=surface,
        require_current_source_checkout=require_current_source_checkout,
    )
    observed_feature_bank_root = str(protocol.get("feature_bank_root", ""))
    if resolved_feature_source == FEATURE_SOURCE_FEATURE_BANK:
        expected_feature_bank_root = str(Path(feature_bank_root))
        if observed_feature_bank_root != expected_feature_bank_root:
            raise ValueError(
                f"{surface} feature_bank_root does not match the selected HPO study. "
                f"cli={expected_feature_bank_root} hpo={observed_feature_bank_root}."
            )
    elif observed_feature_bank_root not in {"", "."}:
        raise ValueError(
            f"{surface} runtime HPO study must not be tied to a feature_bank_root; "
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
            f"{surface} selected HPO study records train_support_scope="
            "'support_example_limit' but is missing support_example_limit. "
            "Regenerate the maintained HPO summary before promotion or replay."
        )
    if observed_support_limit != expected_support_limit:
        raise ValueError(
            f"{surface} support_example_limit does not match the selected HPO study. "
            f"cli={expected_support_limit} hpo={observed_support_limit}."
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
        and observed_feature_attention_batch_size != expected_feature_attention_batch_size
    ):
        raise ValueError(
            f"{surface} feature_attention_max_batch_size does not match the selected HPO study. "
            f"cli={expected_feature_attention_batch_size} "
            f"hpo={observed_feature_attention_batch_size}."
        )
    expected_feature_attention_contract = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        if feature_alignment_uses_feature_attention(protocol_selection.feature_alignment)
        else None
    )
    observed_feature_attention_contract = protocol.get("feature_attention_contract")
    if observed_feature_attention_contract != expected_feature_attention_contract:
        raise ValueError(
            f"{surface} feature_attention_contract does not match the selected HPO study. "
            f"expected={expected_feature_attention_contract!r} "
            f"hpo={observed_feature_attention_contract!r}."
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
            f"{surface} feature_attention_role_dim is required for feature-attention "
            "HPO study replay."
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
    if (
        feature_alignment_uses_feature_attention(protocol_selection.feature_alignment)
    ):
        if observed_feature_attention_role_dim != expected_feature_attention_role_dim:
            raise ValueError(
                f"{surface} feature_attention_role_dim does not match the selected "
                f"HPO study. cli={expected_feature_attention_role_dim} "
                f"hpo={observed_feature_attention_role_dim}."
            )
        if observed_feature_attention_num_layers != expected_feature_attention_num_layers:
            raise ValueError(
                f"{surface} feature_attention_num_layers does not match the selected "
                f"HPO study. cli={expected_feature_attention_num_layers} "
                f"hpo={observed_feature_attention_num_layers}."
            )
        if observed_feature_attention_num_heads != expected_feature_attention_num_heads:
            raise ValueError(
                f"{surface} feature_attention_num_heads does not match the selected "
                f"HPO study. cli={expected_feature_attention_num_heads} "
                f"hpo={observed_feature_attention_num_heads}."
            )
    observed_feature_bank_identity = protocol.get("feature_bank_identity")
    if not isinstance(observed_feature_bank_identity, Mapping):
        raise ValueError(
            f"{surface} cannot replay the selected HPO study because the summary is missing "
            "feature_bank_identity in its protocol payload."
        )
    expected_case_ids = [str(case_id) for case_id in case_ids]
    observed_case_ids = _resolve_hpo_inventory(
        selection_row=selection_row,
        protocol=protocol,
        key="case_ids",
        surface=surface,
        label="train/CV",
    )
    if [str(case_id) for case_id in observed_case_ids] != expected_case_ids:
        raise ValueError(
            f"{surface} case bank does not match the selected HPO study. "
            f"cli={expected_case_ids} hpo={observed_case_ids}."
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
        label="full-bank",
    )
    if observed_full_case_bank_ids != expected_full_case_bank_ids:
        raise ValueError(
            f"{surface} full-bank inventory does not match the selected HPO study. "
            f"cli={expected_full_case_bank_ids} hpo={observed_full_case_bank_ids}."
        )
    expected_feature_bank_identity = (
        dict(feature_source_identity)
        if feature_source_identity is not None
        else (
            build_runtime_interpbench_content_identity(
                case_ids=expected_case_ids,
                train_support_size=expected_support_limit,
                validation_example_count=protocol.get("validation_example_count"),
            )
            if resolved_feature_source == FEATURE_SOURCE_RUNTIME
            else build_feature_bank_content_identity(
                FeatureBankLayout(Path(feature_bank_root)),
                benchmark="interpbench",
                case_ids=expected_case_ids,
            )
        )
    )
    if dict(observed_feature_bank_identity) != expected_feature_bank_identity:
        if not (
            not require_current_source_checkout
            and resolved_feature_source == FEATURE_SOURCE_RUNTIME
            and _runtime_feature_identity_matches_parent_data_contract(
                observed_feature_bank_identity,
                expected_feature_bank_identity,
            )
        ):
            raise ValueError(
                f"{surface} feature-bank content identity does not match the selected HPO study. "
                "Regenerate the maintained study or replay it against the original cached bank."
            )
    resolved_split_path = (
        Path(structural_split_spec_path)
        if structural_split_spec_path is not None
        else default_structural_split_spec_path()
    )
    observed_split_payload = protocol.get("structural_split_spec_payload")
    if not isinstance(observed_split_payload, Mapping):
        raise ValueError(
            f"{surface} cannot replay the selected HPO study because the summary is missing "
            "structural_split_spec_payload in its protocol payload."
        )
    expected_split_payload = (
        dict(structural_split_spec_payload)
        if structural_split_spec_payload is not None
        else load_structural_split_spec(resolved_split_path)
    )
    if _structural_split_contract_payload(
        observed_split_payload
    ) != _structural_split_contract_payload(expected_split_payload):
        raise ValueError(
            f"{surface} split card contract payload does not match the selected HPO study. "
            "Regenerate the maintained study or replay it against the original split card."
        )
    if held_out_case_ids is not None:
        expected_held_out_case_ids = [str(case_id) for case_id in held_out_case_ids]
        observed_test_case_ids = _resolve_hpo_inventory(
            selection_row=selection_row,
            protocol=protocol,
            key="test_case_ids",
            surface=surface,
            label="held-out",
        )
        if observed_test_case_ids != expected_held_out_case_ids:
            raise ValueError(
                f"{surface} held-out inventory does not match the selected HPO study. "
                f"cli={expected_held_out_case_ids} hpo={observed_test_case_ids}."
            )


# A fixed retained rank reaches a run through its HPO row config, so a source
# that carries no ``top_k`` of its own takes the no-fixed-rank value.
_LINE_GRAPH_HPO_OVERRIDE_DEFAULTS = {
    "top_k": None,
    "max_context_edges_per_batch": 0,
    "complete_dag_eval_contexts_per_batch": 0,
    "max_contexts_per_batch": None,
    "feature_attention_role_dim": LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    "feature_attention_num_layers": LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    "feature_attention_num_heads": LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
}


def resolve_line_graph_hpo_runtime_contract(
    *,
    selection_row: Mapping[str, object] | None,
    cli_modular_selection: ModularPipelineSelection,
    cli_alignment_input_dim: int | None,
    surface: str,
) -> tuple[ModularPipelineSelection, int | None]:
    """Resolve the strict maintained runtime contract for train or compare or promotion."""
    resolved_cli_alignment_input_dim = _coerce_optional_positive_int(
        value=cli_alignment_input_dim,
        key="alignment_input_dim",
    )
    if selection_row is None:
        if (
            not feature_alignment_uses_feature_attention(
                cli_modular_selection.feature_alignment
            )
            and resolved_cli_alignment_input_dim is not None
        ):
            raise ValueError(
                f"{surface} alignment_input_dim is only valid for feature-attention selections."
            )
        require_line_graph_hpo_modular_selection(
            cli_modular_selection,
        )
        if (
            feature_alignment_uses_feature_attention(
                cli_modular_selection.feature_alignment
            )
            and resolved_cli_alignment_input_dim is None
        ):
            raise ValueError(
                f"{surface} with feature-attention alignment requires a positive "
                "--alignment-input-dim."
            )
        return cli_modular_selection, resolved_cli_alignment_input_dim

    hpo_modular_selection = resolve_line_graph_hpo_modular_selection(selection_row)
    require_line_graph_hpo_modular_selection(
        hpo_modular_selection,
    )
    hpo_alignment_input_dim = resolve_line_graph_hpo_alignment_input_dim(selection_row)
    default_selection = default_modular_pipeline_selection()
    cli_selection_is_default = cli_modular_selection.to_dict() == default_selection.to_dict()
    cli_selection_matches_hpo = (
        cli_modular_selection.to_dict() == hpo_modular_selection.to_dict()
    )
    if not cli_selection_is_default and not cli_selection_matches_hpo:
        raise ValueError(
            f"{surface} modular selection does not match the selected HPO study. "
            f"cli={cli_modular_selection.to_dict()} "
            f"hpo={hpo_modular_selection.to_dict()}."
        )
    if (
        not feature_alignment_uses_feature_attention(
            hpo_modular_selection.feature_alignment
        )
        and resolved_cli_alignment_input_dim is not None
    ):
        raise ValueError(
            f"{surface} alignment_input_dim is only valid for feature-attention selections."
        )
    if (
        resolved_cli_alignment_input_dim is not None
        and resolved_cli_alignment_input_dim != hpo_alignment_input_dim
    ):
        raise ValueError(
            f"{surface} alignment_input_dim does not match the selected HPO study. "
            f"cli={resolved_cli_alignment_input_dim} hpo={hpo_alignment_input_dim}."
        )
    if (
        feature_alignment_uses_feature_attention(hpo_modular_selection.feature_alignment)
        and hpo_alignment_input_dim is None
    ):
        raise ValueError(
            f"{surface} cannot replay the selected feature-attention HPO study because the "
            "summary is missing alignment_input_dim."
        )
    return hpo_modular_selection, hpo_alignment_input_dim


def line_graph_hpo_selection_modular_selection_dict(
    selection_row: Mapping[str, object] | None,
) -> dict[str, str]:
    """Return the serialized modular selection for one HPO selection row."""
    return resolve_line_graph_hpo_modular_selection(selection_row).to_dict()


def _trainer_config_modular_selection_matches(
    trainer_config: Mapping[str, object],
    *,
    expected_modular_selection: Mapping[str, object] | None,
) -> bool:
    """Return whether nested trainer modular-selection metadata is strict and current."""
    if "modular_selection" not in trainer_config:
        return expected_modular_selection is None
    observed_modular_selection = trainer_config.get("modular_selection")
    if expected_modular_selection is None:
        return observed_modular_selection is None
    try:
        expected_selection = parse_persisted_modular_pipeline_selection(
            expected_modular_selection,
            field_name="expected trainer_config modular_selection",
        )
        observed_selection = parse_persisted_modular_pipeline_selection(
            observed_modular_selection,
            field_name="artifact trainer_config modular_selection",
        )
    except ValueError:
        return False
    if expected_selection is None or observed_selection is None:
        return False
    return observed_selection.to_dict() == expected_selection.to_dict()


def _json_identity_equal(left: object, right: object) -> bool:
    """Compare JSON identity without Python boolean/integer equivalence."""
    try:
        return json.dumps(
            left,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ) == json.dumps(
            right,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return False


def line_graph_train_metrics_artifact_matches(
    path: str | Path,
    *,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    feature_bank_identity: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
    artifact_lock_verification_cache: (
        MutableMapping[tuple[str, bool], bool] | None
    ) = None,
) -> bool:
    """Return whether one saved full-bank train metrics bundle matches the expected contract."""
    if not line_graph_metrics_artifact_matches(
        path,
        backend=backend,
        case_ids=case_ids,
        modular_selection=modular_selection,
        feature_alignment_spec=feature_alignment_spec,
        hpo_selection=hpo_selection,
        endpoint_pooling=endpoint_pooling,
        endpoint_combiner=endpoint_combiner,
        expected_dagformer_operator_contract=expected_dagformer_operator_contract,
        artifact_lock_verification_cache=artifact_lock_verification_cache,
    ):
        return False
    try:
        payload = json.loads(Path(path).read_text())
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, Mapping):
        return False
    trainer_config = payload.get("trainer_config")
    if isinstance(trainer_config, Mapping):
        if not _trainer_config_modular_selection_matches(
            trainer_config,
            expected_modular_selection=modular_selection,
        ):
            return False
    elif feature_bank_identity is not None or trainer_contract is not None:
        return False
    if feature_bank_identity is None and trainer_contract is None:
        return True
    if feature_bank_identity is not None:
        observed_feature_bank_identity = trainer_config.get("feature_bank_identity")
        if not isinstance(observed_feature_bank_identity, Mapping):
            return False
        if dict(observed_feature_bank_identity) != dict(feature_bank_identity):
            return False
    if trainer_contract is not None:
        for key, expected_value in trainer_contract.items():
            observed_value = trainer_config.get(key)
            if isinstance(expected_value, Mapping):
                if not isinstance(observed_value, Mapping):
                    return False
                if dict(observed_value) != dict(expected_value):
                    return False
            elif observed_value != expected_value:
                return False
    return True


def line_graph_checkpoint_artifact_matches(
    path: str | Path,
    *,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    feature_bank_identity: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
    artifact_lock_verification_cache: (
        MutableMapping[tuple[str, bool], bool] | None
    ) = None,
) -> bool:
    """Return whether one saved checkpoint matches the expected training contract."""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return False
    if not artifact_lock_is_valid_or_absent(
        checkpoint_path,
        verification_cache=artifact_lock_verification_cache,
    ):
        return False
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    except Exception:
        return False
    if not isinstance(payload, Mapping):
        return False
    if str(payload.get("backend", "")) != str(backend):
        return False
    if not dirgnn_operator_contract_is_compatible(payload, backend=backend):
        return False
    if not dagformer_operator_contract_is_compatible(payload, backend=backend):
        return False
    observed_dagformer_contract = payload.get(DAGFORMER_OPERATOR_CONTRACT_FIELD)
    if isinstance(observed_dagformer_contract, Mapping) and (
        observed_dagformer_contract.get("attention_backend") == "factorized"
    ):
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, Mapping):
            return False
        try:
            require_factorized_operator_launch_ready(
                dagformer_tau=payload.get("dagformer_tau"),
                operator_contract=observed_dagformer_contract,
                state_dict=state_dict,
            )
        except (RuntimeError, TypeError, ValueError):
            return False
    if expected_dagformer_operator_contract is not None:
        if not isinstance(observed_dagformer_contract, Mapping):
            return False
        if not _json_identity_equal(
            dict(observed_dagformer_contract),
            dict(expected_dagformer_operator_contract),
        ):
            return False
    observed_case_ids = payload.get("case_ids")
    if not isinstance(observed_case_ids, list):
        return False
    if sorted(str(case_id) for case_id in observed_case_ids) != sorted(
        str(case_id) for case_id in case_ids
    ):
        return False
    expected_modular_selection = (
        None if modular_selection is None else dict(modular_selection)
    )
    observed_modular_selection = payload.get("modular_selection")
    if expected_modular_selection is None:
        return False
    else:
        if not isinstance(observed_modular_selection, Mapping):
            return False
        try:
            expected_selection = parse_persisted_modular_pipeline_selection(
                expected_modular_selection,
                field_name="expected modular_selection",
            )
            observed_selection = parse_persisted_modular_pipeline_selection(
                observed_modular_selection,
                field_name="artifact modular_selection",
            )
        except ValueError:
            return False
        if expected_selection is None or observed_selection is None:
            return False
        if observed_selection.to_dict() != expected_selection.to_dict():
            return False
        if not component_edge_pipeline_contract_matches_expected(
            payload,
            modular_selection=expected_selection,
            endpoint_pooling=endpoint_pooling,
            endpoint_combiner=endpoint_combiner,
        ):
            return False
        if payload.get("svd_processing") is None:
            return False
        try:
            reject_persisted_svd_processing(payload.get("svd_processing"))
        except ValueError:
            # UnsupportedPipelineOptionError subclasses ValueError. A payload naming
            # an SVD-bearing run is not the expected selection here, so this
            # predicate reports a mismatch and does not fail the caller.
            return False
        expected_graph_connectivity = normalize_graph_connectivity(
            expected_selection.graph_connectivity
        )
        if payload.get("graph_connectivity") is None:
            return False
        try:
            observed_graph_connectivity = parse_persisted_graph_connectivity(
                payload.get("graph_connectivity")
            )
        except ValueError:
            return False
        if observed_graph_connectivity != expected_graph_connectivity:
            return False
        observed_graph_agnostic_control = payload.get("is_graph_agnostic_control")
        if observed_graph_agnostic_control is None:
            return False
        try:
            parse_persisted_graph_agnostic_flag(
                observed_graph_agnostic_control,
                graph_connectivity=expected_graph_connectivity,
            )
        except ValueError:
            return False
    expected_feature_alignment_spec = (
        None if feature_alignment_spec is None else dict(feature_alignment_spec)
    )
    observed_feature_alignment_spec = payload.get("feature_alignment_spec")
    if expected_feature_alignment_spec is None:
        if observed_feature_alignment_spec is not None:
            return False
    else:
        if not isinstance(observed_feature_alignment_spec, Mapping):
            return False
        if dict(observed_feature_alignment_spec) != expected_feature_alignment_spec:
            return False
    trainer_config = payload.get("trainer_config")
    if isinstance(trainer_config, Mapping):
        if not _trainer_config_modular_selection_matches(
            trainer_config,
            expected_modular_selection=modular_selection,
        ):
            return False
    elif (
        hpo_selection is not None
        or feature_bank_identity is not None
        or trainer_contract is not None
    ):
        return False
    if hpo_selection is None and feature_bank_identity is None and trainer_contract is None:
        return True
    if hpo_selection is not None:
        observed_hpo_selection = trainer_config.get("hpo_selection")
        if not isinstance(observed_hpo_selection, Mapping):
            return False
        if dict(observed_hpo_selection) != dict(hpo_selection):
            return False
    if feature_bank_identity is not None:
        observed_feature_bank_identity = trainer_config.get("feature_bank_identity")
        if not isinstance(observed_feature_bank_identity, Mapping):
            return False
        if dict(observed_feature_bank_identity) != dict(feature_bank_identity):
            return False
    if trainer_contract is not None:
        for key, expected_value in trainer_contract.items():
            observed_value = trainer_config.get(key)
            if isinstance(expected_value, Mapping):
                if not isinstance(observed_value, Mapping):
                    return False
                if dict(observed_value) != dict(expected_value):
                    return False
            elif observed_value != expected_value:
                return False
    return True


def assert_line_graph_run_artifacts_reusable(
    *,
    checkpoint_path: str | Path,
    metrics_path: str | Path,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    feature_bank_identity: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
    checkpoint_policy: str = CHECKPOINT_POLICY_BEST,
    surface: str,
) -> None:
    """Fail closed when a reused full-bank run directory does not match the expected contract."""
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
            f"{surface} found partially populated run artifacts at "
            f"{resolved_checkpoint_path.parent}. Remove the stale checkpoint/metrics pair or "
            "use a clean output directory."
        )
    if resolved_checkpoint_policy == CHECKPOINT_POLICY_NONE and checkpoint_exists:
        raise ValueError(
            f"{surface} expected metrics-only artifacts by checkpoint policy but found "
            f"a model checkpoint at {resolved_checkpoint_path}. Remove the stale artifacts "
            "or use a clean output directory."
        )
    if not metrics_exists:
        return
    artifact_lock_cache: dict[tuple[str, bool], bool] = {}
    if not line_graph_train_metrics_artifact_matches(
        resolved_metrics_path,
        backend=backend,
        case_ids=case_ids,
        modular_selection=modular_selection,
        feature_alignment_spec=feature_alignment_spec,
        hpo_selection=hpo_selection,
        feature_bank_identity=feature_bank_identity,
        trainer_contract=trainer_contract,
        endpoint_pooling=endpoint_pooling,
        endpoint_combiner=endpoint_combiner,
        expected_dagformer_operator_contract=expected_dagformer_operator_contract,
        artifact_lock_verification_cache=artifact_lock_cache,
    ):
        raise ValueError(
            f"{surface} refuses to overwrite mismatched existing run artifacts at "
            f"{resolved_metrics_path}. Remove the stale artifacts or use a clean output directory."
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
        feature_bank_identity=feature_bank_identity,
        trainer_contract=trainer_contract,
        endpoint_pooling=endpoint_pooling,
        endpoint_combiner=endpoint_combiner,
        expected_dagformer_operator_contract=expected_dagformer_operator_contract,
        artifact_lock_verification_cache=artifact_lock_cache,
    ):
        raise ValueError(
            f"{surface} refuses to overwrite mismatched existing checkpoint artifacts at "
            f"{resolved_checkpoint_path}. Remove the stale artifacts or use a clean output directory."
        )


def extract_line_graph_run_hparams(source: Mapping[str, object] | object) -> dict[str, object]:
    """Extract the shared line-graph run hyperparameter block from one source object."""
    extracted: dict[str, object] = {}
    for key in LINE_GRAPH_HPO_OVERRIDE_KEYS:
        if isinstance(source, Mapping):
            if key in source:
                extracted[key] = source[key]
            elif key in _LINE_GRAPH_HPO_OVERRIDE_DEFAULTS:
                extracted[key] = _LINE_GRAPH_HPO_OVERRIDE_DEFAULTS[key]
            else:
                raise KeyError(key)
        else:
            extracted[key] = getattr(
                source,
                key,
                _LINE_GRAPH_HPO_OVERRIDE_DEFAULTS[key]
                if key in _LINE_GRAPH_HPO_OVERRIDE_DEFAULTS
                else None,
            )
            if extracted[key] is None and key not in _LINE_GRAPH_HPO_OVERRIDE_DEFAULTS:
                raise AttributeError(key)
    return extracted


def apply_line_graph_hpo_overrides(
    base_config: Mapping[str, object],
    hpo_config: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Overlay HPO-tuned keys on top of one line-graph run config."""
    merged = dict(base_config)
    if hpo_config is None:
        return merged
    for key in LINE_GRAPH_HPO_OVERRIDE_KEYS:
        if key in hpo_config:
            merged[key] = hpo_config[key]
    return merged


def normalize_line_graph_run_hparams(
    run_hparams: Mapping[str, object],
    *,
    modular_selection: ModularPipelineSelection,
) -> dict[str, object]:
    """Normalize runtime hyperparameters to the actual maintained modular contract."""
    normalized = dict(run_hparams)
    if modular_selection.feature_alignment != FEATURE_ALIGNMENT_TOP_K:
        normalized["top_k"] = None
    if feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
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
    else:
        normalized["feature_attention_role_dim"] = None
        normalized["feature_attention_num_layers"] = None
        normalized["feature_attention_num_heads"] = None
    return normalized


__all__ = [
    "GROUPED_STRUCTURAL_HPO_PROTOCOL",
    "LINE_GRAPH_HPO_OVERRIDE_KEYS",
    "apply_line_graph_hpo_overrides",
    "extract_line_graph_run_hparams",
    "assert_line_graph_run_artifacts_reusable",
    "line_graph_runtime_contract_fields",
    "line_graph_checkpoint_artifact_matches",
    "line_graph_hpo_selection_has_strict_metadata",
    "line_graph_hpo_selection_modular_selection_dict",
    "line_graph_hpo_summary_backends",
    "line_graph_hpo_summary_payload_backends",
    "line_graph_train_metrics_artifact_matches",
    "load_line_graph_hpo_selection",
    "load_line_graph_hpo_selection_row",
    "normalize_line_graph_run_hparams",
    "resolve_line_graph_hpo_protocol",
    "resolve_line_graph_hpo_alignment_input_dim",
    "resolve_line_graph_hpo_feature_attention_aligner_hparams",
    "resolve_line_graph_hpo_feature_attention_role_dim",
    "resolve_line_graph_hpo_max_steps",
    "resolve_line_graph_hpo_modular_selection",
    "resolve_line_graph_hpo_feature_attention_max_batch_size",
    "resolve_line_graph_hpo_support_example_limit",
    "resolve_line_graph_hpo_runtime_contract",
    "require_grouped_structural_hpo_protocol",
    "validate_line_graph_hpo_selection_row_config",
    "validate_line_graph_hpo_selection_metadata",
    "validate_line_graph_hpo_study_contract",
]
