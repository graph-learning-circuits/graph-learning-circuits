"""The five independent axes a circuit-learning configuration is chosen along.

A configuration picks a feature-creation mode, a feature aligner, a graph
transformation, a connectivity control, and a graph learner.
Not every combination is coherent, and fewer still are executable here, so
this module holds both the compatibility rules between axes and the record of
which combinations the shipped code can run.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

from mi.graphs.connectivity_controls import (
    GRAPH_AGNOSTIC_CONNECTIVITY_CHOICES,
    GRAPH_CONNECTIVITY_CHOICES,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_graph_connectivity,
)


FEATURE_CREATION_RAW = "raw_features"

# Declared so that a persisted artifact or command line carrying this token is
# rejected by name rather than by a lookup miss.
FEATURE_ALIGNMENT_TOP_K = "top_k_truncation"
FEATURE_ALIGNMENT_FEATURE_ATTENTION = "feature_attention"
FEATURE_ATTENTION_ALIGNMENT_KINDS = frozenset(
    {
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    }
)

GRAPH_TRANSFORMATION_LINE_DIGRAPH = "line_digraph"
GRAPH_TRANSFORMATION_HETEROGRAPH = "structural_heterograph"
GRAPH_TRANSFORMATION_COMPONENT_GRAPH = "component_graph"
ARCHIVED_TYPED_HETEROGRAPH_KEY = "typed_heterograph"

GRAPH_LEARNING_DAGFORMER = "dagformer"
GRAPH_LEARNING_DIRGNN = "dirgnn"

PERSISTED_SVD_PROCESSING_FIELD = "svd_processing"
SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE = "no_svd"


class UnsupportedPipelineOptionError(ValueError):
    """Raised when a persisted artifact names a pipeline option this code cannot run."""


def _reject_unsupported_option(
    *,
    field_name: str,
    value: object,
    supported: str,
) -> None:
    raise UnsupportedPipelineOptionError(
        f"Unsupported {field_name}: {value!r}. Supported: {supported!r}."
    )


def is_archived_typed_heterograph_token(value: object) -> bool:
    """Return whether a persisted token uses the archived typed-heterograph name."""
    return isinstance(value, str) and value.strip() == ARCHIVED_TYPED_HETEROGRAPH_KEY


def modular_selection_uses_archived_typed_heterograph(payload: object) -> bool:
    """Return whether a modular-selection mapping uses the archived graph token."""
    return isinstance(payload, Mapping) and is_archived_typed_heterograph_token(
        payload.get("graph_transformation"),
    )


def graph_payload_uses_archived_typed_heterograph_key(payload: object) -> bool:
    """Return whether a graph-view payload still exposes archived graph keys."""
    return isinstance(payload, Mapping) and any(
        is_archived_typed_heterograph_token(key)
        for key in payload
    )


def reject_archived_typed_heterograph_selection(
    payload: object,
    *,
    surface: str = "Modular pipeline selections",
) -> None:
    """Reject the archived graph-transformation token in modular selections."""
    if not modular_selection_uses_archived_typed_heterograph(payload):
        return
    raise ValueError(
        f"{surface} must use graph_transformation={GRAPH_TRANSFORMATION_HETEROGRAPH!r}; "
        f"{ARCHIVED_TYPED_HETEROGRAPH_KEY!r} is reserved for archived graph payload keys."
    )


def reject_archived_typed_heterograph_graph_keys(
    payload: object,
    *,
    field_name: str,
) -> None:
    if not graph_payload_uses_archived_typed_heterograph_key(payload):
        return
    raise ValueError(
        f"{field_name} uses archived {ARCHIVED_TYPED_HETEROGRAPH_KEY} graph keys; "
        f"use {GRAPH_TRANSFORMATION_HETEROGRAPH!r} graph keys instead."
    )


def parse_persisted_feature_creation(
    value: object,
    *,
    field_name: str = "feature_creation",
) -> str:
    """Parse feature-creation metadata persisted in strict run artifacts."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} metadata must be one canonical string.")
    if value != FEATURE_CREATION_RAW:
        _reject_unsupported_option(
            field_name=field_name,
            value=value,
            supported=FEATURE_CREATION_RAW,
        )
    return value


def reject_persisted_svd_processing(
    value: object,
    *,
    field_name: str = "svd_processing",
) -> None:
    """Accept only ``"no_svd"`` for a persisted ``svd_processing`` field.

    Records and checkpoints carry the field even on the raw feature path, where
    ``"no_svd"`` is its only value; that value says nothing and is dropped.
    Any other value describes a run this code cannot reproduce, and silently
    reading it as a raw run would misattribute the result.
    """
    if not isinstance(value, str):
        raise ValueError(f"{field_name} metadata must be one canonical string.")
    if value != SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE:
        _reject_unsupported_option(
            field_name=field_name,
            value=value,
            supported=SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        )


@dataclass(frozen=True)
class FeatureInventory:
    """Feature inventory emitted by one feature-creation configuration."""

    has_raw_node_features: bool
    has_raw_edge_features: bool


@dataclass(frozen=True)
class ModularPipelineOption:
    """One choice available on one pipeline axis, and the text describing it.

    Which axis it belongs to is carried by the catalog that holds it, not here.
    """

    option_id: str
    label: str
    description: str

    def to_dict(self) -> dict[str, str]:
        return {
            "option_id": self.option_id,
            "label": self.label,
            "description": self.description,
        }


@dataclass(frozen=True, kw_only=True)
class ModularPipelineSelection:
    """One complete modular pipeline configuration."""

    feature_creation: str
    feature_alignment: str
    graph_transformation: str
    graph_learning: str
    graph_connectivity: str

    def __post_init__(self) -> None:
        if not isinstance(self.graph_connectivity, str) or not self.graph_connectivity:
            raise ValueError(
                "ModularPipelineSelection requires explicit graph_connectivity."
            )
        try:
            parse_persisted_graph_connectivity(self.graph_connectivity)
        except ValueError as exc:
            raise ValueError(
                "ModularPipelineSelection requires canonical graph_connectivity."
            ) from exc

    def to_dict(self) -> dict[str, str]:
        return {
            "feature_creation": self.feature_creation,
            "feature_alignment": self.feature_alignment,
            "graph_transformation": self.graph_transformation,
            "graph_learning": self.graph_learning,
            "graph_connectivity": self.graph_connectivity,
        }

    @property
    def is_graph_agnostic_control(self) -> bool:
        """Return whether the selection removes benchmark-native connectivity."""
        return is_graph_agnostic_connectivity(self.graph_connectivity)


@dataclass(frozen=True)
class ModularPipelineCompatibility:
    """Compatibility result for one complete modular pipeline configuration."""

    selection: ModularPipelineSelection
    logically_valid: bool
    executable: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "selection": self.selection.to_dict(),
            "logically_valid": bool(self.logically_valid),
            "executable": bool(self.executable),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ModularPipelineCatalog:
    """Catalog of modular pipeline options and compatibility results."""

    feature_creation_options: tuple[ModularPipelineOption, ...]
    feature_alignment_options: tuple[ModularPipelineOption, ...]
    graph_transformation_options: tuple[ModularPipelineOption, ...]
    graph_learning_options: tuple[ModularPipelineOption, ...]
    graph_connectivity_options: tuple[ModularPipelineOption, ...]
    default_selection: ModularPipelineSelection
    compatibilities: tuple[ModularPipelineCompatibility, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_creation_options": [option.to_dict() for option in self.feature_creation_options],
            "feature_alignment_options": [option.to_dict() for option in self.feature_alignment_options],
            "graph_transformation_options": [option.to_dict() for option in self.graph_transformation_options],
            "graph_learning_options": [option.to_dict() for option in self.graph_learning_options],
            "graph_connectivity_options": [option.to_dict() for option in self.graph_connectivity_options],
            "default_selection": self.default_selection.to_dict(),
            "compatibilities": [compatibility.to_dict() for compatibility in self.compatibilities],
        }


DEFAULT_MODULAR_PIPELINE_SELECTION = ModularPipelineSelection(
    feature_creation=FEATURE_CREATION_RAW,
    feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    graph_learning=GRAPH_LEARNING_DAGFORMER,
    graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
)


def feature_alignment_uses_feature_attention(feature_alignment: str) -> bool:
    return str(feature_alignment) in FEATURE_ATTENTION_ALIGNMENT_KINDS


_MAINTAINED_COMPONENT_OBSERVED_SELECTION_SPECS = (
    (
        FEATURE_CREATION_RAW,
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ),
    (
        FEATURE_CREATION_RAW,
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        GRAPH_TRANSFORMATION_HETEROGRAPH,
    ),
    (
        FEATURE_CREATION_RAW,
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
    ),
)


_MAINTAINED_OBSERVED_MODULAR_PIPELINE_SELECTION_KEYS = tuple(
    (
        feature_creation,
        feature_alignment,
        graph_transformation,
        graph_learning,
    )
    for feature_creation, feature_alignment, graph_transformation in (
        _MAINTAINED_COMPONENT_OBSERVED_SELECTION_SPECS
    )
    for graph_learning in (GRAPH_LEARNING_DAGFORMER, GRAPH_LEARNING_DIRGNN)
)

_MAINTAINED_MODULAR_PIPELINE_SELECTION_KEYS = frozenset(
    {
        (*base_key, graph_connectivity)
        for base_key in _MAINTAINED_OBSERVED_MODULAR_PIPELINE_SELECTION_KEYS
        for graph_connectivity in (
            GRAPH_CONNECTIVITY_CHOICES
            if base_key[3] == GRAPH_LEARNING_DAGFORMER
            else (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES)
        )
    }
)


_FEATURE_CREATION_OPTIONS = (
    ModularPipelineOption(
        option_id=FEATURE_CREATION_RAW,
        label="Raw node and edge features",
        description=(
            "Use clean activations, corrupt activations, gradients, and virtual edge operators "
            "without static type or metadata feature channels."
        ),
    ),
)

_FEATURE_ALIGNMENT_OPTIONS = (
    ModularPipelineOption(
        option_id=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        label="Feature attention",
        description=(
            "Use exact trainable softmax attention over variable-width raw feature tokens."
        ),
    ),
)

_GRAPH_TRANSFORMATION_OPTIONS = (
    ModularPipelineOption(
        option_id=GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
        label="Original component graph",
        description=(
            "Keep original component nodes and directed component edges without a "
            "line-digraph or incidence transformation; form component-edge states "
            "from ordered endpoint node states only at readout."
        ),
    ),
    ModularPipelineOption(
        option_id=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        label="Line digraph",
        description=(
            "Transform original circuit edges into transformed graph nodes and keep the representation edge-only."
        ),
    ),
    ModularPipelineOption(
        option_id=GRAPH_TRANSFORMATION_HETEROGRAPH,
        label="Component-edge incidence graph",
        description=(
            "Keep original nodes and original edges as distinct transformed nodes with source and target incidence relations plus next-edge relations."
        ),
    ),
)

_GRAPH_LEARNING_OPTIONS = (
    ModularPipelineOption(
        option_id=GRAPH_LEARNING_DAGFORMER,
        label="DAGformer",
        description=(
            "Use DAGformer as the graph-learning backbone. "
            "On the component-edge incidence path, a wrapper keeps structural relation updates "
            "around the shared DAGformer backbone."
        ),
    ),
    ModularPipelineOption(
        option_id=GRAPH_LEARNING_DIRGNN,
        label="DirGNN",
        description=(
            "Run directed GraphConv-style message passing with a graph-shape-specific "
            "message backend over original component, line-digraph, or component-edge "
            "incidence nodes."
        ),
    ),
)

_GRAPH_CONNECTIVITY_OPTIONS = (
    ModularPipelineOption(
        option_id=GRAPH_CONNECTIVITY_OBSERVED,
        label="Observed connectivity",
        description=(
            "Use the benchmark-native graph connectivity after the selected graph transformation."
        ),
    ),
    ModularPipelineOption(
        option_id=GRAPH_CONNECTIVITY_NO_EDGES,
        label="No edges",
        description=(
            "Remove graph edges while keeping the same transformed nodes and feature inputs."
        ),
    ),
    ModularPipelineOption(
        option_id=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        label="Complete DAG",
        description=(
            "Use every forward edge under a validated topological order so DAGformer receives "
            "a fully connected DAG control."
        ),
    ),
)

_FEATURE_CREATION_ORDER = {
    option.option_id: index for index, option in enumerate(_FEATURE_CREATION_OPTIONS)
}
_FEATURE_ALIGNMENT_ORDER = {
    option.option_id: index for index, option in enumerate(_FEATURE_ALIGNMENT_OPTIONS)
}
_GRAPH_TRANSFORMATION_ORDER = {
    option.option_id: index for index, option in enumerate(_GRAPH_TRANSFORMATION_OPTIONS)
}
_GRAPH_LEARNING_ORDER = {
    option.option_id: index for index, option in enumerate(_GRAPH_LEARNING_OPTIONS)
}
_GRAPH_CONNECTIVITY_ORDER = {
    option.option_id: index for index, option in enumerate(_GRAPH_CONNECTIVITY_OPTIONS)
}


def _feature_inventory(feature_creation: str) -> FeatureInventory:
    if feature_creation == FEATURE_CREATION_RAW:
        return FeatureInventory(
            has_raw_node_features=True,
            has_raw_edge_features=True,
        )
    raise ValueError(f"Unsupported feature_creation {feature_creation!r}.")


def evaluate_modular_pipeline_selection(
    selection: ModularPipelineSelection,
) -> ModularPipelineCompatibility:
    """Evaluate one modular pipeline selection for logical validity and executability."""
    reasons: list[str] = []

    if selection.feature_creation not in _FEATURE_CREATION_ORDER:
        reasons.append(f"Unsupported feature-creation module {selection.feature_creation!r}.")
    if selection.feature_alignment not in _FEATURE_ALIGNMENT_ORDER:
        reasons.append(f"Unsupported feature-alignment module {selection.feature_alignment!r}.")
    if selection.graph_transformation not in _GRAPH_TRANSFORMATION_ORDER:
        reasons.append(f"Unsupported graph-transformation module {selection.graph_transformation!r}.")
    if selection.graph_learning not in _GRAPH_LEARNING_ORDER:
        reasons.append(f"Unsupported graph-learning module {selection.graph_learning!r}.")
    try:
        graph_connectivity = normalize_graph_connectivity(selection.graph_connectivity)
    except ValueError:
        graph_connectivity = str(selection.graph_connectivity)
        reasons.append(f"Unsupported graph-connectivity control {selection.graph_connectivity!r}.")

    if reasons:
        return ModularPipelineCompatibility(
            selection=selection,
            logically_valid=False,
            executable=False,
            reasons=tuple(reasons),
        )
    if graph_connectivity != selection.graph_connectivity:
        selection = ModularPipelineSelection(
            feature_creation=selection.feature_creation,
            feature_alignment=selection.feature_alignment,
            graph_transformation=selection.graph_transformation,
            graph_learning=selection.graph_learning,
            graph_connectivity=graph_connectivity,
        )

    inventory = _feature_inventory(selection.feature_creation)
    feature_alignment = str(selection.feature_alignment)

    if selection.graph_transformation == GRAPH_TRANSFORMATION_LINE_DIGRAPH:
        if not feature_alignment_uses_feature_attention(feature_alignment):
            reasons.append(
                "The line digraph requires a supported feature-alignment module."
            )

    if selection.graph_transformation == GRAPH_TRANSFORMATION_COMPONENT_GRAPH:
        if not inventory.has_raw_node_features:
            reasons.append(
                "The original component graph requires raw component-node features."
            )
        if feature_alignment != FEATURE_ALIGNMENT_FEATURE_ATTENTION:
            reasons.append(
                "The original component graph requires feature attention over raw "
                "component-node features."
            )
        if selection.graph_learning != GRAPH_LEARNING_DIRGNN:
            reasons.append(
                "The original component graph baseline requires graph_learning='dirgnn'."
            )

    if selection.graph_transformation == GRAPH_TRANSFORMATION_HETEROGRAPH:
        if not inventory.has_raw_node_features:
            reasons.append(
                "The component-edge incidence graph requires raw node features for original graph nodes, but the selected feature-creation module does not produce them."
            )
        if not inventory.has_raw_edge_features:
            reasons.append(
                "The component-edge incidence graph requires raw operator-modified edge features, but the selected feature-creation module does not produce them."
            )

    logically_valid = not reasons

    executable = logically_valid
    executable_reasons: list[str] = []
    if logically_valid:
        if selection.graph_learning == GRAPH_LEARNING_DAGFORMER:
            if not feature_alignment_uses_feature_attention(feature_alignment):
                executable = False
                executable_reasons.append(
                    "This logically valid modular combination is not yet wired into the maintained DAGformer runtime."
                )
            if selection.graph_connectivity not in GRAPH_CONNECTIVITY_CHOICES:
                executable = False
                executable_reasons.append(
                    "DAGformer supports observed connectivity, no-edge controls, and complete-DAG controls."
                )
        elif selection.graph_learning == GRAPH_LEARNING_DIRGNN:
            if selection.graph_connectivity not in {
                GRAPH_CONNECTIVITY_OBSERVED,
                GRAPH_CONNECTIVITY_NO_EDGES,
            }:
                executable = False
                executable_reasons.append(
                    "DirGNN supports observed connectivity and no-edge controls; "
                    "complete-DAG relation semantics are intentionally undefined."
                )
            elif not feature_alignment_uses_feature_attention(feature_alignment):
                executable = False
                executable_reasons.append(
                    "This logically valid modular combination is not wired into DirGNN."
                )
    if executable_reasons:
        reasons.extend(executable_reasons)

    return ModularPipelineCompatibility(
        selection=selection,
        logically_valid=logically_valid,
        executable=executable,
        reasons=tuple(reasons),
    )


def _modular_pipeline_selection_sort_key(
    selection: ModularPipelineSelection,
) -> tuple[int, int, int, int, int]:
    try:
        graph_connectivity = normalize_graph_connectivity(selection.graph_connectivity)
    except ValueError:
        graph_connectivity = str(selection.graph_connectivity)
    return (
        _FEATURE_CREATION_ORDER.get(selection.feature_creation, len(_FEATURE_CREATION_ORDER)),
        _GRAPH_TRANSFORMATION_ORDER.get(
            selection.graph_transformation,
            len(_GRAPH_TRANSFORMATION_ORDER),
        ),
        _FEATURE_ALIGNMENT_ORDER.get(selection.feature_alignment, len(_FEATURE_ALIGNMENT_ORDER)),
        _GRAPH_LEARNING_ORDER.get(selection.graph_learning, len(_GRAPH_LEARNING_ORDER)),
        _GRAPH_CONNECTIVITY_ORDER.get(graph_connectivity, len(_GRAPH_CONNECTIVITY_ORDER)),
    )


def _modular_pipeline_compatibility_sort_key(
    compatibility: ModularPipelineCompatibility,
) -> tuple[int, int, tuple[int, int, int, int, int]]:
    if compatibility.executable:
        category = 0
    elif compatibility.logically_valid:
        category = 1
    else:
        category = 2
    reason_group = 0
    if not compatibility.executable and compatibility.logically_valid:
        if compatibility.selection.graph_transformation == GRAPH_TRANSFORMATION_LINE_DIGRAPH:
            reason_group = 0
        else:
            reason_group = 1
    elif not compatibility.logically_valid:
        reasons = " ".join(compatibility.reasons)
        if "requires raw node features" in reasons:
            reason_group = 2
        else:
            reason_group = 5
    return (
        category,
        reason_group,
        _modular_pipeline_selection_sort_key(compatibility.selection),
    )


def default_modular_pipeline_selection() -> ModularPipelineSelection:
    """Return the default DAGformer selection."""
    return DEFAULT_MODULAR_PIPELINE_SELECTION


def modular_pipeline_selection_from_mapping(
    payload: Mapping[str, object] | None,
) -> ModularPipelineSelection | None:
    """Parse one explicit five-axis modular selection payload."""
    return parse_persisted_modular_pipeline_selection(payload)


def parse_persisted_modular_pipeline_selection(
    payload: object,
    *,
    field_name: str = "modular_selection",
) -> ModularPipelineSelection | None:
    """Parse a serialized modular selection from strict persisted metadata."""
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError(f"{field_name} metadata must be a mapping.")
    required_fields = (
        "feature_creation",
        "feature_alignment",
        "graph_transformation",
        "graph_learning",
        "graph_connectivity",
    )
    for key in required_fields:
        if key not in payload:
            raise ValueError(f"{field_name} metadata is missing {key}.")
        if not isinstance(payload[key], str):
            raise ValueError(f"{field_name}.{key} metadata must be a string.")
    if PERSISTED_SVD_PROCESSING_FIELD in payload:
        reject_persisted_svd_processing(
            payload[PERSISTED_SVD_PROCESSING_FIELD],
            field_name=f"{field_name}.{PERSISTED_SVD_PROCESSING_FIELD}",
        )
    reject_archived_typed_heterograph_selection(payload)
    graph_transformation = str(payload["graph_transformation"])
    return ModularPipelineSelection(
        feature_creation=parse_persisted_feature_creation(
            payload["feature_creation"],
            field_name=f"{field_name}.feature_creation",
        ),
        feature_alignment=str(payload["feature_alignment"]),
        graph_transformation=graph_transformation,
        graph_learning=str(payload["graph_learning"]),
        graph_connectivity=parse_persisted_graph_connectivity(
            payload["graph_connectivity"],
            field_name=f"{field_name}.graph_connectivity",
        ),
    )


def require_executable_modular_pipeline_selection(
    selection: ModularPipelineSelection,
    *,
    surface: str,
) -> ModularPipelineCompatibility:
    """Return one compatibility result or fail closed when it is not executable."""
    compatibility = evaluate_modular_pipeline_selection(selection)
    if not compatibility.executable:
        reasons = "; ".join(compatibility.reasons) or "unknown incompatibility"
        raise ValueError(
            f"Modular pipeline selection {selection.to_dict()} is not executable on the "
            f"{surface}: {reasons}."
        )
    return compatibility


def require_maintained_modular_pipeline_selection(
    selection: ModularPipelineSelection,
    *,
    surface: str,
) -> ModularPipelineCompatibility:
    """Return the compatibility result for one selection.

    Raises unless the selection is one of the configurations the experiments
    are defined over.
    """
    compatibility = require_executable_modular_pipeline_selection(
        selection,
        surface=surface,
    )
    key = (
        selection.feature_creation,
        selection.feature_alignment,
        selection.graph_transformation,
        selection.graph_learning,
        normalize_graph_connectivity(selection.graph_connectivity),
    )
    if key not in _MAINTAINED_MODULAR_PIPELINE_SELECTION_KEYS:
        raise ValueError(
            f"Modular pipeline selection {selection.to_dict()} is executable but is "
            f"not part of the maintained experiment on the "
            f"{surface}."
        )
    return compatibility


def build_modular_pipeline_catalog() -> ModularPipelineCatalog:
    """Return the active modular-pipeline option catalog and compatibility matrix."""
    compatibilities = tuple(
        evaluate_modular_pipeline_selection(
            ModularPipelineSelection(
                feature_creation=feature_creation.option_id,
                feature_alignment=feature_alignment.option_id,
                graph_transformation=graph_transformation.option_id,
                graph_learning=graph_learning.option_id,
                graph_connectivity=graph_connectivity.option_id,
            )
        )
        for feature_creation, feature_alignment, graph_transformation, graph_learning, graph_connectivity in product(
            _FEATURE_CREATION_OPTIONS,
            _FEATURE_ALIGNMENT_OPTIONS,
            _GRAPH_TRANSFORMATION_OPTIONS,
            _GRAPH_LEARNING_OPTIONS,
            _GRAPH_CONNECTIVITY_OPTIONS,
        )
    )
    compatibilities = tuple(sorted(compatibilities, key=_modular_pipeline_compatibility_sort_key))
    return ModularPipelineCatalog(
        feature_creation_options=_FEATURE_CREATION_OPTIONS,
        feature_alignment_options=_FEATURE_ALIGNMENT_OPTIONS,
        graph_transformation_options=_GRAPH_TRANSFORMATION_OPTIONS,
        graph_learning_options=_GRAPH_LEARNING_OPTIONS,
        graph_connectivity_options=_GRAPH_CONNECTIVITY_OPTIONS,
        default_selection=DEFAULT_MODULAR_PIPELINE_SELECTION,
        compatibilities=compatibilities,
    )


__all__ = [
    "ARCHIVED_TYPED_HETEROGRAPH_KEY",
    "FEATURE_ATTENTION_ALIGNMENT_KINDS",
    "FEATURE_ALIGNMENT_FEATURE_ATTENTION",
    "FEATURE_ALIGNMENT_TOP_K",
    "FEATURE_CREATION_RAW",
    "GRAPH_AGNOSTIC_CONNECTIVITY_CHOICES",
    "GRAPH_CONNECTIVITY_CHOICES",
    "GRAPH_CONNECTIVITY_COMPLETE_DAG",
    "GRAPH_CONNECTIVITY_NO_EDGES",
    "GRAPH_CONNECTIVITY_OBSERVED",
    "GRAPH_LEARNING_DAGFORMER",
    "GRAPH_LEARNING_DIRGNN",
    "GRAPH_TRANSFORMATION_HETEROGRAPH",
    "GRAPH_TRANSFORMATION_COMPONENT_GRAPH",
    "GRAPH_TRANSFORMATION_LINE_DIGRAPH",
    "PERSISTED_SVD_PROCESSING_FIELD",
    "SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE",
    "DEFAULT_MODULAR_PIPELINE_SELECTION",
    "ModularPipelineCatalog",
    "ModularPipelineCompatibility",
    "ModularPipelineOption",
    "ModularPipelineSelection",
    "UnsupportedPipelineOptionError",
    "build_modular_pipeline_catalog",
    "default_modular_pipeline_selection",
    "evaluate_modular_pipeline_selection",
    "feature_alignment_uses_feature_attention",
    "graph_payload_uses_archived_typed_heterograph_key",
    "is_graph_agnostic_connectivity",
    "is_archived_typed_heterograph_token",
    "modular_pipeline_selection_from_mapping",
    "modular_selection_uses_archived_typed_heterograph",
    "parse_persisted_feature_creation",
    "parse_persisted_modular_pipeline_selection",
    "reject_persisted_svd_processing",
    "normalize_graph_connectivity",
    "reject_archived_typed_heterograph_graph_keys",
    "reject_archived_typed_heterograph_selection",
    "require_executable_modular_pipeline_selection",
    "require_maintained_modular_pipeline_selection",
]
