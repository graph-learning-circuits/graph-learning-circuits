"""Options of a GCL configuration and checks of their saved metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED as GRAPH_CONNECTIVITY_FULLY_CONNECTED,
)
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_NO_EDGES as GRAPH_CONNECTIVITY_NO_EDGES,
)
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_OBSERVED,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_graph_connectivity,
)

FEATURE_CREATION_RAW = "raw_features"

FEATURE_ALIGNMENT_FEATURE_ATTENTION = "feature_attention"
FEATURE_ATTENTION_ALIGNMENT_KINDS = frozenset(
    {
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    }
)

GRAPH_REPRESENTATION_LINE_DIGRAPH = "line_digraph"
GRAPH_REPRESENTATION_COMPONENT_GRAPH = "component_graph"

GRAPH_LEARNING_DAGFORMER = "dagformer"
GRAPH_LEARNING_DIRGNN = "dirgnn"

PERSISTED_SVD_PROCESSING_FIELD = "svd_processing"
SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE = "no_svd"


class UnsupportedPipelineOptionError(ValueError):
    """Raised when saved metadata names an unsupported option of a GCL configuration."""


def _reject_unsupported_option(
    *,
    field_name: str,
    value: object,
    supported: str,
) -> None:
    raise UnsupportedPipelineOptionError(
        f"Unsupported {field_name}: {value!r}. Supported: {supported!r}."
    )


def parse_persisted_feature_creation(
    value: object,
    *,
    field_name: str = "feature_creation",
) -> str:
    """Validate a saved ``feature_creation`` value."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} metadata must be a string.")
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
    """Raise an error unless saved ``svd_processing`` metadata is ``"no_svd"``."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} metadata must be a string.")
    if value != SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE:
        _reject_unsupported_option(
            field_name=field_name,
            value=value,
            supported=SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        )


@dataclass(frozen=True, kw_only=True)
class ModularPipelineSelection:
    """Options of a GCL configuration for feature processing and graph learning."""

    feature_creation: str
    feature_alignment: str
    graph_representation: str
    graph_learning: str
    graph_connectivity: str

    def __post_init__(self) -> None:
        if not isinstance(self.graph_connectivity, str) or not self.graph_connectivity:
            raise ValueError(
                "ModularPipelineSelection requires a graph_connectivity value."
            )
        try:
            parse_persisted_graph_connectivity(self.graph_connectivity)
        except ValueError as exc:
            raise ValueError(
                "ModularPipelineSelection received an unsupported graph_connectivity."
            ) from exc

    def to_dict(self) -> dict[str, str]:
        return {
            "feature_creation": self.feature_creation,
            "feature_alignment": self.feature_alignment,
            "graph_representation": self.graph_representation,
            "graph_learning": self.graph_learning,
            "graph_connectivity": self.graph_connectivity,
        }

    @property
    def is_graph_agnostic_control(self) -> bool:
        """Return whether the options use a connectivity control (``no_edges`` or ``fully_connected``)."""
        return is_graph_agnostic_connectivity(self.graph_connectivity)


@dataclass(frozen=True)
class ModularPipelineCompatibility:
    """Result of checking whether the options of a GCL configuration are supported."""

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


DEFAULT_MODULAR_PIPELINE_SELECTION = ModularPipelineSelection(
    feature_creation=FEATURE_CREATION_RAW,
    feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    graph_representation=GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    graph_learning=GRAPH_LEARNING_DAGFORMER,
    graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
)


def feature_alignment_uses_feature_attention(feature_alignment: str) -> bool:
    return str(feature_alignment) in FEATURE_ATTENTION_ALIGNMENT_KINDS


def evaluate_modular_pipeline_selection(
    selection: ModularPipelineSelection,
) -> ModularPipelineCompatibility:
    """Check the options of a GCL configuration and list any unsupported ones."""
    reasons: list[str] = []
    if selection.feature_creation not in {FEATURE_CREATION_RAW}:
        reasons.append(f"Unsupported feature_creation {selection.feature_creation!r}.")
    if selection.feature_alignment not in {FEATURE_ALIGNMENT_FEATURE_ATTENTION}:
        reasons.append(
            f"Unsupported feature_alignment {selection.feature_alignment!r}."
        )
    if selection.graph_representation not in {
        GRAPH_REPRESENTATION_LINE_DIGRAPH,
        GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    }:
        reasons.append(
            f"Unsupported graph_representation {selection.graph_representation!r}."
        )
    if selection.graph_learning not in {
        GRAPH_LEARNING_DAGFORMER,
        GRAPH_LEARNING_DIRGNN,
    }:
        reasons.append(f"Unsupported graph_learning {selection.graph_learning!r}.")
    try:
        graph_connectivity = normalize_graph_connectivity(selection.graph_connectivity)
    except ValueError:
        graph_connectivity = str(selection.graph_connectivity)
        reasons.append(
            f"Unsupported graph_connectivity {selection.graph_connectivity!r}."
        )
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
            graph_representation=selection.graph_representation,
            graph_learning=selection.graph_learning,
            graph_connectivity=graph_connectivity,
        )
    return ModularPipelineCompatibility(
        selection=selection,
        logically_valid=True,
        executable=True,
        reasons=(),
    )


def default_modular_pipeline_selection() -> ModularPipelineSelection:
    """Return the default options, which use DAGformer on the component graph."""
    return DEFAULT_MODULAR_PIPELINE_SELECTION


def parse_persisted_modular_pipeline_selection(
    payload: object,
    *,
    field_name: str = "modular_selection",
) -> ModularPipelineSelection | None:
    """Parse saved ``modular_selection`` metadata, or return None if ``payload`` is None."""
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError(f"{field_name} metadata must be a mapping.")
    required_fields = (
        "feature_creation",
        "feature_alignment",
        "graph_representation",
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
    graph_representation = str(payload["graph_representation"])
    if graph_representation not in {
        GRAPH_REPRESENTATION_LINE_DIGRAPH,
        GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    }:
        raise UnsupportedPipelineOptionError(
            f"Unsupported {field_name}.graph_representation: {graph_representation!r}."
        )
    return ModularPipelineSelection(
        feature_creation=parse_persisted_feature_creation(
            payload["feature_creation"],
            field_name=f"{field_name}.feature_creation",
        ),
        feature_alignment=str(payload["feature_alignment"]),
        graph_representation=graph_representation,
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
    """Raise ValueError if the options of a GCL configuration are not supported."""
    compatibility = evaluate_modular_pipeline_selection(selection)
    if not compatibility.executable:
        reasons = "; ".join(compatibility.reasons) or "unknown incompatibility"
        raise ValueError(
            f"GCL configuration with options {selection.to_dict()} is not executable on the "
            f"{surface}: {reasons}."
        )
    return compatibility
