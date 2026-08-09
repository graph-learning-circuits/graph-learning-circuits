"""The on-disk layout of a cached feature bank, and how training walks it.

Features are extracted once and cached, so no benchmark model has to stay
resident while the graph learner trains.
A bank stores one manifest per case, recording every shard, its tensors, and
the graph they belong to, so an incompatible bank fails on load rather than
part-way through a run.

Cases contribute wildly different numbers of examples, so the step plan visits
each case equally often instead of sampling examples uniformly, which would
let the largest cases dominate.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import random
from dataclasses import dataclass, field
from enum import Enum
import fcntl
import hashlib
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Iterable, Mapping, Optional

import torch

from mi.file_io import atomic_write_text as _atomic_write_text
from mi.file_io import sha256_file as _sha256_file


class FeatureBankPool(str, Enum):
    """Named feature-bank pools for support/query and behavioral evaluation."""

    TRAIN_SUPPORT = "train_support"
    TRAIN_QUERY = "train_query"
    VAL_SUPPORT = "val_support"
    VAL_QUERY = "val_query"
    TRAIN_BEHAVIOR = "train_behavior"
    VAL_BEHAVIOR = "val_behavior"
    TEST_SUPPORT = "test_support"
    TEST_QUERY = "test_query"
    TEST_BEHAVIOR = "test_behavior"


FEATURE_BANK_POOL_ORDER: tuple[FeatureBankPool, ...] = (
    FeatureBankPool.TRAIN_SUPPORT,
    FeatureBankPool.TRAIN_QUERY,
    FeatureBankPool.TRAIN_BEHAVIOR,
    FeatureBankPool.VAL_SUPPORT,
    FeatureBankPool.VAL_QUERY,
    FeatureBankPool.VAL_BEHAVIOR,
    FeatureBankPool.TEST_SUPPORT,
    FeatureBankPool.TEST_QUERY,
    FeatureBankPool.TEST_BEHAVIOR,
)


@dataclass(frozen=True)
class FeatureTensorSpec:
    """Metadata for one tensor stored inside a feature-bank shard."""

    key: str
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FeatureTensorSpec":
        shape = payload.get("shape")
        if not isinstance(shape, list):
            raise TypeError("FeatureTensorSpec.shape must be a JSON list.")
        return cls(
            key=str(payload["key"]),
            shape=tuple(int(dim) for dim in shape),
            dtype=str(payload["dtype"]),
        )


@dataclass(frozen=True)
class FeatureBankShard:
    """One serialized pool shard inside a per-case feature bank."""

    pool: FeatureBankPool
    relative_path: str
    example_count: int
    tensors: tuple[FeatureTensorSpec, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "pool": self.pool.value,
            "relative_path": self.relative_path,
            "example_count": self.example_count,
            "tensors": [tensor.to_dict() for tensor in self.tensors],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FeatureBankShard":
        tensors = payload.get("tensors")
        if not isinstance(tensors, list):
            raise TypeError("FeatureBankShard.tensors must be a JSON list.")
        return cls(
            pool=FeatureBankPool(str(payload["pool"])),
            relative_path=str(payload["relative_path"]),
            example_count=int(payload["example_count"]),
            tensors=tuple(FeatureTensorSpec.from_dict(item) for item in tensors),
        )


@dataclass(frozen=True)
class FeatureBankGraphSpec:
    """Metadata for the graph object shared by all pools of one case."""

    relative_path: str
    num_nodes: int
    num_edges: int
    graph_hash: str | None = None

    def compatible_with(self, other: "FeatureBankGraphSpec") -> bool:
        """Whether two pools describe the same graph and so belong to one case."""
        if (
            self.relative_path != other.relative_path
            or self.num_nodes != other.num_nodes
            or self.num_edges != other.num_edges
        ):
            return False
        if self.graph_hash is None or other.graph_hash is None:
            return self.graph_hash is None and other.graph_hash is None
        return self.graph_hash == other.graph_hash

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "relative_path": self.relative_path,
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
        }
        if self.graph_hash is not None:
            payload["graph_hash"] = self.graph_hash
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FeatureBankGraphSpec":
        return cls(
            relative_path=str(payload["relative_path"]),
            num_nodes=int(payload["num_nodes"]),
            num_edges=int(payload["num_edges"]),
            graph_hash=(
                None
                if payload.get("graph_hash") is None
                else str(payload["graph_hash"])
            ),
        )


FeatureBankMetadataValue = str | int | float | bool | None


class LineGraphGradientFamily(str, Enum):
    """Gradient-family variants for line-graph feature banks."""

    SINGLE_POINT = "single_point"
    CLEAN_CORRUPTED = "clean_corrupted"
    IG_INPUTS = "ig_inputs"
    IG_ACTIVATIONS = "ig_activations"


class LineGraphRepresentationKind(str, Enum):
    """Lifted feature-bank representation families."""

    RAW_COMPONENT = "raw_component"
    LIFTED_SVD = "lifted_svd"


class LineGraphSupportStructure(str, Enum):
    """How support examples are represented inside one feature bank."""

    EXPLICIT = "explicit"
    HIERARCHICAL = "hierarchical"


class LineGraphPositionAxisKind(str, Enum):
    """How sequence position is represented in one feature bank."""

    POOLED = "pooled"
    EXPLICIT_MASKED = "explicit_masked"


class LineGraphInputBoundaryKind(str, Enum):
    """How the input boundary is represented in the source space."""

    HISTOGRAM = "histogram"
    TOKEN_POSITION_COEFFICIENTS = "token_position_coefficients"


class LineGraphPathAxisKind(str, Enum):
    """Whether path samples are absent or explicitly represented."""

    SINGLETON = "singleton"
    EXPLICIT_BANK = "explicit_bank"


INTERPBENCH_RAW_FEATURE_VERSION = "interpbench_raw_component"
MIB_RAW_FEATURE_VERSION = "mib_raw_component"
INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE = 4
INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE = 4
INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE = 1
INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE = 1
INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT = 100
INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT = 100
INTERPBENCH_CLEAN_SAMPLE_SEED = 42
INTERPBENCH_CORRUPT_SAMPLE_SEED = 43

_RETIRED_FEATURE_VERSIONS: frozenset[str] = frozenset(
    {
        "interpbench_raw_component_v4",
        "interpbench_raw_v1",
        "mib_raw_component_v3",
        "mib_raw_v1",
    }
)


GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT = "grouped_edge_component_states"
GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT = (
    "grouped_edge_component_states_complete_roles"
)
_SUPPORTED_GROUPED_EDGE_DYNAMIC_PAYLOAD_FORMATS = {
    GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
}


def canonicalize_feature_version(feature_version: str) -> str:
    """Strip a feature-version label, raising on a retired one.

    An unrecognized label passes through: only versions whose meaning has
    changed are listed and rejected.
    """
    normalized = str(feature_version).strip()
    if normalized in _RETIRED_FEATURE_VERSIONS:
        raise ValueError(
            f"Retired feature_version {normalized!r} is no longer accepted; "
            "rebuild or restage the feature bank with the canonical semantic "
            "feature-version label."
        )
    return normalized


@dataclass(frozen=True)
class LineGraphFeatureMetadata:
    """What a bank's tensors mean, recorded so a mismatch is caught on load.

    Two banks can hold identically shaped tensors that carry different
    quantities -- a different gradient family, a different position axis, a
    different input boundary.
    Recording those choices is what stops a checkpoint trained on one bank from
    loading against the other.
    """

    dynamic_payload_format: str = GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT
    gradient_family: LineGraphGradientFamily = LineGraphGradientFamily.SINGLE_POINT
    representation_kind: LineGraphRepresentationKind = (
        LineGraphRepresentationKind.RAW_COMPONENT
    )
    support_structure: LineGraphSupportStructure = LineGraphSupportStructure.EXPLICIT
    position_axis_kind: LineGraphPositionAxisKind = LineGraphPositionAxisKind.EXPLICIT_MASKED
    input_boundary_kind: LineGraphInputBoundaryKind = (
        LineGraphInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS
    )
    path_axis_kind: LineGraphPathAxisKind = LineGraphPathAxisKind.SINGLETON
    path_steps: int = 1
    path_schedule: str = "single_point"

    def __post_init__(self) -> None:
        if self.dynamic_payload_format not in _SUPPORTED_GROUPED_EDGE_DYNAMIC_PAYLOAD_FORMATS:
            raise ValueError(
                "LineGraphFeatureMetadata.dynamic_payload_format must be one of "
                f"{tuple(sorted(_SUPPORTED_GROUPED_EDGE_DYNAMIC_PAYLOAD_FORMATS))}; "
                f"got {self.dynamic_payload_format!r}."
            )
        if self.path_steps <= 0:
            raise ValueError("LineGraphFeatureMetadata.path_steps must be positive.")

    def to_metadata_dict(
        self,
        *,
        extra: Mapping[str, FeatureBankMetadataValue] | None = None,
    ) -> dict[str, FeatureBankMetadataValue]:
        metadata: dict[str, FeatureBankMetadataValue] = {
            "dynamic_payload_format": self.dynamic_payload_format,
            "gradient_family": self.gradient_family.value,
            "representation_kind": self.representation_kind.value,
            "support_structure": self.support_structure.value,
            "position_axis_kind": self.position_axis_kind.value,
            "input_boundary_kind": self.input_boundary_kind.value,
            "path_axis_kind": self.path_axis_kind.value,
            "path_schedule_steps": int(self.path_steps),
            "path_schedule_kind": self.path_schedule,
        }
        if extra is not None:
            metadata.update(dict(extra))
        return metadata

    @classmethod
    def from_metadata(
        cls,
        metadata: Mapping[str, FeatureBankMetadataValue],
    ) -> "LineGraphFeatureMetadata":
        dynamic_payload_format = str(
            metadata.get(
                "dynamic_payload_format",
                GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
            )
        )
        gradient_family = LineGraphGradientFamily(
            str(metadata.get("gradient_family", LineGraphGradientFamily.SINGLE_POINT.value))
        )
        representation_kind = LineGraphRepresentationKind(
            str(
                metadata.get(
                    "representation_kind",
                    LineGraphRepresentationKind.RAW_COMPONENT.value,
                )
            )
        )
        support_structure = LineGraphSupportStructure(
            str(metadata.get("support_structure", LineGraphSupportStructure.EXPLICIT.value))
        )
        position_axis_kind = LineGraphPositionAxisKind(
            str(
                metadata.get(
                    "position_axis_kind",
                    LineGraphPositionAxisKind.EXPLICIT_MASKED.value,
                )
            )
        )
        input_boundary_kind = LineGraphInputBoundaryKind(
            str(
                metadata.get(
                    "input_boundary_kind",
                    LineGraphInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS.value,
                )
            )
        )
        path_axis_kind = LineGraphPathAxisKind(
            str(metadata.get("path_axis_kind", LineGraphPathAxisKind.SINGLETON.value))
        )
        raw_path_steps = metadata.get("path_schedule_steps", 1)
        if isinstance(raw_path_steps, bool):
            raise TypeError("Feature-bank metadata path_steps must be an integer, not bool.")
        path_steps = int(raw_path_steps)
        path_schedule = str(metadata.get("path_schedule_kind", "single_point"))
        return cls(
            dynamic_payload_format=dynamic_payload_format,
            gradient_family=gradient_family,
            representation_kind=representation_kind,
            support_structure=support_structure,
            position_axis_kind=position_axis_kind,
            input_boundary_kind=input_boundary_kind,
            path_axis_kind=path_axis_kind,
            path_steps=path_steps,
            path_schedule=path_schedule,
        )

    def matches(self, other: "LineGraphFeatureMetadata") -> bool:
        return self == other


FEATURE_BANK_METADATA_DYNAMIC_PAYLOAD_FORMAT = "dynamic_payload_format"
FEATURE_BANK_METADATA_GRADIENT_FAMILY = "gradient_family"
FEATURE_BANK_METADATA_REPRESENTATION_KIND = "representation_kind"
FEATURE_BANK_METADATA_SUPPORT_STRUCTURE = "support_structure"
FEATURE_BANK_METADATA_POSITION_AXIS_KIND = "position_axis_kind"
FEATURE_BANK_METADATA_INPUT_BOUNDARY_KIND = "input_boundary_kind"
FEATURE_BANK_METADATA_PATH_AXIS_KIND = "path_axis_kind"
FEATURE_BANK_METADATA_PATH_SCHEDULE_KIND = "path_schedule_kind"
FEATURE_BANK_METADATA_PATH_SCHEDULE_STEPS = "path_schedule_steps"

LINE_GRAPH_FEATURE_METADATA_KEYS: tuple[str, ...] = (
    FEATURE_BANK_METADATA_DYNAMIC_PAYLOAD_FORMAT,
    FEATURE_BANK_METADATA_GRADIENT_FAMILY,
    FEATURE_BANK_METADATA_REPRESENTATION_KIND,
    FEATURE_BANK_METADATA_SUPPORT_STRUCTURE,
    FEATURE_BANK_METADATA_POSITION_AXIS_KIND,
    FEATURE_BANK_METADATA_INPUT_BOUNDARY_KIND,
    FEATURE_BANK_METADATA_PATH_AXIS_KIND,
    FEATURE_BANK_METADATA_PATH_SCHEDULE_KIND,
    FEATURE_BANK_METADATA_PATH_SCHEDULE_STEPS,
)

GROUND_TRUTH_FEATURE_BANK_METADATA_KEYS: tuple[str, ...] = (
    "ground_truth_provenance",
    "ground_truth_format",
    "ground_truth_reference",
    "ground_truth_evaluation",
)


def missing_line_graph_feature_metadata_keys(
    metadata: Mapping[str, object],
    *,
    keys: Iterable[str] = LINE_GRAPH_FEATURE_METADATA_KEYS,
) -> tuple[str, ...]:
    """Return which line-graph feature-contract keys are absent from one metadata mapping."""
    present_keys = {str(key) for key in metadata}
    return tuple(str(key) for key in keys if str(key) not in present_keys)


def require_complete_line_graph_feature_metadata(
    metadata: Mapping[str, object],
    *,
    surface: str,
) -> LineGraphFeatureMetadata:
    """Load line-graph feature metadata while failing closed on missing contract keys."""
    missing_keys = missing_line_graph_feature_metadata_keys(metadata)
    if missing_keys:
        raise ValueError(
            f"{surface} is missing required line-graph feature-contract metadata keys: "
            + ", ".join(missing_keys)
        )
    return LineGraphFeatureMetadata.from_metadata(metadata)


def default_line_graph_feature_metadata(
    *,
    dynamic_payload_format: str = GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    gradient_family: LineGraphGradientFamily = LineGraphGradientFamily.SINGLE_POINT,
    representation_kind: LineGraphRepresentationKind = (
        LineGraphRepresentationKind.RAW_COMPONENT
    ),
    support_structure: LineGraphSupportStructure = LineGraphSupportStructure.EXPLICIT,
    position_axis_kind: LineGraphPositionAxisKind = LineGraphPositionAxisKind.EXPLICIT_MASKED,
    input_boundary_kind: LineGraphInputBoundaryKind = (
        LineGraphInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS
    ),
    path_axis_kind: LineGraphPathAxisKind = LineGraphPathAxisKind.SINGLETON,
    path_schedule_kind: str = "single_point",
    path_schedule_steps: int | None = 1,
) -> dict[str, FeatureBankMetadataValue]:
    """Return the standard metadata block for one line-graph feature bank."""
    if path_schedule_steps is None:
        resolved_path_steps = 1
    else:
        resolved_path_steps = int(path_schedule_steps)
    return LineGraphFeatureMetadata(
        dynamic_payload_format=str(dynamic_payload_format),
        gradient_family=LineGraphGradientFamily(gradient_family),
        representation_kind=LineGraphRepresentationKind(representation_kind),
        support_structure=LineGraphSupportStructure(support_structure),
        position_axis_kind=LineGraphPositionAxisKind(position_axis_kind),
        input_boundary_kind=LineGraphInputBoundaryKind(input_boundary_kind),
        path_axis_kind=LineGraphPathAxisKind(path_axis_kind),
        path_steps=resolved_path_steps,
        path_schedule=str(path_schedule_kind),
    ).to_metadata_dict()


def shared_feature_bank_metadata(
    manifests: Iterable["FeatureBankCaseManifest"],
    *,
    keys: Iterable[str] = LINE_GRAPH_FEATURE_METADATA_KEYS,
) -> dict[str, FeatureBankMetadataValue]:
    """Return one normalized shared line-graph feature-bank contract."""
    manifest_list = list(manifests)
    if not manifest_list:
        return default_line_graph_feature_metadata()
    resolved_keys = tuple(str(key) for key in keys)
    resolved_by_case = {
        manifest.case_id: LineGraphFeatureMetadata.from_metadata(manifest.metadata).to_metadata_dict()
        for manifest in manifest_list
    }
    first_case_id = manifest_list[0].case_id
    shared = {
        key: resolved_by_case[first_case_id][key]
        for key in resolved_keys
    }
    mismatches: list[str] = []
    for case_id, resolved in resolved_by_case.items():
        for key in resolved_keys:
            if resolved[key] != shared[key]:
                mismatches.append(
                    f"{case_id}:{key}={resolved[key]!r} expected {shared[key]!r}"
                )
    if mismatches:
        raise ValueError(
            "Feature-bank metadata mismatch for "
            + ", ".join(sorted(mismatches))
        )
    return shared


def _ground_truth_metadata_subset(
    metadata: Mapping[str, FeatureBankMetadataValue],
) -> dict[str, FeatureBankMetadataValue]:
    return {
        key: metadata[key]
        for key in GROUND_TRUTH_FEATURE_BANK_METADATA_KEYS
        if key in metadata
    }


def _unknown_ground_truth_metadata_keys(
    metadata: Mapping[str, FeatureBankMetadataValue],
) -> tuple[str, ...]:
    allowed = set(GROUND_TRUTH_FEATURE_BANK_METADATA_KEYS)
    return tuple(
        sorted(
            str(key)
            for key in metadata
            if str(key).startswith("ground_truth_") and str(key) not in allowed
        )
    )


def _is_mib_serialized_ground_truth_metadata(
    metadata: Mapping[str, FeatureBankMetadataValue],
) -> bool:
    return (
        metadata.get("ground_truth_provenance") == "mib_hf_interpbench_graph_json"
        and metadata.get("ground_truth_format")
        == "autocircuit_edge_mask_mapped_from_mib_eap_graph"
        and metadata.get("ground_truth_reference")
        == "hf://mib-bench/interpbench/interpbench_graph.json"
        and metadata.get("ground_truth_evaluation") == "mib_auroc"
    )


def _is_mib_unserialized_ground_truth_metadata(
    metadata: Mapping[str, FeatureBankMetadataValue],
) -> bool:
    return (
        metadata.get("ground_truth_provenance")
        == "mib_hf_interpbench_graph_json_not_serialized"
        and metadata.get("ground_truth_format") == "mib_eap_graph"
        and metadata.get("ground_truth_reference")
        == "hf://mib-bench/interpbench/interpbench_graph.json"
        and metadata.get("ground_truth_evaluation") == "mib_auroc"
    )


def _is_behavior_only_ground_truth_metadata(
    metadata: Mapping[str, FeatureBankMetadataValue],
) -> bool:
    return (
        metadata.get("ground_truth_provenance") == "none_behavior_only"
        and metadata.get("ground_truth_format") == "none"
        and metadata.get("ground_truth_reference") == ""
        and metadata.get("ground_truth_evaluation") == "cmd_cpr"
    )


def _is_interpbench_ground_truth_metadata(
    metadata: Mapping[str, FeatureBankMetadataValue],
) -> bool:
    return (
        metadata.get("ground_truth_provenance") == "interpbench_edges_pkl"
        and metadata.get("ground_truth_format") == "autocircuit_edge_mask"
        and metadata.get("ground_truth_reference") == "staged InterpBench edges.pkl"
        and metadata.get("ground_truth_evaluation") == "auroc"
    )


def _require_valid_ground_truth_metadata(
    metadata: Mapping[str, FeatureBankMetadataValue],
    *,
    benchmark: str,
    case_id: str,
) -> None:
    unknown = _unknown_ground_truth_metadata_keys(metadata)
    if unknown:
        raise ValueError(
            "Cannot merge feature-bank manifests with unknown ground-truth metadata keys: "
            + ", ".join(unknown)
        )
    subset = _ground_truth_metadata_subset(metadata)
    if not subset:
        return
    missing = [
        key
        for key in GROUND_TRUTH_FEATURE_BANK_METADATA_KEYS
        if key not in subset
    ]
    if missing:
        raise ValueError(
            "Cannot merge feature-bank manifests with incomplete ground-truth metadata: "
            + ", ".join(missing)
        )
    if benchmark == "mib":
        if case_id == "interpbench_ioi":
            if (
                _is_mib_serialized_ground_truth_metadata(subset)
                or _is_mib_unserialized_ground_truth_metadata(subset)
            ):
                return
        elif _is_behavior_only_ground_truth_metadata(subset):
            return
    elif benchmark == "interpbench":
        if _is_interpbench_ground_truth_metadata(subset):
            return
    raise ValueError(
        "Cannot merge feature-bank manifests with unsupported ground-truth metadata."
    )


def _merge_ground_truth_metadata(
    existing_metadata: Mapping[str, FeatureBankMetadataValue],
    incoming_metadata: Mapping[str, FeatureBankMetadataValue],
    *,
    benchmark: str,
    case_id: str,
) -> dict[str, FeatureBankMetadataValue]:
    """Merge ground-truth provenance, keeping a serialized mask over a claim of one."""
    existing = _ground_truth_metadata_subset(existing_metadata)
    incoming = _ground_truth_metadata_subset(incoming_metadata)
    if _unknown_ground_truth_metadata_keys(existing_metadata):
        _require_valid_ground_truth_metadata(
            existing_metadata,
            benchmark=benchmark,
            case_id=case_id,
        )
    if _unknown_ground_truth_metadata_keys(incoming_metadata):
        _require_valid_ground_truth_metadata(
            incoming_metadata,
            benchmark=benchmark,
            case_id=case_id,
        )
    if benchmark == "mib" and case_id != "interpbench_ioi":
        if not existing and not incoming:
            return {}
        if incoming and _is_behavior_only_ground_truth_metadata(incoming):
            return incoming
        if existing and _is_behavior_only_ground_truth_metadata(existing) and not incoming:
            return existing
        raise ValueError(
            "Cannot merge feature-bank manifests with unsupported ground-truth metadata."
        )
    if benchmark == "mib" and case_id == "interpbench_ioi":
        if (
            existing
            and _is_behavior_only_ground_truth_metadata(existing)
            and (
                _is_mib_serialized_ground_truth_metadata(incoming)
                or _is_mib_unserialized_ground_truth_metadata(incoming)
            )
        ):
            return incoming
    _require_valid_ground_truth_metadata(
        existing_metadata,
        benchmark=benchmark,
        case_id=case_id,
    )
    _require_valid_ground_truth_metadata(
        incoming_metadata,
        benchmark=benchmark,
        case_id=case_id,
    )
    if not existing:
        return incoming
    if not incoming:
        return existing
    if existing == incoming:
        return existing
    if (
        _is_behavior_only_ground_truth_metadata(existing)
        and _is_mib_serialized_ground_truth_metadata(incoming)
    ):
        return incoming
    if (
        _is_mib_serialized_ground_truth_metadata(existing)
        and _is_behavior_only_ground_truth_metadata(incoming)
    ):
        return existing
    if (
        _is_mib_unserialized_ground_truth_metadata(existing)
        and _is_mib_serialized_ground_truth_metadata(incoming)
    ):
        return incoming
    if (
        _is_mib_serialized_ground_truth_metadata(existing)
        and _is_mib_unserialized_ground_truth_metadata(incoming)
    ):
        return existing
    raise ValueError(
        "Cannot merge feature-bank manifests with different ground-truth metadata."
    )


def _merge_feature_bank_metadata(
    existing_metadata: Mapping[str, FeatureBankMetadataValue],
    incoming_metadata: Mapping[str, FeatureBankMetadataValue],
    *,
    benchmark: str,
    case_id: str,
) -> dict[str, FeatureBankMetadataValue]:
    metadata = {**existing_metadata, **incoming_metadata}
    ground_truth_metadata = _merge_ground_truth_metadata(
        existing_metadata,
        incoming_metadata,
        benchmark=benchmark,
        case_id=case_id,
    )
    for key in GROUND_TRUTH_FEATURE_BANK_METADATA_KEYS:
        metadata.pop(key, None)
    metadata.update(ground_truth_metadata)
    return metadata


@dataclass(frozen=True)
class FeatureBankCaseManifest:
    """Manifest for one benchmark case inside an offline feature bank."""

    benchmark: str
    case_id: str
    feature_version: str
    graph: FeatureBankGraphSpec
    shards: tuple[FeatureBankShard, ...]
    metadata: dict[str, FeatureBankMetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "feature_version",
            canonicalize_feature_version(self.feature_version),
        )
        seen_pools: set[FeatureBankPool] = set()
        for shard in self.shards:
            if shard.pool in seen_pools:
                raise ValueError(f"Duplicate feature-bank shard for pool {shard.pool.value!r}.")
            seen_pools.add(shard.pool)
        _validate_feature_bank_manifest_relative_paths(self)

    def shard_for(self, pool: FeatureBankPool) -> FeatureBankShard:
        for shard in self.shards:
            if shard.pool is pool:
                return shard
        raise KeyError(f"No shard registered for pool {pool.value!r}.")

    def available_pools(self) -> tuple[FeatureBankPool, ...]:
        return tuple(shard.pool for shard in self.shards)

    def missing_pools(
        self,
        pools: Iterable[FeatureBankPool] = FEATURE_BANK_POOL_ORDER,
    ) -> tuple[FeatureBankPool, ...]:
        available = set(self.available_pools())
        return tuple(pool for pool in pools if pool not in available)

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark": self.benchmark,
            "case_id": self.case_id,
            "feature_version": self.feature_version,
            "graph": self.graph.to_dict(),
            "shards": [shard.to_dict() for shard in self.shards],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FeatureBankCaseManifest":
        graph = payload.get("graph")
        shards = payload.get("shards")
        metadata = payload.get("metadata", {})
        if not isinstance(graph, Mapping):
            raise TypeError("FeatureBankCaseManifest.graph must be a JSON object.")
        if not isinstance(shards, list):
            raise TypeError("FeatureBankCaseManifest.shards must be a JSON list.")
        if not isinstance(metadata, Mapping):
            raise TypeError("FeatureBankCaseManifest.metadata must be a JSON object.")
        return cls(
            benchmark=str(payload["benchmark"]),
            case_id=str(payload["case_id"]),
            feature_version=str(payload["feature_version"]),
            graph=FeatureBankGraphSpec.from_dict(graph),
            shards=tuple(FeatureBankShard.from_dict(item) for item in shards),
            metadata={str(key): value for key, value in metadata.items()},
        )


@dataclass(frozen=True)
class FeatureBankLayout:
    """Stable path layout for cached raw feature banks."""

    root: Path

    def case_dir(self, benchmark: str, case_id: str) -> Path:
        return self.root / benchmark / case_id

    def manifest_path(self, benchmark: str, case_id: str) -> Path:
        return self.case_dir(benchmark, case_id) / "manifest.json"

    def graph_path(self, benchmark: str, case_id: str) -> Path:
        return self.case_dir(benchmark, case_id) / "graph.pt"

    def pool_path(self, benchmark: str, case_id: str, pool: FeatureBankPool) -> Path:
        return self.case_dir(benchmark, case_id) / f"{pool.value}.pt"


def feature_bank_case_content_hash(
    layout: FeatureBankLayout,
    benchmark: str,
    case_id: str,
) -> dict[str, object]:
    """Return one manifest-backed content hash for a cached feature-bank case."""
    manifest = load_feature_bank_manifest(layout, benchmark, case_id)
    case_dir = layout.case_dir(benchmark, case_id)
    manifest_path = layout.manifest_path(benchmark, case_id)
    file_hashes: dict[str, str] = {
        "manifest.json": _sha256_file(manifest_path),
    }
    graph_relative_path = str(manifest.graph.relative_path).strip()
    if not graph_relative_path:
        raise ValueError(
            "Feature-bank manifests must record one non-empty graph relative_path to build "
            "a content identity."
        )
    graph_path = case_dir / graph_relative_path
    if not graph_path.exists():
        raise FileNotFoundError(
            "Missing feature-bank graph while building content identity for "
            f"{benchmark}/{case_id}: {graph_path}"
        )
    file_hashes[graph_relative_path] = _sha256_file(graph_path)
    for shard in manifest.shards:
        relative_path = str(shard.relative_path).strip()
        if not relative_path:
            raise ValueError(
                "Feature-bank shard manifests must record one non-empty relative_path to build "
                "a content identity."
            )
        shard_path = case_dir / relative_path
        if not shard_path.exists():
            raise FileNotFoundError(
                "Missing feature-bank shard while building content identity for "
                f"{benchmark}/{case_id}: {shard_path}"
            )
        file_hashes[relative_path] = _sha256_file(shard_path)
    combined = hashlib.sha256()
    for relative_path in sorted(file_hashes):
        combined.update(relative_path.encode("utf-8"))
        combined.update(b"\0")
        combined.update(file_hashes[relative_path].encode("utf-8"))
        combined.update(b"\0")
    return {
        "manifest_sha256": file_hashes["manifest.json"],
        "content_sha256": combined.hexdigest(),
        "file_sha256": file_hashes,
    }


def write_feature_bank_manifest(layout: FeatureBankLayout, manifest: FeatureBankCaseManifest) -> Path:
    path = layout.manifest_path(manifest.benchmark, manifest.case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        path,
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
    )
    return path


def atomic_torch_save(
    path: Path | str,
    payload: object,
) -> Path:
    """Serialize to a temporary file and rename, so no reader sees a partial shard."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, destination)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return destination


def merge_feature_bank_manifest(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
    *,
    before_write: Callable[[FeatureBankCaseManifest], None] | None = None,
) -> FeatureBankCaseManifest:
    """Merge a partial manifest into whatever is already on disk for that case.

    The two must agree on benchmark, case, feature version, graph spec, and
    metadata; disagreement raises, in place of producing a bank whose shards
    describe different feature contracts.
    Shards merge by pool, an incoming shard replacing any existing one.
    The callback runs after validation and before the merged manifest is
    published, so it can write the shard files the manifest is about to name.
    """
    path = layout.manifest_path(manifest.benchmark, manifest.case_id)
    lock_path = path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if path.exists():
            existing = load_feature_bank_manifest(layout, manifest.benchmark, manifest.case_id)
            if existing.feature_version != manifest.feature_version:
                raise ValueError(
                    "Cannot merge feature-bank manifests with different feature versions: "
                    f"{existing.feature_version!r} vs {manifest.feature_version!r}."
                )
            if not existing.graph.compatible_with(manifest.graph):
                raise ValueError(
                    "Cannot merge feature-bank manifests with different graph specs."
                )
            existing_contract = LineGraphFeatureMetadata.from_metadata(
                existing.metadata
            ).to_metadata_dict()
            incoming_contract = LineGraphFeatureMetadata.from_metadata(
                manifest.metadata
            ).to_metadata_dict()
            if existing_contract != incoming_contract:
                raise ValueError(
                    "Cannot merge feature-bank manifests with different contract metadata."
                )
            contract_keys = set(LINE_GRAPH_FEATURE_METADATA_KEYS)
            existing_extra = {
                key: value
                for key, value in existing.metadata.items()
                if (
                    key not in contract_keys
                    and key not in GROUND_TRUTH_FEATURE_BANK_METADATA_KEYS
                )
            }
            incoming_extra = {
                key: value
                for key, value in manifest.metadata.items()
                if (
                    key not in contract_keys
                    and key not in GROUND_TRUTH_FEATURE_BANK_METADATA_KEYS
                )
            }
            if existing_extra != incoming_extra:
                raise ValueError(
                    "Cannot merge feature-bank manifests with different non-contract metadata."
                )
            merged_metadata = _merge_feature_bank_metadata(
                existing.metadata,
                manifest.metadata,
                benchmark=manifest.benchmark,
                case_id=manifest.case_id,
            )
            merged_shards = {shard.pool: shard for shard in existing.shards}
            for shard in manifest.shards:
                merged_shards[shard.pool] = shard
            ordered_shards = tuple(
                merged_shards[pool]
                for pool in FEATURE_BANK_POOL_ORDER
                if pool in merged_shards
            )
            merged = FeatureBankCaseManifest(
                benchmark=manifest.benchmark,
                case_id=manifest.case_id,
                feature_version=manifest.feature_version,
                graph=manifest.graph,
                shards=ordered_shards,
                metadata=merged_metadata,
            )
        else:
            _require_valid_ground_truth_metadata(
                manifest.metadata,
                benchmark=manifest.benchmark,
                case_id=manifest.case_id,
            )
            merged = manifest

        if before_write is not None:
            before_write(merged)
        write_feature_bank_manifest(layout, merged)
        return merged


def load_feature_bank_manifest(
    layout: FeatureBankLayout,
    benchmark: str,
    case_id: str,
) -> FeatureBankCaseManifest:
    path = layout.manifest_path(benchmark, case_id)
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected JSON object in {path}, got {type(payload).__name__}.")
    manifest = FeatureBankCaseManifest.from_dict(payload)
    _validate_feature_bank_manifest_location(
        manifest,
        expected_benchmark=benchmark,
        expected_case_id=case_id,
        manifest_path=path,
    )
    return manifest


def list_feature_bank_manifests(
    layout: FeatureBankLayout,
    benchmark: Optional[str] = None,
) -> list[FeatureBankCaseManifest]:
    """List manifests present under a feature-bank root."""
    roots = [layout.root / benchmark] if benchmark is not None else [
        child for child in sorted(layout.root.iterdir()) if child.is_dir()
    ]
    manifests: list[FeatureBankCaseManifest] = []
    for root in roots:
        if not root.exists():
            continue
        for case_dir in sorted(root.iterdir()):
            if not case_dir.is_dir():
                continue
            manifest_path = case_dir / "manifest.json"
            if manifest_path.exists():
                payload = json.loads(manifest_path.read_text())
                if not isinstance(payload, Mapping):
                    raise TypeError(
                        f"Expected JSON object in {manifest_path}, got {type(payload).__name__}."
                    )
                manifest = FeatureBankCaseManifest.from_dict(payload)
                _validate_feature_bank_manifest_location(
                    manifest,
                    expected_benchmark=root.name,
                    expected_case_id=case_dir.name,
                    manifest_path=manifest_path,
                )
                manifests.append(manifest)
    return manifests


def _validate_feature_bank_manifest_location(
    manifest: FeatureBankCaseManifest,
    *,
    expected_benchmark: str,
    expected_case_id: str,
    manifest_path: Path,
) -> None:
    """Raise if a manifest's own benchmark and case disagree with where it was found."""
    expected_case = str(expected_case_id)
    if manifest.benchmark != str(expected_benchmark) or manifest.case_id != expected_case:
        raise ValueError(
            "Feature-bank manifest identity does not match its path: "
            f"path={manifest_path} expected={expected_benchmark}/{expected_case} "
            f"payload={manifest.benchmark}/{manifest.case_id}."
        )


def _validate_feature_bank_manifest_relative_paths(
    manifest: FeatureBankCaseManifest,
) -> None:
    """Raise on an absolute or ``..``-bearing shard path.

    Shard paths are resolved against the bank root, so either would let a
    manifest name a file outside the bank it belongs to.
    """
    _validate_feature_bank_relative_path(
        manifest.graph.relative_path,
        field_name="graph.relative_path",
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
    )
    for shard in manifest.shards:
        _validate_feature_bank_relative_path(
            shard.relative_path,
            field_name=f"shard[{shard.pool.value}].relative_path",
            benchmark=manifest.benchmark,
            case_id=manifest.case_id,
        )


def _validate_feature_bank_relative_path(
    relative_path: str,
    *,
    field_name: str,
    benchmark: str,
    case_id: str,
) -> None:
    raw_path = str(relative_path)
    path = raw_path.strip()
    posix_path = PurePosixPath(path)
    invalid_parts = {"", ".", ".."}
    if (
        not path
        or path != raw_path
        or "\\" in path
        or ":" in path
        or posix_path.is_absolute()
        or any(part in invalid_parts for part in posix_path.parts)
    ):
        raise ValueError(
            "Feature-bank manifest artifact paths must be non-empty POSIX-relative "
            "paths without parent traversal; "
            f"{benchmark}/{case_id} has {field_name}={relative_path!r}."
        )


def build_case_balanced_step_plan(
    case_ids: Iterable[str],
    *,
    cases_per_step: int,
    cycles: int = 1,
    seed: int = 0,
    drop_last: bool = False,
) -> list[tuple[str, ...]]:
    """Plan optimizer steps that visit every case equally often.

    Each cycle shuffles the cases, visits each exactly once, and groups them
    into tuples of ``cases_per_step``.
    A case contributing many examples therefore gets no more gradient steps
    than one contributing few.

    ``drop_last`` discards a trailing short group, which costs the cases that
    land in it one step per cycle.
    Raises ``ValueError`` unless both ``cases_per_step`` and ``cycles`` are
    positive.
    """
    if cases_per_step <= 0:
        raise ValueError("cases_per_step must be positive.")
    if cycles <= 0:
        raise ValueError("cycles must be positive.")

    case_list = sorted(str(case_id) for case_id in case_ids)
    if not case_list:
        return []

    rng = random.Random(seed)
    steps: list[tuple[str, ...]] = []
    for _ in range(cycles):
        shuffled = list(case_list)
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled), cases_per_step):
            chunk = tuple(shuffled[start:start + cases_per_step])
            if drop_last and len(chunk) < cases_per_step:
                continue
            steps.append(chunk)
    return steps


def tensor_specs_from_payload(payload: Mapping[str, object]) -> tuple[FeatureTensorSpec, ...]:
    """Infer manifest tensor specs from a tensor-only shard payload."""
    specs: list[FeatureTensorSpec] = []
    for key, value in payload.items():
        if not torch.is_tensor(value):
            raise TypeError(
                "Feature-bank shard payloads must contain tensors only for manifest inference; "
                f"key {key!r} has type {type(value).__name__}."
            )
        specs.append(
            FeatureTensorSpec(
                key=str(key),
                shape=tuple(int(dim) for dim in value.shape),
                dtype=str(value.dtype).replace("torch.", ""),
            )
        )
    return tuple(specs)


__all__ = [
    "atomic_torch_save",
    "canonicalize_feature_version",
    "feature_bank_case_content_hash",
    "FeatureBankCaseManifest",
    "FeatureBankGraphSpec",
    "FeatureBankLayout",
    "FeatureBankPool",
    "FEATURE_BANK_POOL_ORDER",
    "FeatureBankShard",
    "FeatureTensorSpec",
    "GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT",
    "GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT",
    "INTERPBENCH_RAW_FEATURE_VERSION",
    "MIB_RAW_FEATURE_VERSION",
    "build_case_balanced_step_plan",
    "LineGraphFeatureMetadata",
    "LineGraphGradientFamily",
    "LineGraphInputBoundaryKind",
    "LineGraphPathAxisKind",
    "LineGraphPositionAxisKind",
    "LineGraphRepresentationKind",
    "LineGraphSupportStructure",
    "default_line_graph_feature_metadata",
    "list_feature_bank_manifests",
    "load_feature_bank_manifest",
    "merge_feature_bank_manifest",
    "missing_line_graph_feature_metadata_keys",
    "require_complete_line_graph_feature_metadata",
    "shared_feature_bank_metadata",
    "tensor_specs_from_payload",
    "write_feature_bank_manifest",
]
