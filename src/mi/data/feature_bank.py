"""Read and write feature banks, which store precomputed GCL inputs for each case.

Each case directory contains a manifest, a graph file, and one tensor file per pool.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath

import torch

from mi.file_io import atomic_write_text as _atomic_write_text


class FeatureBankPool(str, Enum):
    """Example pools of each split for the support set, query set, and behavioral evaluation."""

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
    """Key, shape, and dtype of one tensor in a pool file."""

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
    def from_dict(cls, payload: Mapping[str, object]) -> FeatureTensorSpec:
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
    """Metadata of the tensor file for one pool."""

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
    def from_dict(cls, payload: Mapping[str, object]) -> FeatureBankShard:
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
    def from_dict(cls, payload: Mapping[str, object]) -> FeatureBankGraphSpec:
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


class FeatureGradientFamily(str, Enum):
    """Gradient type of the stored features."""

    SINGLE_POINT = "single_point"


class FeatureRepresentationKind(str, Enum):
    """Representation of the stored features."""

    RAW_COMPONENT = "raw_component"


class FeatureSupportStructure(str, Enum):
    """How a feature bank stores support examples."""

    EXPLICIT = "explicit"


class FeaturePositionAxisKind(str, Enum):
    """How a feature bank stores sequence positions."""

    EXPLICIT_MASKED = "explicit_masked"


class FeatureInputBoundaryKind(str, Enum):
    """How a feature bank stores the input node, as token and position indices."""

    TOKEN_POSITION_COEFFICIENTS = "token_position_coefficients"


class FeaturePathAxisKind(str, Enum):
    """Path axis of the stored gradients, which has length one for single-point gradients."""

    SINGLETON = "singleton"


INTERPBENCH_RAW_FEATURE_VERSION = "interpbench_raw_component_official_gt"
INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE = 4
INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE = 4
INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE = 1
INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE = 1
INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT = 100
INTERPBENCH_CLEAN_SAMPLE_SEED = 42
INTERPBENCH_CORRUPT_SAMPLE_SEED = 43

_RETIRED_FEATURE_VERSIONS: frozenset[str] = frozenset(
    {
        "interpbench_raw_component_v4",
        "interpbench_raw_component",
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
    """Strip surrounding whitespace and reject unsupported feature versions."""
    normalized = str(feature_version).strip()
    if normalized in _RETIRED_FEATURE_VERSIONS:
        raise ValueError(
            f"Unsupported feature_version {normalized!r}. "
            "Rebuild the feature bank with the current feature version."
        )
    return normalized


@dataclass(frozen=True)
class FeatureBankMetadata:
    """Definitions of the gradients, positions, and input features in a stored case."""

    dynamic_payload_format: str = GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT
    gradient_family: FeatureGradientFamily = FeatureGradientFamily.SINGLE_POINT
    representation_kind: FeatureRepresentationKind = (
        FeatureRepresentationKind.RAW_COMPONENT
    )
    support_structure: FeatureSupportStructure = FeatureSupportStructure.EXPLICIT
    position_axis_kind: FeaturePositionAxisKind = (
        FeaturePositionAxisKind.EXPLICIT_MASKED
    )
    input_boundary_kind: FeatureInputBoundaryKind = (
        FeatureInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS
    )
    path_axis_kind: FeaturePathAxisKind = FeaturePathAxisKind.SINGLETON
    path_steps: int = 1
    path_schedule: str = "single_point"

    def __post_init__(self) -> None:
        if (
            self.dynamic_payload_format
            not in _SUPPORTED_GROUPED_EDGE_DYNAMIC_PAYLOAD_FORMATS
        ):
            raise ValueError(
                "FeatureBankMetadata.dynamic_payload_format must be one of "
                f"{tuple(sorted(_SUPPORTED_GROUPED_EDGE_DYNAMIC_PAYLOAD_FORMATS))}, "
                f"got {self.dynamic_payload_format!r}."
            )
        if self.path_steps <= 0:
            raise ValueError("FeatureBankMetadata.path_steps must be positive.")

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
    ) -> FeatureBankMetadata:
        dynamic_payload_format = str(
            metadata.get(
                "dynamic_payload_format",
                GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
            )
        )
        gradient_family = FeatureGradientFamily(
            str(
                metadata.get(
                    "gradient_family", FeatureGradientFamily.SINGLE_POINT.value
                )
            )
        )
        representation_kind = FeatureRepresentationKind(
            str(
                metadata.get(
                    "representation_kind",
                    FeatureRepresentationKind.RAW_COMPONENT.value,
                )
            )
        )
        support_structure = FeatureSupportStructure(
            str(
                metadata.get(
                    "support_structure", FeatureSupportStructure.EXPLICIT.value
                )
            )
        )
        position_axis_kind = FeaturePositionAxisKind(
            str(
                metadata.get(
                    "position_axis_kind",
                    FeaturePositionAxisKind.EXPLICIT_MASKED.value,
                )
            )
        )
        input_boundary_kind = FeatureInputBoundaryKind(
            str(
                metadata.get(
                    "input_boundary_kind",
                    FeatureInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS.value,
                )
            )
        )
        path_axis_kind = FeaturePathAxisKind(
            str(metadata.get("path_axis_kind", FeaturePathAxisKind.SINGLETON.value))
        )
        raw_path_steps = metadata.get("path_schedule_steps", 1)
        if isinstance(raw_path_steps, bool):
            raise TypeError(
                "Feature bank metadata path_schedule_steps must be an integer, got bool."
            )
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

    def matches(self, other: FeatureBankMetadata) -> bool:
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

FEATURE_BANK_METADATA_KEYS: tuple[str, ...] = (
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


def missing_feature_bank_metadata_keys(
    metadata: Mapping[str, object],
    *,
    keys: Iterable[str] = FEATURE_BANK_METADATA_KEYS,
) -> tuple[str, ...]:
    """Return the feature bank metadata keys missing from ``metadata``."""
    present_keys = {str(key) for key in metadata}
    return tuple(str(key) for key in keys if str(key) not in present_keys)


def require_complete_feature_bank_metadata(
    metadata: Mapping[str, object],
    *,
    surface: str,
) -> FeatureBankMetadata:
    """Parse feature bank metadata and raise ValueError if a required key is missing."""
    missing_keys = missing_feature_bank_metadata_keys(metadata)
    if missing_keys:
        raise ValueError(
            f"{surface} is missing required feature bank metadata keys: "
            + ", ".join(missing_keys)
        )
    return FeatureBankMetadata.from_metadata(metadata)


def default_feature_bank_metadata(
    *,
    dynamic_payload_format: str = GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    gradient_family: FeatureGradientFamily = FeatureGradientFamily.SINGLE_POINT,
    representation_kind: FeatureRepresentationKind = (
        FeatureRepresentationKind.RAW_COMPONENT
    ),
    support_structure: FeatureSupportStructure = FeatureSupportStructure.EXPLICIT,
    position_axis_kind: FeaturePositionAxisKind = FeaturePositionAxisKind.EXPLICIT_MASKED,
    input_boundary_kind: FeatureInputBoundaryKind = (
        FeatureInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS
    ),
    path_axis_kind: FeaturePathAxisKind = FeaturePathAxisKind.SINGLETON,
    path_schedule_kind: str = "single_point",
    path_schedule_steps: int | None = 1,
) -> dict[str, FeatureBankMetadataValue]:
    """Return the metadata dictionary of a feature bank."""
    if path_schedule_steps is None:
        resolved_path_steps = 1
    else:
        resolved_path_steps = int(path_schedule_steps)
    return FeatureBankMetadata(
        dynamic_payload_format=str(dynamic_payload_format),
        gradient_family=FeatureGradientFamily(gradient_family),
        representation_kind=FeatureRepresentationKind(representation_kind),
        support_structure=FeatureSupportStructure(support_structure),
        position_axis_kind=FeaturePositionAxisKind(position_axis_kind),
        input_boundary_kind=FeatureInputBoundaryKind(input_boundary_kind),
        path_axis_kind=FeaturePathAxisKind(path_axis_kind),
        path_steps=resolved_path_steps,
        path_schedule=str(path_schedule_kind),
    ).to_metadata_dict()


def shared_feature_bank_metadata(
    manifests: Iterable[FeatureBankCaseManifest],
    *,
    keys: Iterable[str] = FEATURE_BANK_METADATA_KEYS,
) -> dict[str, FeatureBankMetadataValue]:
    """Return the metadata shared by all manifests.

    Raises ValueError if two cases have different values for a key.
    """
    manifest_list = list(manifests)
    if not manifest_list:
        return default_feature_bank_metadata()
    resolved_keys = tuple(str(key) for key in keys)
    resolved_by_case = {
        manifest.case_id: FeatureBankMetadata.from_metadata(
            manifest.metadata
        ).to_metadata_dict()
        for manifest in manifest_list
    }
    first_case_id = manifest_list[0].case_id
    shared = {key: resolved_by_case[first_case_id][key] for key in resolved_keys}
    mismatches: list[str] = []
    for case_id, resolved in resolved_by_case.items():
        for key in resolved_keys:
            if resolved[key] != shared[key]:
                mismatches.append(
                    f"{case_id}:{key}={resolved[key]!r} expected {shared[key]!r}"
                )
    if mismatches:
        raise ValueError(
            "Feature bank metadata differs between cases: "
            + ", ".join(sorted(mismatches))
        )
    return shared


@dataclass(frozen=True)
class FeatureBankCaseManifest:
    """Manifest of one case in a feature bank."""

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
                raise ValueError(
                    f"Duplicate feature bank file for pool {shard.pool.value!r}."
                )
            seen_pools.add(shard.pool)
        _validate_feature_bank_manifest_relative_paths(self)

    def shard_for(self, pool: FeatureBankPool) -> FeatureBankShard:
        for shard in self.shards:
            if shard.pool is pool:
                return shard
        raise KeyError(f"No feature bank file for pool {pool.value!r}.")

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
    def from_dict(cls, payload: Mapping[str, object]) -> FeatureBankCaseManifest:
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
    """File paths of a feature bank under ``root``."""

    root: Path

    def case_dir(self, benchmark: str, case_id: str) -> Path:
        return self.root / benchmark / case_id

    def manifest_path(self, benchmark: str, case_id: str) -> Path:
        return self.case_dir(benchmark, case_id) / "manifest.json"

    def graph_path(self, benchmark: str, case_id: str) -> Path:
        return self.case_dir(benchmark, case_id) / "graph.pt"

    def pool_path(self, benchmark: str, case_id: str, pool: FeatureBankPool) -> Path:
        return self.case_dir(benchmark, case_id) / f"{pool.value}.pt"


def write_feature_bank_manifest(
    layout: FeatureBankLayout, manifest: FeatureBankCaseManifest
) -> Path:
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
    """Save ``payload`` through a temporary file, so that readers never see a partial file."""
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


def load_feature_bank_manifest(
    layout: FeatureBankLayout,
    benchmark: str,
    case_id: str,
) -> FeatureBankCaseManifest:
    path = layout.manifest_path(benchmark, case_id)
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Expected JSON object in {path}, got {type(payload).__name__}."
        )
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
    benchmark: str | None = None,
) -> list[FeatureBankCaseManifest]:
    """Load all case manifests under the feature bank root, optionally for one benchmark."""
    roots = (
        [layout.root / benchmark]
        if benchmark is not None
        else [child for child in sorted(layout.root.iterdir()) if child.is_dir()]
    )
    manifests: list[FeatureBankCaseManifest] = []
    for root in roots:
        if not root.exists():
            continue
        for case_dir in sorted(root.iterdir()):
            if not case_dir.is_dir():
                continue
            manifest_path = case_dir / "manifest.json"
            if manifest_path.exists():
                manifests.append(
                    load_feature_bank_manifest(
                        FeatureBankLayout(root.parent), root.name, case_dir.name
                    )
                )
    return manifests


def _validate_feature_bank_manifest_location(
    manifest: FeatureBankCaseManifest,
    *,
    expected_benchmark: str,
    expected_case_id: str,
    manifest_path: Path,
) -> None:
    """Raise ValueError if the benchmark and case in a manifest differ from its path."""
    expected_case = str(expected_case_id)
    if (
        manifest.benchmark != str(expected_benchmark)
        or manifest.case_id != expected_case
    ):
        raise ValueError(
            "Feature bank manifest does not match its path: "
            f"path={manifest_path} expected={expected_benchmark}/{expected_case} "
            f"payload={manifest.benchmark}/{manifest.case_id}."
        )


def _validate_feature_bank_manifest_relative_paths(
    manifest: FeatureBankCaseManifest,
) -> None:
    """Reject paths that can refer to files outside the case directory."""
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
            "Feature bank manifest paths must be relative POSIX paths inside the "
            f"case directory, got {field_name}={relative_path!r} for {benchmark}/{case_id}."
        )


def build_case_balanced_step_plan(
    case_ids: Iterable[str],
    *,
    cases_per_step: int,
    cycles: int = 1,
    seed: int = 0,
    drop_last: bool = False,
) -> list[tuple[str, ...]]:
    """Return shuffled groups of ``cases_per_step`` case IDs for each cycle.

    Each case appears once per cycle, regardless of its example count.
    With ``drop_last``, the function drops the last group of a cycle if it is smaller.
    Raises ValueError if ``cases_per_step`` or ``cycles`` is not positive.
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
            chunk = tuple(shuffled[start : start + cases_per_step])
            if drop_last and len(chunk) < cases_per_step:
                continue
            steps.append(chunk)
    return steps


def tensor_specs_from_payload(
    payload: Mapping[str, object],
) -> tuple[FeatureTensorSpec, ...]:
    """Return the tensor specs of a pool file payload.

    Raises TypeError if a value is not a tensor.
    """
    specs: list[FeatureTensorSpec] = []
    for key, value in payload.items():
        if not torch.is_tensor(value):
            raise TypeError(
                f"Expected only tensors in the pool payload, got {type(value).__name__} "
                f"for key {key!r}."
            )
        specs.append(
            FeatureTensorSpec(
                key=str(key),
                shape=tuple(int(dim) for dim in value.shape),
                dtype=str(value.dtype).replace("torch.", ""),
            )
        )
    return tuple(specs)
