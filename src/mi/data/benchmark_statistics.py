"""Counting what is in the benchmarks: models, graphs, and ground-truth circuits.

Everything is read from cached feature-bank metadata and raw graph artifacts,
so a summary can be regenerated without loading a single benchmark model.
Passing a loaded model adds the few fields that only it can supply.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
from statistics import mean, median

import torch

from mi.data.feature_bank import (
    FEATURE_BANK_POOL_ORDER,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
)
from mi.data.line_graph_feature_bank import FeatureBankCaseStore
from mi.data.mib import (
    MIB_MODEL_METADATA,
    MODEL_REGISTRY,
    list_mib_task_ids,
    list_quick_mib_task_ids,
    parse_task_id,
)
from mi.graphs.line_graph import build_directed_line_graph
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    raw_graph_artifact_hash,
    validate_raw_graph_artifact,
)
from mi.file_io import atomic_write_text, sha256_file


BENCHMARK_STATISTICS_SCHEMA_VERSION = 4
GRAPH_STATISTICS_SIDECAR_SCHEMA_VERSION = 2
GRAPH_STATISTICS_SOURCE_SIDECAR = "graph_statistics_sidecar"
GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT = "legacy_graph_pt"
GRAPH_STATISTICS_SOURCE_VALUES: tuple[str, ...] = (
    GRAPH_STATISTICS_SOURCE_SIDECAR,
    GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT,
)

GROUND_TRUTH_STATISTICS_METADATA_KEYS: tuple[str, ...] = (
    "ground_truth_provenance",
    "ground_truth_format",
    "ground_truth_reference",
    "ground_truth_evaluation",
)

MODEL_STATISTICS_FIELD_NAMES: tuple[str, ...] = (
    "model_id",
    "model_family",
    "parameter_count",
    "n_layers",
    "n_heads",
    "d_model",
    "d_mlp",
    "n_ctx",
    "d_vocab",
)

ATTENTION_NODE_NAME_PATTERN = re.compile(r"^a(?P<layer>[0-9]+)\.h(?P<head>[0-9]+)$")
MLP_NODE_NAME_PATTERN = re.compile(r"^m(?P<layer>[0-9]+)$")


@dataclass(frozen=True)
class NumericSummary:
    """Deterministic summary for one finite numeric sequence."""

    count: int
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.mean,
            "median": self.median,
        }


@dataclass(frozen=True)
class ModelStatistics:
    """Model identity and shape fields available without changing loaders."""

    model_id: str
    model_family: str = ""
    parameter_count: int | None = None
    n_layers: int | None = None
    n_heads: int | None = None
    d_model: int | None = None
    d_mlp: int | None = None
    n_ctx: int | None = None
    d_vocab: int | None = None
    field_sources: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "model_family": self.model_family,
            "parameter_count": self.parameter_count,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_model": self.d_model,
            "d_mlp": self.d_mlp,
            "n_ctx": self.n_ctx,
            "d_vocab": self.d_vocab,
            "field_sources": dict(sorted(self.field_sources.items())),
        }


@dataclass(frozen=True)
class CaseTaskMetadata:
    """Stable human-readable case and task identity fields."""

    case_id: str = ""
    case_name: str = ""
    task_name: str = ""
    model_name: str = ""
    metric_name: str = ""
    field_sources: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "case_name": self.case_name,
            "task_name": self.task_name,
            "model_name": self.model_name,
            "metric_name": self.metric_name,
            "field_sources": dict(sorted(self.field_sources.items())),
        }


@dataclass(frozen=True)
class LineGraphStatistics:
    """Compact directed line-graph statistics for one raw-edge subset."""

    node_count: int = 0
    edge_count: int = 0
    density_directed_no_self: float = 0.0
    self_loop_count: int = 0
    isolated_node_count: int = 0
    pivot_node_count: int = 0
    pivot_node_type_counts: dict[str, int] = field(default_factory=dict)
    in_degree: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    out_degree: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    pivot_multiplicity: NumericSummary = field(
        default_factory=lambda: numeric_summary(())
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "density_directed_no_self": self.density_directed_no_self,
            "self_loop_count": self.self_loop_count,
            "isolated_node_count": self.isolated_node_count,
            "pivot_node_count": self.pivot_node_count,
            "pivot_node_type_counts": dict(self.pivot_node_type_counts),
            "in_degree": self.in_degree.to_dict(),
            "out_degree": self.out_degree.to_dict(),
            "pivot_multiplicity": self.pivot_multiplicity.to_dict(),
        }


@dataclass(frozen=True)
class LayerModuleHeadStatistics:
    """Compact unique-component counts by layer, module family, and head."""

    layer_counts: dict[str, int] = field(default_factory=dict)
    module_type_counts: dict[str, int] = field(default_factory=dict)
    head_counts: dict[str, int] = field(default_factory=dict)
    attention_head_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "layer_counts": dict(self.layer_counts),
            "module_type_counts": dict(self.module_type_counts),
            "head_counts": dict(self.head_counts),
            "attention_head_count": self.attention_head_count,
        }


@dataclass(frozen=True)
class RawCircuitStatistics:
    """Structural and feature-shape statistics for one raw circuit graph."""

    node_count: int
    edge_count: int
    density_directed_no_self: float
    self_loop_count: int = 0
    isolated_node_count: int = 0
    node_type_counts: dict[str, int] = field(default_factory=dict)
    edge_type_counts: dict[str, int] = field(default_factory=dict)
    operator_shape_counts: dict[str, int] = field(default_factory=dict)
    in_degree: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    out_degree: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    source_dim: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    shared_dim: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    dest_dim: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    source_state_kind_counts: dict[str, int] = field(default_factory=dict)
    line_graph: LineGraphStatistics = field(default_factory=LineGraphStatistics)
    layer_module_head: LayerModuleHeadStatistics = field(
        default_factory=LayerModuleHeadStatistics
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "density_directed_no_self": self.density_directed_no_self,
            "self_loop_count": self.self_loop_count,
            "isolated_node_count": self.isolated_node_count,
            "node_type_counts": dict(self.node_type_counts),
            "edge_type_counts": dict(self.edge_type_counts),
            "operator_shape_counts": dict(self.operator_shape_counts),
            "in_degree": self.in_degree.to_dict(),
            "out_degree": self.out_degree.to_dict(),
            "source_dim": self.source_dim.to_dict(),
            "shared_dim": self.shared_dim.to_dict(),
            "dest_dim": self.dest_dim.to_dict(),
            "source_state_kind_counts": dict(self.source_state_kind_counts),
            "line_graph": self.line_graph.to_dict(),
            "layer_module_head": self.layer_module_head.to_dict(),
        }


@dataclass(frozen=True)
class GroundTruthCircuitStatistics:
    """Ground-truth circuit coverage for one graph."""

    has_ground_truth: bool
    edge_count: int = 0
    node_count: int = 0
    edge_fraction: float = 0.0
    node_fraction: float = 0.0
    density_directed_no_self: float = 0.0
    self_loop_count: int = 0
    weakly_connected_component_count: int = 0
    largest_weakly_connected_component_node_count: int = 0
    largest_weakly_connected_component_edge_count: int = 0
    mask_contract: str = ""
    mask_shape: tuple[int, ...] = ()
    node_type_counts: dict[str, int] = field(default_factory=dict)
    edge_type_counts: dict[str, int] = field(default_factory=dict)
    operator_shape_counts: dict[str, int] = field(default_factory=dict)
    source_state_kind_counts: dict[str, int] = field(default_factory=dict)
    in_degree: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    out_degree: NumericSummary = field(default_factory=lambda: numeric_summary(()))
    line_graph: LineGraphStatistics = field(default_factory=LineGraphStatistics)
    layer_module_head: LayerModuleHeadStatistics = field(
        default_factory=LayerModuleHeadStatistics
    )
    provenance: str = ""
    format: str = ""
    reference: str = ""
    evaluation: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "has_ground_truth": self.has_ground_truth,
            "edge_count": self.edge_count,
            "node_count": self.node_count,
            "edge_fraction": self.edge_fraction,
            "node_fraction": self.node_fraction,
            "density_directed_no_self": self.density_directed_no_self,
            "self_loop_count": self.self_loop_count,
            "weakly_connected_component_count": self.weakly_connected_component_count,
            "largest_weakly_connected_component_node_count": (
                self.largest_weakly_connected_component_node_count
            ),
            "largest_weakly_connected_component_edge_count": (
                self.largest_weakly_connected_component_edge_count
            ),
            "mask_contract": self.mask_contract,
            "mask_shape": list(self.mask_shape),
            "node_type_counts": dict(self.node_type_counts),
            "edge_type_counts": dict(self.edge_type_counts),
            "operator_shape_counts": dict(self.operator_shape_counts),
            "source_state_kind_counts": dict(self.source_state_kind_counts),
            "in_degree": self.in_degree.to_dict(),
            "out_degree": self.out_degree.to_dict(),
            "line_graph": self.line_graph.to_dict(),
            "layer_module_head": self.layer_module_head.to_dict(),
            "provenance": self.provenance,
            "format": self.format,
            "reference": self.reference,
            "evaluation": self.evaluation,
        }


@dataclass(frozen=True)
class FeatureBankSourceStatistics:
    """Where one case's cached files came from, and their checksums.

    Paths are relative to the bank root, so a published summary carries no
    machine-specific location.
    """

    feature_version: str
    manifest_path: str
    graph_path: str
    manifest_sha256: str
    graph_sha256: str
    graph_hash: str | None = None
    graph_statistics_source: str = ""
    shard_count: int = 0
    shard_pools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "graph_statistics_source",
            _graph_statistics_source_value(
                self.graph_statistics_source,
                context="feature-bank source statistics",
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_version": self.feature_version,
            "manifest_path": self.manifest_path,
            "graph_path": self.graph_path,
            "manifest_sha256": self.manifest_sha256,
            "graph_sha256": self.graph_sha256,
            "graph_hash": self.graph_hash,
            "graph_statistics_source": self.graph_statistics_source,
            "shard_count": self.shard_count,
            "shard_pools": list(self.shard_pools),
        }


@dataclass(frozen=True)
class GraphStatisticsSidecar:
    """Compact graph-derived statistics cached next to one feature-bank graph."""

    raw_circuit: RawCircuitStatistics
    ground_truth: GroundTruthCircuitStatistics
    model: ModelStatistics
    graph_sha256: str


@dataclass(frozen=True)
class SplitInventoryStatistics:
    """Manifest-level inventory of materialized train, validation, and test pools."""

    available_pools: tuple[str, ...] = ()
    missing_standard_pools: tuple[str, ...] = ()
    pool_example_counts: dict[str, int] = field(default_factory=dict)
    split_pool_counts: dict[str, int] = field(default_factory=dict)
    split_pool_example_rows: dict[str, int] = field(default_factory=dict)
    role_pool_counts: dict[str, int] = field(default_factory=dict)
    role_pool_example_rows: dict[str, int] = field(default_factory=dict)
    pool_tensor_counts: dict[str, int] = field(default_factory=dict)
    tensor_shape_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "available_pools": list(self.available_pools),
            "missing_standard_pools": list(self.missing_standard_pools),
            "pool_example_counts": dict(self.pool_example_counts),
            "split_pool_counts": dict(self.split_pool_counts),
            "split_pool_example_rows": dict(self.split_pool_example_rows),
            "role_pool_counts": dict(self.role_pool_counts),
            "role_pool_example_rows": dict(self.role_pool_example_rows),
            "pool_tensor_counts": dict(self.pool_tensor_counts),
            "tensor_shape_counts": dict(self.tensor_shape_counts),
        }


@dataclass(frozen=True)
class BenchmarkCaseStatistics:
    """Complete reusable statistics row for one benchmark case."""

    benchmark: str
    case_id: str
    target_set: str
    model: ModelStatistics
    raw_circuit: RawCircuitStatistics
    ground_truth: GroundTruthCircuitStatistics
    split_inventory: SplitInventoryStatistics = field(
        default_factory=SplitInventoryStatistics
    )
    feature_bank: FeatureBankSourceStatistics | None = None
    case_metadata: CaseTaskMetadata = field(default_factory=CaseTaskMetadata)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": BENCHMARK_STATISTICS_SCHEMA_VERSION,
            "benchmark": self.benchmark,
            "case_id": self.case_id,
            "target_set": self.target_set,
            "case_metadata": self.case_metadata.to_dict(),
            "model": self.model.to_dict(),
            "raw_circuit": self.raw_circuit.to_dict(),
            "ground_truth": self.ground_truth.to_dict(),
            "split_inventory": self.split_inventory.to_dict(),
            "feature_bank": (
                None if self.feature_bank is None else self.feature_bank.to_dict()
            ),
        }


def numeric_summary(values: Sequence[int | float]) -> NumericSummary:
    """Return a stable numeric summary for ``values``."""
    numeric_values = [float(value) for value in values]
    if not numeric_values:
        return NumericSummary(count=0)
    return NumericSummary(
        count=len(numeric_values),
        minimum=min(numeric_values),
        maximum=max(numeric_values),
        mean=float(mean(numeric_values)),
        median=float(median(numeric_values)),
    )


def model_statistics_from_model(
    model: object,
    *,
    model_id: str,
    model_family: str = "",
) -> ModelStatistics:
    """Collect model statistics from a loaded model when one is available."""
    cfg = getattr(model, "cfg", None)
    parameter_count: int | None = None
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        parameter_count = int(sum(int(param.numel()) for param in parameters()))
    field_sources = {
        "model_id": "caller",
        "model_family": "caller",
        "parameter_count": "loaded_model" if callable(parameters) else "unknown",
        "n_layers": _attr_source(cfg, "n_layers"),
        "n_heads": _attr_source(cfg, "n_heads"),
        "d_model": _attr_source(cfg, "d_model"),
        "d_mlp": _attr_source(cfg, "d_mlp"),
        "n_ctx": _attr_source(cfg, "n_ctx"),
        "d_vocab": _attr_source(cfg, "d_vocab"),
    }
    return ModelStatistics(
        model_id=str(model_id),
        model_family=str(model_family),
        parameter_count=parameter_count,
        n_layers=_optional_int_attr(cfg, "n_layers"),
        n_heads=_optional_int_attr(cfg, "n_heads"),
        d_model=_optional_int_attr(cfg, "d_model"),
        d_mlp=_optional_int_attr(cfg, "d_mlp"),
        n_ctx=_optional_int_attr(cfg, "n_ctx"),
        d_vocab=_optional_int_attr(cfg, "d_vocab"),
        field_sources=field_sources,
    )


def model_statistics_for_case(
    benchmark: str,
    case_id: str,
    *,
    metadata: Mapping[str, object] | None = None,
    raw_graph: RawGraphArtifact | None = None,
) -> ModelStatistics:
    """Return model identity fields available from the benchmark ID/metadata."""
    metadata = metadata or {}
    if benchmark == "mib":
        model_name, _task_name = parse_task_id(case_id)
        registry_metadata = MIB_MODEL_METADATA.get(model_name, {})
        numeric_values: dict[str, int | None] = {}
        field_sources: dict[str, str] = {
            "model_id": "manifest"
            if "model_id" in metadata
            else ("mib_model_registry" if model_name in MODEL_REGISTRY else "task_id"),
            "model_family": "manifest"
            if "model_family" in metadata or "model_name" in metadata
            else "mib_task_id",
        }
        for field_name in (
            "parameter_count",
            "n_layers",
            "n_heads",
            "d_model",
            "d_mlp",
            "n_ctx",
            "d_vocab",
        ):
            value, source = _optional_int_with_fallback_and_source(
                metadata,
                registry_metadata,
                field_name,
                fallback_source="mib_model_metadata",
            )
            numeric_values[field_name] = value
            field_sources[field_name] = source
        return ModelStatistics(
            model_id=str(
                metadata.get("model_id")
                or MODEL_REGISTRY.get(model_name, model_name)
            ),
            model_family=str(
                metadata.get("model_family")
                or metadata.get("model_name")
                or model_name
            ),
            parameter_count=numeric_values["parameter_count"],
            n_layers=numeric_values["n_layers"],
            n_heads=numeric_values["n_heads"],
            d_model=numeric_values["d_model"],
            d_mlp=numeric_values["d_mlp"],
            n_ctx=numeric_values["n_ctx"],
            d_vocab=numeric_values["d_vocab"],
            field_sources=field_sources,
        )
    raw_graph_metadata = (
        _interpbench_model_metadata_from_raw_graph(raw_graph)
        if benchmark == "interpbench" and raw_graph is not None
        else {}
    )
    field_sources = {
        "model_id": "manifest"
        if "model_id" in metadata or "model_name" in metadata
        else "case_id",
        "model_family": "manifest" if "model_family" in metadata else "default",
    }
    numeric_values: dict[str, int | None] = {}
    for field_name in (
        "parameter_count",
        "n_layers",
        "n_heads",
        "d_model",
        "d_mlp",
        "n_ctx",
        "d_vocab",
    ):
        if field_name in metadata:
            numeric_values[field_name] = _optional_int_mapping(metadata, field_name)
            field_sources[field_name] = "manifest"
        elif field_name in raw_graph_metadata:
            numeric_values[field_name] = raw_graph_metadata[field_name]
            field_sources[field_name] = "raw_graph"
        else:
            numeric_values[field_name] = None
            field_sources[field_name] = "unknown"
    return ModelStatistics(
        model_id=str(metadata.get("model_id") or metadata.get("model_name") or case_id),
        model_family=str(metadata.get("model_family") or "interpbench"),
        parameter_count=numeric_values["parameter_count"],
        n_layers=numeric_values["n_layers"],
        n_heads=numeric_values["n_heads"],
        d_model=numeric_values["d_model"],
        d_mlp=numeric_values["d_mlp"],
        n_ctx=numeric_values["n_ctx"],
        d_vocab=numeric_values["d_vocab"],
        field_sources=field_sources,
    )


def _interpbench_model_metadata_from_raw_graph(
    raw_graph: RawGraphArtifact,
) -> dict[str, int]:
    """Infer lightweight InterpBench model-shape metadata from raw graph records."""
    layers: set[int] = set()
    heads_by_layer: dict[int, set[int]] = {}
    shared_dims: list[int] = []
    mlp_dims: list[int] = []
    vocab_sizes: list[int] = []
    position_sizes: list[int] = []
    for record in raw_graph.edge_records:
        for module_name, node_name, head_idx in (
            (record.src_module_name, record.src_name, record.src_head_idx),
            (record.dst_module_name, record.dst_name, record.dst_head_idx),
        ):
            layer = _component_layer_index(str(module_name), str(node_name))
            if layer is not None:
                layers.add(layer)
                if head_idx is not None:
                    heads_by_layer.setdefault(layer, set()).add(int(head_idx))
            module_type = _component_module_type(str(module_name), str(node_name))
            if module_type == "mlp":
                mlp_dims.extend(
                    [
                        int(record.source_dim),
                        int(record.shared_dim),
                        int(record.dest_dim),
                    ]
                )
        shared_dims.append(int(record.shared_dim))
        if int(record.src_vocab_size) > 0:
            vocab_sizes.append(int(record.src_vocab_size))
        if int(record.src_pos_size) > 0:
            position_sizes.append(int(record.src_pos_size))

    metadata: dict[str, int] = {}
    if layers:
        metadata["n_layers"] = max(layers) + 1
    if heads_by_layer:
        metadata["n_heads"] = max(len(heads) for heads in heads_by_layer.values())
    if shared_dims:
        metadata["d_model"] = max(shared_dims)
    candidate_mlp_dims = [dim for dim in mlp_dims if dim != metadata.get("d_model")]
    if candidate_mlp_dims:
        metadata["d_mlp"] = max(candidate_mlp_dims)
    if vocab_sizes:
        metadata["d_vocab"] = max(vocab_sizes)
    if position_sizes:
        metadata["n_ctx"] = max(position_sizes)
    return metadata


def case_task_metadata_for_case(
    benchmark: str,
    case_id: str,
    *,
    metadata: Mapping[str, object] | None = None,
) -> CaseTaskMetadata:
    """Return stable case/task identity fields without loading benchmark models."""
    metadata = metadata or {}
    field_sources: dict[str, str] = {"case_id": "case_id"}
    if benchmark == "mib":
        model_name, task_name = parse_task_id(case_id)
        resolved_model_name = str(metadata.get("model_name") or model_name)
        resolved_task_name = str(metadata.get("task_name") or task_name)
        metric_name = str(
            metadata.get("metric_name")
            or (
                "mib_auroc"
                if case_id == "interpbench_ioi"
                else "cmd_cpr"
            )
        )
        field_sources.update(
            {
                "case_name": "manifest" if "case_name" in metadata else "task_id",
                "task_name": "manifest" if "task_name" in metadata else "task_id",
                "model_name": "manifest" if "model_name" in metadata else "task_id",
                "metric_name": (
                    "manifest" if "metric_name" in metadata else "mib_contract"
                ),
            }
        )
        return CaseTaskMetadata(
            case_id=str(case_id),
            case_name=str(metadata.get("case_name") or case_id),
            task_name=resolved_task_name,
            model_name=resolved_model_name,
            metric_name=metric_name,
            field_sources=field_sources,
        )

    case_name = str(
        metadata.get("case_name")
        or metadata.get("task_name")
        or case_id
    )
    task_name = str(metadata.get("task_name") or metadata.get("case_name") or "")
    model_name = str(metadata.get("model_name") or metadata.get("model_id") or "")
    metric_name = str(
        metadata.get("metric_name")
        or metadata.get("ground_truth_evaluation")
        or ""
    )
    field_sources.update(
        {
            "case_name": _metadata_field_source(
                metadata,
                ("case_name", "task_name"),
                fallback="case_id",
            ),
            "task_name": _metadata_field_source(
                metadata,
                ("task_name", "case_name"),
                fallback="unknown",
            ),
            "model_name": _metadata_field_source(
                metadata,
                ("model_name", "model_id"),
                fallback="unknown",
            ),
            "metric_name": _metadata_field_source(
                metadata,
                ("metric_name", "ground_truth_evaluation"),
                fallback="unknown",
            ),
        }
    )
    return CaseTaskMetadata(
        case_id=str(case_id),
        case_name=case_name,
        task_name=task_name,
        model_name=model_name,
        metric_name=metric_name,
        field_sources=field_sources,
    )


def _metadata_field_source(
    metadata: Mapping[str, object],
    keys: Sequence[str],
    *,
    fallback: str,
) -> str:
    for key in keys:
        if key in metadata:
            return f"manifest.{key}"
    return fallback


def raw_circuit_statistics(raw_graph: RawGraphArtifact) -> RawCircuitStatistics:
    """Collect structural and feature-dimension statistics from a raw graph."""
    records = tuple(raw_graph.edge_records)
    node_types = {
        idx: _node_type(name)
        for idx, name in enumerate(raw_graph.node_names)
    }
    node_type_counts = Counter(node_types.values())
    edge_type_counts: Counter[str] = Counter()
    operator_shape_counts: Counter[str] = Counter()
    source_state_kind_counts: Counter[str] = Counter()
    source_dims: list[int] = []
    shared_dims: list[int] = []
    dest_dims: list[int] = []
    in_degrees = [0 for _ in range(int(raw_graph.num_nodes))]
    out_degrees = [0 for _ in range(int(raw_graph.num_nodes))]
    self_loop_count = 0
    for record in records:
        edge_type_counts[_edge_type(record, node_types)] += 1
        operator_shape_counts[_operator_shape_key(record)] += 1
        source_state_kind_counts[str(record.src_state_kind)] += 1
        source_dims.append(int(record.source_dim))
        shared_dims.append(int(record.shared_dim))
        dest_dims.append(int(record.dest_dim))
        src_idx = int(record.src_idx)
        dst_idx = int(record.dst_idx)
        if 0 <= src_idx < len(out_degrees):
            out_degrees[src_idx] += 1
        if 0 <= dst_idx < len(in_degrees):
            in_degrees[dst_idx] += 1
        if src_idx == dst_idx:
            self_loop_count += 1
    max_edges = int(raw_graph.num_nodes) * max(int(raw_graph.num_nodes) - 1, 0)
    density = 0.0 if max_edges == 0 else int(raw_graph.num_edges) / max_edges
    isolated_node_count = sum(
        1
        for in_degree, out_degree in zip(in_degrees, out_degrees)
        if in_degree == 0 and out_degree == 0
    )
    return RawCircuitStatistics(
        node_count=int(raw_graph.num_nodes),
        edge_count=int(raw_graph.num_edges),
        density_directed_no_self=float(density),
        self_loop_count=self_loop_count,
        isolated_node_count=isolated_node_count,
        node_type_counts=dict(sorted(node_type_counts.items())),
        edge_type_counts=dict(sorted(edge_type_counts.items())),
        operator_shape_counts=dict(sorted(operator_shape_counts.items())),
        in_degree=numeric_summary(in_degrees),
        out_degree=numeric_summary(out_degrees),
        source_dim=numeric_summary(source_dims),
        shared_dim=numeric_summary(shared_dims),
        dest_dim=numeric_summary(dest_dims),
        source_state_kind_counts=dict(sorted(source_state_kind_counts.items())),
        line_graph=line_graph_statistics(raw_graph),
        layer_module_head=layer_module_head_statistics(raw_graph),
    )


def line_graph_statistics(
    raw_graph: RawGraphArtifact,
    *,
    edge_indices: set[int] | Sequence[int] | None = None,
) -> LineGraphStatistics:
    """Collect compact observed-connectivity directed line-graph statistics."""
    selected_edges = (
        {int(edge_idx) for edge_idx in edge_indices}
        if edge_indices is not None
        else set(range(int(raw_graph.num_edges)))
    )
    if not selected_edges:
        return LineGraphStatistics()
    line_graph = build_directed_line_graph(raw_graph)
    in_degrees: Counter[int] = Counter({edge_idx: 0 for edge_idx in selected_edges})
    out_degrees: Counter[int] = Counter({edge_idx: 0 for edge_idx in selected_edges})
    pivot_multiplicity: Counter[int] = Counter()
    line_edge_count = 0
    self_loop_count = 0
    if int(line_graph.edge_index.shape[1]) > 0:
        src_edges = [int(value) for value in line_graph.edge_index[0].tolist()]
        dst_edges = [int(value) for value in line_graph.edge_index[1].tolist()]
        pivot_nodes = [int(value) for value in line_graph.pivot_node_index.tolist()]
        for src_edge, dst_edge, pivot_node in zip(src_edges, dst_edges, pivot_nodes):
            if src_edge not in selected_edges or dst_edge not in selected_edges:
                continue
            line_edge_count += 1
            out_degrees[src_edge] += 1
            in_degrees[dst_edge] += 1
            pivot_multiplicity[pivot_node] += 1
            if src_edge == dst_edge:
                self_loop_count += 1

    node_count = len(selected_edges)
    max_edges = node_count * max(node_count - 1, 0)
    node_types = {
        idx: _node_type(name)
        for idx, name in enumerate(raw_graph.node_names)
    }
    pivot_node_type_counts = Counter(
        node_types.get(pivot_node, "unknown")
        for pivot_node in pivot_multiplicity
    )
    return LineGraphStatistics(
        node_count=node_count,
        edge_count=line_edge_count,
        density_directed_no_self=(
            0.0 if max_edges == 0 else (line_edge_count - self_loop_count) / max_edges
        ),
        self_loop_count=self_loop_count,
        isolated_node_count=sum(
            1
            for edge_idx in selected_edges
            if in_degrees[edge_idx] == 0 and out_degrees[edge_idx] == 0
        ),
        pivot_node_count=len(pivot_multiplicity),
        pivot_node_type_counts=dict(sorted(pivot_node_type_counts.items())),
        in_degree=numeric_summary(
            [int(in_degrees[edge_idx]) for edge_idx in sorted(selected_edges)]
        ),
        out_degree=numeric_summary(
            [int(out_degrees[edge_idx]) for edge_idx in sorted(selected_edges)]
        ),
        pivot_multiplicity=numeric_summary(
            [int(count) for count in pivot_multiplicity.values()]
        ),
    )


def layer_module_head_statistics(
    raw_graph: RawGraphArtifact,
    *,
    node_indices: set[int] | Sequence[int] | None = None,
) -> LayerModuleHeadStatistics:
    """Collect compact unique-component summaries for raw or selected nodes."""
    selected_nodes = (
        {int(node_idx) for node_idx in node_indices}
        if node_indices is not None
        else set(range(int(raw_graph.num_nodes)))
    )
    if not selected_nodes:
        return LayerModuleHeadStatistics()
    identities = _component_identities_by_node(raw_graph)
    layer_counts: Counter[str] = Counter()
    module_type_counts: Counter[str] = Counter()
    head_counts: Counter[str] = Counter()
    for node_idx in sorted(selected_nodes):
        identity = identities.get(node_idx)
        if identity is None:
            node_name = (
                str(raw_graph.node_names[node_idx])
                if 0 <= node_idx < len(raw_graph.node_names)
                else ""
            )
            module_name = node_name
            head_idx = None
        else:
            node_name, module_name, head_idx = identity
        layer_label = _component_layer_label(module_name, node_name)
        module_type = _component_module_type(module_name, node_name)
        layer_counts[layer_label] += 1
        module_type_counts[module_type] += 1
        head_label = _component_head_label(module_name, node_name, head_idx)
        if head_label:
            head_counts[head_label] += 1
    return LayerModuleHeadStatistics(
        layer_counts=dict(sorted(layer_counts.items())),
        module_type_counts=dict(sorted(module_type_counts.items())),
        head_counts=dict(sorted(head_counts.items())),
        attention_head_count=len(head_counts),
    )


def ground_truth_circuit_statistics(
    raw_graph: RawGraphArtifact,
    *,
    benchmark: str = "",
    case_id: str = "",
    metadata: Mapping[str, object] | None = None,
) -> GroundTruthCircuitStatistics:
    """Collect ground-truth edge and node coverage from a raw graph."""
    mask = raw_graph.ground_truth_mask
    if benchmark == "mib" and case_id != "interpbench_ioi":
        mask = None
    raw_metadata = metadata or {}
    if benchmark == "interpbench" and mask is None:
        raise ValueError(
            f"InterpBench row {case_id!r} must include a serialized ground_truth_mask."
        )
    _validate_mib_ground_truth_mask_metadata(
        benchmark=benchmark,
        case_id=case_id,
        mask=mask,
        metadata=raw_metadata,
    )
    has_ground_truth = _raw_graph_has_ground_truth(
        benchmark=benchmark,
        case_id=case_id,
        mask=mask,
    )
    metadata = _ground_truth_metadata(
        benchmark=benchmark,
        case_id=case_id,
        has_ground_truth=has_ground_truth,
        metadata=raw_metadata,
    )
    mask_contract = _ground_truth_mask_contract(
        benchmark=benchmark,
        case_id=case_id,
        mask=mask,
        has_ground_truth=has_ground_truth,
    )
    mask_shape = () if mask is None else tuple(int(dim) for dim in mask.shape)
    if not has_ground_truth:
        return GroundTruthCircuitStatistics(
            has_ground_truth=False,
            mask_contract=mask_contract,
            mask_shape=mask_shape,
            **metadata,
        )
    if mask is None:
        raise ValueError(
            f"{benchmark}/{case_id} is marked as having ground truth but has no "
            "serialized ground_truth_mask."
        )
    flat_mask = mask.detach().flatten().to(dtype=torch.float32, device="cpu") > 0.5
    gt_indices = {
        int(index)
        for index, value in enumerate(flat_mask.tolist())
        if bool(value)
    }
    gt_nodes: set[int] = set()
    node_types = {
        idx: _node_type(name)
        for idx, name in enumerate(raw_graph.node_names)
    }
    gt_node_type_counts: Counter[str] = Counter()
    gt_edge_type_counts: Counter[str] = Counter()
    gt_operator_shape_counts: Counter[str] = Counter()
    gt_source_state_kind_counts: Counter[str] = Counter()
    gt_in_degrees: Counter[int] = Counter()
    gt_out_degrees: Counter[int] = Counter()
    gt_edges: list[tuple[int, int]] = []
    self_loop_count = 0
    for record in raw_graph.edge_records:
        if int(record.edge_idx) not in gt_indices:
            continue
        src_idx = int(record.src_idx)
        dst_idx = int(record.dst_idx)
        gt_nodes.add(src_idx)
        gt_nodes.add(dst_idx)
        gt_edge_type_counts[_edge_type(record, node_types)] += 1
        gt_operator_shape_counts[_operator_shape_key(record)] += 1
        gt_source_state_kind_counts[str(record.src_state_kind)] += 1
        gt_out_degrees[src_idx] += 1
        gt_in_degrees[dst_idx] += 1
        gt_edges.append((src_idx, dst_idx))
        if src_idx == dst_idx:
            self_loop_count += 1
    if len(gt_edges) != len(gt_indices):
        raise ValueError(
            f"{benchmark}/{case_id} ground_truth_mask selected edge indices that "
            "are not present in raw graph edge_records."
        )
    for node_idx in gt_nodes:
        gt_node_type_counts[node_types.get(node_idx, "unknown")] += 1
    edge_count = len(gt_indices)
    node_count = len(gt_nodes)
    max_edges = node_count * max(node_count - 1, 0)
    component_count, largest_component_nodes, largest_component_edges = (
        _weakly_connected_component_summary(gt_nodes, gt_edges)
    )
    gt_node_order = sorted(gt_nodes)
    return GroundTruthCircuitStatistics(
        has_ground_truth=True,
        edge_count=edge_count,
        node_count=node_count,
        edge_fraction=(
            0.0
            if int(raw_graph.num_edges) == 0
            else edge_count / int(raw_graph.num_edges)
        ),
        node_fraction=(
            0.0
            if int(raw_graph.num_nodes) == 0
            else node_count / int(raw_graph.num_nodes)
        ),
        density_directed_no_self=(
            0.0 if max_edges == 0 else (edge_count - self_loop_count) / max_edges
        ),
        self_loop_count=self_loop_count,
        weakly_connected_component_count=component_count,
        largest_weakly_connected_component_node_count=largest_component_nodes,
        largest_weakly_connected_component_edge_count=largest_component_edges,
        mask_contract=mask_contract,
        mask_shape=mask_shape,
        node_type_counts=dict(sorted(gt_node_type_counts.items())),
        edge_type_counts=dict(sorted(gt_edge_type_counts.items())),
        operator_shape_counts=dict(sorted(gt_operator_shape_counts.items())),
        source_state_kind_counts=dict(sorted(gt_source_state_kind_counts.items())),
        in_degree=numeric_summary(
            [int(gt_in_degrees[node_idx]) for node_idx in gt_node_order]
        ),
        out_degree=numeric_summary(
            [int(gt_out_degrees[node_idx]) for node_idx in gt_node_order]
        ),
        line_graph=line_graph_statistics(raw_graph, edge_indices=gt_indices),
        layer_module_head=layer_module_head_statistics(
            raw_graph,
            node_indices=gt_nodes,
        ),
        **metadata,
    )


def _weakly_connected_component_summary(
    nodes: set[int],
    edges: Sequence[tuple[int, int]],
) -> tuple[int, int, int]:
    if not nodes:
        return (0, 0, 0)
    adjacency: dict[int, set[int]] = {node: set() for node in nodes}
    for src_idx, dst_idx in edges:
        adjacency.setdefault(src_idx, set()).add(dst_idx)
        adjacency.setdefault(dst_idx, set()).add(src_idx)
    visited: set[int] = set()
    component_count = 0
    largest_node_count = 0
    largest_edge_count = 0
    for start in sorted(nodes):
        if start in visited:
            continue
        component_count += 1
        stack = [start]
        component_nodes: set[int] = set()
        visited.add(start)
        while stack:
            node = stack.pop()
            component_nodes.add(node)
            for neighbor in sorted(adjacency.get(node, ())):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                stack.append(neighbor)
        component_edge_count = sum(
            1
            for src_idx, dst_idx in edges
            if src_idx in component_nodes and dst_idx in component_nodes
        )
        if (
            len(component_nodes) > largest_node_count
            or (
                len(component_nodes) == largest_node_count
                and component_edge_count > largest_edge_count
            )
        ):
            largest_node_count = len(component_nodes)
            largest_edge_count = component_edge_count
    return (component_count, largest_node_count, largest_edge_count)


def _validate_mib_ground_truth_mask_metadata(
    *,
    benchmark: str,
    case_id: str,
    mask: torch.Tensor | None,
    metadata: Mapping[str, object],
) -> None:
    """Raise when MIB's IOI metadata and its serialized mask disagree on edge counts."""
    if benchmark != "mib":
        return
    if case_id != "interpbench_ioi":
        return
    unknown = _unknown_ground_truth_metadata_keys(metadata)
    if unknown:
        raise ValueError(
            "MIB interpbench_ioi metadata contains unknown ground-truth fields: "
            + ", ".join(unknown)
        )
    provenance = str(metadata.get("ground_truth_provenance") or "")
    ground_truth_format = str(metadata.get("ground_truth_format") or "")
    claims_serialized_mask = (
        provenance == "mib_hf_interpbench_graph_json"
        or ground_truth_format == "autocircuit_edge_mask_mapped_from_mib_eap_graph"
    )
    claims_unserialized_reference = (
        provenance == "mib_hf_interpbench_graph_json_not_serialized"
        or ground_truth_format == "mib_eap_graph"
    )
    if claims_serialized_mask and mask is None:
        raise ValueError(
            "MIB interpbench_ioi metadata claims a serialized ground-truth mask, "
            "but the raw graph has no ground_truth_mask."
        )
    if claims_unserialized_reference and mask is not None:
        raise ValueError(
            "MIB interpbench_ioi metadata claims an unserialized reference graph, "
            "but the raw graph already contains a ground_truth_mask."
        )


def _has_ground_truth_metadata(metadata: Mapping[str, object]) -> bool:
    return any(key in metadata for key in GROUND_TRUTH_STATISTICS_METADATA_KEYS)


def _unknown_ground_truth_metadata_keys(metadata: Mapping[str, object]) -> tuple[str, ...]:
    allowed = set(GROUND_TRUTH_STATISTICS_METADATA_KEYS)
    return tuple(
        sorted(
            str(key)
            for key in metadata
            if str(key).startswith("ground_truth_") and str(key) not in allowed
        )
    )


def _raw_graph_has_ground_truth(
    *,
    benchmark: str,
    case_id: str,
    mask: torch.Tensor | None,
) -> bool:
    """Return whether a serialized mask is part of this benchmark contract."""
    if benchmark == "mib":
        return case_id == "interpbench_ioi" and mask is not None
    return mask is not None


def _ground_truth_mask_contract(
    *,
    benchmark: str,
    case_id: str,
    mask: torch.Tensor | None,
    has_ground_truth: bool,
) -> str:
    if benchmark == "mib" and case_id != "interpbench_ioi":
        return "behavior_only"
    if mask is None:
        if benchmark == "mib" and case_id == "interpbench_ioi":
            return "unserialized_reference"
        return "missing"
    if has_ground_truth:
        return "serialized_mask"
    return "serialized_mask_without_ground_truth_contract"


def _ground_truth_metadata(
    *,
    benchmark: str,
    case_id: str,
    has_ground_truth: bool,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """Return stable provenance fields for one ground-truth circuit source."""
    metadata = metadata or {}
    if benchmark == "mib":
        if case_id != "interpbench_ioi":
            return {
                "provenance": "none_behavior_only",
                "format": "none",
                "reference": "",
                "evaluation": "cmd_cpr",
            }
        if _has_ground_truth_metadata(metadata):
            return {
                "provenance": str(metadata.get("ground_truth_provenance") or ""),
                "format": str(metadata.get("ground_truth_format") or ""),
                "reference": str(metadata.get("ground_truth_reference") or ""),
                "evaluation": str(metadata.get("ground_truth_evaluation") or ""),
            }
        return {
            "provenance": (
                "mib_hf_interpbench_graph_json"
                if has_ground_truth
                else "mib_hf_interpbench_graph_json_not_serialized"
            ),
            "format": (
                "autocircuit_edge_mask_mapped_from_mib_eap_graph"
                if has_ground_truth
                else "mib_eap_graph"
            ),
            "reference": "hf://mib-bench/interpbench/interpbench_graph.json",
            "evaluation": "mib_auroc",
        }
    if _has_ground_truth_metadata(metadata):
        return {
            "provenance": str(metadata.get("ground_truth_provenance") or ""),
            "format": str(metadata.get("ground_truth_format") or ""),
            "reference": str(metadata.get("ground_truth_reference") or ""),
            "evaluation": str(metadata.get("ground_truth_evaluation") or ""),
        }
    if benchmark == "interpbench":
        return {
            "provenance": "interpbench_edges_pkl",
            "format": "autocircuit_edge_mask",
            "reference": "staged InterpBench edges.pkl",
            "evaluation": "auroc",
        }
    return {
        "provenance": "",
        "format": "",
        "reference": "",
        "evaluation": "",
    }


def feature_bank_source_statistics(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
    *,
    graph_sha256: str | None = None,
    graph_statistics_source: str = "",
) -> FeatureBankSourceStatistics:
    """Collect deterministic source paths and checksums for one manifest."""
    manifest_path = layout.manifest_path(manifest.benchmark, manifest.case_id)
    graph_path = (
        layout.case_dir(manifest.benchmark, manifest.case_id)
        / manifest.graph.relative_path
    )
    return FeatureBankSourceStatistics(
        feature_version=manifest.feature_version,
        manifest_path=manifest_path.relative_to(layout.root).as_posix(),
        graph_path=graph_path.relative_to(layout.root).as_posix(),
        manifest_sha256=sha256_file(manifest_path),
        graph_sha256=graph_sha256 or sha256_file(graph_path),
        graph_hash=manifest.graph.graph_hash,
        graph_statistics_source=_graph_statistics_source_value(
            graph_statistics_source,
            context=(
                "feature-bank source statistics "
                f"{manifest.benchmark}/{manifest.case_id}"
            ),
        ),
        shard_count=len(manifest.shards),
        shard_pools=tuple(str(shard.pool.value) for shard in manifest.shards),
    )


def split_inventory_statistics(
    manifest: FeatureBankCaseManifest,
) -> SplitInventoryStatistics:
    """Collect materialized split and pool counts from one feature-bank manifest."""
    pool_example_counts = {
        str(shard.pool.value): int(shard.example_count)
        for shard in manifest.shards
    }
    pool_tensor_counts = {
        str(shard.pool.value): len(shard.tensors)
        for shard in manifest.shards
    }
    tensor_shape_counts: Counter[str] = Counter()
    for shard in manifest.shards:
        for tensor in shard.tensors:
            shape = "x".join(str(dim) for dim in tensor.shape)
            tensor_shape_counts[f"{tensor.key}:{shape}:{tensor.dtype}"] += 1
    available_pools = _ordered_pool_values(pool_example_counts)
    missing_standard_pools = tuple(
        pool.value
        for pool in FEATURE_BANK_POOL_ORDER
        if pool.value not in pool_example_counts
    )
    split_pool_counts: Counter[str] = Counter()
    split_pool_example_rows: Counter[str] = Counter()
    role_pool_counts: Counter[str] = Counter()
    role_pool_example_rows: Counter[str] = Counter()
    for pool, example_count in pool_example_counts.items():
        split = feature_bank_pool_split(pool)
        role = feature_bank_pool_role(pool)
        split_pool_counts[split] += 1
        split_pool_example_rows[split] += int(example_count)
        role_pool_counts[role] += 1
        role_pool_example_rows[role] += int(example_count)
    return SplitInventoryStatistics(
        available_pools=available_pools,
        missing_standard_pools=missing_standard_pools,
        pool_example_counts=dict(sorted(pool_example_counts.items())),
        split_pool_counts=dict(sorted(split_pool_counts.items())),
        split_pool_example_rows=dict(sorted(split_pool_example_rows.items())),
        role_pool_counts=dict(sorted(role_pool_counts.items())),
        role_pool_example_rows=dict(sorted(role_pool_example_rows.items())),
        pool_tensor_counts=dict(sorted(pool_tensor_counts.items())),
        tensor_shape_counts=dict(sorted(tensor_shape_counts.items())),
    )


def _graph_statistics_sidecar_relative_path(graph_relative_path: str) -> str:
    """Return the sidecar path for one graph file, relative to the bank root."""
    graph_path = PurePosixPath(str(graph_relative_path))
    if not graph_path.name:
        raise ValueError("Feature-bank graph relative_path must name a file.")
    sidecar_name = f"{graph_path.stem}_statistics.json"
    return graph_path.with_name(sidecar_name).as_posix()


def _graph_statistics_sidecar_path(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
) -> Path:
    return (
        layout.case_dir(manifest.benchmark, manifest.case_id)
        / _graph_statistics_sidecar_relative_path(manifest.graph.relative_path)
    )


def _graph_statistics_sidecar_payload(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
    raw_graph_payload: RawGraphArtifact | Mapping[str, object],
    *,
    raw_graph_hash: str | None = None,
) -> dict[str, object]:
    """Build the compact graph-statistics sidecar payload for one materialized case."""
    if manifest.graph.graph_hash is not None:
        observed_graph_hash = raw_graph_hash
        if observed_graph_hash is None:
            observed_graph_hash = _raw_graph_artifact_hash_if_available(
                raw_graph_payload
            )
        if observed_graph_hash is None:
            raise ValueError(
                "Raw graph payload content hash cannot be verified from a "
                "statistics-only graph view for "
                f"{manifest.benchmark}/{manifest.case_id}."
            )
        if observed_graph_hash != manifest.graph.graph_hash:
            raise ValueError(
                "Raw graph payload content hash does not match the manifest graph hash "
                f"for {manifest.benchmark}/{manifest.case_id}: "
                f"manifest={manifest.graph.graph_hash} loaded={observed_graph_hash}."
            )
    raw_graph = _coerce_raw_graph_statistics_artifact(raw_graph_payload)
    validate_raw_graph_artifact(raw_graph)
    _validate_raw_graph_statistics_shape(raw_graph, manifest)
    graph_path = (
        layout.case_dir(manifest.benchmark, manifest.case_id)
        / manifest.graph.relative_path
    )
    model = model_statistics_for_case(
        manifest.benchmark,
        manifest.case_id,
        metadata=manifest.metadata,
        raw_graph=raw_graph,
    )
    return {
        "schema_version": GRAPH_STATISTICS_SIDECAR_SCHEMA_VERSION,
        "benchmark": manifest.benchmark,
        "case_id": manifest.case_id,
        "feature_version": manifest.feature_version,
        "graph": manifest.graph.to_dict(),
        "graph_sha256": sha256_file(graph_path),
        "model": model.to_dict(),
        "raw_circuit": raw_circuit_statistics(raw_graph).to_dict(),
        "ground_truth": ground_truth_circuit_statistics(
            raw_graph,
            benchmark=manifest.benchmark,
            case_id=manifest.case_id,
            metadata=manifest.metadata,
        ).to_dict(),
    }


def _raw_graph_artifact_hash_if_available(
    raw_graph_payload: RawGraphArtifact | Mapping[str, object],
) -> str | None:
    try:
        return raw_graph_artifact_hash(raw_graph_payload)
    except NotImplementedError as exc:
        if "meta tensor" not in str(exc).lower():
            raise
        return None


def write_graph_statistics_sidecar(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
    raw_graph_payload: RawGraphArtifact | Mapping[str, object],
    *,
    raw_graph_hash: str | None = None,
) -> Path:
    """Write the compact graph-statistics sidecar for one feature-bank case."""
    path = _graph_statistics_sidecar_path(layout, manifest)
    payload = _graph_statistics_sidecar_payload(
        layout,
        manifest,
        raw_graph_payload,
        raw_graph_hash=raw_graph_hash,
    )
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_graph_statistics_sidecar(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
) -> GraphStatisticsSidecar | None:
    """Load compact graph statistics when a materialized case provides them."""
    path = _graph_statistics_sidecar_path(layout, manifest)
    if not path.exists():
        return None
    graph_path = (
        layout.case_dir(manifest.benchmark, manifest.case_id)
        / manifest.graph.relative_path
    )
    observed_graph_sha256 = sha256_file(graph_path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in graph statistics sidecar {path}.") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object for graph statistics sidecar {path}.")
    return _graph_statistics_sidecar_from_payload(
        payload,
        manifest,
        observed_graph_sha256=observed_graph_sha256,
        context=f"graph statistics sidecar {path}",
    )


def benchmark_case_statistics_from_store(
    store: FeatureBankCaseStore,
    *,
    target_set: str,
    require_graph_statistics_sidecar: bool = False,
) -> BenchmarkCaseStatistics:
    """Collect all statistics available from one feature-bank case store."""
    manifest = store.manifest
    sidecar = load_graph_statistics_sidecar(store.layout, manifest)
    if sidecar is None:
        if require_graph_statistics_sidecar:
            raise ValueError(
                "Missing graph statistics sidecar for "
                f"{manifest.benchmark}/{manifest.case_id}; refusing legacy graph.pt "
                "fallback because graph-statistics sidecars are required."
            )
        raw_graph = _load_raw_graph_for_statistics(store)
        raw_circuit = raw_circuit_statistics(raw_graph)
        ground_truth = ground_truth_circuit_statistics(
            raw_graph,
            benchmark=manifest.benchmark,
            case_id=manifest.case_id,
            metadata=manifest.metadata,
        )
        model = model_statistics_for_case(
            manifest.benchmark,
            manifest.case_id,
            metadata=manifest.metadata,
            raw_graph=raw_graph,
        )
        graph_sha256 = None
        graph_statistics_source = GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT
    else:
        raw_circuit = sidecar.raw_circuit
        ground_truth = sidecar.ground_truth
        model = sidecar.model
        graph_sha256 = sidecar.graph_sha256
        graph_statistics_source = GRAPH_STATISTICS_SOURCE_SIDECAR
    return BenchmarkCaseStatistics(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        target_set=target_set,
        case_metadata=case_task_metadata_for_case(
            manifest.benchmark,
            manifest.case_id,
            metadata=manifest.metadata,
        ),
        model=model,
        raw_circuit=raw_circuit,
        ground_truth=ground_truth,
        split_inventory=split_inventory_statistics(manifest),
        feature_bank=feature_bank_source_statistics(
            store.layout,
            manifest,
            graph_sha256=graph_sha256,
            graph_statistics_source=graph_statistics_source,
        ),
    )


def _load_raw_graph_for_statistics(
    store: FeatureBankCaseStore,
) -> RawGraphArtifact:
    """Load one raw graph, skipping the content hash when the manifest records it."""
    manifest = store.manifest
    graph_path = (
        store.layout.case_dir(manifest.benchmark, manifest.case_id)
        / manifest.graph.relative_path
    )
    payload = _torch_load_raw_graph_payload(graph_path)
    raw_graph = _coerce_raw_graph_statistics_artifact(payload)
    validate_raw_graph_artifact(raw_graph)
    _validate_raw_graph_statistics_shape(raw_graph, manifest)
    return raw_graph


def _validate_raw_graph_statistics_shape(
    raw_graph: RawGraphArtifact,
    manifest: FeatureBankCaseManifest,
) -> None:
    loaded_graph_spec = FeatureBankGraphSpec(
        relative_path=manifest.graph.relative_path,
        num_nodes=int(raw_graph.num_nodes),
        num_edges=int(raw_graph.num_edges),
        graph_hash=manifest.graph.graph_hash,
    )
    if (
        manifest.graph.relative_path != loaded_graph_spec.relative_path
        or manifest.graph.num_nodes != loaded_graph_spec.num_nodes
        or manifest.graph.num_edges != loaded_graph_spec.num_edges
    ):
        raise ValueError(
            "Loaded raw graph does not match manifest graph shape for "
            f"{manifest.benchmark}/{manifest.case_id}: "
            f"manifest={manifest.graph} loaded={loaded_graph_spec}."
        )


def _graph_statistics_sidecar_from_payload(
    payload: Mapping[str, object],
    manifest: FeatureBankCaseManifest,
    *,
    observed_graph_sha256: str,
    context: str,
) -> GraphStatisticsSidecar:
    observed = payload.get("schema_version")
    if observed != GRAPH_STATISTICS_SIDECAR_SCHEMA_VERSION:
        raise ValueError(
            f"Expected {context} schema_version "
            f"{GRAPH_STATISTICS_SIDECAR_SCHEMA_VERSION}, got {observed!r}."
        )
    if _required_str(payload, "benchmark", context=context) != manifest.benchmark:
        raise ValueError(f"{context} benchmark does not match the manifest.")
    if _required_str(payload, "case_id", context=context) != manifest.case_id:
        raise ValueError(f"{context} case_id does not match the manifest.")
    if (
        _required_str(payload, "feature_version", context=context)
        != manifest.feature_version
    ):
        raise ValueError(f"{context} feature_version does not match the manifest.")

    sidecar_graph = FeatureBankGraphSpec.from_dict(
        _required_mapping(payload, "graph", context=context)
    )
    if sidecar_graph != manifest.graph:
        raise ValueError(
            f"{context} graph spec does not match the manifest graph spec."
        )
    graph_sha256 = _required_str(payload, "graph_sha256", context=context)
    if graph_sha256 != observed_graph_sha256:
        raise ValueError(f"{context} graph_sha256 does not match graph.pt.")

    raw_circuit = _raw_circuit_statistics_from_dict(
        _required_mapping(payload, "raw_circuit", context=context),
        context=f"{context}.raw_circuit",
    )
    model = _model_statistics_from_dict(
        _required_mapping(payload, "model", context=context),
        context=f"{context}.model",
    )
    _validate_graph_statistics_sidecar_model_metadata(
        model,
        manifest,
        context=context,
    )
    ground_truth = _ground_truth_circuit_statistics_from_dict(
        _required_mapping(payload, "ground_truth", context=context),
        context=f"{context}.ground_truth",
    )
    expected_ground_truth_metadata = _ground_truth_metadata(
        benchmark=manifest.benchmark,
        case_id=manifest.case_id,
        has_ground_truth=ground_truth.has_ground_truth,
        metadata=manifest.metadata,
    )
    observed_ground_truth_metadata = {
        "provenance": ground_truth.provenance,
        "format": ground_truth.format,
        "reference": ground_truth.reference,
        "evaluation": ground_truth.evaluation,
    }
    if observed_ground_truth_metadata != expected_ground_truth_metadata:
        raise ValueError(
            f"{context} ground-truth metadata does not match the manifest."
        )
    if raw_circuit.node_count != manifest.graph.num_nodes:
        raise ValueError(f"{context} raw node count does not match the manifest.")
    if raw_circuit.edge_count != manifest.graph.num_edges:
        raise ValueError(f"{context} raw edge count does not match the manifest.")
    if ground_truth.node_count > raw_circuit.node_count:
        raise ValueError(f"{context} ground-truth node count exceeds raw nodes.")
    if ground_truth.edge_count > raw_circuit.edge_count:
        raise ValueError(f"{context} ground-truth edge count exceeds raw edges.")
    return GraphStatisticsSidecar(
        raw_circuit=raw_circuit,
        ground_truth=ground_truth,
        model=model,
        graph_sha256=graph_sha256,
    )


def _validate_graph_statistics_sidecar_model_metadata(
    observed: ModelStatistics,
    manifest: FeatureBankCaseManifest,
    *,
    context: str,
) -> None:
    """Raise when a cached sidecar describes a different model than its manifest."""
    expected = model_statistics_for_case(
        manifest.benchmark,
        manifest.case_id,
        metadata=manifest.metadata,
    )
    for field_name in MODEL_STATISTICS_FIELD_NAMES:
        expected_source = expected.field_sources.get(field_name, "unknown")
        observed_source = observed.field_sources.get(field_name, "unknown")
        expected_value = getattr(expected, field_name)
        observed_value = getattr(observed, field_name)
        if expected_source != "unknown":
            if observed_value != expected_value:
                raise ValueError(
                    f"{context} model metadata field {field_name} does not "
                    "match the manifest."
                )
            if observed_source != expected_source:
                raise ValueError(
                    f"{context} model metadata provenance for {field_name} "
                    "does not match the manifest."
                )
        elif observed_source == "manifest":
            raise ValueError(
                f"{context} model metadata provenance for {field_name} is stale; "
                "the manifest no longer supplies that field."
            )


def _coerce_raw_graph_statistics_artifact(payload: object) -> RawGraphArtifact:
    """Load a raw graph with its operator matrices replaced by shape-only stubs.

    Statistics need topology, edge metadata, ground-truth labels, and tensor
    shapes, but never an operator's values.
    ``coerce_raw_graph_artifact`` copies and validates every matrix, which
    makes generating statistics scale with feature dimensionality for no
    benefit here.
    The stubs are meta tensors carrying the real shape and nothing else: they
    hold no values, and their dtype is uniform rather than the source's.
    """
    if isinstance(payload, RawGraphArtifact):
        return _statistics_artifact_from_raw_graph(payload)
    if not isinstance(payload, Mapping):
        raise TypeError(
            "Raw graph statistics loading expected a mapping payload or "
            f"RawGraphArtifact, got {type(payload).__name__}."
        )
    return _statistics_artifact_from_mapping(payload)


def _statistics_artifact_from_mapping(
    payload: Mapping[str, object],
) -> RawGraphArtifact:
    edge_index = payload.get("edge_index")
    edge_records = payload.get("edge_records")
    node_names = payload.get("node_names")
    if not torch.is_tensor(edge_index):
        raise TypeError("Raw graph payload must contain a tensor edge_index.")
    if not isinstance(edge_records, Sequence) or isinstance(edge_records, (str, bytes)):
        raise TypeError("Raw graph payload must contain edge_records as a sequence.")
    if not isinstance(node_names, Sequence) or isinstance(node_names, (str, bytes)):
        raise TypeError("Raw graph payload must contain node_names as a sequence.")

    records = [
        _statistics_edge_record_from_mapping(record)
        for record in edge_records
    ]
    ground_truth_mask = payload.get("ground_truth_mask")
    return _statistics_artifact(
        edge_index=edge_index,
        ground_truth_mask=ground_truth_mask,
        node_names=node_names,
        edge_records=records,
        num_nodes=payload["num_nodes"],
        num_edges=payload["num_edges"],
    )


def _statistics_artifact_from_raw_graph(
    raw_graph: RawGraphArtifact,
) -> RawGraphArtifact:
    records = [
        _statistics_edge_record_from_record(record)
        for record in raw_graph.edge_records
    ]
    return _statistics_artifact(
        edge_index=raw_graph.edge_index,
        ground_truth_mask=raw_graph.ground_truth_mask,
        node_names=raw_graph.node_names,
        edge_records=records,
        num_nodes=raw_graph.num_nodes,
        num_edges=raw_graph.num_edges,
    )


def _statistics_artifact(
    *,
    edge_index: object,
    ground_truth_mask: object,
    node_names: Sequence[object],
    edge_records: Sequence[RawGraphEdgeRecord],
    num_nodes: object,
    num_edges: object,
) -> RawGraphArtifact:
    if not torch.is_tensor(edge_index):
        raise TypeError("Raw graph payload must contain a tensor edge_index.")
    if ground_truth_mask is not None and not torch.is_tensor(ground_truth_mask):
        raise TypeError("Raw graph payload ground_truth_mask must be a tensor or None.")
    _validate_statistics_edge_record_shape_consistency(edge_records)
    raw_graph = RawGraphArtifact(
        edge_index=edge_index.detach().to(dtype=torch.long, device="cpu"),
        ground_truth_mask=(
            None
            if ground_truth_mask is None
            else ground_truth_mask.detach().to(dtype=torch.float32, device="cpu")
        ),
        node_names=tuple(str(name) for name in node_names),
        edge_records=tuple(sorted(edge_records, key=lambda item: item.edge_idx)),
        num_nodes=int(num_nodes),
        num_edges=int(num_edges),
    )
    validate_raw_graph_artifact(raw_graph)
    return raw_graph


def _validate_statistics_edge_record_shape_consistency(
    edge_records: Sequence[RawGraphEdgeRecord],
) -> None:
    writer_shapes: dict[
        tuple[str, int | None],
        tuple[tuple[int, int], tuple[str, int, int]],
    ] = {}
    reader_shapes: dict[tuple[str, int | None], tuple[int, int]] = {}
    for record in edge_records:
        writer_key = (record.src_module_name, record.src_head_idx)
        writer_value = (
            tuple(int(dim) for dim in record.write_matrix.shape),
            (
                record.src_state_kind,
                int(record.src_vocab_size),
                int(record.src_pos_size),
            ),
        )
        existing_writer = writer_shapes.setdefault(writer_key, writer_value)
        if existing_writer != writer_value:
            raise ValueError(
                "Raw graph statistics payload reuses logical writer key "
                f"{writer_key!r} with inconsistent shape or source metadata."
            )
        reader_key = (record.dst_module_name, record.dst_head_idx)
        reader_value = tuple(int(dim) for dim in record.read_matrix.shape)
        existing_reader = reader_shapes.setdefault(reader_key, reader_value)
        if existing_reader != reader_value:
            raise ValueError(
                "Raw graph statistics payload reuses logical reader key "
                f"{reader_key!r} with inconsistent shape."
            )


def _statistics_edge_record_from_mapping(
    raw_record: object,
) -> RawGraphEdgeRecord:
    if not isinstance(raw_record, Mapping):
        raise TypeError("Each raw graph edge record must be a mapping.")
    write_matrix = raw_record.get("write_matrix")
    read_matrix = raw_record.get("read_matrix")
    if not torch.is_tensor(write_matrix) or not torch.is_tensor(read_matrix):
        raise TypeError("Each edge record must contain tensor write/read matrices.")
    return _statistics_edge_record(
        edge_idx=raw_record["edge_idx"],
        src_idx=raw_record["src_idx"],
        dst_idx=raw_record["dst_idx"],
        src_name=raw_record["src_name"],
        dst_name=raw_record["dst_name"],
        src_module_name=raw_record["src_module_name"],
        dst_module_name=raw_record["dst_module_name"],
        src_head_idx=raw_record["src_head_idx"],
        dst_head_idx=raw_record["dst_head_idx"],
        seq_idx=raw_record.get("seq_idx"),
        write_shape=tuple(int(dim) for dim in write_matrix.shape),
        read_shape=tuple(int(dim) for dim in read_matrix.shape),
        src_state_kind=raw_record.get("src_state_kind", "dense"),
        src_vocab_size=raw_record.get("src_vocab_size", 0),
        src_pos_size=raw_record.get("src_pos_size", 0),
    )


def _statistics_edge_record_from_record(
    raw_record: RawGraphEdgeRecord,
) -> RawGraphEdgeRecord:
    return _statistics_edge_record(
        edge_idx=raw_record.edge_idx,
        src_idx=raw_record.src_idx,
        dst_idx=raw_record.dst_idx,
        src_name=raw_record.src_name,
        dst_name=raw_record.dst_name,
        src_module_name=raw_record.src_module_name,
        dst_module_name=raw_record.dst_module_name,
        src_head_idx=raw_record.src_head_idx,
        dst_head_idx=raw_record.dst_head_idx,
        seq_idx=raw_record.seq_idx,
        write_shape=tuple(int(dim) for dim in raw_record.write_matrix.shape),
        read_shape=tuple(int(dim) for dim in raw_record.read_matrix.shape),
        src_state_kind=raw_record.src_state_kind,
        src_vocab_size=raw_record.src_vocab_size,
        src_pos_size=raw_record.src_pos_size,
    )


def _statistics_edge_record(
    *,
    edge_idx: object,
    src_idx: object,
    dst_idx: object,
    src_name: object,
    dst_name: object,
    src_module_name: object,
    dst_module_name: object,
    src_head_idx: object,
    dst_head_idx: object,
    seq_idx: object,
    write_shape: Sequence[int],
    read_shape: Sequence[int],
    src_state_kind: object,
    src_vocab_size: object,
    src_pos_size: object,
) -> RawGraphEdgeRecord:
    src_head = None if src_head_idx is None else int(src_head_idx)
    dst_head = None if dst_head_idx is None else int(dst_head_idx)
    sequence_index = None if seq_idx is None else int(seq_idx)
    return RawGraphEdgeRecord(
        edge_idx=int(edge_idx),
        src_idx=int(src_idx),
        dst_idx=int(dst_idx),
        src_name=str(src_name),
        dst_name=str(dst_name),
        src_module_name=str(src_module_name),
        dst_module_name=str(dst_module_name),
        src_head_idx=src_head,
        dst_head_idx=dst_head,
        write_matrix=_shape_only_operator_matrix(write_shape, field_name="write_matrix"),
        read_matrix=_shape_only_operator_matrix(read_shape, field_name="read_matrix"),
        seq_idx=sequence_index,
        src_state_kind=_canonical_statistics_source_state_kind(src_state_kind),
        src_vocab_size=int(src_vocab_size),
        src_pos_size=int(src_pos_size),
    )


def _shape_only_operator_matrix(
    shape: Sequence[int],
    *,
    field_name: str,
) -> torch.Tensor:
    if len(shape) != 2:
        raise ValueError(
            f"Raw graph {field_name} must be rank-2, got shape {tuple(shape)}."
        )
    if any(int(dim) < 0 for dim in shape):
        raise ValueError(
            f"Raw graph {field_name} shape must be non-negative, got {tuple(shape)}."
        )
    return torch.empty(
        tuple(int(dim) for dim in shape),
        dtype=torch.float32,
        device="meta",
    )


def _canonical_statistics_source_state_kind(value: object) -> str:
    source_state_kind = str(value)
    if source_state_kind == "token_position":
        return "token_position_coefficients"
    if source_state_kind in {"dense", "token_position_coefficients"}:
        return source_state_kind
    return source_state_kind


def _torch_load_raw_graph_payload(graph_path: object) -> object:
    try:
        return torch.load(
            graph_path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    except TypeError:
        return torch.load(graph_path, map_location="cpu", weights_only=False)
    except RuntimeError as exc:
        if "mmap" not in str(exc).lower():
            raise
        return torch.load(graph_path, map_location="cpu", weights_only=False)


def benchmark_statistics_from_feature_bank(
    layout: FeatureBankLayout,
    *,
    benchmark: str,
    case_ids: Sequence[str],
    target_set: str,
    progress_callback: Callable[[str], None] | None = None,
    require_graph_statistics_sidecars: bool = False,
) -> list[BenchmarkCaseStatistics]:
    """Collect statistics for ``case_ids`` from one cached feature bank."""
    rows: list[BenchmarkCaseStatistics] = []
    for case_id in case_ids:
        from mi.data.feature_bank import load_feature_bank_manifest

        if progress_callback is not None:
            progress_callback(f"loading {benchmark}/{case_id}")
        manifest = load_feature_bank_manifest(layout, benchmark, str(case_id))
        rows.append(
            benchmark_case_statistics_from_store(
                FeatureBankCaseStore(layout, manifest),
                target_set=target_set,
                require_graph_statistics_sidecar=require_graph_statistics_sidecars,
            )
        )
        if progress_callback is not None:
            progress_callback(f"loaded {benchmark}/{case_id}")
    return rows


def benchmark_case_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str = "benchmark statistics case",
) -> BenchmarkCaseStatistics:
    """Reconstruct one schema-versioned benchmark-statistics row."""
    _require_statistics_schema_version(payload, context=context)
    benchmark = _required_str(payload, "benchmark", context=context)
    case_id = _required_str(payload, "case_id", context=context)
    feature_bank_payload = payload.get("feature_bank")
    feature_bank = (
        None
        if feature_bank_payload is None
        else _feature_bank_source_statistics_from_dict(
            _as_mapping(feature_bank_payload, context=f"{context}.feature_bank"),
            context=f"{context}.feature_bank",
        )
    )
    case_metadata_payload = payload.get("case_metadata")
    case_metadata = (
        case_task_metadata_for_case(benchmark, case_id)
        if case_metadata_payload is None
        else _case_task_metadata_from_dict(
            _as_mapping(case_metadata_payload, context=f"{context}.case_metadata"),
            fallback_case_id=case_id,
        )
    )
    return BenchmarkCaseStatistics(
        benchmark=benchmark,
        case_id=case_id,
        target_set=_required_str(payload, "target_set", context=context),
        case_metadata=case_metadata,
        model=_model_statistics_from_dict(
            _required_mapping(payload, "model", context=context),
            context=f"{context}.model",
        ),
        raw_circuit=_raw_circuit_statistics_from_dict(
            _required_mapping(payload, "raw_circuit", context=context),
            context=f"{context}.raw_circuit",
        ),
        ground_truth=_ground_truth_circuit_statistics_from_dict(
            _required_mapping(payload, "ground_truth", context=context),
            context=f"{context}.ground_truth",
        ),
        split_inventory=_split_inventory_statistics_from_dict(
            _required_mapping(payload, "split_inventory", context=context),
            context=f"{context}.split_inventory",
        ),
        feature_bank=feature_bank,
    )


def _case_task_metadata_from_dict(
    payload: Mapping[str, object],
    *,
    fallback_case_id: str,
) -> CaseTaskMetadata:
    case_id = str(payload.get("case_id") or fallback_case_id)
    return CaseTaskMetadata(
        case_id=case_id,
        case_name=str(payload.get("case_name") or ""),
        task_name=str(payload.get("task_name") or ""),
        model_name=str(payload.get("model_name") or ""),
        metric_name=str(payload.get("metric_name") or ""),
        field_sources=_str_str_dict(payload.get("field_sources", {})),
    )


def _model_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> ModelStatistics:
    return ModelStatistics(
        model_id=_required_str(payload, "model_id", context=context),
        model_family=str(payload.get("model_family") or ""),
        parameter_count=_optional_int_value(payload.get("parameter_count")),
        n_layers=_optional_int_value(payload.get("n_layers")),
        n_heads=_optional_int_value(payload.get("n_heads")),
        d_model=_optional_int_value(payload.get("d_model")),
        d_mlp=_optional_int_value(payload.get("d_mlp")),
        n_ctx=_optional_int_value(payload.get("n_ctx")),
        d_vocab=_optional_int_value(payload.get("d_vocab")),
        field_sources=_str_str_dict(payload.get("field_sources", {})),
    )


def _raw_circuit_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> RawCircuitStatistics:
    return RawCircuitStatistics(
        node_count=_required_int(payload, "node_count", context=context),
        edge_count=_required_int(payload, "edge_count", context=context),
        density_directed_no_self=_required_float(
            payload,
            "density_directed_no_self",
            context=context,
        ),
        self_loop_count=_required_int(payload, "self_loop_count", context=context),
        isolated_node_count=_required_int(
            payload,
            "isolated_node_count",
            context=context,
        ),
        node_type_counts=_str_int_dict(payload.get("node_type_counts", {})),
        edge_type_counts=_str_int_dict(payload.get("edge_type_counts", {})),
        operator_shape_counts=_str_int_dict(payload.get("operator_shape_counts", {})),
        in_degree=_numeric_summary_from_dict(
            _required_mapping(payload, "in_degree", context=context),
            context=f"{context}.in_degree",
        ),
        out_degree=_numeric_summary_from_dict(
            _required_mapping(payload, "out_degree", context=context),
            context=f"{context}.out_degree",
        ),
        source_dim=_numeric_summary_from_dict(
            _required_mapping(payload, "source_dim", context=context),
            context=f"{context}.source_dim",
        ),
        shared_dim=_numeric_summary_from_dict(
            _required_mapping(payload, "shared_dim", context=context),
            context=f"{context}.shared_dim",
        ),
        dest_dim=_numeric_summary_from_dict(
            _required_mapping(payload, "dest_dim", context=context),
            context=f"{context}.dest_dim",
        ),
        source_state_kind_counts=_str_int_dict(
            payload.get("source_state_kind_counts", {})
        ),
        line_graph=_line_graph_statistics_from_dict(
            _required_mapping(payload, "line_graph", context=context),
            context=f"{context}.line_graph",
        ),
        layer_module_head=_layer_module_head_statistics_from_dict(
            _required_mapping(payload, "layer_module_head", context=context),
            context=f"{context}.layer_module_head",
        ),
    )


def _ground_truth_circuit_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> GroundTruthCircuitStatistics:
    empty_summary_payload = {"count": 0}
    return GroundTruthCircuitStatistics(
        has_ground_truth=_required_bool(payload, "has_ground_truth", context=context),
        edge_count=_required_int(payload, "edge_count", context=context),
        node_count=_required_int(payload, "node_count", context=context),
        edge_fraction=_required_float(payload, "edge_fraction", context=context),
        node_fraction=_required_float(payload, "node_fraction", context=context),
        density_directed_no_self=float(
            payload.get("density_directed_no_self", 0.0)
        ),
        self_loop_count=int(payload.get("self_loop_count", 0)),
        weakly_connected_component_count=int(
            payload.get("weakly_connected_component_count", 0)
        ),
        largest_weakly_connected_component_node_count=int(
            payload.get("largest_weakly_connected_component_node_count", 0)
        ),
        largest_weakly_connected_component_edge_count=int(
            payload.get("largest_weakly_connected_component_edge_count", 0)
        ),
        mask_contract=str(payload.get("mask_contract") or ""),
        mask_shape=tuple(
            int(dim)
            for dim in _as_sequence(
                payload.get("mask_shape", []),
                context=f"{context}.mask_shape",
            )
        ),
        node_type_counts=_str_int_dict(payload.get("node_type_counts", {})),
        edge_type_counts=_str_int_dict(payload.get("edge_type_counts", {})),
        operator_shape_counts=_str_int_dict(payload.get("operator_shape_counts", {})),
        source_state_kind_counts=_str_int_dict(
            payload.get("source_state_kind_counts", {})
        ),
        in_degree=_numeric_summary_from_dict(
            _as_mapping(
                payload.get("in_degree", empty_summary_payload),
                context=f"{context}.in_degree",
            ),
            context=f"{context}.in_degree",
        ),
        out_degree=_numeric_summary_from_dict(
            _as_mapping(
                payload.get("out_degree", empty_summary_payload),
                context=f"{context}.out_degree",
            ),
            context=f"{context}.out_degree",
        ),
        line_graph=_line_graph_statistics_from_dict(
            _as_mapping(
                payload.get("line_graph", {}),
                context=f"{context}.line_graph",
            ),
            context=f"{context}.line_graph",
        ),
        layer_module_head=_layer_module_head_statistics_from_dict(
            _as_mapping(
                payload.get("layer_module_head", {}),
                context=f"{context}.layer_module_head",
            ),
            context=f"{context}.layer_module_head",
        ),
        provenance=str(payload.get("provenance") or ""),
        format=str(payload.get("format") or ""),
        reference=str(payload.get("reference") or ""),
        evaluation=str(payload.get("evaluation") or ""),
    )


def _line_graph_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> LineGraphStatistics:
    if not payload:
        return LineGraphStatistics()
    return LineGraphStatistics(
        node_count=_required_int(payload, "node_count", context=context),
        edge_count=_required_int(payload, "edge_count", context=context),
        density_directed_no_self=_required_float(
            payload,
            "density_directed_no_self",
            context=context,
        ),
        self_loop_count=_required_int(payload, "self_loop_count", context=context),
        isolated_node_count=_required_int(
            payload,
            "isolated_node_count",
            context=context,
        ),
        pivot_node_count=_required_int(payload, "pivot_node_count", context=context),
        pivot_node_type_counts=_str_int_dict(
            payload.get("pivot_node_type_counts", {})
        ),
        in_degree=_numeric_summary_from_dict(
            _required_mapping(payload, "in_degree", context=context),
            context=f"{context}.in_degree",
        ),
        out_degree=_numeric_summary_from_dict(
            _required_mapping(payload, "out_degree", context=context),
            context=f"{context}.out_degree",
        ),
        pivot_multiplicity=_numeric_summary_from_dict(
            _required_mapping(payload, "pivot_multiplicity", context=context),
            context=f"{context}.pivot_multiplicity",
        ),
    )


def _layer_module_head_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> LayerModuleHeadStatistics:
    if not payload:
        return LayerModuleHeadStatistics()
    return LayerModuleHeadStatistics(
        layer_counts=_str_int_dict(payload.get("layer_counts", {})),
        module_type_counts=_str_int_dict(payload.get("module_type_counts", {})),
        head_counts=_str_int_dict(payload.get("head_counts", {})),
        attention_head_count=_required_int(
            payload,
            "attention_head_count",
            context=context,
        ),
    )


def _feature_bank_source_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> FeatureBankSourceStatistics:
    return FeatureBankSourceStatistics(
        feature_version=_required_str(payload, "feature_version", context=context),
        manifest_path=_required_str(payload, "manifest_path", context=context),
        graph_path=_required_str(payload, "graph_path", context=context),
        manifest_sha256=_required_str(payload, "manifest_sha256", context=context),
        graph_sha256=_required_str(payload, "graph_sha256", context=context),
        graph_hash=(
            None if payload.get("graph_hash") is None else str(payload.get("graph_hash"))
        ),
        graph_statistics_source=_graph_statistics_source_value(
            payload.get("graph_statistics_source"),
            context=context,
        ),
        shard_count=_required_int(payload, "shard_count", context=context),
        shard_pools=tuple(
            str(pool)
            for pool in _as_sequence(
                payload.get("shard_pools", []),
                context=f"{context}.shard_pools",
            )
        ),
    )


def _split_inventory_statistics_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> SplitInventoryStatistics:
    return SplitInventoryStatistics(
        available_pools=tuple(
            str(pool)
            for pool in _as_sequence(
                payload.get("available_pools", []),
                context=f"{context}.available_pools",
            )
        ),
        missing_standard_pools=tuple(
            str(pool)
            for pool in _as_sequence(
                payload.get("missing_standard_pools", []),
                context=f"{context}.missing_standard_pools",
            )
        ),
        pool_example_counts=_str_int_dict(payload.get("pool_example_counts", {})),
        split_pool_counts=_str_int_dict(payload.get("split_pool_counts", {})),
        split_pool_example_rows=_str_int_dict(
            payload.get("split_pool_example_rows", {})
        ),
        role_pool_counts=_str_int_dict(payload.get("role_pool_counts", {})),
        role_pool_example_rows=_str_int_dict(
            payload.get("role_pool_example_rows", {})
        ),
        pool_tensor_counts=_str_int_dict(payload.get("pool_tensor_counts", {})),
        tensor_shape_counts=_str_int_dict(payload.get("tensor_shape_counts", {})),
    )


def _numeric_summary_from_dict(
    payload: Mapping[str, object],
    *,
    context: str,
) -> NumericSummary:
    return NumericSummary(
        count=_required_int(payload, "count", context=context),
        minimum=_optional_float_value(payload.get("min")),
        maximum=_optional_float_value(payload.get("max")),
        mean=_optional_float_value(payload.get("mean")),
        median=_optional_float_value(payload.get("median")),
    )


def _require_statistics_schema_version(
    payload: Mapping[str, object],
    *,
    context: str,
) -> None:
    observed = payload.get("schema_version")
    if observed != BENCHMARK_STATISTICS_SCHEMA_VERSION:
        raise ValueError(
            f"Expected {context} schema_version "
            f"{BENCHMARK_STATISTICS_SCHEMA_VERSION}, got {observed!r}."
        )


def _required_mapping(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> Mapping[str, object]:
    if key not in payload:
        raise ValueError(f"{context} is missing {key!r}.")
    return _as_mapping(payload[key], context=f"{context}.{key}")


def _as_mapping(value: object, *, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected object for {context}.")
    return value


def _as_sequence(value: object, *, context: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"Expected array for {context}.")
    return value


def _graph_statistics_source_value(value: object, *, context: str) -> str:
    source = str(value or "")
    if not source:
        return ""
    if source not in GRAPH_STATISTICS_SOURCE_VALUES:
        allowed = ", ".join(GRAPH_STATISTICS_SOURCE_VALUES)
        raise ValueError(
            f"{context} graph_statistics_source must be one of: {allowed}; "
            f"got {source!r}."
        )
    return source


def _required_str(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> str:
    if key not in payload or payload[key] is None:
        raise ValueError(f"{context} is missing {key!r}.")
    return str(payload[key])


def _required_int(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> int:
    if key not in payload or payload[key] is None:
        raise ValueError(f"{context} is missing {key!r}.")
    return int(payload[key])


def _required_float(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> float:
    if key not in payload or payload[key] is None:
        raise ValueError(f"{context} is missing {key!r}.")
    return float(payload[key])


def _required_bool(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{context}.{key} must be a boolean.")
    return value


def _optional_int_value(value: object) -> int | None:
    return None if value is None else int(value)


def _optional_float_value(value: object) -> float | None:
    return None if value is None else float(value)


def _str_int_dict(value: object) -> dict[str, int]:
    mapping = _as_mapping(value, context="count mapping")
    return {str(key): int(count) for key, count in mapping.items()}


def _str_str_dict(value: object) -> dict[str, str]:
    mapping = _as_mapping(value, context="string mapping")
    return {str(key): str(item) for key, item in mapping.items()}


def aggregate_benchmark_statistics(
    rows: Sequence[BenchmarkCaseStatistics],
) -> dict[str, object]:
    """Return deterministic aggregate statistics over case rows."""
    raw_nodes = [row.raw_circuit.node_count for row in rows]
    raw_edges = [row.raw_circuit.edge_count for row in rows]
    raw_densities = [row.raw_circuit.density_directed_no_self for row in rows]
    raw_line_edges = [row.raw_circuit.line_graph.edge_count for row in rows]
    raw_line_densities = [
        row.raw_circuit.line_graph.density_directed_no_self for row in rows
    ]
    gt_edges = [row.ground_truth.edge_count for row in rows if row.ground_truth.has_ground_truth]
    gt_nodes = [row.ground_truth.node_count for row in rows if row.ground_truth.has_ground_truth]
    gt_line_edges = [
        row.ground_truth.line_graph.edge_count
        for row in rows
        if row.ground_truth.has_ground_truth
    ]
    gt_edge_fractions = [
        row.ground_truth.edge_fraction
        for row in rows
        if row.ground_truth.has_ground_truth
    ]
    gt_node_fractions = [
        row.ground_truth.node_fraction
        for row in rows
        if row.ground_truth.has_ground_truth
    ]
    gt_densities = [
        row.ground_truth.density_directed_no_self
        for row in rows
        if row.ground_truth.has_ground_truth
    ]
    parameter_counts = [
        row.model.parameter_count
        for row in rows
        if row.model.parameter_count is not None
    ]
    node_type_counts: Counter[str] = Counter()
    edge_type_counts: Counter[str] = Counter()
    operator_shape_counts: Counter[str] = Counter()
    source_state_kind_counts: Counter[str] = Counter()
    raw_layer_counts: Counter[str] = Counter()
    raw_module_type_counts: Counter[str] = Counter()
    raw_head_counts: Counter[str] = Counter()
    raw_line_pivot_node_type_counts: Counter[str] = Counter()
    gt_node_type_counts: Counter[str] = Counter()
    gt_edge_type_counts: Counter[str] = Counter()
    gt_operator_shape_counts: Counter[str] = Counter()
    gt_source_state_kind_counts: Counter[str] = Counter()
    gt_layer_counts: Counter[str] = Counter()
    gt_module_type_counts: Counter[str] = Counter()
    gt_head_counts: Counter[str] = Counter()
    gt_line_pivot_node_type_counts: Counter[str] = Counter()
    shard_pool_counts: Counter[str] = Counter()
    split_pool_counts: Counter[str] = Counter()
    split_pool_example_rows: Counter[str] = Counter()
    role_pool_counts: Counter[str] = Counter()
    role_pool_example_rows: Counter[str] = Counter()
    graph_statistics_source_counts: Counter[str] = Counter()
    model_field_source_counts: dict[str, Counter[str]] = {}
    for row in rows:
        node_type_counts.update(row.raw_circuit.node_type_counts)
        edge_type_counts.update(row.raw_circuit.edge_type_counts)
        operator_shape_counts.update(row.raw_circuit.operator_shape_counts)
        source_state_kind_counts.update(row.raw_circuit.source_state_kind_counts)
        raw_layer_counts.update(row.raw_circuit.layer_module_head.layer_counts)
        raw_module_type_counts.update(
            row.raw_circuit.layer_module_head.module_type_counts
        )
        raw_head_counts.update(row.raw_circuit.layer_module_head.head_counts)
        raw_line_pivot_node_type_counts.update(
            row.raw_circuit.line_graph.pivot_node_type_counts
        )
        split_pool_counts.update(row.split_inventory.split_pool_counts)
        split_pool_example_rows.update(row.split_inventory.split_pool_example_rows)
        role_pool_counts.update(row.split_inventory.role_pool_counts)
        role_pool_example_rows.update(row.split_inventory.role_pool_example_rows)
        gt_node_type_counts.update(row.ground_truth.node_type_counts)
        gt_edge_type_counts.update(row.ground_truth.edge_type_counts)
        gt_operator_shape_counts.update(row.ground_truth.operator_shape_counts)
        gt_source_state_kind_counts.update(row.ground_truth.source_state_kind_counts)
        gt_layer_counts.update(row.ground_truth.layer_module_head.layer_counts)
        gt_module_type_counts.update(
            row.ground_truth.layer_module_head.module_type_counts
        )
        gt_head_counts.update(row.ground_truth.layer_module_head.head_counts)
        gt_line_pivot_node_type_counts.update(
            row.ground_truth.line_graph.pivot_node_type_counts
        )
        for field_name, source in row.model.field_sources.items():
            model_field_source_counts.setdefault(field_name, Counter()).update([source])
        if row.feature_bank is not None:
            shard_pool_counts.update(row.feature_bank.shard_pools)
            if row.feature_bank.graph_statistics_source:
                graph_statistics_source_counts.update(
                    [row.feature_bank.graph_statistics_source]
                )
    return {
        "schema_version": BENCHMARK_STATISTICS_SCHEMA_VERSION,
        "case_count": len(rows),
        "benchmarks": dict(sorted(Counter(row.benchmark for row in rows).items())),
        "target_sets": dict(sorted(Counter(row.target_set for row in rows).items())),
        "model_families": dict(sorted(Counter(row.model.model_family for row in rows).items())),
        "model_parameter_count": numeric_summary(parameter_counts).to_dict(),
        "raw_node_count": numeric_summary(raw_nodes).to_dict(),
        "raw_edge_count": numeric_summary(raw_edges).to_dict(),
        "raw_density_directed_no_self": numeric_summary(raw_densities).to_dict(),
        "raw_line_graph_edge_count": numeric_summary(raw_line_edges).to_dict(),
        "raw_line_graph_density_directed_no_self": numeric_summary(
            raw_line_densities
        ).to_dict(),
        "raw_node_type_counts": dict(sorted(node_type_counts.items())),
        "raw_edge_type_counts": dict(sorted(edge_type_counts.items())),
        "raw_operator_shape_counts": dict(sorted(operator_shape_counts.items())),
        "source_state_kind_counts": dict(sorted(source_state_kind_counts.items())),
        "raw_layer_counts": dict(sorted(raw_layer_counts.items())),
        "raw_module_type_counts": dict(sorted(raw_module_type_counts.items())),
        "raw_head_counts": dict(sorted(raw_head_counts.items())),
        "raw_line_graph_pivot_node_type_counts": dict(
            sorted(raw_line_pivot_node_type_counts.items())
        ),
        "split_pool_counts": dict(sorted(split_pool_counts.items())),
        "split_pool_example_rows": dict(sorted(split_pool_example_rows.items())),
        "role_pool_counts": dict(sorted(role_pool_counts.items())),
        "role_pool_example_rows": dict(sorted(role_pool_example_rows.items())),
        "model_field_source_counts": {
            field_name: dict(sorted(counts.items()))
            for field_name, counts in sorted(model_field_source_counts.items())
        },
        "ground_truth_edge_count": numeric_summary(gt_edges).to_dict(),
        "ground_truth_node_count": numeric_summary(gt_nodes).to_dict(),
        "ground_truth_line_graph_edge_count": numeric_summary(gt_line_edges).to_dict(),
        "ground_truth_edge_fraction": numeric_summary(gt_edge_fractions).to_dict(),
        "ground_truth_node_fraction": numeric_summary(gt_node_fractions).to_dict(),
        "ground_truth_density_directed_no_self": numeric_summary(
            gt_densities
        ).to_dict(),
        "ground_truth_node_type_counts": dict(sorted(gt_node_type_counts.items())),
        "ground_truth_edge_type_counts": dict(sorted(gt_edge_type_counts.items())),
        "ground_truth_operator_shape_counts": dict(
            sorted(gt_operator_shape_counts.items())
        ),
        "ground_truth_source_state_kind_counts": dict(
            sorted(gt_source_state_kind_counts.items())
        ),
        "ground_truth_layer_counts": dict(sorted(gt_layer_counts.items())),
        "ground_truth_module_type_counts": dict(sorted(gt_module_type_counts.items())),
        "ground_truth_head_counts": dict(sorted(gt_head_counts.items())),
        "ground_truth_line_graph_pivot_node_type_counts": dict(
            sorted(gt_line_pivot_node_type_counts.items())
        ),
        "ground_truth_case_count": sum(1 for row in rows if row.ground_truth.has_ground_truth),
        "feature_bank_shard_pool_counts": dict(sorted(shard_pool_counts.items())),
        "graph_statistics_source_counts": dict(
            sorted(graph_statistics_source_counts.items())
        ),
    }


def benchmark_statistics_payload(
    rows: Sequence[BenchmarkCaseStatistics],
    *,
    source: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return the schema-versioned JSON payload for a set of case statistics."""
    source_payload = dict(source or {})
    return {
        "schema_version": BENCHMARK_STATISTICS_SCHEMA_VERSION,
        "source": source_payload,
        "inventory": benchmark_statistics_inventory(rows, source=source_payload),
        "summary": aggregate_benchmark_statistics(rows),
        "cases": [row.to_dict() for row in rows],
    }


def benchmark_statistics_inventory(
    rows: Sequence[BenchmarkCaseStatistics],
    *,
    source: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return selected benchmark inventories in a path-safe, auditable shape."""
    source = source or {}
    selected_by_benchmark: dict[str, list[str]] = {}
    for benchmark in sorted({row.benchmark for row in rows}):
        selected_by_benchmark[benchmark] = [
            row.case_id
            for row in sorted(
                (candidate for candidate in rows if candidate.benchmark == benchmark),
                key=_row_sort_key_for_statistics,
            )
        ]
    inventory: dict[str, object] = {
        "selected_case_ids": selected_by_benchmark,
    }
    if "mib" in selected_by_benchmark:
        inventory["mib"] = {
            "registry_case_ids": list_mib_task_ids(),
            "quick_case_ids": default_quick_mib_statistics_task_ids(),
            "artifact_coverage": mib_statistics_artifact_coverage(rows),
            "inventory_source": "mi.data.mib.MIB_TASK_CONFIGS",
        }
    if "interpbench" in selected_by_benchmark:
        eval_metadata = source.get("interpbench_eval_contract_metadata")
        interpbench_target_sets = sorted(
            {
                row.target_set
                for row in rows
                if row.benchmark == "interpbench" and row.target_set
            }
        )
        inferred_eval_contract = (
            interpbench_target_sets[0] if len(interpbench_target_sets) == 1 else ""
        )
        inventory["interpbench"] = {
            "eval_contract": str(
                source.get("interpbench_eval_contract") or inferred_eval_contract
            ),
            "inventory_source": "scripts.line_graph.interpbench_case_selection",
        }
        if isinstance(eval_metadata, Mapping):
            inventory["interpbench"]["eval_contract_metadata"] = dict(eval_metadata)
    return inventory


def render_benchmark_statistics_markdown(
    rows: Sequence[BenchmarkCaseStatistics],
) -> str:
    """Render a compact Markdown table for benchmark-statistics inspection."""
    payload = benchmark_statistics_payload(rows)
    summary = payload["summary"]
    lines = [
        "# Benchmark Statistics",
        "",
        "## Summary",
        "",
        f"Cases: {summary['case_count']}.",
        f"Ground-truth cases: {summary['ground_truth_case_count']}.",
        "",
        (
            "| Benchmark | Case | Target Set | Model | Params | Feature Pools | "
            "Graph Stats Source | Nodes | Edges | Density | Ground-Truth Source | "
            "Line Edges | GT Nodes | GT Edges | GT Line Edges | GT Edge Fraction |"
        ),
        (
            "| --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | "
            "---: | --- | ---: | ---: | ---: | ---: |"
        ),
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row.benchmark} | "
            f"{row.case_id} | "
            f"{row.target_set} | "
            f"{row.model.model_id} | "
            f"{_format_optional_int(row.model.parameter_count)} | "
            f"{_format_split_inventory(row.split_inventory)} | "
            f"{_format_graph_statistics_source(row)} | "
            f"{row.raw_circuit.node_count} | "
            f"{row.raw_circuit.edge_count} | "
            f"{row.raw_circuit.density_directed_no_self:.6f} | "
            f"{_format_ground_truth_source(row)} | "
            f"{row.raw_circuit.line_graph.edge_count} | "
            f"{_format_ground_truth_int(row.ground_truth.node_count, row)} | "
            f"{_format_ground_truth_int(row.ground_truth.edge_count, row)} | "
            f"{_format_ground_truth_int(row.ground_truth.line_graph.edge_count, row)} | "
            f"{_format_ground_truth_fraction(row)} |"
        )
    lines.append("")
    return "\n".join(lines)


def default_quick_mib_statistics_task_ids() -> list[str]:
    """Return the quick MIB target IDs used by statistics and timing slices."""
    return list_quick_mib_task_ids()


def mib_statistics_artifact_coverage(
    rows: Sequence[BenchmarkCaseStatistics],
) -> dict[str, object]:
    """Return explicit quick/full MIB coverage for one statistics artifact."""
    selected_mib_case_ids = [
        row.case_id
        for row in sorted(
            (candidate for candidate in rows if candidate.benchmark == "mib"),
            key=_row_sort_key_for_statistics,
        )
    ]
    return {
        "quick": _case_coverage_payload(
            selected_mib_case_ids,
            default_quick_mib_statistics_task_ids(),
        ),
        "full": _case_coverage_payload(
            selected_mib_case_ids,
            list_mib_task_ids(),
        ),
    }


def _case_coverage_payload(
    selected_case_ids: Sequence[str],
    expected_case_ids: Sequence[str],
) -> dict[str, object]:
    selected = [str(case_id) for case_id in selected_case_ids]
    expected = [str(case_id) for case_id in expected_case_ids]
    selected_set = set(selected)
    expected_set = set(expected)
    covered = [case_id for case_id in expected if case_id in selected_set]
    missing = [case_id for case_id in expected if case_id not in selected_set]
    unexpected = [case_id for case_id in selected if case_id not in expected_set]
    return {
        "expected_case_count": len(expected),
        "selected_case_count": len(selected),
        "covered_case_count": len(covered),
        "expected_case_ids": expected,
        "covered_case_ids": covered,
        "missing_case_ids": missing,
        "unexpected_case_ids": unexpected,
        "covers_expected": not missing,
        "exact_match": not missing and not unexpected,
    }


def _optional_int_attr(obj: object, name: str) -> int | None:
    if obj is None or not hasattr(obj, name):
        return None
    value = getattr(obj, name)
    if value is None:
        return None
    return int(value)


def _attr_source(obj: object, name: str) -> str:
    if obj is None or not hasattr(obj, name) or getattr(obj, name) is None:
        return "unknown"
    return "loaded_model_config"


def _optional_int_mapping(mapping: Mapping[str, object], name: str) -> int | None:
    value = mapping.get(name)
    if value is None:
        return None
    return int(value)


def _optional_int_with_fallback_and_source(
    mapping: Mapping[str, object],
    fallback: Mapping[str, object],
    name: str,
    *,
    fallback_source: str,
) -> tuple[int | None, str]:
    if name in mapping:
        value = mapping[name]
        source = "manifest"
    elif name in fallback:
        value = fallback[name]
        source = fallback_source
    else:
        value = None
        source = "unknown"
    if value is None:
        return None, source
    return int(value), source


def _ordered_pool_values(pool_example_counts: Mapping[str, int]) -> tuple[str, ...]:
    standard_pool_values = {pool.value for pool in FEATURE_BANK_POOL_ORDER}
    known = [
        pool.value
        for pool in FEATURE_BANK_POOL_ORDER
        if pool.value in pool_example_counts
    ]
    extras = sorted(
        pool
        for pool in pool_example_counts
        if pool not in standard_pool_values
    )
    return tuple([*known, *extras])


def _row_sort_key_for_statistics(
    row: BenchmarkCaseStatistics,
) -> tuple[str, tuple[int, int | str]]:
    return (row.benchmark, _case_id_sort_key_for_statistics(row.case_id))


def _case_id_sort_key_for_statistics(case_id: str) -> tuple[int, int | str]:
    if str(case_id).isdigit():
        return (0, int(case_id))
    return (1, str(case_id))


def feature_bank_pool_split(pool: str) -> str:
    """Return the train, validation, test, or other split encoded in a pool name."""
    if pool.startswith("train_"):
        return "train"
    if pool.startswith("val_"):
        return "validation"
    if pool.startswith("test_"):
        return "test"
    return "other"


def feature_bank_pool_role(pool: str) -> str:
    """Return the support, query, behavior, or other role encoded in a pool name."""
    parts = pool.split("_", maxsplit=1)
    if len(parts) != 2:
        return "other"
    return parts[1]


def _format_optional_int(value: int | None) -> str:
    return "-" if value is None else str(int(value))


def _format_split_inventory(split_inventory: SplitInventoryStatistics) -> str:
    if not split_inventory.pool_example_counts:
        return "-"
    return "; ".join(
        f"{pool}={split_inventory.pool_example_counts[pool]}"
        for pool in split_inventory.available_pools
    )


def _format_graph_statistics_source(row: BenchmarkCaseStatistics) -> str:
    if row.feature_bank is None or not row.feature_bank.graph_statistics_source:
        return "-"
    return row.feature_bank.graph_statistics_source


def _format_ground_truth_source(row: BenchmarkCaseStatistics) -> str:
    if row.ground_truth.has_ground_truth:
        return row.ground_truth.provenance or "available"
    return row.ground_truth.provenance or "none"


def _format_ground_truth_int(
    value: int,
    row: BenchmarkCaseStatistics,
) -> str:
    if not row.ground_truth.has_ground_truth:
        return "-"
    return str(int(value))


def _format_ground_truth_fraction(row: BenchmarkCaseStatistics) -> str:
    if not row.ground_truth.has_ground_truth:
        return "-"
    return f"{row.ground_truth.edge_fraction:.6f}"


def _component_identities_by_node(
    raw_graph: RawGraphArtifact,
) -> dict[int, tuple[str, str, int | None]]:
    identities: dict[int, tuple[str, str, int | None]] = {
        idx: (str(name), str(name), None)
        for idx, name in enumerate(raw_graph.node_names)
    }

    def _maybe_set(
        node_idx: int,
        *,
        node_name: str,
        module_name: str,
        head_idx: int | None,
    ) -> None:
        current = identities.get(node_idx)
        candidate = (str(node_name), str(module_name), head_idx)
        if (
            current is None
            or _component_identity_score(candidate) > _component_identity_score(current)
        ):
            identities[node_idx] = candidate

    for record in raw_graph.edge_records:
        _maybe_set(
            int(record.src_idx),
            node_name=record.src_name,
            module_name=record.src_module_name,
            head_idx=record.src_head_idx,
        )
        _maybe_set(
            int(record.dst_idx),
            node_name=record.dst_name,
            module_name=record.dst_module_name,
            head_idx=record.dst_head_idx,
        )
    return identities


def _component_identity_score(identity: tuple[str, str, int | None]) -> tuple[int, int]:
    node_name, module_name, head_idx = identity
    return (
        1 if _component_layer_index(module_name, node_name) is not None else 0,
        1 if head_idx is not None else 0,
    )


def _component_layer_index(module_name: str, node_name: str) -> int | None:
    parts = str(module_name).split(".")
    for index, part in enumerate(parts[:-1]):
        if part != "blocks":
            continue
        try:
            return int(parts[index + 1])
        except ValueError:
            return None
    attention_match = ATTENTION_NODE_NAME_PATTERN.fullmatch(str(node_name).lower())
    if attention_match is not None:
        return int(attention_match.group("layer"))
    mlp_match = MLP_NODE_NAME_PATTERN.fullmatch(str(node_name).lower())
    if mlp_match is not None:
        return int(mlp_match.group("layer"))
    return None


def _component_layer_label(module_name: str, node_name: str) -> str:
    layer = _component_layer_index(module_name, node_name)
    if layer is not None:
        return f"layer_{layer}"
    node_type = _component_module_type(module_name, node_name)
    if node_type in {"input", "output"}:
        return node_type
    return "unknown"


def _component_module_type(module_name: str, node_name: str) -> str:
    lowered_module = str(module_name).lower()
    lowered_node = str(node_name).lower()
    if (
        lowered_node in {"input", "hook_embed", "hook_pos_embed"}
        or "embed" in lowered_node
        or "embed" in lowered_module
    ):
        return "input"
    if lowered_node in {"logits", "output"} or "logit" in lowered_node:
        return "output"
    if (
        "mlp" in lowered_module
        or "mlp" in lowered_node
        or MLP_NODE_NAME_PATTERN.fullmatch(lowered_node)
    ):
        return "mlp"
    if (
        "attn" in lowered_module
        or "attn" in lowered_node
        or ATTENTION_NODE_NAME_PATTERN.fullmatch(lowered_node)
        or "hook_q" in lowered_module
        or "hook_k" in lowered_module
        or "hook_v" in lowered_module
    ):
        return "attention"
    if "resid" in lowered_module or "resid" in lowered_node:
        return "residual"
    return _node_type(node_name)


def _component_head_label(
    module_name: str,
    node_name: str,
    head_idx: int | None,
) -> str:
    resolved_head = head_idx
    if resolved_head is None:
        attention_match = ATTENTION_NODE_NAME_PATTERN.fullmatch(str(node_name).lower())
        if attention_match is not None:
            resolved_head = int(attention_match.group("head"))
    if resolved_head is None:
        return ""
    return f"{_component_layer_label(module_name, node_name)}:head_{int(resolved_head)}"


def _node_type(node_name: str) -> str:
    lowered = str(node_name).lower()
    if lowered in {"input", "hook_embed", "hook_pos_embed"} or "embed" in lowered:
        return "input"
    if lowered in {"logits", "output"} or "logit" in lowered:
        return "output"
    if "mlp" in lowered or lowered.startswith("m"):
        return "mlp"
    if (
        "attn" in lowered
        or ".h" in lowered
        or "hook_q" in lowered
        or "hook_k" in lowered
        or "hook_v" in lowered
    ):
        return "attention"
    if "resid" in lowered:
        return "residual"
    return "other"


def _edge_type(
    record: RawGraphEdgeRecord,
    node_types: Mapping[int, str],
) -> str:
    return (
        f"{node_types.get(int(record.src_idx), 'unknown')}->"
        f"{node_types.get(int(record.dst_idx), 'unknown')}"
    )


def _operator_shape_key(record: RawGraphEdgeRecord) -> str:
    source_dim, shared_dim, dest_dim, source_kind, vocab_size, position_size = (
        record.operator_shape_key
    )
    return (
        f"{int(source_dim)}x{int(shared_dim)}x{int(dest_dim)}:"
        f"{source_kind}:vocab={int(vocab_size)}:pos={int(position_size)}"
    )


__all__ = [
    "BENCHMARK_STATISTICS_SCHEMA_VERSION",
    "BenchmarkCaseStatistics",
    "CaseTaskMetadata",
    "FeatureBankSourceStatistics",
    "GRAPH_STATISTICS_SIDECAR_SCHEMA_VERSION",
    "GRAPH_STATISTICS_SOURCE_LEGACY_GRAPH_PT",
    "GRAPH_STATISTICS_SOURCE_SIDECAR",
    "GRAPH_STATISTICS_SOURCE_VALUES",
    "GraphStatisticsSidecar",
    "GroundTruthCircuitStatistics",
    "LayerModuleHeadStatistics",
    "LineGraphStatistics",
    "ModelStatistics",
    "NumericSummary",
    "RawCircuitStatistics",
    "SplitInventoryStatistics",
    "aggregate_benchmark_statistics",
    "benchmark_case_statistics_from_dict",
    "benchmark_case_statistics_from_store",
    "benchmark_statistics_inventory",
    "benchmark_statistics_from_feature_bank",
    "benchmark_statistics_payload",
    "case_task_metadata_for_case",
    "default_quick_mib_statistics_task_ids",
    "feature_bank_source_statistics",
    "feature_bank_pool_role",
    "feature_bank_pool_split",
    "ground_truth_circuit_statistics",
    "layer_module_head_statistics",
    "line_graph_statistics",
    "load_graph_statistics_sidecar",
    "model_statistics_for_case",
    "model_statistics_from_model",
    "mib_statistics_artifact_coverage",
    "numeric_summary",
    "raw_circuit_statistics",
    "render_benchmark_statistics_markdown",
    "split_inventory_statistics",
    "write_graph_statistics_sidecar",
]
