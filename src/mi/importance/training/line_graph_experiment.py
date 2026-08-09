"""Shared experiment helpers for cached line-graph training."""

from __future__ import annotations

import gc
import hashlib
import json
import math
from numbers import Integral, Real
import time
from dataclasses import asdict, dataclass, is_dataclass, replace
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import torch
import torch_geometric
from torch import nn

from mi.artifact_lock import artifact_lock_is_valid_or_absent
from mi.data.feature_bank import (
    FeatureBankLayout,
    FeatureBankPool,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    LineGraphFeatureMetadata,
    list_feature_bank_manifests,
    require_complete_line_graph_feature_metadata,
    shared_feature_bank_metadata,
)
from mi.data.interpbench_program_analysis import (
    build_staged_structural_program_split_manifest,
    default_staged_structural_case_bank_ids,
)
from mi.data.line_graph_feature_bank import (
    FeatureBankCaseStore,
    LineGraphSplit,
    required_feature_bank_pools_for_splits,
)
from mi.data.mib_protocol import (
    validate_mib_localization_manifest,
    validate_supervised_mib_evaluation_splits,
    validate_mib_reported_metrics,
)
from mi.data.mib_localization_identity import require_mib_localization_identity
from mi.graphs.edge_payload import load_grouped_edge_dynamic_payload
from mi.graphs.line_graph import build_directed_line_graph
from mi.graphs.raw_graph_artifact import RawGraphArtifact
from mi.graphs.structural_heterograph import build_structural_heterograph
from mi.graphs.connectivity_controls import (
    parse_persisted_graph_agnostic_flag,
    parse_persisted_graph_connectivity,
)
from mi.evaluation.line_graph_validation import (
    AutocircuitLineGraphValidationContext,
    build_cached_circuit_graph_data,
    load_interpbench_validation_context,
    load_mib_validation_context,
    load_mib_validation_contexts,
)
from mi.evaluation.mib_submission import MIBArtifactEvaluationContext
from mi.evaluation.runtime_timing import (
    LOAD_STAGE,
    METRICS_STAGE,
    PREDICTION_STAGE,
    RuntimeTimingRecorder,
    SUPPORT_FEATURE_STAGE,
)
from mi.file_io import atomic_write_text
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
    FeatureAlignmentSpec,
    FeatureAttentionAlignmentSpec,
    feature_alignment_spec_from_dict,
    resolve_dense_top_k_for_alignment,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    PERSISTED_SVD_PROCESSING_FIELD,
    feature_alignment_uses_feature_attention,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_modular_pipeline_selection,
    reject_persisted_svd_processing,
    require_executable_modular_pipeline_selection,
)
from mi.importance.learned.backends import (
    ComponentGraphDirGNNClassifier,
    DAGformerConfig,
    DAGformerLineGraphClassifier,
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    FeatureAttentionConfig,
    FeatureAttentionComponentGraphClassifier,
    FeatureAttentionHeterographClassifier,
    FeatureAttentionLineGraphClassifier,
    StructuralHeterographDAGformerClassifier,
    StructuralHeterographDirGNNClassifier,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DIRGNN_AGGREGATION,
    DIRGNN_CONVOLUTION_GAT,
    DIRGNN_CONVOLUTION_GCN,
    DIRGNN_CONVOLUTION_GRAPHCONV,
    DIRGNN_CONVOLUTION_SAGE,
    DIRGNN_DIRECTION_ALPHA,
    DIRGNN_EDGE_WEIGHT_POLICY,
    DIRGNN_GAT_ADD_SELF_LOOPS,
    DIRGNN_GAT_ATTENTION_DROPOUT,
    DIRGNN_GAT_CONCAT,
    DIRGNN_GAT_EDGE_DIM,
    DIRGNN_GAT_HEADS,
    DIRGNN_GAT_NEGATIVE_SLOPE,
    DIRGNN_GAT_OPERATOR_ID,
    DIRGNN_GAT_RESIDUAL,
    DIRGNN_GCN_ADD_SELF_LOOPS,
    DIRGNN_GCN_CACHED,
    DIRGNN_GCN_FLOW,
    DIRGNN_GCN_IMPROVED,
    DIRGNN_GCN_NORMALIZATION,
    DIRGNN_GCN_OPERATOR_ID,
    DIRGNN_NEIGHBOR_BIAS,
    DIRGNN_OPERATOR_ID,
    DIRGNN_RELATION_POLICY,
    DIRGNN_ROOT_BIAS,
    DIRGNN_ROOT_POLICY,
    DIRGNN_SAGE_AGGREGATION,
    DIRGNN_SAGE_NORMALIZE,
    DIRGNN_SAGE_OPERATOR_ID,
    DIRGNN_SAGE_PROJECT,
    DIRGNN_SAGE_ROOT_WEIGHT,
    normalize_dirgnn_convolution,
)
from mi.importance.learned.backends.factorized_attention import (
    DAGFORMER_ATTENTION_FACTORIZED,
    DAGFORMER_ATTENTION_QUADRATIC,
    DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
    DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
    DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
    DAGFORMER_CANDIDATE_A_RB_ORDER,
    DAGFORMER_CANDIDATE_A_SAT,
    DAGFORMER_CANDIDATE_A_TAU,
    DAGFORMER_CANDIDATE_A_USE_BN,
    DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
    DAGFORMER_CANDIDATE_A_USE_GUMBEL,
    DAGFORMER_UPSTREAM_COMMIT,
    dagformer_candidate_a_operator_contract,
    dagformer_operator_contract,
    normalize_dagformer_attention_backend,
    require_resolved_dagformer_tau,
    validate_dagformer_candidate_a,
)
from mi.importance.training.line_graph_trainer import (
    LineGraphPredictFn,
    LineGraphTrainResult,
    LineGraphTrainer,
    LineGraphTrainerConfig,
    LineGraphValidationFn,
    predict_support_logits,
    profile_episode_support,
)
from mi.importance.training.selection_metrics import selection_metric_higher_is_better
from mi.utils.memory_profile import (
    log_cuda_devices,
    log_model_device_bytes,
    log_model_devices,
    log_visible_cuda_memory,
    profiled_stage,
    reset_cuda_peak_memory_stats,
)
from mi.utils.progress import progress_log, progress_stage
from mi.utils.run_tracking import RunTracker
from scripts.line_graph.resources import tl_model_parallel_n_devices_for_feature_bank


DIRGNN_OPERATOR_CONTRACT_FIELD = "dirgnn_operator_contract"
DIRGNN_OPERATOR_CONTRACT_VERSION = 3
DAGFORMER_OPERATOR_CONTRACT_FIELD = "dagformer_operator_contract"
DAGFORMER_PROJECTION_MANIFEST_SCHEMA_VERSION = 1

COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD = "component_edge_pipeline_contract"
COMPONENT_EDGE_PIPELINE_CONTRACT_VERSION = 1
COMPONENT_EDGE_PIPELINE_STAGE_ORDER = (
    "context_graph_encoder",
    "component_edge_readout",
    "position_deepsets",
    "support_deepsets",
    "classifier",
)
COMPONENT_EDGE_DOWNSTREAM_PIPELINE = "component_edge_prompt_classifier"
COMPONENT_EDGE_IDENTITY_READOUT = "identity_component_edge_readout"
COMPONENT_EDGE_INDEXED_READOUT = "indexed_component_edge_readout"
COMPONENT_EDGE_ORDERED_NODE_ENDPOINT_READOUT = (
    "ordered_component_node_endpoint_readout"
)


@dataclass(frozen=True)
class LineGraphBackendSetup:
    """One backend-specific model/trainer configuration."""

    backend: str
    modular_selection: ModularPipelineSelection | None
    model: nn.Module
    predict_fn: LineGraphPredictFn
    feature_alignment_spec: FeatureAlignmentSpec | None
    top_k: int | None
    support_reduce: str
    feature_metadata: LineGraphFeatureMetadata
    run_label: str
    checkpoint_name: str
    metrics_name: str
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED
    materialize_complete_dag: bool = True
    dirgnn_operator_contract: dict[str, object] | None = None
    dagformer_tau: float | None = None
    dagformer_operator_contract: dict[str, object] | None = None


def configure_component_evaluation_context_edge_budget(
    setup: LineGraphBackendSetup,
    *,
    max_context_edges_per_batch: int,
) -> int:
    """Apply one runtime-only evaluation budget to a component DirGNN setup."""
    if type(max_context_edges_per_batch) is not int:
        raise TypeError(
            "Component evaluation max_context_edges_per_batch must be an integer, "
            "not a boolean or coercible value."
        )
    requested = max_context_edges_per_batch
    if requested <= 0:
        raise ValueError(
            "Component evaluation max_context_edges_per_batch must be positive."
        )
    selection = setup.modular_selection
    if (
        setup.backend != GRAPH_LEARNING_DIRGNN
        or selection is None
        or selection.graph_learning != GRAPH_LEARNING_DIRGNN
        or selection.graph_transformation
        not in {
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        }
    ):
        raise TypeError(
            "The evaluation context-edge budget applies only to component DirGNN "
            "setups."
        )
    model = setup.model
    if isinstance(
        model,
        (ComponentGraphDirGNNClassifier, FeatureAttentionComponentGraphClassifier),
    ):
        raise TypeError(
            "Component evaluation context batching accepts only maintained line or "
            "incidence graph learners; use the component_graph-specific setter for "
            "component-graph models."
        )
    if isinstance(
        model,
        (DirGNNLineGraphClassifier, StructuralHeterographDirGNNClassifier),
    ):
        graph_learner = model
    elif isinstance(
        model,
        (FeatureAttentionLineGraphClassifier, FeatureAttentionHeterographClassifier),
    ):
        graph_learner = model.graph_learner
    else:
        raise TypeError(
            "Component DirGNN setup uses an unrecognized graph-learner wrapper."
        )
    if not isinstance(
        graph_learner,
        (DirGNNLineGraphClassifier, StructuralHeterographDirGNNClassifier),
    ):
        raise TypeError(
            "Component evaluation context batching requires a maintained DirGNN "
            "line or incidence graph learner."
        )
    graph_learner.configure_evaluation_context_edge_budget(requested)
    return requested


def component_graph_evaluation_context_edge_budget_options(
    options: Sequence[int],
) -> tuple[int, ...]:
    """Validate caller-ordered component-graph evaluation budget options.

    This pure declaration seam assigns no device-specific values or ranking.
    Callers must supply a finite sequence backed by reviewed calibration.
    """
    resolved = tuple(options)
    for option in resolved:
        if type(option) is not int:
            raise TypeError(
                "Component-graph evaluation context-edge budget options must be "
                "integers, not booleans or coercible values."
            )
        if option <= 0:
            raise ValueError(
                "Component-graph evaluation context-edge budget options must be "
                "positive."
            )
    if len(set(resolved)) != len(resolved):
        raise ValueError(
            "Component-graph evaluation context-edge budget options must be "
            "distinct."
        )
    return resolved


def configure_component_graph_evaluation_context_edge_budget(
    setup: LineGraphBackendSetup,
    *,
    max_context_edges_per_batch: int,
) -> int:
    """Apply one runtime-only evaluation budget to a component-graph setup."""
    if type(max_context_edges_per_batch) is not int:
        raise TypeError(
            "Component-graph evaluation max_context_edges_per_batch must be an "
            "integer, not a boolean or coercible value."
        )
    requested = max_context_edges_per_batch
    if requested <= 0:
        raise ValueError(
            "Component-graph evaluation max_context_edges_per_batch must be positive."
        )
    selection = setup.modular_selection
    if (
        setup.backend != GRAPH_LEARNING_DIRGNN
        or selection is None
        or selection.graph_learning != GRAPH_LEARNING_DIRGNN
        or selection.graph_transformation != GRAPH_TRANSFORMATION_COMPONENT_GRAPH
    ):
        raise TypeError(
            "The component-graph evaluation context-edge budget applies only to "
            "component_graph DirGNN setups."
        )
    model = setup.model
    if isinstance(model, ComponentGraphDirGNNClassifier):
        graph_learner = model
    elif isinstance(model, FeatureAttentionComponentGraphClassifier):
        graph_learner = model.graph_learner
    else:
        raise TypeError(
            "component_graph DirGNN setup uses an unrecognized graph-learner wrapper."
        )
    if not isinstance(graph_learner, ComponentGraphDirGNNClassifier):
        raise TypeError(
            "component_graph evaluation context batching requires the maintained "
            "component-graph DirGNN learner."
        )
    graph_learner.configure_evaluation_context_edge_budget(requested)
    return requested


@dataclass(frozen=True)
class LineGraphRunArtifacts:
    """Serializable summary for one finished backend run."""

    backend: str
    run_label: str
    case_ids: tuple[str, ...]
    best_step: int
    best_metric: float
    best_metrics: dict[str, float]
    final_metrics: dict[str, float]
    final_loss: float
    checkpoint_path: str
    checkpoint_policy: str
    checkpoint_saved: bool
    metrics_path: str
    modular_selection: dict[str, str] | None
    graph_connectivity: str
    is_graph_agnostic_control: bool
    feature_alignment_spec: dict[str, object] | None
    top_k: int | None
    support_reduce: str
    feature_metadata: dict[str, object]
    dirgnn_operator_contract: dict[str, object] | None
    component_edge_pipeline_contract: dict[str, object]
    dagformer_tau: float | None = None
    dagformer_operator_contract: dict[str, object] | None = None


def dagformer_projection_buffer_descriptor(
    name: str,
    buffer: torch.Tensor,
    *,
    layer_index: int,
    projection_base_seed: int,
    projection_seed: int,
    random_feature_rank: int,
    head_dimension: int,
    upstream_commit: str = DAGFORMER_UPSTREAM_COMMIT,
) -> dict[str, object]:
    """Describe one persistent projection buffer for artifact identity."""
    integer_metadata = {
        "layer_index": layer_index,
        "projection_base_seed": projection_base_seed,
        "projection_seed": projection_seed,
        "random_feature_rank": random_feature_rank,
        "head_dimension": head_dimension,
    }
    malformed = [
        field
        for field, value in integer_metadata.items()
        if isinstance(value, bool) or not isinstance(value, Integral)
    ]
    if malformed:
        raise ValueError(
            "DAGformer projection descriptor integer metadata is malformed: "
            f"{malformed}."
        )
    if not isinstance(upstream_commit, str) or upstream_commit != DAGFORMER_UPSTREAM_COMMIT:
        raise ValueError("DAGformer projection descriptor upstream commit mismatch.")
    resolved_layer_index = int(layer_index)
    resolved_base_seed = int(projection_base_seed)
    resolved_seed = int(projection_seed)
    resolved_rank = int(random_feature_rank)
    resolved_head_dimension = int(head_dimension)
    if resolved_rank <= 0 or resolved_head_dimension <= 0:
        raise ValueError("DAGformer projection dimensions must be positive.")
    if resolved_layer_index < 0 or resolved_base_seed < 0 or resolved_seed < 0:
        raise ValueError(
            "DAGformer projection seeds and layer indices must be non-negative."
        )
    canonical = buffer.detach().cpu().contiguous()
    expected_shape = (resolved_rank, resolved_head_dimension)
    if tuple(canonical.shape) != expected_shape:
        raise ValueError(
            "DAGformer projection shape disagrees with its identity key: "
            f"name={name!r} shape={tuple(canonical.shape)} expected={expected_shape}."
        )
    if resolved_seed != resolved_base_seed + resolved_layer_index:
        raise ValueError(
            "DAGformer projection seed must equal base seed plus layer index."
        )
    digest = hashlib.sha256(
        bytes(canonical.view(torch.uint8).reshape(-1).tolist())
    ).hexdigest()
    return {
        "name": name,
        "key": {
            "upstream_commit": upstream_commit,
            "random_feature_rank": resolved_rank,
            "head_dimension": resolved_head_dimension,
            "projection_base_seed": resolved_base_seed,
            "layer_index": resolved_layer_index,
            "projection_seed": resolved_seed,
        },
        "shape": list(canonical.shape),
        "dtype": str(canonical.dtype),
        "sha256": digest,
    }


def dagformer_projection_buffer_descriptors(
    model: nn.Module,
) -> list[dict[str, object]]:
    """Describe every persistent factorized projection in a model."""
    descriptors: list[dict[str, object]] = []
    for module_name, module in sorted(model.named_modules()):
        buffer = module._buffers.get("_mi_factorized_projection")
        if not isinstance(buffer, torch.Tensor):
            continue
        required_attributes = (
            "_mi_factorized_layer_index",
            "_mi_factorized_projection_base_seed",
            "_mi_factorized_projection_seed",
            "_mi_factorized_random_feature_rank",
            "_mi_factorized_head_dimension",
        )
        missing = [name for name in required_attributes if not hasattr(module, name)]
        if missing:
            raise RuntimeError(
                "Factorized DAGformer projection metadata is incomplete: "
                f"module={module_name!r} missing={missing}."
            )
        name = (
            f"{module_name}._mi_factorized_projection"
            if module_name
            else "_mi_factorized_projection"
        )
        descriptors.append(
            dagformer_projection_buffer_descriptor(
                name,
                buffer,
                layer_index=module._mi_factorized_layer_index,
                projection_base_seed=module._mi_factorized_projection_base_seed,
                projection_seed=module._mi_factorized_projection_seed,
                random_feature_rank=module._mi_factorized_random_feature_rank,
                head_dimension=module._mi_factorized_head_dimension,
            )
        )
    return sorted(
        descriptors,
        key=lambda descriptor: int(dict(descriptor["key"])["layer_index"]),
    )


def _canonical_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _dagformer_identity_values_equal(left: object, right: object) -> bool:
    """Compare nested identity values without Python bool/integer equivalence."""
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        if set(left) != set(right):
            return False
        return all(
            _dagformer_identity_values_equal(left[key], right[key])
            for key in left
        )
    if isinstance(left, list) or isinstance(right, list):
        if not isinstance(left, list) or not isinstance(right, list):
            return False
        return len(left) == len(right) and all(
            _dagformer_identity_values_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    if isinstance(left, tuple) or isinstance(right, tuple):
        if not isinstance(left, tuple) or not isinstance(right, tuple):
            return False
        return len(left) == len(right) and all(
            _dagformer_identity_values_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


def dagformer_projection_manifest(model: nn.Module) -> dict[str, object]:
    """Return one hash-bound manifest for every realized projection matrix."""
    descriptors = dagformer_projection_buffer_descriptors(model)
    if not descriptors:
        raise RuntimeError(
            "Factorized DAGformer model does not expose persistent projection buffers."
        )
    buffers = [
        {key: value for key, value in descriptor.items() if key != "name"}
        for descriptor in descriptors
    ]
    bindings = [
        {
            "layer_index": int(dict(descriptor["key"])["layer_index"]),
            "name": str(descriptor["name"]),
        }
        for descriptor in descriptors
    ]
    payload: dict[str, object] = {
        "schema_version": DAGFORMER_PROJECTION_MANIFEST_SCHEMA_VERSION,
        "upstream_commit": DAGFORMER_UPSTREAM_COMMIT,
        "projection_seed_policy": "base_seed_plus_layer_index",
        "buffers": buffers,
    }
    return {
        **payload,
        "bindings": bindings,
        "manifest_sha256": _canonical_sha256(payload),
    }


@lru_cache(maxsize=None)
def _candidate_a_projection_manifest_json(
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
) -> str:
    """Materialize one canonical Candidate A architecture manifest once."""
    if hidden_dim <= 0 or num_layers <= 0 or num_heads <= 0:
        raise ValueError("DAGformer projection architecture dimensions must be positive.")
    if hidden_dim % num_heads:
        raise ValueError("DAGformer hidden_dim must be divisible by num_heads.")
    model = DAGformerLineGraphClassifier(
        input_dim=1,
        config=DAGformerConfig(
            hidden_channels=hidden_dim,
            out_channels=1,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=0.0,
            nb_random_features=DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
            use_bn=DAGFORMER_CANDIDATE_A_USE_BN,
            use_gumbel=DAGFORMER_CANDIDATE_A_USE_GUMBEL,
            rb_order=DAGFORMER_CANDIDATE_A_RB_ORDER,
            use_edge_loss=DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
            tau=DAGFORMER_CANDIDATE_A_TAU,
            sat=DAGFORMER_CANDIDATE_A_SAT,
            attention_backend=DAGFORMER_ATTENTION_FACTORIZED,
            factorized_projection_seed=DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
            factorized_numerical_stabilizer=(
                DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER
            ),
        ),
    )
    return json.dumps(
        dagformer_projection_manifest(model),
        sort_keys=True,
        separators=(",", ":"),
    )


def candidate_a_projection_manifest_for_architecture(
    *,
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
) -> dict[str, object]:
    """Return the source-bound projection manifest for one HPO architecture."""
    payload = json.loads(
        _candidate_a_projection_manifest_json(
            int(hidden_dim),
            int(num_layers),
            int(num_heads),
        )
    )
    if not isinstance(payload, dict):
        raise RuntimeError("Cached DAGformer projection manifest is malformed.")
    return payload


def validate_dagformer_projection_manifest(
    value: object,
) -> dict[str, object]:
    """Return the manifest, raising if any projection differs from what it records."""
    if not isinstance(value, Mapping):
        raise ValueError("Factorized DAGformer requires a projection manifest mapping.")
    manifest = dict(value)
    expected_manifest_fields = {
        "schema_version",
        "upstream_commit",
        "projection_seed_policy",
        "buffers",
        "bindings",
        "manifest_sha256",
    }
    if set(manifest) != expected_manifest_fields:
        raise ValueError("DAGformer projection manifest fields are malformed.")
    manifest_hash = manifest.get("manifest_sha256")
    bindings = manifest.get("bindings")
    payload = {
        key: item
        for key, item in manifest.items()
        if key not in {"manifest_sha256", "bindings"}
    }
    if not isinstance(manifest_hash, str) or manifest_hash != _canonical_sha256(payload):
        raise ValueError("Factorized DAGformer projection manifest hash mismatch.")
    schema_version = payload.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != DAGFORMER_PROJECTION_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported DAGformer projection manifest schema version.")
    if payload.get("upstream_commit") != DAGFORMER_UPSTREAM_COMMIT:
        raise ValueError("DAGformer projection manifest upstream commit mismatch.")
    if payload.get("projection_seed_policy") != "base_seed_plus_layer_index":
        raise ValueError("DAGformer projection manifest seed policy mismatch.")
    serialized_buffers = payload.get("buffers")
    if not isinstance(serialized_buffers, list) or not serialized_buffers:
        raise ValueError("DAGformer projection manifest requires non-empty buffers.")
    if not isinstance(bindings, list) or len(bindings) != len(serialized_buffers):
        raise ValueError(
            "DAGformer projection manifest requires one state binding per buffer."
        )
    layer_indices: set[int] = set()
    ordered_layer_indices: list[int] = []
    binding_layers: set[int] = set()
    ordered_binding_layers: list[int] = []
    binding_names: set[str] = set()
    random_feature_ranks: set[int] = set()
    head_dimensions: set[int] = set()
    projection_base_seeds: set[int] = set()
    for raw_entry in serialized_buffers:
        if not isinstance(raw_entry, Mapping):
            raise ValueError("DAGformer projection manifest buffers must be mappings.")
        entry = dict(raw_entry)
        if set(entry) != {"key", "shape", "dtype", "sha256"}:
            raise ValueError("DAGformer projection manifest buffer is malformed.")
        raw_key = entry.get("key")
        if not isinstance(raw_key, Mapping):
            raise ValueError("DAGformer projection manifest buffer is missing its key.")
        key = dict(raw_key)
        expected_key_fields = {
            "upstream_commit",
            "random_feature_rank",
            "head_dimension",
            "projection_base_seed",
            "layer_index",
            "projection_seed",
        }
        if set(key) != expected_key_fields:
            raise ValueError("DAGformer projection manifest buffer key is malformed.")
        integer_fields = (
            "random_feature_rank",
            "head_dimension",
            "projection_base_seed",
            "layer_index",
            "projection_seed",
        )
        if any(
            not isinstance(key[field], int) or isinstance(key[field], bool)
            for field in integer_fields
        ):
            raise ValueError(
                "DAGformer projection manifest integer key fields are malformed."
            )
        random_feature_rank = int(key["random_feature_rank"])
        head_dimension = int(key["head_dimension"])
        projection_base_seed = int(key["projection_base_seed"])
        layer_index = int(key["layer_index"])
        projection_seed = int(key["projection_seed"])
        if random_feature_rank <= 0 or head_dimension <= 0:
            raise ValueError("DAGformer projection dimensions must be positive.")
        if projection_base_seed < 0 or layer_index < 0 or projection_seed < 0:
            raise ValueError("DAGformer projection seeds and layer indices must be non-negative.")
        if layer_index in layer_indices:
            raise ValueError("DAGformer projection manifest layer indices must be unique.")
        layer_indices.add(layer_index)
        ordered_layer_indices.append(layer_index)
        random_feature_ranks.add(random_feature_rank)
        head_dimensions.add(head_dimension)
        projection_base_seeds.add(projection_base_seed)
        if str(key["upstream_commit"]) != DAGFORMER_UPSTREAM_COMMIT:
            raise ValueError("DAGformer projection buffer upstream commit mismatch.")
        if projection_seed != projection_base_seed + layer_index:
            raise ValueError("DAGformer projection buffer seed policy mismatch.")
        expected_shape = [random_feature_rank, head_dimension]
        observed_shape = entry.get("shape")
        if (
            not isinstance(observed_shape, list)
            or any(
                not isinstance(dimension, int) or isinstance(dimension, bool)
                for dimension in observed_shape
            )
            or not _dagformer_identity_values_equal(
                observed_shape,
                expected_shape,
            )
        ):
            raise ValueError("DAGformer projection buffer shape identity mismatch.")
        if entry.get("dtype") not in {
            str(torch.float16),
            str(torch.bfloat16),
            str(torch.float32),
            str(torch.float64),
        }:
            raise ValueError("DAGformer projection buffer dtype is malformed.")
        digest = entry.get("sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("DAGformer projection buffer SHA-256 is malformed.")
    if ordered_layer_indices != sorted(ordered_layer_indices):
        raise ValueError("DAGformer projection manifest buffers must use layer order.")
    if layer_indices != set(range(len(serialized_buffers))):
        raise ValueError(
            "DAGformer projection manifest layer indices must be contiguous from zero."
        )
    if len(random_feature_ranks) != 1 or len(head_dimensions) != 1:
        raise ValueError("DAGformer projection dimensions must be consistent across layers.")
    if len(projection_base_seeds) != 1:
        raise ValueError("DAGformer projection base seed must be consistent across layers.")
    for raw_binding in bindings:
        if not isinstance(raw_binding, Mapping):
            raise ValueError("DAGformer projection bindings must be mappings.")
        binding = dict(raw_binding)
        if set(binding) != {"layer_index", "name"}:
            raise ValueError("DAGformer projection binding is malformed.")
        if (
            not isinstance(binding["layer_index"], int)
            or isinstance(binding["layer_index"], bool)
        ):
            raise ValueError(
                "DAGformer projection binding layer indices must be integers."
            )
        if not isinstance(binding["name"], str) or not binding["name"].endswith(
            "._mi_factorized_projection"
        ):
            raise ValueError(
                "DAGformer projection binding names must use the canonical suffix."
            )
        layer_index = binding["layer_index"]
        name = binding["name"]
        if layer_index in binding_layers or name in binding_names:
            raise ValueError("DAGformer projection bindings must be unique.")
        binding_layers.add(layer_index)
        ordered_binding_layers.append(layer_index)
        binding_names.add(name)
    if binding_layers != layer_indices:
        raise ValueError("DAGformer projection bindings do not cover every layer.")
    if ordered_binding_layers != ordered_layer_indices:
        raise ValueError("DAGformer projection bindings must use canonical layer order.")
    return manifest


def _dagformer_reconstruction_identity(
    contract: Mapping[str, object],
) -> dict[str, object]:
    """Return the deterministic operator identity available before state loading."""
    manifest = validate_dagformer_projection_manifest(
        contract.get("projection_manifest")
    )
    deterministic_buffers = []
    for raw_entry in manifest["buffers"]:
        assert isinstance(raw_entry, Mapping)
        deterministic_buffers.append(
            {
                key: value
                for key, value in raw_entry.items()
                if key != "sha256"
            }
        )
    deterministic_manifest = {
        key: value
        for key, value in manifest.items()
        if key != "manifest_sha256"
    }
    deterministic_manifest["buffers"] = deterministic_buffers
    return {
        **dict(contract),
        "projection_manifest": deterministic_manifest,
    }


def _dagformer_reconstruction_values_equal(
    checkpoint_contract: Mapping[str, object],
    reconstructed_contract: Mapping[str, object],
) -> bool:
    """Compare stable operator fields before loading checkpoint projection state."""
    return _dagformer_identity_values_equal(
        _dagformer_reconstruction_identity(checkpoint_contract),
        _dagformer_reconstruction_identity(reconstructed_contract),
    )


def dagformer_projection_manifest_identity(
    contract: Mapping[str, object],
) -> dict[str, object]:
    """Return wrapper-independent projection identity for external consumers."""
    manifest = validate_dagformer_projection_manifest(
        contract.get("projection_manifest")
    )
    if contract.get("attention_backend") != DAGFORMER_ATTENTION_FACTORIZED:
        raise ValueError("Projection identity is defined only for factorized DAGformer.")
    try:
        raw_expected_rank = contract["random_feature_rank"]
        raw_expected_base_seed = contract["projection_seed"]
    except KeyError as exc:
        raise ValueError(
            "Factorized DAGformer contract is missing projection identity fields."
        ) from exc
    if (
        not isinstance(raw_expected_rank, int)
        or isinstance(raw_expected_rank, bool)
        or not isinstance(raw_expected_base_seed, int)
        or isinstance(raw_expected_base_seed, bool)
    ):
        raise ValueError(
            "Factorized DAGformer projection identity fields must be integers."
        )
    expected_rank = raw_expected_rank
    expected_base_seed = raw_expected_base_seed
    for raw_entry in manifest["buffers"]:
        assert isinstance(raw_entry, Mapping)
        raw_key = raw_entry["key"]
        assert isinstance(raw_key, Mapping)
        if (
            raw_key["upstream_commit"] != contract.get("upstream_commit")
            or raw_key["random_feature_rank"] != expected_rank
            or raw_key["projection_base_seed"] != expected_base_seed
        ):
            raise ValueError(
                "Factorized DAGformer contract and projection manifest disagree."
            )
    return {
        key: value
        for key, value in manifest.items()
        if key != "bindings"
    }


def require_dagformer_projection_identity(
    contract: Mapping[str, object],
    expected_identity: Mapping[str, object],
) -> None:
    """Fail closed when a realized projection differs from an expected identity."""
    observed = dagformer_projection_manifest_identity(contract)
    if not _dagformer_identity_values_equal(observed, dict(expected_identity)):
        raise ValueError("Factorized DAGformer projection identity mismatch.")


def validate_dagformer_checkpoint_projection_manifest(
    contract: Mapping[str, object],
    *,
    state_dict: object,
) -> None:
    """Validate checkpoint projections against their hash-bound manifest."""
    if contract.get("attention_backend") != DAGFORMER_ATTENTION_FACTORIZED:
        return
    manifest = validate_dagformer_projection_manifest(
        contract.get("projection_manifest")
    )
    serialized_buffers = manifest["buffers"]
    bindings = {
        int(dict(binding)["layer_index"]): str(dict(binding)["name"])
        for binding in manifest["bindings"]
    }
    if not isinstance(state_dict, Mapping):
        raise ValueError("Factorized DAGformer checkpoint state_dict must be a mapping.")
    projection_suffix = "._mi_factorized_projection"
    projection_state_names: set[str] = set()
    for raw_name, raw_tensor in state_dict.items():
        name = str(raw_name)
        if not name.endswith(projection_suffix):
            continue
        if not isinstance(raw_name, str) or not isinstance(raw_tensor, torch.Tensor):
            raise ValueError(
                "Factorized DAGformer checkpoint projection buffers must be "
                "string-named tensors."
            )
        projection_state_names.add(name)
    observed_names: set[str] = set()
    for raw_entry in serialized_buffers:
        if not isinstance(raw_entry, Mapping):
            raise ValueError(
                "Factorized DAGformer projection buffer contract entries must be mappings."
            )
        entry = dict(raw_entry)
        raw_key = entry.get("key")
        assert isinstance(raw_key, Mapping)
        key = dict(raw_key)
        name = bindings[int(key["layer_index"])]
        if not name.endswith(projection_suffix) or name in observed_names:
            raise ValueError(
                "Factorized DAGformer projection buffer names must use the canonical "
                "suffix and be unique."
            )
        observed_names.add(name)
        tensor = state_dict.get(name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"Factorized DAGformer checkpoint is missing projection buffer {name!r}."
            )
        expected_entry = dagformer_projection_buffer_descriptor(
            name,
            tensor,
            layer_index=int(key["layer_index"]),
            projection_base_seed=int(key["projection_base_seed"]),
            projection_seed=int(key["projection_seed"]),
            random_feature_rank=int(key["random_feature_rank"]),
            head_dimension=int(key["head_dimension"]),
            upstream_commit=str(key["upstream_commit"]),
        )
        expected_logical_entry = {
            key: value for key, value in expected_entry.items() if key != "name"
        }
        if not _dagformer_identity_values_equal(entry, expected_logical_entry):
            raise ValueError(
                f"Factorized DAGformer projection buffer contract mismatch for {name!r}."
            )
    if observed_names != projection_state_names:
        missing_contract_entries = sorted(projection_state_names - observed_names)
        missing_state_entries = sorted(observed_names - projection_state_names)
        raise ValueError(
            "Factorized DAGformer projection buffer contract must describe exactly "
            "the projection buffers in the checkpoint state_dict: "
            f"missing_contract_entries={missing_contract_entries}, "
            f"missing_state_entries={missing_state_entries}."
        )


def bind_dagformer_projection_contract(
    contract: dict[str, object] | None,
    *,
    model: nn.Module,
) -> dict[str, object] | None:
    """Bind a semantic operator contract to one model's projection buffers."""
    if contract is None:
        return None
    bound = dict(contract)
    if bound.get("attention_backend") != DAGFORMER_ATTENTION_FACTORIZED:
        return bound
    projection_manifest = dagformer_projection_manifest(model)
    bound["projection_manifest"] = projection_manifest
    validate_dagformer_checkpoint_projection_manifest(
        bound,
        state_dict=model.state_dict(),
    )
    bound["launch_ready"] = True
    return bound


def load_line_graph_checkpoint_state_dict(
    setup: LineGraphBackendSetup,
    checkpoint_state_dict: Mapping[str, torch.Tensor],
) -> None:
    """Load one checkpoint into a backend setup."""
    incompatible = setup.model.load_state_dict(dict(checkpoint_state_dict), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint load mismatch for backend {setup.backend!r}: "
            f"missing={list(incompatible.missing_keys)} "
            f"unexpected={list(incompatible.unexpected_keys)}"
        )


def current_dirgnn_operator_contract(
    convolution: str = DIRGNN_CONVOLUTION_GRAPHCONV,
) -> dict[str, object]:
    """Return everything about a DirGNN that its weights alone do not determine."""
    resolved_convolution = normalize_dirgnn_convolution(convolution)
    common = {
        "operator_contract_version": DIRGNN_OPERATOR_CONTRACT_VERSION,
        "torch_geometric_version": str(torch_geometric.__version__),
        "direction_alpha": DIRGNN_DIRECTION_ALPHA,
        "neighbor_bias": DIRGNN_NEIGHBOR_BIAS,
        "root_bias": DIRGNN_ROOT_BIAS,
        "root_policy": DIRGNN_ROOT_POLICY,
        "relation_partition_policy": DIRGNN_RELATION_POLICY,
        "signed_edge_policy": DIRGNN_EDGE_WEIGHT_POLICY,
    }
    if resolved_convolution == DIRGNN_CONVOLUTION_GRAPHCONV:
        return {
            **common,
            "operator_identity": DIRGNN_OPERATOR_ID,
            "aggregation": DIRGNN_AGGREGATION,
        }
    if resolved_convolution == DIRGNN_CONVOLUTION_GCN:
        return {
            **common,
            "operator_identity": DIRGNN_GCN_OPERATOR_ID,
            "normalization": DIRGNN_GCN_NORMALIZATION,
            "add_self_loops": DIRGNN_GCN_ADD_SELF_LOOPS,
            "cached": DIRGNN_GCN_CACHED,
            "improved": DIRGNN_GCN_IMPROVED,
            "flow": DIRGNN_GCN_FLOW,
        }
    if resolved_convolution == DIRGNN_CONVOLUTION_SAGE:
        return {
            **common,
            "operator_identity": DIRGNN_SAGE_OPERATOR_ID,
            "aggregation": DIRGNN_SAGE_AGGREGATION,
            "branch_root_weight": DIRGNN_SAGE_ROOT_WEIGHT,
            "project": DIRGNN_SAGE_PROJECT,
            "normalize": DIRGNN_SAGE_NORMALIZE,
        }
    return {
        **common,
        "operator_identity": DIRGNN_GAT_OPERATOR_ID,
        "heads": DIRGNN_GAT_HEADS,
        "concat": DIRGNN_GAT_CONCAT,
        "per_head_out_channels": "hidden_channels_divided_by_heads",
        "total_out_channels": "hidden_channels",
        "add_self_loops": DIRGNN_GAT_ADD_SELF_LOOPS,
        "attention_dropout": DIRGNN_GAT_ATTENTION_DROPOUT,
        "edge_dim": DIRGNN_GAT_EDGE_DIM,
        "residual": DIRGNN_GAT_RESIDUAL,
        "negative_slope": DIRGNN_GAT_NEGATIVE_SLOPE,
    }


def _dirgnn_convolution_from_operator_contract(
    payload: Mapping[str, object],
) -> str:
    operator_identity = payload.get("operator_identity")
    if operator_identity == DIRGNN_OPERATOR_ID:
        return DIRGNN_CONVOLUTION_GRAPHCONV
    if operator_identity == DIRGNN_GCN_OPERATOR_ID:
        return DIRGNN_CONVOLUTION_GCN
    if operator_identity == DIRGNN_SAGE_OPERATOR_ID:
        return DIRGNN_CONVOLUTION_SAGE
    if operator_identity == DIRGNN_GAT_OPERATOR_ID:
        return DIRGNN_CONVOLUTION_GAT
    raise ValueError(
        "DirGNN checkpoint operator contract mismatch for 'operator_identity': "
        f"unsupported operator identity {operator_identity!r}."
    )


def require_current_dirgnn_operator_contract(
    artifact_payload: Mapping[str, object],
    *,
    backend: str,
    convolution: str | None = None,
) -> None:
    """Reject DirGNN artifacts whose non-parameter semantics are not current."""
    if str(backend) != GRAPH_LEARNING_DIRGNN:
        return

    observed_payload = artifact_payload.get(DIRGNN_OPERATOR_CONTRACT_FIELD)
    if not isinstance(observed_payload, Mapping):
        legacy_version = artifact_payload.get("model_implementation_version")
        if legacy_version is not None:
            raise ValueError(
                "Legacy DirGNN checkpoint model_implementation_version "
                f"{legacy_version!r} does not provide the required "
                f"{DIRGNN_OPERATOR_CONTRACT_FIELD!r} version "
                f"{DIRGNN_OPERATOR_CONTRACT_VERSION}. Retrain the model under the "
                "current DirGNN operator contract."
            )
        raise ValueError(
            "Unversioned DirGNN checkpoint is missing the required "
            f"{DIRGNN_OPERATOR_CONTRACT_FIELD!r} version "
            f"{DIRGNN_OPERATOR_CONTRACT_VERSION}. Retrain the model under the "
            "current DirGNN operator contract."
        )

    observed = dict(observed_payload)
    resolved_convolution = (
        _dirgnn_convolution_from_operator_contract(observed)
        if convolution is None
        else normalize_dirgnn_convolution(convolution)
    )
    expected = current_dirgnn_operator_contract(resolved_convolution)
    missing_fields = sorted(set(expected) - set(observed))
    unexpected_fields = sorted(set(observed) - set(expected))
    if missing_fields or unexpected_fields:
        raise ValueError(
            "DirGNN checkpoint operator contract has the wrong field set: "
            f"missing={missing_fields} unexpected={unexpected_fields}. Retrain the "
            "model under the current DirGNN operator contract."
        )
    for field_name, expected_value in expected.items():
        observed_value = observed[field_name]
        if (
            type(observed_value) is not type(expected_value)
            or observed_value != expected_value
        ):
            raise ValueError(
                "DirGNN checkpoint operator contract mismatch for "
                f"{field_name!r}: expected {expected_value!r}, got "
                f"{observed_value!r}. Retrain the model under the current DirGNN "
                "operator contract."
            )


def dirgnn_operator_contract_is_compatible(
    artifact_payload: Mapping[str, object],
    *,
    backend: str,
) -> bool:
    """Return whether an artifact carries the current DirGNN semantic contract."""
    try:
        require_current_dirgnn_operator_contract(
            artifact_payload,
            backend=backend,
        )
    except ValueError:
        return False
    return True


def _component_edge_readout_identity(
    modular_selection: ModularPipelineSelection,
) -> str:
    """Return which component-edge readout a graph representation implies."""
    if (
        modular_selection.graph_transformation
        == GRAPH_TRANSFORMATION_COMPONENT_GRAPH
    ):
        return COMPONENT_EDGE_ORDERED_NODE_ENDPOINT_READOUT
    if modular_selection.graph_transformation == GRAPH_TRANSFORMATION_LINE_DIGRAPH:
        return COMPONENT_EDGE_IDENTITY_READOUT
    if modular_selection.graph_transformation == GRAPH_TRANSFORMATION_HETEROGRAPH:
        return COMPONENT_EDGE_INDEXED_READOUT
    raise ValueError(
        "Unsupported graph transformation for the component-edge pipeline contract: "
        f"{modular_selection.graph_transformation!r}."
    )


def current_component_edge_pipeline_contract(
    modular_selection: ModularPipelineSelection,
    *,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
) -> dict[str, object]:
    readout_identity = _component_edge_readout_identity(modular_selection)
    contract: dict[str, object] = {
        "contract_version": COMPONENT_EDGE_PIPELINE_CONTRACT_VERSION,
        "stage_order": list(COMPONENT_EDGE_PIPELINE_STAGE_ORDER),
        "downstream_pipeline": COMPONENT_EDGE_DOWNSTREAM_PIPELINE,
        "component_edge_readout": readout_identity,
    }
    if endpoint_pooling is not None or endpoint_combiner is not None:
        raise ValueError(
            "A component-edge pipeline contract takes no endpoint readout "
            "settings. Leave endpoint_pooling and endpoint_combiner unset."
        )
    return contract


def require_current_component_edge_pipeline_contract(
    artifact_payload: Mapping[str, object],
    *,
    modular_selection: ModularPipelineSelection,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
) -> dict[str, object]:
    """Validate and return one persisted component-edge semantic contract."""
    observed_payload = artifact_payload.get(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    if not isinstance(observed_payload, Mapping):
        raise ValueError(
            "Artifact is missing the required versioned "
            f"{COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD!r}. Retrain the model under "
            "the current component-edge pipeline contract."
        )
    observed = dict(observed_payload)
    try:
        expected_structure = current_component_edge_pipeline_contract(
            modular_selection,
            endpoint_pooling=endpoint_pooling,
            endpoint_combiner=endpoint_combiner,
        )
    except ValueError as exc:
        raise ValueError(
            "Component-edge pipeline contract contains unsupported readout semantics."
        ) from exc
    missing_fields = sorted(set(expected_structure) - set(observed))
    unexpected_fields = sorted(set(observed) - set(expected_structure))
    if missing_fields or unexpected_fields:
        raise ValueError(
            "Component-edge pipeline contract has the wrong field set: "
            f"missing={missing_fields} unexpected={unexpected_fields}. Retrain the "
            "model under the current component-edge pipeline contract."
        )
    for field_name, expected_value in expected_structure.items():
        observed_value = observed[field_name]
        if (
            type(observed_value) is not type(expected_value)
            or observed_value != expected_value
        ):
            raise ValueError(
                "Component-edge pipeline contract mismatch for "
                f"{field_name!r}: expected {expected_value!r}, got "
                f"{observed_value!r}. Retrain the model under the current "
                "component-edge pipeline contract."
            )
    return observed


def component_edge_pipeline_contract_is_compatible(
    artifact_payload: Mapping[str, object],
    *,
    modular_selection: ModularPipelineSelection,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
) -> bool:
    """Return whether an artifact carries the requested current pipeline contract."""
    try:
        require_current_component_edge_pipeline_contract(
            artifact_payload,
            modular_selection=modular_selection,
            endpoint_pooling=endpoint_pooling,
            endpoint_combiner=endpoint_combiner,
        )
    except ValueError:
        return False
    return True


def component_edge_pipeline_contract_matches_expected(
    artifact_payload: Mapping[str, object],
    *,
    modular_selection: ModularPipelineSelection,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
) -> bool:
    """Whether an artifact's pipeline contract matches the requested one exactly."""
    if endpoint_pooling is not None or endpoint_combiner is not None:
        return False
    return component_edge_pipeline_contract_is_compatible(
        artifact_payload,
        modular_selection=modular_selection,
        endpoint_pooling=None,
        endpoint_combiner=None,
    )


def _component_edge_pipeline_contract_for_setup(
    setup: LineGraphBackendSetup,
) -> dict[str, object]:
    """Return the semantic contract implemented by one instantiated setup."""
    modular_selection = setup.modular_selection
    if modular_selection is None:
        raise ValueError(
            "Saving a maintained component-edge pipeline requires modular_selection."
        )
    return current_component_edge_pipeline_contract(modular_selection)


def _feature_attention_role_slot_count(selection: ModularPipelineSelection) -> int:
    """Return how many raw roles feature attention feeds into the graph learner."""
    if selection.feature_creation == FEATURE_CREATION_RAW:
        if (
            selection.graph_transformation
            == GRAPH_TRANSFORMATION_COMPONENT_GRAPH
        ):
            return 3
        if selection.graph_transformation not in {
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        }:
            raise ValueError("Raw feature attention requires a maintained graph transformation.")
        return 6
    raise ValueError(f"Unsupported feature-attention feature creation {selection.feature_creation!r}.")


def _resolve_feature_attention_role_dim(
    *,
    alignment_input_dim: int,
    role_slot_count: int,
    feature_attention_role_dim: int | None,
) -> int:
    """Resolve and validate the per-role TabPFN feature-attention width."""
    final_width = int(alignment_input_dim)
    slot_count = int(role_slot_count)
    if final_width <= 0 or slot_count <= 0:
        raise ValueError("Feature-attention alignment width and role-slot count must be positive.")
    if feature_attention_role_dim is None:
        if final_width % slot_count != 0:
            raise ValueError(
                "Feature-attention alignment_input_dim must be divisible by the fixed "
                f"role-slot count: {final_width} % {slot_count} != 0."
            )
        return final_width // slot_count
    role_dim = int(feature_attention_role_dim)
    if role_dim <= 0:
        raise ValueError("feature_attention_role_dim must be positive when provided.")
    if role_dim * slot_count != final_width:
        raise ValueError(
            "feature_attention_role_dim * role_slot_count must match alignment_input_dim; "
            f"got {role_dim} * {slot_count} != {final_width}."
        )
    return role_dim


def _reconcile_checkpoint_feature_alignment_spec(
    *,
    feature_alignment_spec: FeatureAlignmentSpec | None,
    modular_selection: ModularPipelineSelection | None,
) -> FeatureAlignmentSpec | None:
    """Reconcile serialized alignment metadata against the resolved modular selection."""
    if feature_alignment_spec is None:
        return None
    if (
        isinstance(feature_alignment_spec, FeatureAttentionAlignmentSpec)
        and modular_selection is not None
    ):
        if str(feature_alignment_spec.alignment_kind) != str(modular_selection.feature_alignment):
            raise ValueError(
                "Checkpoint feature_alignment_spec.alignment_kind must match "
                "modular_selection.feature_alignment; got "
                f"{feature_alignment_spec.alignment_kind!r} vs "
                f"{modular_selection.feature_alignment!r}."
            )
        expected_feature_creation = str(modular_selection.feature_creation)
        observed_feature_creation = feature_alignment_spec.feature_creation
        if observed_feature_creation in {None, ""}:
            raise ValueError(
                "Checkpoint feature_alignment_spec.feature_creation is required for "
                "maintained modular checkpoints."
            )
        if str(observed_feature_creation) != expected_feature_creation:
            raise ValueError(
                "Checkpoint feature_alignment_spec.feature_creation must match "
                "modular_selection.feature_creation; got "
                f"{observed_feature_creation!r} vs {expected_feature_creation!r}."
            )
    return feature_alignment_spec


def _validate_resolved_feature_attention_hparams(
    *,
    feature_alignment_spec: FeatureAlignmentSpec | None,
    resolved_feature_alignment_spec: FeatureAlignmentSpec | None,
) -> FeatureAlignmentSpec | None:
    """Require serialized feature-attention metadata to match resolved hparams."""
    if not (
        isinstance(feature_alignment_spec, FeatureAttentionAlignmentSpec)
        and feature_alignment_uses_feature_attention(
            str(feature_alignment_spec.alignment_kind)
        )
        and isinstance(resolved_feature_alignment_spec, FeatureAttentionAlignmentSpec)
        and feature_alignment_uses_feature_attention(
            str(resolved_feature_alignment_spec.alignment_kind)
        )
    ):
        return feature_alignment_spec
    if str(feature_alignment_spec.alignment_kind) != str(
        resolved_feature_alignment_spec.alignment_kind
    ):
        raise ValueError(
            "Checkpoint feature_alignment_spec.alignment_kind must match the resolved "
            "feature-attention backend contract."
        )
    if int(feature_alignment_spec.input_dim) != int(
        resolved_feature_alignment_spec.input_dim
    ):
        raise ValueError(
            "Checkpoint feature_alignment_spec.input_dim must match the resolved "
            "feature-attention backend contract; got "
            f"{feature_alignment_spec.input_dim!r} vs "
            f"{resolved_feature_alignment_spec.input_dim!r}."
        )
    def _require_matching_int(
        field_name: str,
        observed: int | None,
        expected: int | None,
        hparam_name: str,
    ) -> None:
        if expected is None:
            return
        if observed is None:
            raise ValueError(
                f"Checkpoint feature_alignment_spec.{field_name} is required for "
                f"maintained feature-attention checkpoints."
            )
        if int(observed) != int(expected):
            raise ValueError(
                f"Checkpoint feature_alignment_spec.{field_name} must match resolved "
                f"{hparam_name}."
            )

    _require_matching_int(
        "role_dim",
        feature_alignment_spec.role_dim,
        resolved_feature_alignment_spec.role_dim,
        "feature_attention_role_dim",
    )
    _require_matching_int(
        "role_slot_count",
        feature_alignment_spec.role_slot_count,
        resolved_feature_alignment_spec.role_slot_count,
        "feature-attention role slots",
    )
    _require_matching_int(
        "num_layers",
        feature_alignment_spec.num_layers,
        resolved_feature_alignment_spec.num_layers,
        "feature_attention_num_layers",
    )
    _require_matching_int(
        "num_heads",
        feature_alignment_spec.num_heads,
        resolved_feature_alignment_spec.num_heads,
        "feature_attention_num_heads",
    )
    if (
        feature_alignment_spec.feature_attention_contract
        != resolved_feature_alignment_spec.feature_attention_contract
    ):
        raise ValueError(
            "Checkpoint feature_alignment_spec.feature_attention_contract must match "
            "the maintained feature-attention contract."
        )
    return replace(
        feature_alignment_spec,
        feature_attention_contract=(
            resolved_feature_alignment_spec.feature_attention_contract
        ),
    )


def _reconcile_checkpoint_feature_metadata(
    *,
    serialized_feature_metadata: Mapping[str, object] | None,
    expected_feature_metadata: LineGraphFeatureMetadata,
) -> LineGraphFeatureMetadata:
    """Validate serialized feature metadata without letting it redefine the backend contract."""
    if not isinstance(serialized_feature_metadata, Mapping):
        raise ValueError(
            "Checkpoint is missing required line-graph feature-contract metadata."
        )
    observed_feature_metadata = require_complete_line_graph_feature_metadata(
        serialized_feature_metadata,
        surface="Checkpoint feature_metadata",
    )
    if not observed_feature_metadata.matches(expected_feature_metadata):
        raise ValueError(
            "Checkpoint feature_metadata must match the backend feature contract; got "
            f"{observed_feature_metadata} expected {expected_feature_metadata}."
    )
    return expected_feature_metadata


_CHECKPOINT_HPARAM_KEYS = (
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
    "feature_attention_num_layers",
    "feature_attention_num_heads",
    "feature_attention_max_batch_size",
    "feature_attention_role_dim",
    "dagformer_attention_backend",
    "dagformer_random_feature_rank",
    "dagformer_projection_seed",
    "dagformer_numerical_stabilizer",
    "dagformer_tau",
)

CHECKPOINT_POLICY_NONE = "none"
CHECKPOINT_POLICY_BEST = "best"
CHECKPOINT_POLICY_CHOICES = (CHECKPOINT_POLICY_NONE, CHECKPOINT_POLICY_BEST)


def normalize_checkpoint_policy(value: str | None) -> str:
    """Return a supported checkpoint policy name, raising on anything else."""
    resolved = CHECKPOINT_POLICY_NONE if value is None else str(value).strip().lower()
    if resolved not in CHECKPOINT_POLICY_CHOICES:
        raise ValueError(
            "Unsupported checkpoint policy "
            f"{value!r}; expected one of {CHECKPOINT_POLICY_CHOICES}."
        )
    return resolved


def _checkpoint_trainer_hparam(
    *,
    trainer_args: Mapping[str, object],
    resolved_hparams: Mapping[str, object],
    key: str,
    default: object,
) -> object:
    """Return one checkpoint trainer hparam, preferring resolved runtime values."""
    if key in resolved_hparams and resolved_hparams[key] is not None:
        return resolved_hparams[key]
    value = trainer_args.get(key)
    return default if value is None else value


def _parse_persisted_checkpoint_modular_selection(
    payload: object,
    *,
    location: str,
) -> ModularPipelineSelection | None:
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError(f"Checkpoint {location} modular_selection metadata is invalid.")
    try:
        return parse_persisted_modular_pipeline_selection(
            payload,
            field_name=f"{location} modular_selection",
        )
    except ValueError as exc:
        raise ValueError(
            f"Checkpoint {exc}"
        ) from exc


def _reconcile_checkpoint_graph_connectivity(
    *,
    checkpoint_payload: Mapping[str, object],
    modular_selection: ModularPipelineSelection | None,
) -> None:
    """Validate checkpoint graph-connectivity metadata against the modular selection."""
    if modular_selection is None:
        raise ValueError("Checkpoint is missing modular_selection metadata.")
    expected_graph_connectivity = normalize_graph_connectivity(
        modular_selection.graph_connectivity
    )
    if "graph_connectivity" not in checkpoint_payload:
        raise ValueError("Checkpoint is missing graph_connectivity metadata.")
    observed_graph_connectivity = parse_persisted_graph_connectivity(
        checkpoint_payload.get("graph_connectivity")
    )
    if observed_graph_connectivity != expected_graph_connectivity:
        raise ValueError(
            "Checkpoint graph_connectivity disagrees with modular_selection. "
            f"checkpoint={observed_graph_connectivity!r} "
            f"selection={expected_graph_connectivity!r}."
        )
    if "is_graph_agnostic_control" not in checkpoint_payload:
        raise ValueError("Checkpoint is missing is_graph_agnostic_control metadata.")
    parse_persisted_graph_agnostic_flag(
        checkpoint_payload.get("is_graph_agnostic_control"),
        graph_connectivity=expected_graph_connectivity,
    )


def _reject_unsupported_checkpoint_svd_processing(
    *,
    checkpoint_payload: Mapping[str, object],
) -> None:
    """Accept only ``"no_svd"`` in a checkpoint's ``svd_processing`` field.

    The field is always present and its accepted value says nothing, so it is
    dropped.
    Any other value names a run this code cannot reproduce, and loading it
    anyway would attribute one configuration's weights to another.
    """
    if PERSISTED_SVD_PROCESSING_FIELD not in checkpoint_payload:
        return
    reject_persisted_svd_processing(
        checkpoint_payload[PERSISTED_SVD_PROCESSING_FIELD],
        field_name=f"checkpoint {PERSISTED_SVD_PROCESSING_FIELD}",
    )


def _reconcile_checkpoint_hpo_selection_metadata(
    *,
    trainer_args: Mapping[str, object],
    modular_selection: ModularPipelineSelection | None,
) -> None:
    """Validate nested HPO-selection metadata against the checkpoint contract."""
    hpo_selection = trainer_args.get("hpo_selection")
    if not isinstance(hpo_selection, Mapping):
        return
    if modular_selection is None:
        raise ValueError(
            "Checkpoint trainer_config hpo_selection cannot be reconciled without "
            "checkpoint modular_selection metadata."
        )

    expected_selection = modular_selection.to_dict()
    expected_graph_connectivity = normalize_graph_connectivity(
        modular_selection.graph_connectivity
    )

    carriers: list[tuple[str, Mapping[str, object]]] = [
        ("selection row", hpo_selection),
    ]
    protocol = hpo_selection.get("protocol")
    if isinstance(protocol, Mapping):
        carriers.append(("protocol", protocol))

    for location, carrier in carriers:
        observed_selection_payload = carrier.get("modular_selection")
        if isinstance(observed_selection_payload, Mapping):
            observed_selection = parse_persisted_modular_pipeline_selection(
                observed_selection_payload,
                field_name=f"trainer_config hpo_selection {location} modular_selection",
            )
            if (
                observed_selection is None
                or observed_selection.to_dict() != expected_selection
            ):
                raise ValueError(
                    "Checkpoint trainer_config hpo_selection modular_selection "
                    "disagrees with top-level modular_selection."
                )
        if PERSISTED_SVD_PROCESSING_FIELD in carrier:
            reject_persisted_svd_processing(
                carrier[PERSISTED_SVD_PROCESSING_FIELD],
                field_name=(
                    "trainer_config hpo_selection "
                    f"{location} {PERSISTED_SVD_PROCESSING_FIELD}"
                ),
            )
        if "graph_connectivity" in carrier:
            observed_graph_connectivity = parse_persisted_graph_connectivity(
                carrier.get("graph_connectivity"),
                field_name=(
                    "trainer_config hpo_selection "
                    f"{location} graph_connectivity"
                ),
            )
            if observed_graph_connectivity != expected_graph_connectivity:
                raise ValueError(
                    "Checkpoint trainer_config hpo_selection graph_connectivity "
                    "disagrees with top-level modular_selection."
                )


def _canonicalize_checkpoint_trainer_args(
    trainer_args: Mapping[str, object],
) -> dict[str, object]:
    """Persist trainer args with resolved runtime hparams promoted to top-level fields."""
    payload = dict(trainer_args)
    resolved_hparams = payload.get("resolved_hparams")
    if isinstance(resolved_hparams, Mapping):
        for key in _CHECKPOINT_HPARAM_KEYS:
            if key in resolved_hparams:
                payload[key] = resolved_hparams[key]
    return payload


def require_matching_dagformer_tau_carriers(
    carriers: Mapping[str, object],
) -> float:
    """Return one explicit temperature shared by every named identity carrier."""
    if not carriers:
        raise ValueError("Factorized DAGformer requires at least one dagformer_tau carrier.")
    normalized = {
        str(location): require_resolved_dagformer_tau(value)
        for location, value in carriers.items()
    }
    observed_values = set(normalized.values())
    if len(observed_values) != 1:
        raise ValueError(
            "Factorized DAGformer dagformer_tau carriers disagree: "
            f"{normalized}."
        )
    return next(iter(observed_values))


def _require_persisted_integer(value: object, *, field_name: str) -> int:
    """Return one exact persisted integer without lossy coercion."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{field_name} must be an exact integer.")
    return int(value)


def _require_persisted_real(value: object, *, field_name: str) -> float:
    """Return one finite persisted real number without string coercion."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a finite real number.")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{field_name} must be a finite real number.")
    return resolved


def _require_persisted_bool(value: object, *, field_name: str) -> bool:
    """Return one exact persisted boolean without truthiness coercion."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean.")
    return value


def require_factorized_checkpoint_dagformer_tau(
    artifact_payload: Mapping[str, object],
) -> float:
    """Require the canonical temperature in every checkpoint/runtime carrier."""
    trainer_config = artifact_payload.get("trainer_config")
    if not isinstance(trainer_config, Mapping):
        raise ValueError(
            "Factorized DAGformer artifact is missing trainer_config metadata."
        )
    resolved_hparams = trainer_config.get("resolved_hparams")
    if not isinstance(resolved_hparams, Mapping):
        raise ValueError(
            "Factorized DAGformer artifact is missing resolved_hparams metadata."
        )
    operator_contract = artifact_payload.get(DAGFORMER_OPERATOR_CONTRACT_FIELD)
    if not isinstance(operator_contract, Mapping):
        raise ValueError(
            "Factorized DAGformer artifact is missing its operator contract."
        )
    if operator_contract.get("attention_backend") != DAGFORMER_ATTENTION_FACTORIZED:
        raise ValueError(
            "Factorized DAGformer artifact has a non-factorized operator contract."
        )
    required_carriers = {
        "artifact.dagformer_tau": artifact_payload,
        "trainer_config.dagformer_tau": trainer_config,
        "trainer_config.resolved_hparams.dagformer_tau": resolved_hparams,
        "dagformer_operator_contract.dagformer_tau": operator_contract,
    }
    missing = [
        location
        for location, carrier in required_carriers.items()
        if "dagformer_tau" not in carrier
    ]
    if missing:
        raise ValueError(
            "Factorized DAGformer artifact is missing required dagformer_tau "
            f"carriers: {missing}."
        )
    return require_matching_dagformer_tau_carriers(
        {
            location: carrier["dagformer_tau"]
            for location, carrier in required_carriers.items()
        }
    )


def dagformer_operator_contract_is_compatible(
    artifact_payload: Mapping[str, object],
    *,
    backend: str,
) -> bool:
    """Return whether DAGformer metadata agrees across its duplicate carriers."""
    if str(backend) != GRAPH_LEARNING_DAGFORMER:
        return True
    trainer_config = artifact_payload.get("trainer_config")
    trainer_args = dict(trainer_config) if isinstance(trainer_config, Mapping) else {}
    resolved_hparams = (
        dict(trainer_args.get("resolved_hparams"))
        if isinstance(trainer_args.get("resolved_hparams"), Mapping)
        else {}
    )
    try:
        attention_backend = normalize_dagformer_attention_backend(
            str(
                _checkpoint_trainer_hparam(
                    trainer_args=trainer_args,
                    resolved_hparams=resolved_hparams,
                    key="dagformer_attention_backend",
                    default=DAGFORMER_ATTENTION_QUADRATIC,
                )
            )
        )
        raw_rank = _checkpoint_trainer_hparam(
            trainer_args=trainer_args,
            resolved_hparams=resolved_hparams,
            key="dagformer_random_feature_rank",
            default=DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
        )
        raw_seed = _checkpoint_trainer_hparam(
            trainer_args=trainer_args,
            resolved_hparams=resolved_hparams,
            key="dagformer_projection_seed",
            default=DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
        )
        raw_stabilizer = _checkpoint_trainer_hparam(
            trainer_args=trainer_args,
            resolved_hparams=resolved_hparams,
            key="dagformer_numerical_stabilizer",
            default=DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
        )
        if attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
            rank = _require_persisted_integer(
                raw_rank,
                field_name="dagformer_random_feature_rank",
            )
            seed = _require_persisted_integer(
                raw_seed,
                field_name="dagformer_projection_seed",
            )
            stabilizer = _require_persisted_real(
                raw_stabilizer,
                field_name="dagformer_numerical_stabilizer",
            )
        else:
            rank = int(raw_rank)
            seed = int(raw_seed)
            stabilizer = float(raw_stabilizer)
        observed_contract = artifact_payload.get(DAGFORMER_OPERATOR_CONTRACT_FIELD)
        if observed_contract is None:
            return (
                attention_backend == DAGFORMER_ATTENTION_QUADRATIC
                and artifact_payload.get("dagformer_tau") is None
                and trainer_args.get("dagformer_tau") is None
                and resolved_hparams.get("dagformer_tau") is None
            )
        if not isinstance(observed_contract, Mapping):
            return False
        observed = dict(observed_contract)
        raw_projection_manifest = observed.get("projection_manifest")
        projection_manifest = (
            dict(raw_projection_manifest)
            if isinstance(raw_projection_manifest, Mapping)
            else None
        )
        if attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
            resolved_dagformer_tau = require_factorized_checkpoint_dagformer_tau(
                artifact_payload
            )
            dagformer_projection_manifest_identity(observed)
            use_gumbel = _require_persisted_bool(
                _checkpoint_trainer_hparam(
                    trainer_args=trainer_args,
                    resolved_hparams=resolved_hparams,
                    key="use_gumbel",
                    default=DAGFORMER_CANDIDATE_A_USE_GUMBEL,
                ),
                field_name="use_gumbel",
            )
            use_bn = _require_persisted_bool(
                _checkpoint_trainer_hparam(
                    trainer_args=trainer_args,
                    resolved_hparams=resolved_hparams,
                    key="use_bn",
                    default=DAGFORMER_CANDIDATE_A_USE_BN,
                ),
                field_name="use_bn",
            )
            validate_dagformer_candidate_a(
                random_feature_rank=rank,
                projection_seed=seed,
                numerical_stabilizer=stabilizer,
                dagformer_tau=resolved_dagformer_tau,
                use_gumbel=use_gumbel,
                rb_order=DAGFORMER_CANDIDATE_A_RB_ORDER,
                use_edge_loss=DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
                use_bn=use_bn,
                sat=0,
            )
            expected = dagformer_candidate_a_operator_contract(
                dagformer_tau=resolved_dagformer_tau,
                projection_manifest=projection_manifest,
            )
        else:
            expected = dagformer_operator_contract(
                attention_backend=attention_backend,
                random_feature_rank=rank,
                projection_seed=seed,
                numerical_stabilizer=stabilizer,
                dagformer_tau=None,
                projection_manifest=None,
            )
    except (TypeError, ValueError):
        return False
    return _dagformer_identity_values_equal(observed, expected)


def require_factorized_operator_launch_ready(
    *,
    dagformer_tau: object,
    operator_contract: Mapping[str, object],
    state_dict: Mapping[str, torch.Tensor] | None = None,
) -> None:
    """Validate a fully bound factorized operator and its projection buffers."""
    contract = dict(operator_contract)
    if contract.get("attention_backend") != DAGFORMER_ATTENTION_FACTORIZED:
        raise ValueError("Expected a factorized DAGformer operator contract.")
    resolved_tau = require_matching_dagformer_tau_carriers(
        {
            "runtime.dagformer_tau": dagformer_tau,
            "dagformer_operator_contract.dagformer_tau": contract.get(
                "dagformer_tau"
            ),
        }
    )
    projection_manifest = contract.get("projection_manifest")
    if not isinstance(projection_manifest, Mapping):
        raise ValueError(
            "Factorized DAGformer setup is missing projection manifest identity."
        )
    expected_contract = dagformer_candidate_a_operator_contract(
        dagformer_tau=resolved_tau,
        projection_manifest=projection_manifest,
    )
    if not _dagformer_identity_values_equal(dict(contract), expected_contract):
        raise ValueError("Factorized DAGformer setup does not match Candidate A.")
    dagformer_projection_manifest_identity(contract)
    if state_dict is not None:
        validate_dagformer_checkpoint_projection_manifest(
            contract,
            state_dict=state_dict,
        )


def require_line_graph_setup_launch_ready(
    setup: LineGraphBackendSetup,
) -> None:
    """Validate one runtime setup before execution or artifact output."""
    contract = setup.dagformer_operator_contract
    if not isinstance(contract, Mapping):
        if setup.backend == GRAPH_LEARNING_DAGFORMER:
            raise ValueError(
                "DAGformer runtime setup is missing its operator contract."
            )
        return
    if contract.get("attention_backend") != DAGFORMER_ATTENTION_FACTORIZED:
        return
    if setup.backend != GRAPH_LEARNING_DAGFORMER:
        raise ValueError(
            "A factorized DAGformer operator contract is invalid for a non-DAGformer setup."
        )
    require_factorized_operator_launch_ready(
        dagformer_tau=setup.dagformer_tau,
        operator_contract=contract,
        state_dict=setup.model.state_dict(),
    )


def load_line_graph_backend_setup_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str,
) -> tuple[dict[str, object], LineGraphBackendSetup]:
    resolved_checkpoint_path = Path(checkpoint_path)
    try:
        checkpoint = torch.load(resolved_checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(resolved_checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            "Expected a mapping checkpoint payload at "
            f"{resolved_checkpoint_path}, got {type(checkpoint).__name__}."
        )
    checkpoint_payload = dict(checkpoint)
    trainer_config_payload = checkpoint_payload.get("trainer_config", {})
    trainer_args = (
        dict(trainer_config_payload)
        if isinstance(trainer_config_payload, Mapping)
        else {}
    )
    resolved_hparams = (
        dict(trainer_args.get("resolved_hparams"))
        if isinstance(trainer_args.get("resolved_hparams"), Mapping)
        else {}
    )
    backend = str(checkpoint_payload["backend"])
    serialized_dagformer_contract = checkpoint_payload.get(
        DAGFORMER_OPERATOR_CONTRACT_FIELD
    )
    if serialized_dagformer_contract is not None and not isinstance(
        serialized_dagformer_contract,
        Mapping,
    ):
        raise ValueError("Checkpoint DAGformer operator contract must be a mapping.")
    dagformer_attention_backend = normalize_dagformer_attention_backend(
        str(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="dagformer_attention_backend",
                default=DAGFORMER_ATTENTION_QUADRATIC,
            )
        )
    )
    if (
        backend == GRAPH_LEARNING_DAGFORMER
        and dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED
        and serialized_dagformer_contract is None
    ):
        raise ValueError(
            "Factorized DAGformer checkpoint is missing its required operator contract."
        )
    raw_dagformer_random_feature_rank = _checkpoint_trainer_hparam(
            trainer_args=trainer_args,
            resolved_hparams=resolved_hparams,
            key="dagformer_random_feature_rank",
            default=DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
    )
    raw_dagformer_projection_seed = _checkpoint_trainer_hparam(
            trainer_args=trainer_args,
            resolved_hparams=resolved_hparams,
            key="dagformer_projection_seed",
            default=DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
    )
    raw_dagformer_numerical_stabilizer = _checkpoint_trainer_hparam(
            trainer_args=trainer_args,
            resolved_hparams=resolved_hparams,
            key="dagformer_numerical_stabilizer",
            default=DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
    )
    if dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
        dagformer_random_feature_rank = _require_persisted_integer(
            raw_dagformer_random_feature_rank,
            field_name="dagformer_random_feature_rank",
        )
        dagformer_projection_seed = _require_persisted_integer(
            raw_dagformer_projection_seed,
            field_name="dagformer_projection_seed",
        )
        dagformer_numerical_stabilizer = _require_persisted_real(
            raw_dagformer_numerical_stabilizer,
            field_name="dagformer_numerical_stabilizer",
        )
    else:
        dagformer_random_feature_rank = int(raw_dagformer_random_feature_rank)
        dagformer_projection_seed = int(raw_dagformer_projection_seed)
        dagformer_numerical_stabilizer = float(
            raw_dagformer_numerical_stabilizer
        )
    dagformer_tau = (
        require_factorized_checkpoint_dagformer_tau(checkpoint_payload)
        if dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED
        else None
    )
    if isinstance(serialized_dagformer_contract, Mapping):
        serialized_contract_dict = dict(serialized_dagformer_contract)
        raw_projection_manifest = serialized_contract_dict.get("projection_manifest")
        projection_manifest = (
            dict(raw_projection_manifest)
            if isinstance(raw_projection_manifest, Mapping)
            else None
        )
        trainer_contract = (
            dagformer_candidate_a_operator_contract(
                dagformer_tau=dagformer_tau,
                projection_manifest=projection_manifest,
            )
            if dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED
            else dagformer_operator_contract(
                attention_backend=dagformer_attention_backend,
                random_feature_rank=dagformer_random_feature_rank,
                projection_seed=dagformer_projection_seed,
                numerical_stabilizer=dagformer_numerical_stabilizer,
                dagformer_tau=None,
                projection_manifest=None,
            )
        )
        if not _dagformer_identity_values_equal(
            serialized_contract_dict,
            trainer_contract,
        ):
            raise ValueError(
                "Checkpoint DAGformer operator contract disagrees with trainer_config."
            )
        validate_dagformer_checkpoint_projection_manifest(
            serialized_contract_dict,
            state_dict=checkpoint_payload.get("state_dict"),
        )
    if dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
        validate_dagformer_candidate_a(
            random_feature_rank=dagformer_random_feature_rank,
            projection_seed=dagformer_projection_seed,
            numerical_stabilizer=dagformer_numerical_stabilizer,
            dagformer_tau=dagformer_tau,
            use_gumbel=_require_persisted_bool(
                _checkpoint_trainer_hparam(
                    trainer_args=trainer_args,
                    resolved_hparams=resolved_hparams,
                    key="use_gumbel",
                    default=DAGFORMER_CANDIDATE_A_USE_GUMBEL,
                ),
                field_name="use_gumbel",
            ),
            rb_order=DAGFORMER_CANDIDATE_A_RB_ORDER,
            use_edge_loss=DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
            use_bn=_require_persisted_bool(
                _checkpoint_trainer_hparam(
                    trainer_args=trainer_args,
                    resolved_hparams=resolved_hparams,
                    key="use_bn",
                    default=DAGFORMER_CANDIDATE_A_USE_BN,
                ),
                field_name="use_bn",
            ),
            sat=0,
        )
    require_current_dirgnn_operator_contract(
        checkpoint_payload,
        backend=backend,
    )
    serialized_dirgnn_contract = checkpoint_payload.get(
        DIRGNN_OPERATOR_CONTRACT_FIELD
    )
    dirgnn_convolution = (
        _dirgnn_convolution_from_operator_contract(
            dict(serialized_dirgnn_contract)
        )
        if (
            backend == GRAPH_LEARNING_DIRGNN
            and isinstance(serialized_dirgnn_contract, Mapping)
        )
        else DIRGNN_CONVOLUTION_GRAPHCONV
    )
    top_level_modular_selection = _parse_persisted_checkpoint_modular_selection(
        checkpoint_payload.get("modular_selection"),
        location="top-level",
    )
    trainer_modular_selection = (
        _parse_persisted_checkpoint_modular_selection(
            trainer_args.get("modular_selection"),
            location="trainer_config",
        )
        if "modular_selection" in trainer_args
        else None
    )
    if (
        top_level_modular_selection is not None
        and trainer_modular_selection is not None
        and trainer_modular_selection != top_level_modular_selection
    ):
        raise ValueError(
            "Checkpoint trainer_config modular_selection disagrees with "
            "top-level modular_selection."
        )
    serialized_modular_selection = (
        top_level_modular_selection
        if top_level_modular_selection is not None
        else trainer_modular_selection
    )
    _reconcile_checkpoint_graph_connectivity(
        checkpoint_payload=checkpoint_payload,
        modular_selection=serialized_modular_selection,
    )
    _reject_unsupported_checkpoint_svd_processing(
        checkpoint_payload=checkpoint_payload,
    )
    _reconcile_checkpoint_hpo_selection_metadata(
        trainer_args=trainer_args,
        modular_selection=serialized_modular_selection,
    )
    if serialized_modular_selection is None:
        raise ValueError("Checkpoint is missing modular_selection metadata.")
    require_current_component_edge_pipeline_contract(
        checkpoint_payload,
        modular_selection=serialized_modular_selection,
    )
    feature_alignment_spec = feature_alignment_spec_from_dict(
        checkpoint_payload.get("feature_alignment_spec")
    )
    if feature_alignment_spec is None:
        trainer_alignment_spec = trainer_args.get("feature_alignment_spec")
        if isinstance(trainer_alignment_spec, Mapping):
            feature_alignment_spec = feature_alignment_spec_from_dict(
                dict(trainer_alignment_spec)
            )
    if feature_alignment_spec is None and serialized_modular_selection is not None:
        if feature_alignment_uses_feature_attention(
            serialized_modular_selection.feature_alignment
        ):
            raise ValueError(
                "Checkpoint is missing required feature-attention contract metadata. "
                "Regenerate the checkpoint with the maintained TabPFN 1D feature module."
            )
    feature_alignment = (
        str(feature_alignment_spec.alignment_kind)
        if feature_alignment_spec is not None
        else (
            str(serialized_modular_selection.feature_alignment)
            if serialized_modular_selection is not None
            else str(
                trainer_args.get(
                    "feature_alignment",
                    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                )
            )
        )
    )
    if (
        feature_alignment_uses_feature_attention(feature_alignment)
        and serialized_modular_selection is None
    ):
        raise ValueError(
            "Ambiguous feature-attention checkpoint is missing both modular_selection and "
            "feature_alignment_spec.feature_creation."
        )
    top_k = None
    if isinstance(feature_alignment_spec, FeatureAttentionAlignmentSpec):
        alignment_input_dim = int(feature_alignment_spec.input_dim)
    else:
        alignment_input_dim = (
            None
            if trainer_args.get("alignment_input_dim") in {None, 0, "0", ""}
            else int(trainer_args["alignment_input_dim"])
        )
    raw_feature_attention_max_batch_size = _checkpoint_trainer_hparam(
        trainer_args=trainer_args,
        resolved_hparams=resolved_hparams,
        key="feature_attention_max_batch_size",
        default=None,
    )
    feature_attention_max_batch_size = (
        None
        if raw_feature_attention_max_batch_size in {None, "", 0, "0"}
        else int(raw_feature_attention_max_batch_size)
    )
    raw_feature_attention_num_layers = _checkpoint_trainer_hparam(
        trainer_args=trainer_args,
        resolved_hparams=resolved_hparams,
        key="feature_attention_num_layers",
        default=None,
    )
    feature_attention_num_layers = (
        None
        if raw_feature_attention_num_layers in {None, "", 0, "0"}
        else int(raw_feature_attention_num_layers)
    )
    raw_feature_attention_num_heads = _checkpoint_trainer_hparam(
        trainer_args=trainer_args,
        resolved_hparams=resolved_hparams,
        key="feature_attention_num_heads",
        default=None,
    )
    feature_attention_num_heads = (
        None
        if raw_feature_attention_num_heads in {None, "", 0, "0"}
        else int(raw_feature_attention_num_heads)
    )
    raw_feature_attention_role_dim = _checkpoint_trainer_hparam(
        trainer_args=trainer_args,
        resolved_hparams=resolved_hparams,
        key="feature_attention_role_dim",
        default=None,
    )
    feature_attention_role_dim = (
        None
        if raw_feature_attention_role_dim in {None, "", 0, "0"}
        else int(raw_feature_attention_role_dim)
    )
    if isinstance(feature_alignment_spec, FeatureAttentionAlignmentSpec):
        if feature_attention_num_layers is None:
            feature_attention_num_layers = feature_alignment_spec.num_layers
        if feature_attention_num_heads is None:
            feature_attention_num_heads = feature_alignment_spec.num_heads
        if feature_attention_role_dim is None:
            feature_attention_role_dim = feature_alignment_spec.role_dim
    setup = build_line_graph_backend(
        backend,
        hidden_dim=int(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="hidden_dim",
                default=64,
            )
        ),
        num_layers=int(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="num_layers",
                default=2,
            )
        ),
        num_heads=int(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="num_heads",
                default=4,
            )
        ),
        dropout=float(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="dropout",
                default=0.1,
            )
        ),
        use_bn=bool(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="use_bn",
                default=True,
            )
        ),
        use_gumbel=bool(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="use_gumbel",
                default=True,
            )
        ),
        max_context_edges_per_batch=int(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="max_context_edges_per_batch",
                default=0,
            )
        ),
        complete_dag_eval_contexts_per_batch=int(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="complete_dag_eval_contexts_per_batch",
                default=0,
            )
        ),
        top_k=top_k,
        feature_alignment=feature_alignment,
        alignment_input_dim=(
            alignment_input_dim
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        modular_selection=serialized_modular_selection,
        feature_attention_max_batch_size=(
            feature_attention_max_batch_size
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        feature_attention_role_dim=(
            feature_attention_role_dim
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        feature_attention_num_layers=(
            feature_attention_num_layers
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        feature_attention_num_heads=(
            feature_attention_num_heads
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        dirgnn_convolution=dirgnn_convolution,
        dagformer_attention_backend=dagformer_attention_backend,
        dagformer_random_feature_rank=dagformer_random_feature_rank,
        dagformer_projection_seed=dagformer_projection_seed,
        dagformer_numerical_stabilizer=dagformer_numerical_stabilizer,
        dagformer_tau=dagformer_tau,
    )
    if isinstance(serialized_dagformer_contract, Mapping):
        expected_contract = setup.dagformer_operator_contract
        if expected_contract is None:
            contracts_match = False
        elif dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
            contracts_match = _dagformer_reconstruction_values_equal(
                dict(serialized_dagformer_contract),
                expected_contract,
            )
        else:
            contracts_match = _dagformer_identity_values_equal(
                dict(serialized_dagformer_contract),
                expected_contract,
            )
        if not contracts_match:
            raise ValueError(
                "Checkpoint DAGformer operator contract does not match the reconstructed backend."
            )
    modular_selection = (
        setup.modular_selection
        if serialized_modular_selection is None
        else serialized_modular_selection
    )
    feature_alignment_spec = (
        setup.feature_alignment_spec
        if feature_alignment_spec is None
        else feature_alignment_spec
    )
    feature_alignment_spec = _reconcile_checkpoint_feature_alignment_spec(
        feature_alignment_spec=feature_alignment_spec,
        modular_selection=modular_selection,
    )
    feature_alignment_spec = _validate_resolved_feature_attention_hparams(
        feature_alignment_spec=feature_alignment_spec,
        resolved_feature_alignment_spec=setup.feature_alignment_spec,
    )
    support_reduce = str(
        checkpoint_payload.get("support_reduce", getattr(setup, "support_reduce", "mean"))
    )
    feature_metadata = _reconcile_checkpoint_feature_metadata(
        serialized_feature_metadata=checkpoint_payload.get("feature_metadata"),
        expected_feature_metadata=expected_feature_metadata_for_setup(setup),
    )
    if is_dataclass(setup):
        setup = replace(
            setup,
            feature_alignment_spec=feature_alignment_spec,
            modular_selection=modular_selection,
            support_reduce=support_reduce,
            feature_metadata=feature_metadata,
            dagformer_operator_contract=(
                dict(serialized_dagformer_contract)
                if isinstance(serialized_dagformer_contract, Mapping)
                else setup.dagformer_operator_contract
            ),
        )
    else:
        setup.feature_alignment_spec = feature_alignment_spec
        setup.modular_selection = modular_selection
        setup.support_reduce = support_reduce
        setup.feature_metadata = feature_metadata
        if isinstance(serialized_dagformer_contract, Mapping):
            setup.dagformer_operator_contract = dict(serialized_dagformer_contract)
    load_line_graph_checkpoint_state_dict(
        setup,
        checkpoint_payload["state_dict"],
    )
    if isinstance(serialized_dagformer_contract, Mapping):
        validate_dagformer_checkpoint_projection_manifest(
            serialized_dagformer_contract,
            state_dict=setup.model.state_dict(),
        )
    setup.model.to(device)
    setup.model.eval()
    require_line_graph_setup_launch_ready(setup)
    return checkpoint_payload, setup


def expected_feature_metadata_for_setup(setup: LineGraphBackendSetup) -> LineGraphFeatureMetadata:
    """Return the feature-bank metadata contract required by one backend setup."""
    return setup.feature_metadata


def _selection_requires_complete_component_roles(
    modular_selection: ModularPipelineSelection | None,
) -> bool:
    """Return whether one selection needs complete per-node raw roles in the prompt pool."""
    return (
        modular_selection is not None
        and feature_alignment_uses_feature_attention(
            modular_selection.feature_alignment
        )
        and modular_selection.graph_transformation
        in {
            GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        }
        and modular_selection.feature_creation == FEATURE_CREATION_RAW
    )


def _line_graph_feature_metadata_for_selection(
    modular_selection: ModularPipelineSelection | None,
) -> LineGraphFeatureMetadata:
    """Return the cached feature-bank contract for one modular selection."""
    dynamic_payload_format = (
        GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
        if _selection_requires_complete_component_roles(modular_selection)
        else GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT
    )
    return LineGraphFeatureMetadata(dynamic_payload_format=dynamic_payload_format)


# Artifact names are relative to one fixed baseline selection: edge-only SVD
# features, top-k alignment, line digraph, observed connectivity. That baseline
# is not runnable here, but keeping it as the origin means existing checkpoint
# and metrics paths still resolve.
_ARTIFACT_BASELINE_FEATURE_CREATION = "svd_edge_only"
_ARTIFACT_BASELINE_FEATURE_ALIGNMENT = "top_k_truncation"
_ARTIFACT_BASELINE_GRAPH_TRANSFORMATION = GRAPH_TRANSFORMATION_LINE_DIGRAPH

_FEATURE_CREATION_ARTIFACT_TOKENS = {
    FEATURE_CREATION_RAW: "raw",
}

_FEATURE_ALIGNMENT_ARTIFACT_TOKENS = {
    FEATURE_ALIGNMENT_FEATURE_ATTENTION: "feature_attention",
}

_GRAPH_TRANSFORMATION_ARTIFACT_TOKENS = {
    GRAPH_TRANSFORMATION_COMPONENT_GRAPH: "component_graph",
    GRAPH_TRANSFORMATION_LINE_DIGRAPH: "line_digraph",
    GRAPH_TRANSFORMATION_HETEROGRAPH: "structural_heterograph",
}

_GRAPH_CONNECTIVITY_ARTIFACT_TOKENS = {
    GRAPH_CONNECTIVITY_OBSERVED: "observed_connectivity",
    GRAPH_CONNECTIVITY_NO_EDGES: "no_edges",
    GRAPH_CONNECTIVITY_COMPLETE_DAG: "complete_dag",
}


def line_graph_modular_variant_suffix(
    modular_selection: ModularPipelineSelection | None,
) -> str:
    """Return the filename suffix encoding one selection's departures from the baseline."""
    if modular_selection is None:
        return ""
    tokens: list[str] = []
    if modular_selection.feature_creation != _ARTIFACT_BASELINE_FEATURE_CREATION:
        tokens.append(
            _FEATURE_CREATION_ARTIFACT_TOKENS[modular_selection.feature_creation]
        )
    if modular_selection.feature_alignment != _ARTIFACT_BASELINE_FEATURE_ALIGNMENT:
        tokens.append(
            _FEATURE_ALIGNMENT_ARTIFACT_TOKENS[modular_selection.feature_alignment]
        )
    if (
        modular_selection.graph_transformation
        != _ARTIFACT_BASELINE_GRAPH_TRANSFORMATION
    ):
        tokens.append(
            _GRAPH_TRANSFORMATION_ARTIFACT_TOKENS[
                modular_selection.graph_transformation
            ]
        )
    graph_connectivity = normalize_graph_connectivity(
        modular_selection.graph_connectivity
    )
    if graph_connectivity != GRAPH_CONNECTIVITY_OBSERVED:
        tokens.append(_GRAPH_CONNECTIVITY_ARTIFACT_TOKENS[graph_connectivity])
    return "" if not tokens else "_" + "_".join(tokens)


def line_graph_artifact_stem(
    backend: str,
    *,
    modular_selection: ModularPipelineSelection | None,
) -> str:
    """Return the filename stem shared by one checkpoint family."""
    return f"line_graph_{backend}{line_graph_modular_variant_suffix(modular_selection)}"


def line_graph_run_label(
    backend: str,
    *,
    modular_selection: ModularPipelineSelection | None,
    dagformer_attention_backend: str = DAGFORMER_ATTENTION_QUADRATIC,
) -> str:
    """Return the stable run label used by summaries and post-HPO surfaces."""
    return _operator_specific_run_label(
        line_graph_artifact_stem(
            backend,
            modular_selection=modular_selection,
        ).removeprefix("line_graph_"),
        attention_backend=normalize_dagformer_attention_backend(
            dagformer_attention_backend
        ),
    )


def line_graph_checkpoint_filename(
    backend: str,
    *,
    modular_selection: ModularPipelineSelection | None,
    dagformer_attention_backend: str = DAGFORMER_ATTENTION_QUADRATIC,
) -> str:
    return _operator_specific_artifact_name(
        (
        line_graph_artifact_stem(
            backend,
            modular_selection=modular_selection,
        )
        + ".pt"
        ),
        attention_backend=normalize_dagformer_attention_backend(
            dagformer_attention_backend
        ),
    )


def line_graph_metrics_filename(
    backend: str,
    *,
    modular_selection: ModularPipelineSelection | None,
    dagformer_attention_backend: str = DAGFORMER_ATTENTION_QUADRATIC,
) -> str:
    return _operator_specific_artifact_name(
        (
        line_graph_artifact_stem(
            backend,
            modular_selection=modular_selection,
        )
        + "_metrics.json"
        ),
        attention_backend=normalize_dagformer_attention_backend(
            dagformer_attention_backend
        ),
    )


def validate_store_metadata_compatibility(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    setup: LineGraphBackendSetup,
) -> None:
    """Fail fast when selected stores do not match the backend's feature contract."""
    manifests = tuple(store.manifest for store in stores.values())
    for manifest in manifests:
        require_complete_line_graph_feature_metadata(
            manifest.metadata,
            surface=(
                "Feature-bank manifest "
                f"{manifest.benchmark}/{manifest.case_id}"
            ),
        )
    shared_metadata = shared_feature_bank_metadata(manifests)
    actual = LineGraphFeatureMetadata.from_metadata(shared_metadata)
    expected = expected_feature_metadata_for_setup(setup)
    if actual.matches(expected):
        return
    compatible_complete_roles_upgrade = (
        expected.dynamic_payload_format == GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT
        and actual.dynamic_payload_format
        == GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
        and actual.matches(
            replace(
                expected,
                dynamic_payload_format=(
                    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
                ),
            )
        )
    )
    if compatible_complete_roles_upgrade:
        return
    raise ValueError(
        "Feature-bank metadata does not match the selected backend contract: "
        f"actual={actual} expected={expected}."
    )


def _build_eval_contexts(
    benchmark: str,
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    split: LineGraphSplit,
    batch_size: int,
    device: str,
    n_devices: int | None = None,
) -> dict[str, AutocircuitLineGraphValidationContext]:
    if benchmark == "interpbench":
        if split is not LineGraphSplit.VAL:
            raise ValueError("InterpBench cached evaluation currently supports only the val split.")
        return build_interpbench_validation_contexts(
            stores,
            device=device,
        )
    if benchmark == "mib":
        return build_mib_validation_contexts(
            stores,
            split=split,
            batch_size=batch_size,
            device=device,
            n_devices=n_devices,
        )
    raise ValueError(f"Unsupported held-out evaluation benchmark {benchmark!r}.")


def evaluate_line_graph_setup(
    setup: LineGraphBackendSetup,
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    benchmark: str,
    splits: Sequence[LineGraphSplit],
    batch_size: int,
    device: str,
    n_devices: int | None = None,
    interpbench_eval_example_count: int | None = None,
    case_outputs: dict[str, dict[str, dict[str, object]]] | None = None,
    runtime_timings: dict[str, dict[str, dict[str, object]]] | None = None,
    mib_context_wrapper: Callable[
        [
            str,
            LineGraphSplit,
            AutocircuitLineGraphValidationContext,
        ],
        MIBArtifactEvaluationContext,
    ]
    | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate one cached line-graph backend on held-out cases."""
    require_line_graph_setup_launch_ready(setup)
    if benchmark == "mib":
        validate_supervised_mib_evaluation_splits(splits)
        if mib_context_wrapper is None:
            raise ValueError(
                "MIB evaluation requires an importances.json context wrapper."
            )
        for store in stores.values():
            validate_mib_localization_manifest(store.manifest)
    elif mib_context_wrapper is not None:
        raise ValueError("mib_context_wrapper is valid only for MIB evaluation.")
    support_splits = (
        (LineGraphSplit.TEST,)
        if benchmark == "mib"
        else tuple(splits)
    )
    validate_store_metadata_compatibility(stores, setup=setup)
    preflight_support_pool_contracts(
        stores,
        splits=support_splits,
        interpbench_eval_example_count=(
            interpbench_eval_example_count
            if benchmark == "interpbench"
            else None
        ),
        batch_size=batch_size,
        device=device,
    )
    results: dict[str, dict[str, dict[str, float]]] = {}
    setup.model.to(device)
    setup.model.eval()
    log_model_devices("heldout eval backend placement", backend_model=setup.model)
    log_model_device_bytes("heldout eval backend placement", backend_model=setup.model)
    log_visible_cuda_memory("heldout eval before splits")
    support_top_k = resolve_support_pool_top_k(
        feature_alignment_spec=setup.feature_alignment_spec,
        top_k=setup.top_k,
    )
    for split in splits:
        support_split = (
            LineGraphSplit.TEST
            if benchmark == "mib"
            else split
        )
        progress_log(
            f"Held-out split start: benchmark={benchmark} split={split.value} "
            f"cases={len(stores)} backend={setup.backend}"
        )
        for case_id, store in stores.items():
            details = (
                f"benchmark={benchmark} backend={setup.backend} "
                f"case={case_id} split={split.value}"
            )
            timing = RuntimeTimingRecorder(
                device=setup.model,
                metadata={
                    "method_family": "line_graph",
                    "benchmark": benchmark,
                    "backend": setup.backend,
                    "case_id": case_id,
                    "split": split.value,
                },
            )
            progress_log(f"Held-out case start: {details}")
            log_cuda_devices(f"heldout case pre {details}", setup.model)
            reset_cuda_peak_memory_stats(setup.model)
            context = None
            episode = None
            logits = None
            try:
                with progress_stage("Held-out context", details=details):
                    with timing.stage(LOAD_STAGE):
                        with profiled_stage(f"heldout context {details}", setup.model):
                            context = _build_eval_contexts(
                                benchmark,
                                {case_id: store},
                                split=split,
                                batch_size=batch_size,
                                device=device,
                                n_devices=n_devices,
                            )[case_id]
                            if mib_context_wrapper is not None:
                                context = mib_context_wrapper(
                                    case_id,
                                    split,
                                    context,
                                )
                                if not isinstance(
                                    context,
                                    MIBArtifactEvaluationContext,
                                ):
                                    raise TypeError(
                                        "MIB context wrappers must return "
                                        "MIBArtifactEvaluationContext."
                                    )
                log_cuda_devices(f"heldout after context {details}", setup.model)
                reset_cuda_peak_memory_stats(setup.model)

                with progress_stage("Held-out support episode", details=details):
                    with timing.stage(SUPPORT_FEATURE_STAGE):
                        with profiled_stage(f"heldout support episode {details}", setup.model):
                            episode = store.load_support_episode(
                                support_split,
                                alignment_spec=setup.feature_alignment_spec,
                                top_k=support_top_k,
                                device=device,
                                graph_connectivity=getattr(
                                    setup,
                                    "graph_connectivity",
                                    GRAPH_CONNECTIVITY_OBSERVED,
                                ),
                                materialize_complete_dag=getattr(
                                    setup,
                                    "materialize_complete_dag",
                                    True,
                                ),
                                interpbench_eval_example_count=(
                                    interpbench_eval_example_count
                                    if benchmark == "interpbench"
                                    else None
                                ),
                                support_materialize_batch_size=batch_size,
                            )
                log_cuda_devices(f"heldout after support episode {details}", setup.model)
                if episode is not None:
                    profile_episode_support(
                        f"heldout support episode ready {details}",
                        episode,
                    )
                reset_cuda_peak_memory_stats(setup.model)

                with progress_stage("Held-out predict", details=details):
                    with timing.stage(PREDICTION_STAGE):
                        with profiled_stage(f"heldout predict {details}", setup.model):
                            with torch.no_grad():
                                logits = setup.predict_fn(
                                    setup.model,
                                    episode,
                                    support_reduce=setup.support_reduce,
                                ).detach().cpu()
                log_cuda_devices(f"heldout after predict {details}", setup.model)
                reset_cuda_peak_memory_stats(setup.model)

                with progress_stage("Held-out metrics", details=details):
                    with timing.stage(METRICS_STAGE):
                        with profiled_stage(f"heldout metrics {details}", setup.model):
                            metrics = context.evaluate_edge_scores(logits)
                            if benchmark == "mib":
                                validate_mib_reported_metrics(
                                    metrics,
                                    task_id=case_id,
                                    surface=f"MIB Circuit Learning producer {case_id}/{split.value}",
                                )
                            results.setdefault(case_id, {})[split.value] = metrics
                            if case_outputs is not None:
                                case_outputs.setdefault(case_id, {})[split.value] = (
                                    _line_graph_case_output_artifact(
                                        store=store,
                                        split=split,
                                        metrics=metrics,
                                        logits=logits,
                                    )
                                )
                progress_log(f"Held-out case done: {details}")
            finally:
                if runtime_timings is not None:
                    runtime_timings.setdefault(case_id, {})[split.value] = timing.to_dict()
                if episode is not None:
                    del episode
                if context is not None:
                    del context
                if logits is not None:
                    del logits
                gc.collect()
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                log_cuda_devices(f"heldout after cleanup {details}", setup.model)
    return results


def evaluate_line_graph_case_store(
    setup: LineGraphBackendSetup,
    store: FeatureBankCaseStore,
    *,
    split_contexts: Mapping[
        LineGraphSplit,
        AutocircuitLineGraphValidationContext | MIBArtifactEvaluationContext,
    ],
    device: str,
    interpbench_eval_example_count: int | None = None,
    case_outputs: dict[str, dict[str, object]] | None = None,
    runtime_timings: dict[str, dict[str, object]] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate one cached case store given prebuilt split contexts."""
    require_line_graph_setup_launch_ready(setup)
    evaluation_splits = tuple(split_contexts)
    if store.manifest.benchmark == "mib":
        validate_supervised_mib_evaluation_splits(evaluation_splits)
        validate_mib_localization_manifest(store.manifest)
        if any(
            not isinstance(context, MIBArtifactEvaluationContext)
            for context in split_contexts.values()
        ):
            raise TypeError(
                "MIB evaluation requires artifact-first split contexts."
            )
    support_splits = (
        (LineGraphSplit.TEST,)
        if store.manifest.benchmark == "mib"
        else evaluation_splits
    )
    validate_store_metadata_compatibility({store.manifest.case_id: store}, setup=setup)
    preflight_support_pool_contracts(
        {store.manifest.case_id: store},
        splits=support_splits,
        interpbench_eval_example_count=(
            interpbench_eval_example_count
            if store.manifest.benchmark == "interpbench"
            else None
        ),
        device=device,
    )
    case_id = store.manifest.case_id
    results: dict[str, dict[str, float]] = {}
    setup.model.to(device)
    setup.model.eval()
    details_prefix = f"backend={setup.backend} case={case_id}"
    support_top_k = resolve_support_pool_top_k(
        feature_alignment_spec=setup.feature_alignment_spec,
        top_k=setup.top_k,
    )
    for split, context in split_contexts.items():
        support_split = (
            LineGraphSplit.TEST
            if store.manifest.benchmark == "mib"
            else split
        )
        details = f"{details_prefix} split={split.value}"
        timing = RuntimeTimingRecorder(
            device=setup.model,
            metadata={
                "method_family": "line_graph",
                "benchmark": store.manifest.benchmark,
                "backend": setup.backend,
                "case_id": case_id,
                "split": split.value,
            },
        )
        progress_log(f"Held-out case start: {details}")
        log_cuda_devices(f"heldout case pre {details}", setup.model)
        reset_cuda_peak_memory_stats(setup.model)
        episode = None
        logits = None
        try:
            with progress_stage("Held-out support episode", details=details):
                with timing.stage(SUPPORT_FEATURE_STAGE):
                    with profiled_stage(f"heldout support episode {details}", setup.model):
                        episode = store.load_support_episode(
                            support_split,
                            alignment_spec=setup.feature_alignment_spec,
                            top_k=support_top_k,
                            device=device,
                            graph_connectivity=getattr(
                                setup,
                                "graph_connectivity",
                                GRAPH_CONNECTIVITY_OBSERVED,
                            ),
                            materialize_complete_dag=getattr(
                                setup,
                                "materialize_complete_dag",
                                True,
                            ),
                            interpbench_eval_example_count=(
                                interpbench_eval_example_count
                                if store.manifest.benchmark == "interpbench"
                                else None
                            ),
                        )
            log_cuda_devices(f"heldout after support episode {details}", setup.model)
            if episode is not None:
                profile_episode_support(
                    f"heldout support episode ready {details}",
                    episode,
                )
            reset_cuda_peak_memory_stats(setup.model)

            with progress_stage("Held-out predict", details=details):
                with timing.stage(PREDICTION_STAGE):
                    with profiled_stage(f"heldout predict {details}", setup.model):
                        with torch.no_grad():
                            logits = setup.predict_fn(
                                setup.model,
                                episode,
                                support_reduce=setup.support_reduce,
                            ).detach().cpu()
            log_cuda_devices(f"heldout after predict {details}", setup.model)
            reset_cuda_peak_memory_stats(setup.model)

            with progress_stage("Held-out metrics", details=details):
                with timing.stage(METRICS_STAGE):
                    with profiled_stage(f"heldout metrics {details}", setup.model):
                        metrics = context.evaluate_edge_scores(logits)
                        if store.manifest.benchmark == "mib":
                            validate_mib_reported_metrics(
                                metrics,
                                task_id=store.manifest.case_id,
                                surface=(
                                    "MIB Circuit Learning producer "
                                    f"{store.manifest.case_id}/{split.value}"
                                ),
                            )
                        results[split.value] = metrics
                        if case_outputs is not None:
                            case_outputs[split.value] = _line_graph_case_output_artifact(
                                store=store,
                                split=split,
                                metrics=metrics,
                                logits=logits,
                            )
            progress_log(f"Held-out case done: {details}")
        finally:
            if runtime_timings is not None:
                runtime_timings[split.value] = timing.to_dict()
            if episode is not None:
                del episode
            if logits is not None:
                del logits
            gc.collect()
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            log_cuda_devices(f"heldout after cleanup {details}", setup.model)
    return results


def summarize_line_graph_evaluation(
    results: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, float]]:
    """Macro-average held-out metrics per split."""
    split_buckets: dict[str, list[Mapping[str, float]]] = {}
    for case_results in results.values():
        for split, metrics in case_results.items():
            split_buckets.setdefault(str(split), []).append(metrics)
    return {
        split: {
            key: sum(float(item[key]) for item in metric_dicts if key in item) / len(
                [item for item in metric_dicts if key in item]
            )
            for key in sorted({key for item in metric_dicts for key in item})
        }
        for split, metric_dicts in split_buckets.items()
    }


def write_line_graph_evaluation(
    output_path: Path,
    *,
    benchmark: str,
    backend: str,
    checkpoint_path: str,
    case_ids: Sequence[str],
    results: Mapping[str, Mapping[str, Mapping[str, float]]],
    case_artifacts: Mapping[str, Mapping[str, Mapping[str, object]]] | None = None,
    runtime_timings: Mapping[str, Mapping[str, Mapping[str, object]]] | None = None,
    feature_metadata: Mapping[str, object] | None = None,
    modular_selection: Mapping[str, object] | None = None,
    extra_fields: Mapping[str, object] | None = None,
) -> Path:
    """Write held-out evaluation results plus macro summaries."""
    payload = {
        "benchmark": benchmark,
        "backend": backend,
        "checkpoint": checkpoint_path,
        "case_ids": list(case_ids),
        "feature_metadata": None if feature_metadata is None else dict(feature_metadata),
        "modular_selection": None if modular_selection is None else dict(modular_selection),
        "macro_metrics": summarize_line_graph_evaluation(results),
        "results": results,
        "case_artifacts": (
            None
            if case_artifacts is None
            else {
                str(case_id): {
                    str(split): dict(payload)
                    for split, payload in split_payloads.items()
                }
                for case_id, split_payloads in case_artifacts.items()
            }
        ),
        "runtime_timings": (
            None
            if runtime_timings is None
            else {
                str(case_id): {
                    str(split): dict(timing_payload)
                    for split, timing_payload in split_payloads.items()
                }
                for case_id, split_payloads in runtime_timings.items()
            }
        ),
        **(dict(extra_fields) if extra_fields is not None else {}),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return output_path


def default_case_bank_ids(
    layout: FeatureBankLayout,
    *,
    benchmark: str = "interpbench",
    include_ioi: bool = False,
    require_curated_additional_tracrbench: bool = True,
) -> list[str]:
    """Return the case bank the cached feature banks are built over.

    With ``require_curated_additional_tracrbench``, the bank is the one the
    staged split manifest defines and every curated ATB case must be present.
    """
    available = {
        manifest.case_id
        for manifest in list_feature_bank_manifests(layout, benchmark=benchmark)
    }
    filtered_available = sorted(
        case_id
        for case_id in available
        if include_ioi or "ioi" not in case_id.lower()
    )
    if benchmark != "interpbench":
        return filtered_available
    preferred_source = default_staged_structural_case_bank_ids(include_ioi=include_ioi)
    if require_curated_additional_tracrbench:
        missing_expected = [
            case_id for case_id in preferred_source if case_id not in available
        ]
        if missing_expected:
            preview = ", ".join(missing_expected[:8])
            if len(missing_expected) > 8:
                preview += ", ..."
            raise ValueError(
                "Cached InterpBench feature bank is missing required full-bank cases: "
                f"{preview}. Rebuild the bank for the full staged InterpBench plus ATB suite, "
                "or pass explicit case lists for a deliberate engineering-only subset run."
            )
    return [
        case_id
        for case_id in preferred_source
        if case_id in available and (include_ioi or "ioi" not in case_id.lower())
    ]


def default_train_case_ids(
    layout: FeatureBankLayout,
    *,
    benchmark: str = "interpbench",
    include_ioi: bool = False,
    require_curated_additional_tracrbench: bool = True,
) -> list[str]:
    """Return the pool that training and cross-validation draw from, test excluded."""
    resolved_case_bank = default_case_bank_ids(
        layout,
        benchmark=benchmark,
        include_ioi=include_ioi,
        require_curated_additional_tracrbench=require_curated_additional_tracrbench,
    )
    if benchmark != "interpbench":
        return list(resolved_case_bank)
    inferred_data_root = layout.root.parent.parent
    structural_split = build_staged_structural_program_split_manifest(
        data_root=(
            inferred_data_root
            if (inferred_data_root / "interpbench").exists()
            else None
        ),
    )
    allowed_case_ids = set(structural_split.trainval_case_ids)
    return [
        case_id
        for case_id in resolved_case_bank
        if case_id in allowed_case_ids
        or (include_ioi and "ioi" in str(case_id).lower())
    ]


def default_interpbench_test_case_ids(
    layout: FeatureBankLayout,
    *,
    benchmark: str = "interpbench",
    require_curated_additional_tracrbench: bool = True,
) -> list[str]:
    """Return the held-out test case IDs, which no tuning decision may read."""
    if benchmark != "interpbench":
        return []
    resolved_case_bank = default_case_bank_ids(
        layout,
        benchmark=benchmark,
        include_ioi=False,
        require_curated_additional_tracrbench=require_curated_additional_tracrbench,
    )
    inferred_data_root = layout.root.parent.parent
    structural_split = build_staged_structural_program_split_manifest(
        data_root=(
            inferred_data_root
            if (inferred_data_root / "interpbench").exists()
            else None
        ),
    )
    allowed_case_ids = set(structural_split.test_case_ids)
    return [case_id for case_id in resolved_case_bank if case_id in allowed_case_ids]


def complete_case_ids_for_splits(
    layout: FeatureBankLayout,
    *,
    benchmark: str,
    splits: Sequence[LineGraphSplit],
    required_pools: Sequence[FeatureBankPool] | None = None,
) -> list[str]:
    """Return cached cases that already contain every pool required by ``splits``."""
    resolved_required_pools = tuple(required_pools or required_feature_bank_pools_for_splits(splits))
    return [
        manifest.case_id
        for manifest in list_feature_bank_manifests(layout, benchmark=benchmark)
        if not manifest.missing_pools(resolved_required_pools)
    ]


def select_case_stores(
    layout: FeatureBankLayout,
    *,
    benchmark: str,
    case_ids: Sequence[str],
    required_splits: Sequence[LineGraphSplit] | None = None,
    required_pools: Sequence[FeatureBankPool] | None = None,
) -> dict[str, FeatureBankCaseStore]:
    """Load feature-bank stores for a specific case set."""
    manifest_map = {
        manifest.case_id: manifest
        for manifest in list_feature_bank_manifests(layout, benchmark=benchmark)
        if manifest.case_id in set(case_ids)
    }
    missing = sorted(set(case_ids) - set(manifest_map))
    if missing:
        raise FileNotFoundError(
            f"Missing feature-bank manifests for {benchmark}: " + ", ".join(missing)
        )
    if required_pools is not None and required_splits is not None:
        raise ValueError("Pass only one of required_splits or required_pools.")
    resolved_required_pools: tuple[FeatureBankPool, ...] | None = None
    if required_pools is not None:
        resolved_required_pools = tuple(required_pools)
    elif required_splits:
        resolved_required_pools = required_feature_bank_pools_for_splits(required_splits)
    if resolved_required_pools is not None:
        incomplete = {
            case_id: [pool.value for pool in manifest_map[case_id].missing_pools(resolved_required_pools)]
            for case_id in case_ids
            if manifest_map[case_id].missing_pools(resolved_required_pools)
        }
        if incomplete:
            details = ", ".join(
                f"{case_id} missing {missing_pools}"
                for case_id, missing_pools in sorted(incomplete.items())
            )
            raise RuntimeError(
                "Requested feature-bank cases are incomplete for the selected splits: "
                f"{details}"
            )
    feature_versions = {
        manifest_map[case_id].feature_version
        for case_id in case_ids
    }
    if len(feature_versions) > 1:
        raise ValueError(
            "Requested feature-bank cases must share one feature_version; got "
            f"{sorted(feature_versions)}."
        )
    return {
        case_id: FeatureBankCaseStore(layout, manifest_map[case_id])
        for case_id in sorted(case_ids)
    }


def required_mib_eval_feature_bank_pools(
    splits: Sequence[LineGraphSplit],
) -> tuple[FeatureBankPool, ...]:
    """Return the public-test localization context required by frozen LoG."""
    validate_supervised_mib_evaluation_splits(splits)
    return (FeatureBankPool.TEST_SUPPORT,)


def _validate_no_edge_topology(
    case_id: str,
    benchmark: str,
    raw_graph: RawGraphArtifact,
) -> None:
    """Validate that the graph-agnostic no-edge control builds valid empty topology.

    The no-edge control keeps one node per raw node and one per raw edge, and
    empties the edges between them.
    Both representations that can carry it -- the directed line digraph and the
    component-edge incidence graph -- are built once per case, and their
    emptied-edge invariants are checked here rather than being left to each
    builder's own validation.
    A failure raises ``RuntimeError`` naming the case and the representation.
    """
    try:
        line_graph = build_directed_line_graph(
            raw_graph,
            graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        )
    except Exception as exc:
        raise RuntimeError(
            "No-edge topology preflight failed for "
            f"{benchmark}/{case_id} representation=line_digraph: {exc}"
        ) from exc
    if int(line_graph.num_edges) != 0 or int(line_graph.pivot_node_index.shape[0]) != 0:
        raise RuntimeError(
            "No-edge line digraph must contain no line-graph edges for "
            f"{benchmark}/{case_id}; got num_edges={int(line_graph.num_edges)} "
            f"pivot_nodes={int(line_graph.pivot_node_index.shape[0])}."
        )
    if int(line_graph.num_nodes) != int(raw_graph.num_edges):
        raise RuntimeError(
            "No-edge line digraph must keep one node per raw edge for "
            f"{benchmark}/{case_id}; got num_nodes={int(line_graph.num_nodes)} "
            f"vs raw_graph.num_edges={int(raw_graph.num_edges)}."
        )
    try:
        heterograph = build_structural_heterograph(
            raw_graph,
            graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        )
    except Exception as exc:
        raise RuntimeError(
            "No-edge topology preflight failed for "
            f"{benchmark}/{case_id} representation=structural_heterograph: {exc}"
        ) from exc
    empty_relations = (
        int(heterograph.edge_index.shape[1]) == 0
        and int(heterograph.relation_type.shape[0]) == 0
        and int(heterograph.message_passing_edge_index.shape[1]) == 0
        and int(heterograph.message_passing_relation_type.shape[0]) == 0
    )
    if not empty_relations:
        raise RuntimeError(
            "No-edge structural heterograph must contain no relations for "
            f"{benchmark}/{case_id}; got "
            f"relations={int(heterograph.edge_index.shape[1])} "
            f"message_relations={int(heterograph.message_passing_edge_index.shape[1])}."
        )
    if (
        int(heterograph.num_original_nodes) != int(raw_graph.num_nodes)
        or int(heterograph.num_edge_nodes) != int(raw_graph.num_edges)
        or int(heterograph.num_nodes)
        != int(raw_graph.num_nodes) + int(raw_graph.num_edges)
    ):
        raise RuntimeError(
            "No-edge structural heterograph must preserve node counts for "
            f"{benchmark}/{case_id}; got "
            f"num_original_nodes={int(heterograph.num_original_nodes)} "
            f"num_edge_nodes={int(heterograph.num_edge_nodes)} "
            f"num_nodes={int(heterograph.num_nodes)} vs raw_graph "
            f"nodes={int(raw_graph.num_nodes)} edges={int(raw_graph.num_edges)}."
        )


def preflight_support_pool_contracts(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    splits: Sequence[LineGraphSplit],
    interpbench_eval_example_count: int | None = None,
    batch_size: int | None = None,
    device: str | torch.device = "cpu",
    require_no_edge_topology: bool = False,
) -> None:
    """Validate the prompt-pool contract for the support pools needed by ``splits``.

    This is a cheap fail-fast check for cached-bank runs.
    It loads the CPU shard payloads and lets the store-level grouped-edge
    validator reject missing or incompatible prompt-pool tensors before a long
    training or evaluation job enters the dense projection path.
    InterpBench held-out evaluation uses sampled prompt pools with explicit
    example counts, so that path is preflighted by materializing the same
    sampled payload before live validation contexts are built.

    Runtime InterpBench stores have no cached shard payloads to validate.
    For fixed training pools they check only the advertised pool names, while
    sampled validation and test preflight materializes the same payload
    held-out evaluation will use.
    When ``require_no_edge_topology`` is set, each cached-bank case additionally
    builds both graph-agnostic no-edge representations from its raw graph and
    verifies the emptied-edge invariants, failing fast for the no-edge control
    before a once-only run.
    Runtime InterpBench stores are skipped
    because they carry no cached raw graph to transform.
    """
    resolved_interpbench_eval_count = (
        None
        if interpbench_eval_example_count is None
        else int(interpbench_eval_example_count)
    )
    if (
        resolved_interpbench_eval_count is not None
        and resolved_interpbench_eval_count <= 0
    ):
        raise ValueError(
            "interpbench_eval_example_count must be positive when provided, "
            f"got {interpbench_eval_example_count!r}."
        )
    support_pairs: list[tuple[LineGraphSplit, FeatureBankPool]] = []
    seen_pools: set[FeatureBankPool] = set()
    for split in splits:
        pool = split.support_pool
        if pool in seen_pools:
            continue
        seen_pools.add(pool)
        support_pairs.append((split, pool))
    for case_id, store in sorted(stores.items()):
        if store.manifest.metadata.get("feature_source") == "runtime_interpbench":
            advertised_pools = {shard.pool for shard in store.manifest.shards}
            missing_pools = [
                pool.value
                for _split, pool in support_pairs
                if pool not in advertised_pools
            ]
            if missing_pools:
                raise RuntimeError(
                    "Runtime support-pool preflight failed for "
                    f"{store.manifest.benchmark}/{case_id}; missing pools: "
                    f"{', '.join(missing_pools)}."
                )
            for split, _pool in support_pairs:
                if (
                    resolved_interpbench_eval_count is not None
                    and store.manifest.benchmark == "interpbench"
                    and split is not LineGraphSplit.TRAIN
                ):
                    try:
                        store.preflight_interpbench_eval_support_payload(
                            split,
                            example_count=resolved_interpbench_eval_count,
                            batch_size=batch_size,
                            device=device,
                        )
                    except Exception as exc:
                        raise RuntimeError(
                            "Runtime sampled-eval preflight failed for "
                            f"{store.manifest.benchmark}/{case_id} "
                            f"split={split.value}: {exc}"
                        ) from exc
            continue
        raw_graph = store.load_raw_graph()
        if require_no_edge_topology:
            _validate_no_edge_topology(
                case_id,
                store.manifest.benchmark,
                raw_graph,
            )
        for split, pool in support_pairs:
            try:
                if (
                    resolved_interpbench_eval_count is not None
                    and store.manifest.benchmark == "interpbench"
                    and split is not LineGraphSplit.TRAIN
                ):
                    store.preflight_interpbench_eval_support_payload(
                        split,
                        example_count=resolved_interpbench_eval_count,
                        batch_size=batch_size,
                        device=device,
                    )
                else:
                    payload = store.load_pool_payload(pool, cacheable=False)
                    load_grouped_edge_dynamic_payload(raw_graph, payload)
            except Exception as exc:
                raise RuntimeError(
                    "Support-pool preflight failed for "
                    f"{store.manifest.benchmark}/{case_id} pool={pool.value}: {exc}"
                ) from exc


def resolve_support_pool_top_k(
    *,
    feature_alignment_spec: FeatureAlignmentSpec | None,
    top_k: int | None = None,
) -> int | None:
    """Resolve dense top-k only when no modular aligner is active."""
    return resolve_dense_top_k_for_alignment(
        feature_alignment_spec=feature_alignment_spec,
        top_k=top_k,
    )


def prewarm_support_pool_caches(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    splits: Sequence[LineGraphSplit],
    top_k: int | None,
    feature_alignment_spec: FeatureAlignmentSpec | None = None,
    validation_interpbench_example_count: int | None = None,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    materialize_complete_dag: bool = True,
) -> None:
    """Populate CPU support-pool caches for the selected case/split set.

    InterpBench support banks are small enough that prewarming them once can
    eliminate repeated first-touch lifting/projection during the inner training
    loop without changing the training or validation contract.
    """
    if isinstance(feature_alignment_spec, FeatureAttentionAlignmentSpec):
        progress_log(
            "Line-graph support-cache prewarm skipped for full-rank raw alignment; "
            "full-rank prompt pools are loaded uncached to bound host memory."
        )
        return
    for case_id, store in sorted(stores.items()):
        for split in splits:
            progress_log(
                "Line-graph support-cache prewarm: "
                f"benchmark={store.manifest.benchmark} case={case_id} split={split.value} top_k={top_k}"
            )
            store.load_support_episode(
                split,
                alignment_spec=feature_alignment_spec,
                top_k=top_k,
                device="cpu",
                graph_connectivity=graph_connectivity,
                materialize_complete_dag=materialize_complete_dag,
                interpbench_eval_example_count=(
                    validation_interpbench_example_count
                    if (
                        validation_interpbench_example_count is not None
                        and store.manifest.benchmark == "interpbench"
                        and split is LineGraphSplit.VAL
                    )
                    else None
                ),
            )


def _validate_factorized_dagformer_selection(
    *,
    attention_backend: str,
    backend: str,
    feature_alignment: str,
    modular_selection: ModularPipelineSelection | None,
) -> None:
    """Restrict factorized attention to the six approved raw DAGformer configurations."""
    if attention_backend != DAGFORMER_ATTENTION_FACTORIZED:
        return
    if backend != GRAPH_LEARNING_DAGFORMER:
        raise ValueError(
            "Factorized DAGformer attention requires graph_learning='dagformer'."
        )
    selection = modular_selection
    if selection is None:
        raise ValueError(
            "Factorized DAGformer attention requires an explicit modular selection."
        )
    if (
        str(feature_alignment) != FEATURE_ALIGNMENT_FEATURE_ATTENTION
        or selection.feature_alignment != FEATURE_ALIGNMENT_FEATURE_ATTENTION
        or selection.feature_creation != FEATURE_CREATION_RAW
        or selection.graph_transformation
        not in {
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        }
        or selection.graph_connectivity
        not in {
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
            GRAPH_CONNECTIVITY_COMPLETE_DAG,
        }
    ):
        raise ValueError(
            "Factorized DAGformer attention is approved only for the six raw-feature "
            "feature-attention DAGformer selections across line-digraph/heterograph "
            "and observed/no-edges/complete-DAG connectivity."
        )


def _operator_specific_artifact_name(name: str, *, attention_backend: str) -> str:
    """Keep factorized artifacts distinct without changing quadratic defaults."""
    if attention_backend == DAGFORMER_ATTENTION_QUADRATIC:
        return name
    path = Path(name)
    return f"{path.stem}.factorized{path.suffix}"


def _operator_specific_run_label(label: str, *, attention_backend: str) -> str:
    if attention_backend == DAGFORMER_ATTENTION_QUADRATIC:
        return label
    return f"{label}-factorized"


def build_line_graph_backend(
    backend: str,
    *,
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
    dropout: float,
    use_bn: bool = True,
    use_gumbel: bool = True,
    max_context_edges_per_batch: int = 0,
    complete_dag_eval_contexts_per_batch: int = 0,
    top_k: int | None = None,
    feature_alignment: str = FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    alignment_input_dim: int | None = None,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
    modular_selection: ModularPipelineSelection | None = None,
    dirgnn_convolution: str = DIRGNN_CONVOLUTION_GRAPHCONV,
    dagformer_attention_backend: str = DAGFORMER_ATTENTION_QUADRATIC,
    dagformer_random_feature_rank: int = DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
    dagformer_projection_seed: int = DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
    dagformer_numerical_stabilizer: float = (
        DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER
    ),
    dagformer_tau: float | None = None,
) -> LineGraphBackendSetup:
    """Construct one backend model plus its trainer-facing metadata."""
    resolved_dirgnn_convolution = normalize_dirgnn_convolution(dirgnn_convolution)
    if (
        backend != GRAPH_LEARNING_DIRGNN
        and resolved_dirgnn_convolution != DIRGNN_CONVOLUTION_GRAPHCONV
    ):
        raise ValueError(
            "DirGNN convolution options are invalid for non-DirGNN backends."
        )
    attention_backend = normalize_dagformer_attention_backend(
        dagformer_attention_backend
    )
    _validate_factorized_dagformer_selection(
        attention_backend=attention_backend,
        backend=backend,
        feature_alignment=feature_alignment,
        modular_selection=modular_selection,
    )
    resolved_dagformer_tau: float | None = None
    if attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
        resolved_dagformer_tau = require_resolved_dagformer_tau(dagformer_tau)
        validate_dagformer_candidate_a(
            random_feature_rank=dagformer_random_feature_rank,
            projection_seed=dagformer_projection_seed,
            numerical_stabilizer=dagformer_numerical_stabilizer,
            dagformer_tau=resolved_dagformer_tau,
            use_gumbel=use_gumbel,
            rb_order=DAGFORMER_CANDIDATE_A_RB_ORDER,
            use_edge_loss=DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
            use_bn=use_bn,
            sat=0,
        )
    dagformer_contract = (
        (
            dagformer_candidate_a_operator_contract(
                dagformer_tau=resolved_dagformer_tau,
            )
            if attention_backend == DAGFORMER_ATTENTION_FACTORIZED
            else dagformer_operator_contract(
                attention_backend=attention_backend,
                random_feature_rank=int(dagformer_random_feature_rank),
                projection_seed=int(dagformer_projection_seed),
                numerical_stabilizer=float(dagformer_numerical_stabilizer),
                dagformer_tau=None,
            )
        )
        if backend == GRAPH_LEARNING_DAGFORMER
        else None
    )
    materialize_complete_dag = attention_backend != DAGFORMER_ATTENTION_FACTORIZED
    if backend != GRAPH_LEARNING_DAGFORMER and (
        attention_backend != DAGFORMER_ATTENTION_QUADRATIC
        or int(dagformer_random_feature_rank) != 30
        or int(dagformer_projection_seed) != 0
        or float(dagformer_numerical_stabilizer) != 1e-6
        or dagformer_tau is not None
    ):
        raise ValueError(
            "DAGformer attention options are not valid for non-DAGformer backends."
        )
    if backend in {GRAPH_LEARNING_DAGFORMER, GRAPH_LEARNING_DIRGNN}:
        requested_alignment = str(feature_alignment)
        resolved_modular_selection = modular_selection
        if resolved_modular_selection is None:
            raise ValueError(
                "Component graph-learning backend construction requires an explicit "
                "six-axis modular_selection."
            )
        if feature_alignment_uses_feature_attention(requested_alignment):
            if top_k is not None:
                raise ValueError(
                    "Feature attention aligns full raw or singular-mode features; do not pass top_k."
                )
            if alignment_input_dim is None or int(alignment_input_dim) <= 0:
                raise ValueError(
                    "Feature-attention graph learning requires a positive alignment_input_dim."
                )
            require_executable_modular_pipeline_selection(
                resolved_modular_selection,
                surface="maintained feature-attention graph-learning backend",
            )
            if resolved_modular_selection.feature_alignment != requested_alignment:
                raise ValueError(
                    "Requested feature-attention backend requires "
                    "modular_selection.feature_alignment to match feature_alignment."
                )
            if resolved_modular_selection.graph_learning != backend:
                raise ValueError(
                    "Feature-attention graph-learning backend must match "
                    "modular_selection.graph_learning; "
                    f"backend={backend!r} "
                    f"graph_learning={resolved_modular_selection.graph_learning!r}."
                )
            if feature_attention_max_batch_size is not None:
                feature_attention_max_batch_size = int(feature_attention_max_batch_size)
                if feature_attention_max_batch_size <= 0:
                    raise ValueError(
                        "feature_attention_max_batch_size must be positive when provided."
                    )
            if feature_attention_role_dim is not None:
                feature_attention_role_dim = int(feature_attention_role_dim)
                if feature_attention_role_dim <= 0:
                    raise ValueError(
                        "feature_attention_role_dim must be positive when provided."
                    )
            if feature_attention_num_layers is not None:
                feature_attention_num_layers = int(feature_attention_num_layers)
                if feature_attention_num_layers <= 0:
                    raise ValueError(
                        "feature_attention_num_layers must be positive when provided."
                    )
            if feature_attention_num_heads is not None:
                feature_attention_num_heads = int(feature_attention_num_heads)
                if feature_attention_num_heads <= 0:
                    raise ValueError(
                        "feature_attention_num_heads must be positive when provided."
                    )
            role_slot_count = _feature_attention_role_slot_count(resolved_modular_selection)
            resolved_role_dim = _resolve_feature_attention_role_dim(
                alignment_input_dim=int(alignment_input_dim),
                role_slot_count=role_slot_count,
                feature_attention_role_dim=feature_attention_role_dim,
            )
            aligner_config_kwargs: dict[str, object] = {
                "output_dim": int(resolved_role_dim),
            }
            if feature_attention_num_layers is not None:
                aligner_config_kwargs["num_layers"] = feature_attention_num_layers
            if feature_attention_num_heads is not None:
                aligner_config_kwargs["num_heads"] = feature_attention_num_heads
            if feature_attention_max_batch_size is not None:
                aligner_config_kwargs["max_batch_size"] = feature_attention_max_batch_size
            aligner_config = FeatureAttentionConfig(**aligner_config_kwargs)
            dagformer_config = (
                DAGformerConfig(
                    hidden_channels=hidden_dim,
                    out_channels=1,
                    num_layers=num_layers,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_bn=use_bn,
                    use_gumbel=use_gumbel,
                    rb_order=(
                        DAGFORMER_CANDIDATE_A_RB_ORDER
                        if attention_backend == DAGFORMER_ATTENTION_FACTORIZED
                        else 1
                    ),
                    max_context_edges_per_batch=max_context_edges_per_batch,
                    complete_dag_eval_contexts_per_batch=(
                        complete_dag_eval_contexts_per_batch
                    ),
                    use_edge_loss=False,
                    tau=(
                        resolved_dagformer_tau
                        if resolved_dagformer_tau is not None
                        else DAGFORMER_CANDIDATE_A_TAU
                    ),
                    attention_backend=attention_backend,
                    nb_random_features=int(dagformer_random_feature_rank),
                    factorized_projection_seed=int(dagformer_projection_seed),
                    factorized_numerical_stabilizer=float(
                        dagformer_numerical_stabilizer
                    ),
                )
                if backend == GRAPH_LEARNING_DAGFORMER
                else None
            )
            dirgnn_config = (
                DirGNNConfig(
                    hidden_channels=hidden_dim,
                    out_channels=1,
                    num_layers=num_layers,
                    max_context_edges_per_batch=max_context_edges_per_batch,
                    dropout=dropout,
                    convolution=resolved_dirgnn_convolution,
                )
                if backend == GRAPH_LEARNING_DIRGNN
                else None
            )
            if (
                resolved_modular_selection.graph_transformation
                == GRAPH_TRANSFORMATION_COMPONENT_GRAPH
                and resolved_modular_selection.feature_creation
                == FEATURE_CREATION_RAW
            ):
                if backend != GRAPH_LEARNING_DIRGNN or dirgnn_config is None:
                    raise ValueError(
                        "The original component-graph baseline requires DirGNN."
                    )
                graph_learner = ComponentGraphDirGNNClassifier(
                    input_dim=int(alignment_input_dim),
                    config=dirgnn_config,
                )
                model = FeatureAttentionComponentGraphClassifier(
                    input_dim=int(alignment_input_dim),
                    feature_creation=resolved_modular_selection.feature_creation,
                    graph_learner=graph_learner,
                    aligner_config=aligner_config,
                )
            elif (
                resolved_modular_selection.graph_transformation
                == GRAPH_TRANSFORMATION_LINE_DIGRAPH
                and resolved_modular_selection.feature_creation
                == FEATURE_CREATION_RAW
            ):
                graph_learner = (
                    DAGformerLineGraphClassifier(
                        input_dim=int(alignment_input_dim),
                        config=dagformer_config,
                    )
                    if backend == GRAPH_LEARNING_DAGFORMER
                    else DirGNNLineGraphClassifier(
                        input_dim=int(alignment_input_dim),
                        config=dirgnn_config,
                    )
                )
                model = FeatureAttentionLineGraphClassifier(
                    input_dim=int(alignment_input_dim),
                    feature_creation=resolved_modular_selection.feature_creation,
                    graph_learner=graph_learner,
                    aligner_config=aligner_config,
                )
            elif (
                resolved_modular_selection.graph_transformation
                == GRAPH_TRANSFORMATION_HETEROGRAPH
                and resolved_modular_selection.feature_creation
                == FEATURE_CREATION_RAW
            ):
                graph_learner = (
                    StructuralHeterographDAGformerClassifier(
                        input_dim=int(alignment_input_dim),
                        config=dagformer_config,
                        use_node_type_embedding=False,
                    )
                    if backend == GRAPH_LEARNING_DAGFORMER
                    else StructuralHeterographDirGNNClassifier(
                        input_dim=int(alignment_input_dim),
                        config=dirgnn_config,
                        use_node_type_embedding=False,
                    )
                )
                model = FeatureAttentionHeterographClassifier(
                    input_dim=int(alignment_input_dim),
                    feature_creation=resolved_modular_selection.feature_creation,
                    graph_learner=graph_learner,
                    aligner_config=aligner_config,
                )
            else:
                raise ValueError(
                    "Unsupported executable feature-attention modular selection "
                    f"{resolved_modular_selection.to_dict()}."
                )
            return LineGraphBackendSetup(
                backend=backend,
                modular_selection=resolved_modular_selection,
                model=model,
                predict_fn=predict_support_logits,
                feature_alignment_spec=FeatureAttentionAlignmentSpec(
                    input_dim=int(alignment_input_dim),
                    feature_creation=resolved_modular_selection.feature_creation,
                    role_dim=int(resolved_role_dim),
                    role_slot_count=int(role_slot_count),
                    component_node_roles=(
                        resolved_modular_selection.graph_transformation
                        == GRAPH_TRANSFORMATION_COMPONENT_GRAPH
                    ),
                    num_layers=feature_attention_num_layers,
                    num_heads=feature_attention_num_heads,
                    feature_attention_contract=(
                        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
                    ),
                    alignment_kind=requested_alignment,
                ),
                top_k=None,
                support_reduce="mean",
                feature_metadata=_line_graph_feature_metadata_for_selection(
                    resolved_modular_selection
                ),
                run_label=_operator_specific_run_label(
                    line_graph_run_label(
                        backend,
                        modular_selection=resolved_modular_selection,
                    ),
                    attention_backend=attention_backend,
                ),
                checkpoint_name=_operator_specific_artifact_name(
                    line_graph_checkpoint_filename(
                        backend,
                        modular_selection=resolved_modular_selection,
                    ),
                    attention_backend=attention_backend,
                ),
                metrics_name=_operator_specific_artifact_name(
                    line_graph_metrics_filename(
                        backend,
                        modular_selection=resolved_modular_selection,
                    ),
                    attention_backend=attention_backend,
                ),
                graph_connectivity=normalize_graph_connectivity(
                    resolved_modular_selection.graph_connectivity
                ),
                materialize_complete_dag=materialize_complete_dag,
                dirgnn_operator_contract=(
                    current_dirgnn_operator_contract(resolved_dirgnn_convolution)
                    if backend == GRAPH_LEARNING_DIRGNN
                    else None
                ),
                dagformer_tau=resolved_dagformer_tau,
                dagformer_operator_contract=bind_dagformer_projection_contract(
                    dagformer_contract,
                    model=model,
                ),
            )
        raise ValueError(
            "Unsupported component graph-learning feature_alignment "
            f"{requested_alignment!r}."
        )
    raise ValueError(f"Unsupported line-graph backend {backend!r}.")


def build_interpbench_validation_contexts(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    device: str,
) -> dict[str, AutocircuitLineGraphValidationContext]:
    """Build structural InterpBench validation contexts from cached raw graphs."""
    contexts: dict[str, AutocircuitLineGraphValidationContext] = {}
    for case_id, store in stores.items():
        contexts[case_id] = load_interpbench_validation_context(
            case_id,
            raw_graph=store.load_raw_graph(),
            device=device,
        )
    return contexts


class LazyInterpBenchValidationFns(Mapping[str, LineGraphValidationFn]):
    """Build one InterpBench validation context only for the case being evaluated."""

    def __init__(
        self,
        stores: Mapping[str, FeatureBankCaseStore],
        *,
        device: str,
    ) -> None:
        self._stores = dict(stores)
        self._device = str(device)
        self._callbacks_built = 0
        self._callback_build_s = 0.0

    def __getitem__(self, case_id: str) -> LineGraphValidationFn:
        resolved_case_id = str(case_id)
        store = self._stores[resolved_case_id]

        def _evaluate(edge_scores: torch.Tensor) -> Mapping[str, float]:
            context_start = time.perf_counter()
            context = load_interpbench_validation_context(
                resolved_case_id,
                raw_graph=store.load_raw_graph(),
                device=self._device,
            )
            self._callbacks_built += 1
            self._callback_build_s += time.perf_counter() - context_start
            try:
                return context.evaluate_edge_scores(edge_scores)
            finally:
                del context
                gc.collect()
                if torch.cuda.is_available() and self._device.startswith("cuda"):
                    torch.cuda.empty_cache()

        return _evaluate

    def __iter__(self) -> Iterator[str]:
        return iter(self._stores)

    def __len__(self) -> int:
        return len(self._stores)

    def stats_snapshot(self) -> dict[str, float]:
        return {
            "callbacks_built": float(self._callbacks_built),
            "callback_build_s": float(self._callback_build_s),
        }


def build_interpbench_validation_fns(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    device: str,
) -> Mapping[str, LineGraphValidationFn]:
    """Return per-case structural validation callbacks for InterpBench stores."""
    return LazyInterpBenchValidationFns(stores, device=device)



def _raw_graph_edge_name(raw_graph: object | None, edge_index: int) -> str:
    edge_records = getattr(raw_graph, "edge_records", None)
    if not isinstance(edge_records, Sequence):
        return f"edge_{edge_index}"
    if edge_index < 0 or edge_index >= len(edge_records):
        return f"edge_{edge_index}"
    record = edge_records[edge_index]
    edge_name = getattr(record, "edge_name", None)
    if isinstance(edge_name, str) and edge_name.strip():
        return edge_name
    src_name = getattr(record, "src_name", None)
    dst_name = getattr(record, "dst_name", None)
    if isinstance(src_name, str) and isinstance(dst_name, str):
        return f"{src_name}->{dst_name}"
    return f"edge_{edge_index}"


def _line_graph_case_output_artifact(
    *,
    store: FeatureBankCaseStore,
    split: LineGraphSplit,
    metrics: Mapping[str, float],
    logits: torch.Tensor,
    threshold: float = 0.5,
    top_edges_limit: int = 32,
) -> dict[str, object]:
    scores = logits.detach().float().flatten().cpu()
    predicted_edge_indices = (
        torch.nonzero(scores > float(threshold), as_tuple=False)
        .flatten()
        .tolist()
    )
    predicted_edge_index_set = {int(edge_index) for edge_index in predicted_edge_indices}
    sorted_edge_indices = torch.argsort(scores, descending=True).tolist()
    raw_graph = None
    if hasattr(store, "load_raw_graph"):
        try:
            raw_graph = store.load_raw_graph()
        except Exception:
            raw_graph = None
    top_edges = [
        {
            "rank": rank + 1,
            "edge_index": int(edge_index),
            "edge_name": _raw_graph_edge_name(raw_graph, int(edge_index)),
            "score": float(scores[int(edge_index)].item()),
            "in_graph": int(edge_index) in predicted_edge_index_set,
        }
        for rank, edge_index in enumerate(sorted_edge_indices[:top_edges_limit])
    ]
    return {
        "split": split.value,
        "metrics": {str(key): float(value) for key, value in metrics.items()},
        "score_space": "logits",
        "binary_threshold": float(threshold),
        "n_edges": int(scores.numel()),
        "positive_edge_count": len(predicted_edge_indices),
        "predicted_edge_indices": [int(edge_index) for edge_index in predicted_edge_indices],
        "top_edges": top_edges,
    }


def build_mib_validation_contexts(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    split: LineGraphSplit,
    batch_size: int,
    device: str,
    n_devices: int | None = None,
) -> dict[str, AutocircuitLineGraphValidationContext]:
    """Build MIB validation or test contexts from cached case metadata."""
    contexts: dict[str, AutocircuitLineGraphValidationContext] = {}
    for task_id, store in stores.items():
        expected_identity = require_mib_localization_identity(
            store.manifest.metadata
        )
        resolved_n_devices = (
            int(n_devices)
            if n_devices is not None
            else tl_model_parallel_n_devices_for_feature_bank(task_id, device)
        )
        contexts[task_id] = load_mib_validation_context(
            task_id,
            expected_identity=expected_identity,
            split=split,
            batch_size=batch_size,
            device=device,
            n_devices=resolved_n_devices,
            graph_data=build_cached_circuit_graph_data(store.load_raw_graph()),
        )
    return contexts


def build_mib_task_validation_contexts(
    store: FeatureBankCaseStore,
    *,
    splits: Sequence[LineGraphSplit],
    batch_size: int,
    device: str,
    n_devices: int | None = None,
) -> dict[LineGraphSplit, AutocircuitLineGraphValidationContext]:
    """Build all requested MIB split contexts for one cached task."""
    task_id = store.manifest.case_id
    expected_identity = require_mib_localization_identity(
        store.manifest.metadata
    )
    resolved_n_devices = (
        int(n_devices)
        if n_devices is not None
        else tl_model_parallel_n_devices_for_feature_bank(task_id, device)
    )
    return load_mib_validation_contexts(
        task_id,
        expected_identity=expected_identity,
        splits=splits,
        batch_size=batch_size,
        device=device,
        n_devices=resolved_n_devices,
        graph_data=build_cached_circuit_graph_data(store.load_raw_graph()),
    )


def create_line_graph_trainer(
    setup: LineGraphBackendSetup,
    *,
    device: str,
    max_steps: int,
    learning_rate: float,
    weight_decay: float,
    cases_per_step: int,
    eval_every_steps: int,
    patience_evals: int,
    early_stopping_min_delta: float = 0.0,
    selection_metric: str = "auroc",
    seed: int = 0,
    telemetry_every_steps: int = 0,
    support_example_limit: int | None = None,
    validation_interpbench_example_count: int | None = None,
    tracker: RunTracker | None = None,
) -> LineGraphTrainer:
    """Create the shared trainer for one backend."""
    require_line_graph_setup_launch_ready(setup)
    return LineGraphTrainer(
        setup.model,
        LineGraphTrainerConfig(
            max_steps=max_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            cases_per_step=cases_per_step,
            feature_alignment_spec=setup.feature_alignment_spec,
            top_k=setup.top_k,
            support_reduce=setup.support_reduce,
            eval_every_steps=eval_every_steps,
            patience_evals=patience_evals,
            early_stopping_min_delta=early_stopping_min_delta,
            selection_metric=selection_metric,
            selection_higher_is_better=selection_metric_higher_is_better(selection_metric),
            seed=seed,
            telemetry_every_steps=telemetry_every_steps,
            support_example_limit=support_example_limit,
            validation_interpbench_example_count=validation_interpbench_example_count,
            graph_connectivity=setup.graph_connectivity,
            materialize_complete_dag=setup.materialize_complete_dag,
        ),
        device=device,
        predict_fn=setup.predict_fn,
        tracker=tracker,
    )


def save_line_graph_run(
    output_dir: Path,
    *,
    setup: LineGraphBackendSetup,
    result: LineGraphTrainResult,
    case_ids: Sequence[str],
    trainer_args: Mapping[str, object],
    checkpoint_policy: str = CHECKPOINT_POLICY_NONE,
) -> LineGraphRunArtifacts:
    """Save one backend metrics bundle and optionally a model checkpoint."""
    require_line_graph_setup_launch_ready(setup)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / setup.checkpoint_name
    metrics_path = output_dir / setup.metrics_name
    resolved_checkpoint_policy = normalize_checkpoint_policy(checkpoint_policy)
    resolved_trainer_args = _canonicalize_checkpoint_trainer_args(trainer_args)
    if (
        setup.dagformer_operator_contract is not None
        and setup.dagformer_operator_contract.get("attention_backend")
        == DAGFORMER_ATTENTION_FACTORIZED
    ):
        projection_manifest = setup.dagformer_operator_contract.get(
            "projection_manifest"
        )
        if not isinstance(projection_manifest, Mapping):
            raise ValueError(
                "Factorized DAGformer setup is missing projection manifest identity."
            )
        validate_dagformer_checkpoint_projection_manifest(
            setup.dagformer_operator_contract,
            state_dict=setup.model.state_dict(),
        )
        resolved_dagformer_tau = require_resolved_dagformer_tau(setup.dagformer_tau)
        expected_candidate_contract = dagformer_candidate_a_operator_contract(
            dagformer_tau=resolved_dagformer_tau,
            projection_manifest=dict(projection_manifest),
        )
        if not _dagformer_identity_values_equal(
            setup.dagformer_operator_contract,
            expected_candidate_contract,
        ):
            raise ValueError(
                "Factorized DAGformer setup does not match Candidate A."
            )
        resolved_hparams = (
            dict(resolved_trainer_args["resolved_hparams"])
            if isinstance(
                resolved_trainer_args.get("resolved_hparams"),
                Mapping,
            )
            else {}
        )
        resolved_hparams.update(
            {
                "dagformer_attention_backend": DAGFORMER_ATTENTION_FACTORIZED,
                "dagformer_random_feature_rank": (
                    DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK
                ),
                "dagformer_projection_seed": (
                    DAGFORMER_CANDIDATE_A_PROJECTION_SEED
                ),
                "dagformer_numerical_stabilizer": (
                    DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER
                ),
                "dagformer_tau": resolved_dagformer_tau,
                "use_gumbel": DAGFORMER_CANDIDATE_A_USE_GUMBEL,
                "use_bn": DAGFORMER_CANDIDATE_A_USE_BN,
            }
        )
        resolved_trainer_args["dagformer_tau"] = resolved_dagformer_tau
        resolved_trainer_args["resolved_hparams"] = resolved_hparams
    tracking = resolved_trainer_args.get("tracking")
    modular_selection_payload = (
        None if setup.modular_selection is None else setup.modular_selection.to_dict()
    )
    graph_connectivity = normalize_graph_connectivity(setup.graph_connectivity)
    is_graph_agnostic_control = is_graph_agnostic_connectivity(graph_connectivity)
    feature_alignment_spec_payload = (
        None
        if setup.feature_alignment_spec is None
        else setup.feature_alignment_spec.to_dict()
    )
    component_edge_pipeline_contract = _component_edge_pipeline_contract_for_setup(
        setup
    )
    component_edge_pipeline_contract_metadata = {
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: component_edge_pipeline_contract
    }
    dirgnn_operator_contract = setup.dirgnn_operator_contract
    if setup.backend == GRAPH_LEARNING_DIRGNN and dirgnn_operator_contract is None:
        raise ValueError("DirGNN setup is missing its realized operator contract.")
    if setup.backend != GRAPH_LEARNING_DIRGNN and dirgnn_operator_contract is not None:
        raise ValueError("Non-DirGNN setup carries a DirGNN operator contract.")
    dirgnn_operator_contract_metadata = (
        {}
        if dirgnn_operator_contract is None
        else {DIRGNN_OPERATOR_CONTRACT_FIELD: dirgnn_operator_contract}
    )
    dagformer_operator_contract_payload = setup.dagformer_operator_contract
    dagformer_operator_contract_metadata = (
        {}
        if dagformer_operator_contract_payload is None
        else {
            DAGFORMER_OPERATOR_CONTRACT_FIELD: dagformer_operator_contract_payload
        }
    )
    checkpoint_saved = resolved_checkpoint_policy != CHECKPOINT_POLICY_NONE
    if checkpoint_saved:
        torch.save(
            {
                **component_edge_pipeline_contract_metadata,
                **dirgnn_operator_contract_metadata,
                **dagformer_operator_contract_metadata,
                "state_dict": setup.model.state_dict(),
                "backend": setup.backend,
                "modular_selection": modular_selection_payload,
                "graph_connectivity": graph_connectivity,
                "is_graph_agnostic_control": is_graph_agnostic_control,
                "feature_alignment_spec": feature_alignment_spec_payload,
                "case_ids": list(case_ids),
                "top_k": setup.top_k,
                "support_reduce": setup.support_reduce,
                "dagformer_tau": setup.dagformer_tau,
                "feature_metadata": setup.feature_metadata.to_metadata_dict(),
                "checkpoint_policy": resolved_checkpoint_policy,
                "trainer_config": resolved_trainer_args,
            },
            checkpoint_path,
        )
    atomic_write_text(
        metrics_path,
        json.dumps(
            {
                **component_edge_pipeline_contract_metadata,
                **dirgnn_operator_contract_metadata,
                **dagformer_operator_contract_metadata,
                "backend": setup.backend,
                "modular_selection": modular_selection_payload,
                "graph_connectivity": graph_connectivity,
                "is_graph_agnostic_control": is_graph_agnostic_control,
                "feature_alignment_spec": feature_alignment_spec_payload,
                "case_ids": list(case_ids),
                "support_reduce": setup.support_reduce,
                "dagformer_tau": setup.dagformer_tau,
                "feature_metadata": setup.feature_metadata.to_metadata_dict(),
                "checkpoint_path": str(checkpoint_path),
                "metrics_path": str(metrics_path),
                "checkpoint_policy": resolved_checkpoint_policy,
                "checkpoint_saved": checkpoint_saved,
                "trainer_config": resolved_trainer_args,
                "best_step": result.best_step,
                "best_metric": result.best_metric,
                "best_metrics": result.best_metrics,
                "losses": result.losses,
                "final_loss": result.final_loss,
                "final_metrics": result.final_metrics,
                "train_history": [
                    {"step": item.step, "metrics": item.metrics}
                    for item in result.train_history
                ],
                "validation_history": [
                    {"step": item.step, "metrics": item.metrics}
                    for item in result.validation_history
                ],
                **(
                    {"tracking": dict(tracking)}
                    if isinstance(tracking, Mapping)
                    else {}
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    return LineGraphRunArtifacts(
        backend=setup.backend,
        run_label=setup.run_label,
        case_ids=tuple(case_ids),
        best_step=result.best_step,
        best_metric=result.best_metric,
        best_metrics=dict(result.best_metrics),
        final_metrics=dict(result.final_metrics),
        final_loss=result.final_loss,
        checkpoint_path=str(checkpoint_path),
        checkpoint_policy=resolved_checkpoint_policy,
        checkpoint_saved=checkpoint_saved,
        metrics_path=str(metrics_path),
        modular_selection=modular_selection_payload,
        graph_connectivity=graph_connectivity,
        is_graph_agnostic_control=is_graph_agnostic_control,
        feature_alignment_spec=feature_alignment_spec_payload,
        top_k=setup.top_k,
        support_reduce=setup.support_reduce,
        feature_metadata={
            key: value
            for key, value in setup.feature_metadata.to_metadata_dict().items()
        },
        dirgnn_operator_contract=dirgnn_operator_contract,
        component_edge_pipeline_contract=component_edge_pipeline_contract,
        dagformer_tau=setup.dagformer_tau,
        dagformer_operator_contract=dagformer_operator_contract_payload,
    )


def line_graph_metrics_artifact_matches(
    path: str | Path,
    *,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    endpoint_pooling: str | None = None,
    endpoint_combiner: str | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
    artifact_lock_verification_cache: (
        MutableMapping[tuple[str, bool], bool] | None
    ) = None,
) -> bool:
    """Return whether one saved metrics bundle matches the expected training contract."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        return False
    if not artifact_lock_is_valid_or_absent(
        artifact_path,
        verification_cache=artifact_lock_verification_cache,
    ):
        return False
    try:
        payload = json.loads(artifact_path.read_text())
    except json.JSONDecodeError:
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
    if (
        isinstance(observed_dagformer_contract, Mapping)
        and observed_dagformer_contract.get("attention_backend")
        == DAGFORMER_ATTENTION_FACTORIZED
    ):
        try:
            require_factorized_operator_launch_ready(
                dagformer_tau=payload.get("dagformer_tau"),
                operator_contract=observed_dagformer_contract,
            )
        except (RuntimeError, TypeError, ValueError):
            return False
    if expected_dagformer_operator_contract is not None:
        observed_dagformer_contract = payload.get(DAGFORMER_OPERATOR_CONTRACT_FIELD)
        if not isinstance(observed_dagformer_contract, Mapping):
            return False
        if not _dagformer_identity_values_equal(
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
        if PERSISTED_SVD_PROCESSING_FIELD in payload:
            try:
                reject_persisted_svd_processing(
                    payload[PERSISTED_SVD_PROCESSING_FIELD],
                    field_name=f"artifact {PERSISTED_SVD_PROCESSING_FIELD}",
                )
            except ValueError:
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
    if hpo_selection is None:
        return True
    trainer_config = payload.get("trainer_config")
    if not isinstance(trainer_config, Mapping):
        return False
    observed_hpo_selection = trainer_config.get("hpo_selection")
    if not isinstance(observed_hpo_selection, Mapping):
        return False
    return dict(observed_hpo_selection) == dict(hpo_selection)


def write_comparison_summary(
    output_path: Path,
    *,
    benchmark: str,
    case_ids: Sequence[str],
    runs: Sequence[LineGraphRunArtifacts],
    heldout_evaluations: Mapping[str, object] | None = None,
) -> Path:
    for run in runs:
        contract = run.dagformer_operator_contract
        if (
            isinstance(contract, Mapping)
            and contract.get("attention_backend")
            == DAGFORMER_ATTENTION_FACTORIZED
        ):
            require_factorized_operator_launch_ready(
                dagformer_tau=run.dagformer_tau,
                operator_contract=contract,
            )
    payload = {
        "benchmark": benchmark,
        "case_ids": list(case_ids),
        "training_benchmark": benchmark,
        "training_case_ids": list(case_ids),
        "runs": [asdict(run) for run in runs],
    }
    if heldout_evaluations is not None:
        payload["heldout_evaluations"] = heldout_evaluations
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return output_path


__all__ = [
    "LineGraphBackendSetup",
    "LineGraphRunArtifacts",
    "COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD",
    "COMPONENT_EDGE_PIPELINE_CONTRACT_VERSION",
    "COMPONENT_EDGE_PIPELINE_STAGE_ORDER",
    "DIRGNN_OPERATOR_CONTRACT_FIELD",
    "DIRGNN_OPERATOR_CONTRACT_VERSION",
    "DAGFORMER_OPERATOR_CONTRACT_FIELD",
    "DAGFORMER_PROJECTION_MANIFEST_SCHEMA_VERSION",
    "CHECKPOINT_POLICY_BEST",
    "CHECKPOINT_POLICY_CHOICES",
    "CHECKPOINT_POLICY_NONE",
    "build_interpbench_validation_contexts",
    "build_interpbench_validation_fns",
    "build_line_graph_backend",
    "build_mib_task_validation_contexts",
    "build_mib_validation_contexts",
    "bind_dagformer_projection_contract",
    "component_graph_evaluation_context_edge_budget_options",
    "complete_case_ids_for_splits",
    "configure_component_graph_evaluation_context_edge_budget",
    "configure_component_evaluation_context_edge_budget",
    "create_line_graph_trainer",
    "current_component_edge_pipeline_contract",
    "current_dirgnn_operator_contract",
    "default_case_bank_ids",
    "default_interpbench_test_case_ids",
    "default_train_case_ids",
    "dagformer_operator_contract_is_compatible",
    "dagformer_projection_buffer_descriptor",
    "dagformer_projection_buffer_descriptors",
    "dagformer_projection_manifest",
    "dagformer_projection_manifest_identity",
    "evaluate_line_graph_case_store",
    "evaluate_line_graph_setup",
    "expected_feature_metadata_for_setup",
    "load_line_graph_backend_setup_from_checkpoint",
    "load_line_graph_checkpoint_state_dict",
    "line_graph_artifact_stem",
    "line_graph_checkpoint_filename",
    "line_graph_metrics_artifact_matches",
    "component_edge_pipeline_contract_is_compatible",
    "component_edge_pipeline_contract_matches_expected",
    "dirgnn_operator_contract_is_compatible",
    "line_graph_metrics_filename",
    "line_graph_run_label",
    "line_graph_modular_variant_suffix",
    "normalize_checkpoint_policy",
    "prewarm_support_pool_caches",
    "preflight_support_pool_contracts",
    "require_current_component_edge_pipeline_contract",
    "require_current_dirgnn_operator_contract",
    "require_dagformer_projection_identity",
    "require_factorized_checkpoint_dagformer_tau",
    "require_factorized_operator_launch_ready",
    "require_line_graph_setup_launch_ready",
    "require_matching_dagformer_tau_carriers",
    "required_mib_eval_feature_bank_pools",
    "save_line_graph_run",
    "select_case_stores",
    "summarize_line_graph_evaluation",
    "validate_store_metadata_compatibility",
    "validate_dagformer_checkpoint_projection_manifest",
    "validate_dagformer_projection_manifest",
    "write_line_graph_evaluation",
    "write_comparison_summary",
]
