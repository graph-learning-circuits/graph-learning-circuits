"""Build graph learners, save their training results, and load their checkpoints."""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from pathlib import Path

import torch
import torch_geometric
from torch import nn

from config.graph_learning_hpo import (
    DAGFORMER_USE_BN_BY_CONNECTIVITY,
    dagformer_use_bn_for_connectivity,
)
from mi.data.feature_bank import (
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    FeatureBankLayout,
    FeatureBankMetadata,
    FeatureBankPool,
    list_feature_bank_manifests,
    require_complete_feature_bank_metadata,
    shared_feature_bank_metadata,
)
from mi.data.feature_bank_dataset import (
    FeatureBankCaseStore,
    FeatureBankSplit,
    required_feature_bank_pools_for_splits,
)
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchScoreVector,
    load_staged_official_interpbench_in_memory_context,
)
from mi.evaluation.structural_selection import evaluate_structural_pipelines
from mi.file_io import atomic_write_text, sha256_file
from mi.graphs.connectivity_controls import (
    parse_persisted_graph_agnostic_flag,
    parse_persisted_graph_connectivity,
)
from mi.graphs.edge_payload import load_grouped_edge_dynamic_payload
from mi.graphs.line_graph import build_directed_line_graph
from mi.graphs.raw_graph_artifact import RawGraphArtifact
from mi.importance.dagformer_config import (
    require_no_removed_dagformer_config_fields,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
    FeatureAlignmentSpec,
    FeatureAttentionAlignmentSpec,
    feature_alignment_spec_from_dict,
)
from mi.importance.learned.backends.dagformer_adapter import (
    DAGFORMER_UPSTREAM_COMMIT,
    ComponentGraphDAGformerClassifier,
    DAGformerConfig,
    DAGformerLineGraphClassifier,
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
    ComponentGraphDirGNNClassifier,
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    normalize_dirgnn_convolution,
)
from mi.importance.learned.backends.feature_attention_adapter import (
    FeatureAttentionComponentGraphClassifier,
    FeatureAttentionConfig,
    FeatureAttentionLineGraphClassifier,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    GRAPH_REPRESENTATION_LINE_DIGRAPH,
    PERSISTED_SVD_PROCESSING_FIELD,
    ModularPipelineSelection,
    feature_alignment_uses_feature_attention,
    is_graph_agnostic_connectivity,
    normalize_graph_connectivity,
    parse_persisted_modular_pipeline_selection,
    reject_persisted_svd_processing,
    require_executable_modular_pipeline_selection,
)
from mi.importance.training.graph_trainer import (
    TRAINING_QKV_TARGETS_POOLED,
    LineGraphPredictFn,
    LineGraphTrainer,
    LineGraphTrainerConfig,
    LineGraphTrainResult,
    LineGraphValidationFn,
    predict_support_logits,
)
from mi.importance.training.selection_metrics import selection_metric_higher_is_better

DIRGNN_OPERATOR_CONTRACT_FIELD = "dirgnn_operator_contract"
DIRGNN_OPERATOR_CONTRACT_VERSION = 3
DAGFORMER_OPERATOR_CONTRACT_FIELD = "dagformer_operator_contract"
DAGFORMER_OPERATOR_CONTRACT_VERSION = 1
COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD = "component_edge_pipeline_contract"
COMPONENT_EDGE_PIPELINE_CONTRACT_VERSION = 2
COMPONENT_EDGE_PIPELINE_STAGE_ORDER = (
    "context_graph_encoder",
    "component_edge_readout",
    "optional_aligned_raw_edge_skip_concatenation",
    "position_deepsets",
    "support_deepsets",
    "classifier",
)
COMPONENT_EDGE_DOWNSTREAM_PIPELINE = "component_edge_prompt_classifier"
COMPONENT_EDGE_IDENTITY_READOUT = "identity_component_edge_readout"
COMPONENT_EDGE_ORDERED_NODE_ENDPOINT_READOUT = "ordered_component_node_endpoint_readout"


@dataclass(frozen=True)
class LineGraphBackendSetup:
    """Model, prediction function, and feature metadata of one GCL configuration."""

    backend: str
    modular_selection: ModularPipelineSelection | None
    model: nn.Module
    predict_fn: LineGraphPredictFn
    feature_alignment_spec: FeatureAlignmentSpec | None
    top_k: int | None
    support_reduce: str
    feature_metadata: FeatureBankMetadata
    run_label: str
    checkpoint_name: str
    metrics_name: str
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED
    dirgnn_operator_contract: dict[str, object] | None = None
    dagformer_operator_contract: dict[str, object] | None = None


def configure_component_evaluation_context_edge_budget(
    setup: LineGraphBackendSetup,
    *,
    max_context_edges_per_batch: int,
) -> int:
    """Set the maximum number of context edges per evaluation batch of a DirGNN on the directed line graph."""
    if type(max_context_edges_per_batch) is not int:
        raise TypeError("max_context_edges_per_batch must be an integer.")
    requested = max_context_edges_per_batch
    if requested <= 0:
        raise ValueError("max_context_edges_per_batch must be positive.")
    selection = setup.modular_selection
    if (
        setup.backend != GRAPH_LEARNING_DIRGNN
        or selection is None
        or selection.graph_learning != GRAPH_LEARNING_DIRGNN
        or selection.graph_representation != GRAPH_REPRESENTATION_LINE_DIGRAPH
    ):
        raise TypeError(
            "max_context_edges_per_batch applies only to DirGNN on the directed line graph."
        )
    model = setup.model
    if isinstance(
        model,
        (ComponentGraphDirGNNClassifier, FeatureAttentionComponentGraphClassifier),
    ):
        raise TypeError(
            "Expected a directed line graph model, got a component graph model."
        )
    if isinstance(
        model,
        DirGNNLineGraphClassifier,
    ):
        graph_learner = model
    elif isinstance(
        model,
        FeatureAttentionLineGraphClassifier,
    ):
        graph_learner = model.graph_learner
    else:
        raise TypeError(
            f"Unsupported model type {type(model).__name__} for DirGNN on the directed line graph."
        )
    if not isinstance(
        graph_learner,
        DirGNNLineGraphClassifier,
    ):
        raise TypeError(
            "Expected the graph learner to be a DirGNNLineGraphClassifier, got "
            f"{type(graph_learner).__name__}."
        )
    graph_learner.configure_evaluation_context_edge_budget(requested)
    return requested


@dataclass(frozen=True)
class LineGraphRunArtifacts:
    """Checkpoint, metrics, and configuration of a completed training run."""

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
    dagformer_operator_contract: dict[str, object] | None = None
    best_case_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    final_case_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    validation_case_group_ids: dict[str, str] = field(default_factory=dict)
    checkpoint_sha256: str = ""
    checkpoint_size_bytes: int = 0
    # Peak CUDA memory over the whole run, in GiB.
    peak_alloc_gib_max: float = 0.0
    peak_reserved_gib_max: float = 0.0


def _dagformer_identity_values_equal(left: object, right: object) -> bool:
    """Return whether two nested values are equal.

    The function recurses through mappings, lists, and tuples and requires equal types only at the leaves.
    """
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        if set(left) != set(right):
            return False
        return all(
            _dagformer_identity_values_equal(left[key], right[key]) for key in left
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


def current_dagformer_operator_contract() -> dict[str, object]:
    """Return the supported DAGformer operator settings."""
    return {
        "operator_contract_version": DAGFORMER_OPERATOR_CONTRACT_VERSION,
        "upstream_commit": DAGFORMER_UPSTREAM_COMMIT,
        "implementation": "self-citation/dag_transformer.GraphTransformer",
        "attention_operator": "official_sparse_multi_head_softmax",
        "head_dimension_policy": "hidden_channels_divided_across_num_heads",
        "normalization_policy": {
            **DAGFORMER_USE_BN_BY_CONNECTIVITY,
            "rationale": "official_training_batchnorm_with_adjacency_only_connectivity_controls",
        },
    }


def require_current_dagformer_operator_contract(
    artifact_payload: Mapping[str, object],
    *,
    backend: str,
) -> None:
    """Raise ValueError if a saved payload has missing or unsupported DAGformer operator settings."""
    observed = artifact_payload.get(DAGFORMER_OPERATOR_CONTRACT_FIELD)
    if str(backend) != GRAPH_LEARNING_DAGFORMER:
        if observed is not None:
            raise ValueError(
                f"Expected no DAGformer operator settings for backend {backend!r}."
            )
        return
    if not isinstance(observed, Mapping):
        raise ValueError("DAGformer operator settings are missing.")
    if not _dagformer_identity_values_equal(
        dict(observed),
        current_dagformer_operator_contract(),
    ):
        raise ValueError(
            "DAGformer operator settings do not match the pinned GraphTransformer."
        )


def load_line_graph_checkpoint_state_dict(
    setup: LineGraphBackendSetup,
    checkpoint_state_dict: Mapping[str, torch.Tensor],
) -> None:
    """Load a checkpoint state dict into the model of a setup."""
    incompatible = setup.model.load_state_dict(
        dict(checkpoint_state_dict), strict=False
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint load mismatch for backend {setup.backend!r}: "
            f"missing={list(incompatible.missing_keys)} "
            f"unexpected={list(incompatible.unexpected_keys)}."
        )


def current_dirgnn_operator_contract(
    convolution: str = DIRGNN_CONVOLUTION_GRAPHCONV,
) -> dict[str, object]:
    """Return the DirGNN operator settings that are absent from its learned weights."""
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
        "Expected DirGNN operator setting 'operator_identity' to name a supported "
        f"operator, got {operator_identity!r}."
    )


def require_current_dirgnn_operator_contract(
    artifact_payload: Mapping[str, object],
    *,
    backend: str,
    convolution: str | None = None,
) -> None:
    """Raise ValueError if a saved payload has missing or unsupported DirGNN operator settings."""
    if str(backend) != GRAPH_LEARNING_DIRGNN:
        return

    observed_payload = artifact_payload.get(DIRGNN_OPERATOR_CONTRACT_FIELD)
    if not isinstance(observed_payload, Mapping):
        raise ValueError(
            "DirGNN checkpoint is missing "
            f"{DIRGNN_OPERATOR_CONTRACT_FIELD!r} version "
            f"{DIRGNN_OPERATOR_CONTRACT_VERSION}. Retrain the model with the "
            "current DirGNN operator settings."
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
            "DirGNN checkpoint has the wrong operator setting fields: "
            f"missing={missing_fields} unexpected={unexpected_fields}. Retrain the "
            "model with the current DirGNN operator settings."
        )
    for field_name, expected_value in expected.items():
        observed_value = observed[field_name]
        if (
            type(observed_value) is not type(expected_value)
            or observed_value != expected_value
        ):
            raise ValueError(
                f"Expected DirGNN operator setting {field_name!r} to be "
                f"{expected_value!r}, got {observed_value!r}. Retrain the model "
                "with the current DirGNN operator settings."
            )


def dirgnn_operator_contract_is_compatible(
    artifact_payload: Mapping[str, object],
    *,
    backend: str,
) -> bool:
    """Return whether a saved payload has the supported DirGNN operator settings."""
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
    """Return the edge readout name for the graph representation in ``modular_selection``."""
    if modular_selection.graph_representation == GRAPH_REPRESENTATION_COMPONENT_GRAPH:
        return COMPONENT_EDGE_ORDERED_NODE_ENDPOINT_READOUT
    if modular_selection.graph_representation == GRAPH_REPRESENTATION_LINE_DIGRAPH:
        return COMPONENT_EDGE_IDENTITY_READOUT
    raise ValueError(
        f"Unsupported graph representation {modular_selection.graph_representation!r}."
    )


def current_component_edge_pipeline_contract(
    modular_selection: ModularPipelineSelection,
) -> dict[str, object]:
    readout_identity = _component_edge_readout_identity(modular_selection)
    return {
        "contract_version": COMPONENT_EDGE_PIPELINE_CONTRACT_VERSION,
        "stage_order": list(COMPONENT_EDGE_PIPELINE_STAGE_ORDER),
        "downstream_pipeline": COMPONENT_EDGE_DOWNSTREAM_PIPELINE,
        "component_edge_readout": readout_identity,
        "aligned_raw_edge_skip": (
            "six_role_clean_corrupt_grad_w_clean_w_corrupt_wt_grad"
            if modular_selection.graph_representation
            == GRAPH_REPRESENTATION_COMPONENT_GRAPH
            else "none"
        ),
    }


def require_current_component_edge_pipeline_contract(
    artifact_payload: Mapping[str, object],
    *,
    modular_selection: ModularPipelineSelection,
) -> dict[str, object]:
    """Check the saved pipeline settings against ``modular_selection`` and return them."""
    observed_payload = artifact_payload.get(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD)
    if not isinstance(observed_payload, Mapping):
        raise ValueError(
            f"Saved payload is missing {COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD!r}. "
            "Retrain the model with the current pipeline settings."
        )
    observed = dict(observed_payload)
    try:
        expected_structure = current_component_edge_pipeline_contract(
            modular_selection,
        )
    except ValueError as exc:
        raise ValueError(
            "Unsupported graph representation "
            f"{modular_selection.graph_representation!r}."
        ) from exc
    missing_fields = sorted(set(expected_structure) - set(observed))
    unexpected_fields = sorted(set(observed) - set(expected_structure))
    if missing_fields or unexpected_fields:
        raise ValueError(
            "Saved payload has the wrong pipeline setting fields: "
            f"missing={missing_fields} unexpected={unexpected_fields}. Retrain the "
            "model with the current pipeline settings."
        )
    for field_name, expected_value in expected_structure.items():
        observed_value = observed[field_name]
        if (
            type(observed_value) is not type(expected_value)
            or observed_value != expected_value
        ):
            raise ValueError(
                f"Expected pipeline setting {field_name!r} to be "
                f"{expected_value!r}, got {observed_value!r}. Retrain the model "
                "with the current pipeline settings."
            )
    return observed


def component_edge_pipeline_contract_is_compatible(
    artifact_payload: Mapping[str, object],
    *,
    modular_selection: ModularPipelineSelection,
) -> bool:
    """Return whether a saved payload has the pipeline settings of ``modular_selection``."""
    try:
        require_current_component_edge_pipeline_contract(
            artifact_payload,
            modular_selection=modular_selection,
        )
    except ValueError:
        return False
    return True


def _component_edge_pipeline_contract_for_setup(
    setup: LineGraphBackendSetup,
) -> dict[str, object]:
    """Return the pipeline settings of a setup."""
    modular_selection = setup.modular_selection
    if modular_selection is None:
        raise ValueError("Expected setup.modular_selection, got None.")
    return current_component_edge_pipeline_contract(modular_selection)


def _feature_attention_role_slot_count(selection: ModularPipelineSelection) -> int:
    """Return the number of raw feature roles supplied to the graph learner."""
    if selection.feature_creation == FEATURE_CREATION_RAW:
        if selection.graph_representation not in {
            GRAPH_REPRESENTATION_COMPONENT_GRAPH,
            GRAPH_REPRESENTATION_LINE_DIGRAPH,
        }:
            raise ValueError(
                f"Unsupported graph representation {selection.graph_representation!r}."
            )
        return 6
    raise ValueError(
        f"Unsupported feature creation {selection.feature_creation!r} for feature "
        "attention."
    )


def _resolve_feature_attention_role_dim(
    *,
    alignment_input_dim: int,
    role_slot_count: int,
    feature_attention_role_dim: int | None,
) -> int:
    """Return the feature attention width of each feature role."""
    final_width = int(alignment_input_dim)
    slot_count = int(role_slot_count)
    if final_width <= 0 or slot_count <= 0:
        raise ValueError("alignment_input_dim and role_slot_count must be positive.")
    if feature_attention_role_dim is None:
        if final_width % slot_count != 0:
            raise ValueError(
                "alignment_input_dim must be divisible by role_slot_count, got "
                f"{final_width} % {slot_count} != 0."
            )
        return final_width // slot_count
    role_dim = int(feature_attention_role_dim)
    if role_dim <= 0:
        raise ValueError("feature_attention_role_dim must be positive when provided.")
    if role_dim * slot_count != final_width:
        raise ValueError(
            "Expected feature_attention_role_dim * role_slot_count to equal "
            f"alignment_input_dim, got {role_dim} * {slot_count} != {final_width}."
        )
    return role_dim


def _reconcile_checkpoint_feature_alignment_spec(
    *,
    feature_alignment_spec: FeatureAlignmentSpec | None,
    modular_selection: ModularPipelineSelection | None,
) -> FeatureAlignmentSpec | None:
    """Check the saved feature alignment settings against ``modular_selection``."""
    if feature_alignment_spec is None:
        return None
    if (
        isinstance(feature_alignment_spec, FeatureAttentionAlignmentSpec)
        and modular_selection is not None
    ):
        if str(feature_alignment_spec.alignment_kind) != str(
            modular_selection.feature_alignment
        ):
            raise ValueError(
                "Checkpoint feature_alignment_spec.alignment_kind must match "
                "modular_selection.feature_alignment, got "
                f"{feature_alignment_spec.alignment_kind!r} vs "
                f"{modular_selection.feature_alignment!r}."
            )
        expected_feature_creation = str(modular_selection.feature_creation)
        observed_feature_creation = feature_alignment_spec.feature_creation
        if observed_feature_creation in {None, ""}:
            raise ValueError(
                "Checkpoint feature_alignment_spec.feature_creation is missing."
            )
        if str(observed_feature_creation) != expected_feature_creation:
            raise ValueError(
                "Checkpoint feature_alignment_spec.feature_creation must match "
                "modular_selection.feature_creation, got "
                f"{observed_feature_creation!r} vs {expected_feature_creation!r}."
            )
    return feature_alignment_spec


def _validate_resolved_feature_attention_hparams(
    *,
    feature_alignment_spec: FeatureAlignmentSpec | None,
    resolved_feature_alignment_spec: FeatureAlignmentSpec | None,
) -> FeatureAlignmentSpec | None:
    """Check the saved feature attention settings against those of the rebuilt model."""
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
            "Checkpoint feature_alignment_spec.alignment_kind does not match the "
            "rebuilt model."
        )
    if int(feature_alignment_spec.input_dim) != int(
        resolved_feature_alignment_spec.input_dim
    ):
        raise ValueError(
            "Expected checkpoint feature_alignment_spec.input_dim to be "
            f"{resolved_feature_alignment_spec.input_dim!r}, got "
            f"{feature_alignment_spec.input_dim!r}."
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
                "feature attention models."
            )
        if int(observed) != int(expected):
            raise ValueError(
                f"Checkpoint feature_alignment_spec.{field_name} does not match "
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
        "the number of feature roles",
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
            "Checkpoint feature_alignment_spec.feature_attention_contract does not "
            "match the supported feature attention module."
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
    expected_feature_metadata: FeatureBankMetadata,
) -> FeatureBankMetadata:
    """Check the saved feature metadata against the metadata the model expects."""
    if not isinstance(serialized_feature_metadata, Mapping):
        raise ValueError("Checkpoint is missing feature_metadata.")
    observed_feature_metadata = require_complete_feature_bank_metadata(
        serialized_feature_metadata,
        surface="Checkpoint feature_metadata",
    )
    if not observed_feature_metadata.matches(expected_feature_metadata):
        raise ValueError(
            f"Expected checkpoint feature_metadata {expected_feature_metadata}, "
            f"got {observed_feature_metadata}."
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
    "max_context_edges_per_batch",
    "fully_connected_eval_contexts_per_batch",
    "feature_attention_num_layers",
    "feature_attention_num_heads",
    "feature_attention_max_batch_size",
    "feature_attention_role_dim",
)

CHECKPOINT_POLICY_NONE = "none"
CHECKPOINT_POLICY_BEST = "best"
CHECKPOINT_POLICY_TERMINAL = "terminal"
CHECKPOINT_POLICY_CHOICES = (
    CHECKPOINT_POLICY_NONE,
    CHECKPOINT_POLICY_BEST,
    CHECKPOINT_POLICY_TERMINAL,
)


def normalize_checkpoint_policy(value: str | None) -> str:
    """Return the lowercase checkpoint policy name, or ``"none"`` for ``None``."""
    resolved = CHECKPOINT_POLICY_NONE if value is None else str(value).strip().lower()
    if resolved not in CHECKPOINT_POLICY_CHOICES:
        raise ValueError(
            f"Unknown checkpoint policy {value!r}. Expected one of: "
            f"{', '.join(CHECKPOINT_POLICY_CHOICES)}."
        )
    return resolved


def _checkpoint_trainer_hparam(
    *,
    trainer_args: Mapping[str, object],
    resolved_hparams: Mapping[str, object],
    key: str,
    default: object,
) -> object:
    """Return a saved hyperparameter, preferring the value in ``resolved_hparams``."""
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
        raise ValueError(
            f"Expected checkpoint {location} modular_selection to be a mapping."
        )
    try:
        return parse_persisted_modular_pipeline_selection(
            payload,
            field_name=f"{location} modular_selection",
        )
    except ValueError as exc:
        raise ValueError(f"Checkpoint {exc}") from exc


def _reconcile_checkpoint_graph_connectivity(
    *,
    checkpoint_payload: Mapping[str, object],
    modular_selection: ModularPipelineSelection | None,
) -> None:
    """Check the saved graph connectivity against ``modular_selection``."""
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
    """Reject a saved ``svd_processing`` value other than ``"no_svd"``."""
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
    """Check the hyperparameter search record in the trainer configuration against the checkpoint."""
    hpo_selection = trainer_args.get("hpo_selection")
    if not isinstance(hpo_selection, Mapping):
        return
    if modular_selection is None:
        raise ValueError(
            "Checkpoint has trainer_config hpo_selection but no modular_selection."
        )

    expected_selection = modular_selection.to_dict()
    expected_graph_connectivity = normalize_graph_connectivity(
        modular_selection.graph_connectivity
    )

    carriers: list[tuple[str, Mapping[str, object]]] = [
        ("selection record", hpo_selection),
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
                    f"trainer_config hpo_selection {location} graph_connectivity"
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
    """Return the trainer arguments with the values in ``resolved_hparams`` copied to the top level."""
    payload = dict(trainer_args)
    resolved_hparams = payload.get("resolved_hparams")
    if isinstance(resolved_hparams, Mapping):
        for key in _CHECKPOINT_HPARAM_KEYS:
            if key in resolved_hparams:
                payload[key] = resolved_hparams[key]
    return payload


def _require_persisted_bool(value: object, *, field_name: str) -> bool:
    """Return a saved boolean, or raise ValueError for any other type."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean.")
    return value


def dagformer_operator_contract_is_compatible(
    artifact_payload: Mapping[str, object],
    *,
    backend: str,
) -> bool:
    """Return whether a saved payload has the supported DAGformer operator settings."""
    try:
        require_current_dagformer_operator_contract(
            artifact_payload,
            backend=backend,
        )
    except ValueError:
        return False
    return True


def require_line_graph_setup_launch_ready(
    setup: LineGraphBackendSetup,
) -> None:
    """Check the DAGformer operator settings of a setup before training or saving."""
    require_current_dagformer_operator_contract(
        {DAGFORMER_OPERATOR_CONTRACT_FIELD: setup.dagformer_operator_contract}
        if setup.dagformer_operator_contract is not None
        else {},
        backend=setup.backend,
    )


def load_line_graph_backend_setup_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str,
) -> tuple[dict[str, object], LineGraphBackendSetup]:
    resolved_checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(
        resolved_checkpoint_path, map_location="cpu", weights_only=True
    )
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
    require_no_removed_dagformer_config_fields(
        checkpoint_payload,
        backend=backend,
        surface="The checkpoint",
    )
    require_no_removed_dagformer_config_fields(
        trainer_args,
        backend=backend,
        surface="The checkpoint trainer configuration",
    )
    serialized_dagformer_contract = checkpoint_payload.get(
        DAGFORMER_OPERATOR_CONTRACT_FIELD
    )
    require_current_dagformer_operator_contract(
        checkpoint_payload,
        backend=backend,
    )
    require_current_dirgnn_operator_contract(
        checkpoint_payload,
        backend=backend,
    )
    serialized_dirgnn_contract = checkpoint_payload.get(DIRGNN_OPERATOR_CONTRACT_FIELD)
    dirgnn_convolution = (
        _dirgnn_convolution_from_operator_contract(dict(serialized_dirgnn_contract))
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
    if feature_alignment_spec is None:
        if feature_alignment_uses_feature_attention(
            serialized_modular_selection.feature_alignment
        ):
            raise ValueError(
                "Checkpoint is missing feature_alignment_spec for feature attention. "
                "Retrain the model with the TabPFN 1D feature module."
            )
    feature_alignment = (
        str(feature_alignment_spec.alignment_kind)
        if feature_alignment_spec is not None
        else str(serialized_modular_selection.feature_alignment)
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
    attention_hparams = {}
    for key in (
        "feature_attention_max_batch_size",
        "feature_attention_num_layers",
        "feature_attention_num_heads",
        "feature_attention_role_dim",
    ):
        value = _checkpoint_trainer_hparam(
            trainer_args=trainer_args,
            resolved_hparams=resolved_hparams,
            key=key,
            default=None,
        )
        attention_hparams[key] = None if value in {None, "", 0, "0"} else int(value)
    if isinstance(feature_alignment_spec, FeatureAttentionAlignmentSpec):
        for key, value in (
            ("feature_attention_num_layers", feature_alignment_spec.num_layers),
            ("feature_attention_num_heads", feature_alignment_spec.num_heads),
            ("feature_attention_role_dim", feature_alignment_spec.role_dim),
        ):
            if attention_hparams[key] is None:
                attention_hparams[key] = value
    backend_hparams = {
        key: cast(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key=key,
                default=default,
            )
        )
        for key, cast, default in (
            ("hidden_dim", int, 64),
            ("num_layers", int, 2),
            ("num_heads", int, 4),
            ("dropout", float, 0.1),
            ("max_context_edges_per_batch", int, 0),
            ("fully_connected_eval_contexts_per_batch", int, 0),
        )
    }
    setup = build_line_graph_backend(
        backend,
        **backend_hparams,
        use_bn=_require_persisted_bool(
            _checkpoint_trainer_hparam(
                trainer_args=trainer_args,
                resolved_hparams=resolved_hparams,
                key="use_bn",
                default=True,
            ),
            field_name="use_bn",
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
            attention_hparams["feature_attention_max_batch_size"]
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        feature_attention_role_dim=(
            attention_hparams["feature_attention_role_dim"]
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        feature_attention_num_layers=(
            attention_hparams["feature_attention_num_layers"]
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        feature_attention_num_heads=(
            attention_hparams["feature_attention_num_heads"]
            if feature_alignment_uses_feature_attention(feature_alignment)
            else None
        ),
        dirgnn_convolution=dirgnn_convolution,
    )
    if isinstance(serialized_dagformer_contract, Mapping):
        expected_contract = setup.dagformer_operator_contract
        if expected_contract is None:
            contracts_match = False
        else:
            contracts_match = _dagformer_identity_values_equal(
                dict(serialized_dagformer_contract),
                expected_contract,
            )
        if not contracts_match:
            raise ValueError(
                "Checkpoint DAGformer operator settings do not match the rebuilt model."
            )
    modular_selection = serialized_modular_selection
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
        checkpoint_payload.get(
            "support_reduce", getattr(setup, "support_reduce", "mean")
        )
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
    setup.model.to(device)
    setup.model.eval()
    require_line_graph_setup_launch_ready(setup)
    return checkpoint_payload, setup


def expected_feature_metadata_for_setup(
    setup: LineGraphBackendSetup,
) -> FeatureBankMetadata:
    """Return the feature metadata required by a backend."""
    return setup.feature_metadata


def _selection_requires_complete_component_roles(
    modular_selection: ModularPipelineSelection | None,
) -> bool:
    """Return whether a selection needs all raw feature roles for each component graph node."""
    return (
        modular_selection is not None
        and feature_alignment_uses_feature_attention(
            modular_selection.feature_alignment
        )
        and modular_selection.graph_representation
        == GRAPH_REPRESENTATION_COMPONENT_GRAPH
        and modular_selection.feature_creation == FEATURE_CREATION_RAW
    )


def _line_graph_feature_metadata_for_selection(
    modular_selection: ModularPipelineSelection | None,
) -> FeatureBankMetadata:
    """Return the feature metadata for ``modular_selection``."""
    dynamic_payload_format = (
        GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
        if _selection_requires_complete_component_roles(modular_selection)
        else GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT
    )
    return FeatureBankMetadata(dynamic_payload_format=dynamic_payload_format)


# The filename suffix names only the options that differ from these values.
_ARTIFACT_BASELINE_FEATURE_CREATION = "svd_edge_only"
_ARTIFACT_BASELINE_FEATURE_ALIGNMENT = "top_k_truncation"
_ARTIFACT_BASELINE_GRAPH_REPRESENTATION = GRAPH_REPRESENTATION_LINE_DIGRAPH

_FEATURE_CREATION_ARTIFACT_TOKENS = {
    FEATURE_CREATION_RAW: "raw",
}

_FEATURE_ALIGNMENT_ARTIFACT_TOKENS = {
    FEATURE_ALIGNMENT_FEATURE_ATTENTION: "feature_attention",
}

_GRAPH_REPRESENTATION_ARTIFACT_TOKENS = {
    GRAPH_REPRESENTATION_COMPONENT_GRAPH: "component_graph",
    GRAPH_REPRESENTATION_LINE_DIGRAPH: "line_digraph",
}

_GRAPH_CONNECTIVITY_ARTIFACT_TOKENS = {
    GRAPH_CONNECTIVITY_OBSERVED: "observed_connectivity",
    GRAPH_CONNECTIVITY_NO_EDGES: "no_edges",
    GRAPH_CONNECTIVITY_FULLY_CONNECTED: "fully_connected",
}


def line_graph_modular_variant_suffix(
    modular_selection: ModularPipelineSelection | None,
) -> str:
    """Return the filename suffix for the options in ``modular_selection``."""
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
        modular_selection.graph_representation
        != _ARTIFACT_BASELINE_GRAPH_REPRESENTATION
    ):
        tokens.append(
            _GRAPH_REPRESENTATION_ARTIFACT_TOKENS[
                modular_selection.graph_representation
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
    """Return the filename stem shared by the checkpoint and metrics files."""
    return f"line_graph_{backend}{line_graph_modular_variant_suffix(modular_selection)}"


def line_graph_run_label(
    backend: str,
    *,
    modular_selection: ModularPipelineSelection | None,
) -> str:
    """Return the run label used in result summaries."""
    return line_graph_artifact_stem(
        backend,
        modular_selection=modular_selection,
    ).removeprefix("line_graph_")


def line_graph_checkpoint_filename(
    backend: str,
    *,
    modular_selection: ModularPipelineSelection | None,
) -> str:
    return (
        line_graph_artifact_stem(
            backend,
            modular_selection=modular_selection,
        )
        + ".pt"
    )


def line_graph_metrics_filename(
    backend: str,
    *,
    modular_selection: ModularPipelineSelection | None,
) -> str:
    return (
        line_graph_artifact_stem(
            backend,
            modular_selection=modular_selection,
        )
        + "_metrics.json"
    )


def validate_store_metadata_compatibility(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    setup: LineGraphBackendSetup,
) -> None:
    """Check that the feature bank stores provide the features the model expects."""
    manifests = tuple(store.manifest for store in stores.values())
    for manifest in manifests:
        require_complete_feature_bank_metadata(
            manifest.metadata,
            surface=(f"Feature bank manifest {manifest.benchmark}/{manifest.case_id}"),
        )
    shared_metadata = shared_feature_bank_metadata(manifests)
    actual = FeatureBankMetadata.from_metadata(shared_metadata)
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
        "Feature bank metadata does not match the model. "
        f"Expected {expected}, got {actual}."
    )


def select_case_stores(
    layout: FeatureBankLayout,
    *,
    benchmark: str,
    case_ids: Sequence[str],
    required_splits: Sequence[FeatureBankSplit] | None = None,
    required_pools: Sequence[FeatureBankPool] | None = None,
) -> dict[str, FeatureBankCaseStore]:
    """Return the feature bank stores of the given cases."""
    manifest_map = {
        manifest.case_id: manifest
        for manifest in list_feature_bank_manifests(layout, benchmark=benchmark)
        if manifest.case_id in set(case_ids)
    }
    missing = sorted(set(case_ids) - set(manifest_map))
    if missing:
        raise FileNotFoundError(
            f"Missing feature bank manifests for {benchmark}: " + ", ".join(missing)
        )
    if required_pools is not None and required_splits is not None:
        raise ValueError("Pass only one of required_splits or required_pools.")
    resolved_required_pools: tuple[FeatureBankPool, ...] | None = None
    if required_pools is not None:
        resolved_required_pools = tuple(required_pools)
    elif required_splits:
        resolved_required_pools = required_feature_bank_pools_for_splits(
            required_splits
        )
    if resolved_required_pools is not None:
        incomplete = {
            case_id: [
                pool.value
                for pool in manifest_map[case_id].missing_pools(resolved_required_pools)
            ]
            for case_id in case_ids
            if manifest_map[case_id].missing_pools(resolved_required_pools)
        }
        if incomplete:
            details = ", ".join(
                f"{case_id} missing {missing_pools}"
                for case_id, missing_pools in sorted(incomplete.items())
            )
            raise RuntimeError(
                "Requested feature bank cases are incomplete for the selected splits: "
                f"{details}."
            )
    feature_versions = {manifest_map[case_id].feature_version for case_id in case_ids}
    if len(feature_versions) > 1:
        raise ValueError(
            "Requested feature bank cases must share one feature_version, got "
            f"{sorted(feature_versions)}."
        )
    return {
        case_id: FeatureBankCaseStore(
            layout,
            manifest_map[case_id],
        )
        for case_id in sorted(case_ids)
    }


def _validate_no_edge_topology(
    case_id: str,
    benchmark: str,
    raw_graph: RawGraphArtifact,
) -> None:
    """Check that the directed line graph without edges has one node per raw edge."""
    try:
        line_graph = build_directed_line_graph(
            raw_graph,
            graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        )
    except Exception as exc:
        raise RuntimeError(
            "Building the directed line graph without edges failed for "
            f"{benchmark}/{case_id}: {exc}"
        ) from exc
    if int(line_graph.num_edges) != 0 or int(line_graph.pivot_node_index.shape[0]) != 0:
        raise RuntimeError(
            f"Expected the directed line graph without edges for {benchmark}/{case_id} "
            f"to have no edges, got num_edges={int(line_graph.num_edges)} "
            f"pivot_nodes={int(line_graph.pivot_node_index.shape[0])}."
        )
    if int(line_graph.num_nodes) != int(raw_graph.num_edges):
        raise RuntimeError(
            f"Expected the directed line graph without edges for {benchmark}/{case_id} "
            f"to have one node per raw edge, got num_nodes={int(line_graph.num_nodes)} "
            f"and raw_graph.num_edges={int(raw_graph.num_edges)}."
        )


def preflight_support_pool_contracts(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    splits: Sequence[FeatureBankSplit],
    interpbench_eval_example_count: int | None = None,
    batch_size: int | None = None,
    device: str | torch.device = "cpu",
    require_no_edge_topology: bool = False,
) -> None:
    """Check that each store can provide the support pools of the given splits.

    For stores that compute features at run time, the function checks the pool names in the manifest.
    For other stores, it loads and parses each pool.
    If ``interpbench_eval_example_count`` is set, the function builds the sampled evaluation inputs of InterpBench splits other than training in place of loading those pools.
    If ``require_no_edge_topology`` is true, it also checks the directed line graph built without edges for stores that do not compute features at run time.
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
    support_pairs: list[tuple[FeatureBankSplit, FeatureBankPool]] = []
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
                    "Support pool check failed for "
                    f"{store.manifest.benchmark}/{case_id}. Missing pools: "
                    f"{', '.join(missing_pools)}."
                )
            for split, _pool in support_pairs:
                if (
                    resolved_interpbench_eval_count is not None
                    and store.manifest.benchmark == "interpbench"
                    and split is not FeatureBankSplit.TRAIN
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
                            "Building sampled evaluation inputs failed for "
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
                    and split is not FeatureBankSplit.TRAIN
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
                    "Support pool check failed for "
                    f"{store.manifest.benchmark}/{case_id} pool={pool.value}: {exc}"
                ) from exc


def build_line_graph_backend(
    backend: str,
    *,
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
    dropout: float,
    use_bn: bool = True,
    max_context_edges_per_batch: int = 0,
    fully_connected_eval_contexts_per_batch: int = 0,
    top_k: int | None = None,
    feature_alignment: str = FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    alignment_input_dim: int | None = None,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
    modular_selection: ModularPipelineSelection | None = None,
    dirgnn_convolution: str = DIRGNN_CONVOLUTION_GRAPHCONV,
) -> LineGraphBackendSetup:
    """Build a graph learner and return it with its prediction function and metadata."""
    resolved_dirgnn_convolution = normalize_dirgnn_convolution(dirgnn_convolution)
    if (
        backend != GRAPH_LEARNING_DIRGNN
        and resolved_dirgnn_convolution != DIRGNN_CONVOLUTION_GRAPHCONV
    ):
        raise ValueError("dirgnn_convolution applies only to the DirGNN backend.")
    dagformer_contract = (
        current_dagformer_operator_contract()
        if backend == GRAPH_LEARNING_DAGFORMER
        else None
    )
    if backend in {GRAPH_LEARNING_DAGFORMER, GRAPH_LEARNING_DIRGNN}:
        requested_alignment = str(feature_alignment)
        resolved_modular_selection = modular_selection
        if resolved_modular_selection is None:
            raise ValueError(
                "Building a graph learner requires an explicit modular_selection."
            )
        if backend == GRAPH_LEARNING_DAGFORMER:
            expected_use_bn = dagformer_use_bn_for_connectivity(
                resolved_modular_selection.graph_connectivity
            )
            if not isinstance(use_bn, bool) or use_bn is not expected_use_bn:
                raise ValueError(
                    "DAGformer use_bn contradicts the connectivity policy: "
                    f"connectivity={resolved_modular_selection.graph_connectivity!r} "
                    f"expected={expected_use_bn!r} observed={use_bn!r}."
                )
        if feature_alignment_uses_feature_attention(requested_alignment):
            if top_k is not None:
                raise ValueError("top_k must be None for feature attention.")
            if alignment_input_dim is None or int(alignment_input_dim) <= 0:
                raise ValueError(
                    "Feature attention requires a positive alignment_input_dim."
                )
            require_executable_modular_pipeline_selection(
                resolved_modular_selection,
                surface="feature attention graph learner",
            )
            if resolved_modular_selection.feature_alignment != requested_alignment:
                raise ValueError(
                    "modular_selection.feature_alignment must match feature_alignment."
                )
            if resolved_modular_selection.graph_learning != backend:
                raise ValueError(
                    "backend must match modular_selection.graph_learning, got "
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
            role_slot_count = _feature_attention_role_slot_count(
                resolved_modular_selection
            )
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
                aligner_config_kwargs["max_batch_size"] = (
                    feature_attention_max_batch_size
                )
            aligner_config = FeatureAttentionConfig(**aligner_config_kwargs)
            dagformer_config = (
                DAGformerConfig(
                    hidden_channels=hidden_dim,
                    out_channels=1,
                    num_layers=num_layers,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_bn=use_bn,
                    max_context_edges_per_batch=max_context_edges_per_batch,
                    fully_connected_eval_contexts_per_batch=(
                        fully_connected_eval_contexts_per_batch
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
                resolved_modular_selection.graph_representation
                == GRAPH_REPRESENTATION_COMPONENT_GRAPH
                and resolved_modular_selection.feature_creation == FEATURE_CREATION_RAW
            ):
                component_node_input_dim = 3 * int(resolved_role_dim)
                graph_input_dim = component_node_input_dim
                graph_learner = (
                    ComponentGraphDAGformerClassifier(
                        input_dim=graph_input_dim,
                        config=dagformer_config,
                        edge_skip_channels=int(alignment_input_dim),
                    )
                    if backend == GRAPH_LEARNING_DAGFORMER
                    else ComponentGraphDirGNNClassifier(
                        input_dim=graph_input_dim,
                        config=dirgnn_config,
                        edge_skip_channels=int(alignment_input_dim),
                    )
                )
                model = FeatureAttentionComponentGraphClassifier(
                    input_dim=int(alignment_input_dim),
                    feature_creation=resolved_modular_selection.feature_creation,
                    graph_learner=graph_learner,
                    aligner_config=aligner_config,
                )
            elif (
                resolved_modular_selection.graph_representation
                == GRAPH_REPRESENTATION_LINE_DIGRAPH
                and resolved_modular_selection.feature_creation == FEATURE_CREATION_RAW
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
            else:
                raise ValueError(
                    "Unsupported modular_selection for feature attention: "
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
                        resolved_modular_selection.graph_representation
                        == GRAPH_REPRESENTATION_COMPONENT_GRAPH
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
                run_label=line_graph_run_label(
                    backend,
                    modular_selection=resolved_modular_selection,
                ),
                checkpoint_name=line_graph_checkpoint_filename(
                    backend,
                    modular_selection=resolved_modular_selection,
                ),
                metrics_name=line_graph_metrics_filename(
                    backend,
                    modular_selection=resolved_modular_selection,
                ),
                graph_connectivity=normalize_graph_connectivity(
                    resolved_modular_selection.graph_connectivity
                ),
                dirgnn_operator_contract=(
                    current_dirgnn_operator_contract(resolved_dirgnn_convolution)
                    if backend == GRAPH_LEARNING_DIRGNN
                    else None
                ),
                dagformer_operator_contract=dagformer_contract,
            )
        raise ValueError(f"Unsupported feature_alignment {requested_alignment!r}.")
    raise ValueError(f"Unsupported graph learning backend {backend!r}.")


class OfficialInterpBenchValidationCallbacks(Mapping[str, LineGraphValidationFn]):
    """Map each InterpBench case to a callback that evaluates its edge scores.

    Each callback returns the AUROC of top-k and backward greedy sampling (from MIB) with raw and absolute scores.
    It also stores the scores in ``score_vectors``.
    """

    def __init__(
        self,
        stores: Mapping[str, FeatureBankCaseStore],
        *,
        device: str,
    ) -> None:
        self._stores = dict(stores)
        self._device = str(device)
        self.score_vectors = {}
        self._callbacks_built = 0
        self._callback_build_s = 0.0

    def __getitem__(self, case_id: str) -> LineGraphValidationFn:
        resolved_case_id = str(case_id)
        store = self._stores[resolved_case_id]

        def _evaluate(edge_scores: torch.Tensor) -> Mapping[str, float]:
            raw_graph = store.load_raw_graph()
            context_start = time.perf_counter()
            context = load_staged_official_interpbench_in_memory_context(
                resolved_case_id,
                raw_graph=raw_graph,
                device=self._device,
            )
            self._callbacks_built += 1
            self._callback_build_s += time.perf_counter() - context_start
            try:
                self.score_vectors[resolved_case_id] = OfficialInterpBenchScoreVector(
                    case_id=resolved_case_id,
                    scores=edge_scores.detach().cpu().clone(),
                    ordered_edge_identities=context.raw_edge_identities,
                )
                return evaluate_structural_pipelines(context, edge_scores)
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


def build_official_interpbench_validation_callbacks(
    stores: Mapping[str, FeatureBankCaseStore],
    *,
    device: str,
) -> Mapping[str, LineGraphValidationFn]:
    """Build one InterpBench evaluation callback per case."""
    if not stores:
        raise ValueError("InterpBench validation requires at least one case.")
    for case_id, store in stores.items():
        if str(store.manifest.benchmark).lower() != "interpbench":
            raise ValueError(f"Case {case_id!r} is not an InterpBench case.")
    return OfficialInterpBenchValidationCallbacks(stores, device=device)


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
    training_qkv_targets: str = TRAINING_QKV_TARGETS_POOLED,
) -> LineGraphTrainer:
    """Create a ``LineGraphTrainer`` for the model of a setup."""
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
            selection_higher_is_better=selection_metric_higher_is_better(
                selection_metric
            ),
            seed=seed,
            telemetry_every_steps=telemetry_every_steps,
            support_example_limit=support_example_limit,
            validation_interpbench_example_count=validation_interpbench_example_count,
            graph_connectivity=setup.graph_connectivity,
            training_qkv_targets=training_qkv_targets,
        ),
        device=device,
        predict_fn=setup.predict_fn,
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
    """Write the metrics file of a training run and, if requested, a checkpoint."""
    require_line_graph_setup_launch_ready(setup)
    require_no_removed_dagformer_config_fields(
        trainer_args,
        backend=setup.backend,
        surface="The trainer configuration",
    )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / setup.checkpoint_name
    metrics_path = output_dir / setup.metrics_name
    resolved_checkpoint_policy = normalize_checkpoint_policy(checkpoint_policy)
    resolved_trainer_args = _canonicalize_checkpoint_trainer_args(trainer_args)
    validation_metric_spec = resolved_trainer_args.get("validation_metric_spec")
    if validation_metric_spec is not None and not isinstance(
        validation_metric_spec,
        Mapping,
    ):
        raise ValueError("validation_metric_spec must be a mapping when provided.")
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
        raise ValueError("DirGNN setup is missing its operator settings.")
    if setup.backend != GRAPH_LEARNING_DIRGNN and dirgnn_operator_contract is not None:
        raise ValueError(
            f"Expected no DirGNN operator settings for backend {setup.backend!r}."
        )
    dirgnn_operator_contract_metadata = (
        {}
        if dirgnn_operator_contract is None
        else {DIRGNN_OPERATOR_CONTRACT_FIELD: dirgnn_operator_contract}
    )
    dagformer_operator_contract_payload = setup.dagformer_operator_contract
    dagformer_operator_contract_metadata = (
        {}
        if dagformer_operator_contract_payload is None
        else {DAGFORMER_OPERATOR_CONTRACT_FIELD: dagformer_operator_contract_payload}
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
                "feature_metadata": setup.feature_metadata.to_metadata_dict(),
                "checkpoint_policy": resolved_checkpoint_policy,
                "best_step": result.best_step,
                "best_metric": result.best_metric,
                "best_metrics": result.best_metrics,
                "best_case_metrics": result.best_case_metrics,
                "validation_case_group_ids": result.validation_case_group_ids,
                "trainer_config": resolved_trainer_args,
                **(
                    {"validation_metric_spec": dict(validation_metric_spec)}
                    if isinstance(validation_metric_spec, Mapping)
                    else {}
                ),
            },
            checkpoint_path,
        )
    checkpoint_sha256 = sha256_file(checkpoint_path) if checkpoint_saved else ""
    checkpoint_size_bytes = (
        int(checkpoint_path.stat().st_size) if checkpoint_saved else 0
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
                "feature_metadata": setup.feature_metadata.to_metadata_dict(),
                "checkpoint_path": str(checkpoint_path),
                "metrics_path": str(metrics_path),
                "checkpoint_policy": resolved_checkpoint_policy,
                "checkpoint_saved": checkpoint_saved,
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_size_bytes": checkpoint_size_bytes,
                "trainer_config": resolved_trainer_args,
                **(
                    {"validation_metric_spec": dict(validation_metric_spec)}
                    if isinstance(validation_metric_spec, Mapping)
                    else {}
                ),
                "best_step": result.best_step,
                "best_metric": result.best_metric,
                "best_metrics": result.best_metrics,
                "best_case_metrics": result.best_case_metrics,
                "losses": result.losses,
                "final_loss": result.final_loss,
                "final_metrics": result.final_metrics,
                "final_case_metrics": result.final_case_metrics,
                "validation_case_group_ids": result.validation_case_group_ids,
                "train_history": [
                    {"step": item.step, "metrics": item.metrics}
                    for item in result.train_history
                ],
                "validation_history": [
                    {
                        "step": item.step,
                        "metrics": item.metrics,
                        "case_metrics": item.case_metrics,
                        "case_group_ids": item.case_group_ids,
                    }
                    for item in result.validation_history
                ],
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
        dagformer_operator_contract=dagformer_operator_contract_payload,
        peak_alloc_gib_max=float(result.peak_alloc_gib_max),
        peak_reserved_gib_max=float(result.peak_reserved_gib_max),
        best_case_metrics={
            case_id: dict(metrics)
            for case_id, metrics in result.best_case_metrics.items()
        },
        final_case_metrics={
            case_id: dict(metrics)
            for case_id, metrics in result.final_case_metrics.items()
        },
        validation_case_group_ids=dict(result.validation_case_group_ids),
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_size_bytes=checkpoint_size_bytes,
    )


def _json_identity_equal(left: object, right: object) -> bool:
    """Return whether two values have the same JSON encoding."""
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


def line_graph_artifact_payload_matches(
    payload: object,
    *,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
    validate_trainer_config: bool = False,
    checkpoint: bool = False,
) -> bool:
    """Return whether a saved payload matches the requested model and run settings."""
    if not isinstance(payload, Mapping) or str(payload.get("backend", "")) != str(
        backend
    ):
        return False
    trainer_config = payload.get("trainer_config")
    configurations = (payload, trainer_config, hpo_selection)
    if checkpoint:
        configurations += (trainer_contract,)
    try:
        for configuration in configurations:
            if isinstance(configuration, Mapping):
                require_no_removed_dagformer_config_fields(
                    configuration, backend=backend, surface="Saved model configuration"
                )
    except ValueError:
        return False
    if not dirgnn_operator_contract_is_compatible(payload, backend=backend):
        return False
    if not dagformer_operator_contract_is_compatible(payload, backend=backend):
        return False
    if expected_dagformer_operator_contract is not None:
        observed_contract = payload.get(DAGFORMER_OPERATOR_CONTRACT_FIELD)
        identity_equal = (
            _json_identity_equal if checkpoint else _dagformer_identity_values_equal
        )
        if not isinstance(observed_contract, Mapping) or not identity_equal(
            dict(observed_contract), dict(expected_dagformer_operator_contract)
        ):
            return False
    observed_case_ids = payload.get("case_ids")
    if not isinstance(observed_case_ids, list) or sorted(
        str(case) for case in observed_case_ids
    ) != sorted(str(case) for case in case_ids):
        return False
    if modular_selection is None or not isinstance(
        payload.get("modular_selection"), Mapping
    ):
        return False
    try:
        expected_selection = parse_persisted_modular_pipeline_selection(
            dict(modular_selection), field_name="expected modular_selection"
        )
        observed_selection = parse_persisted_modular_pipeline_selection(
            payload.get("modular_selection"), field_name="saved modular_selection"
        )
    except ValueError:
        return False
    if expected_selection is None or observed_selection is None:
        return False
    if observed_selection.to_dict() != expected_selection.to_dict():
        return False
    if checkpoint:
        if not isinstance(payload.get(COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD), Mapping):
            return False
        if payload.get(PERSISTED_SVD_PROCESSING_FIELD) is None:
            return False
    elif not component_edge_pipeline_contract_is_compatible(
        payload, modular_selection=expected_selection
    ):
        return False
    try:
        if PERSISTED_SVD_PROCESSING_FIELD in payload:
            reject_persisted_svd_processing(
                payload[PERSISTED_SVD_PROCESSING_FIELD],
                field_name=f"saved {PERSISTED_SVD_PROCESSING_FIELD}",
            )
        expected_connectivity = normalize_graph_connectivity(
            expected_selection.graph_connectivity
        )
        if (
            payload.get("graph_connectivity") is None
            or payload.get("is_graph_agnostic_control") is None
        ):
            return False
        observed_connectivity = parse_persisted_graph_connectivity(
            payload.get("graph_connectivity")
        )
        if observed_connectivity != expected_connectivity:
            return False
        parse_persisted_graph_agnostic_flag(
            payload.get("is_graph_agnostic_control"),
            graph_connectivity=expected_connectivity,
        )
    except ValueError:
        return False
    observed_alignment = payload.get("feature_alignment_spec")
    if feature_alignment_spec is None:
        if observed_alignment is not None:
            return False
    elif not isinstance(observed_alignment, Mapping) or dict(
        observed_alignment
    ) != dict(feature_alignment_spec):
        return False
    if (validate_trainer_config or checkpoint) and isinstance(trainer_config, Mapping):
        try:
            trainer_selection = parse_persisted_modular_pipeline_selection(
                trainer_config.get("modular_selection"),
                field_name="trainer_config modular_selection",
            )
        except ValueError:
            return False
        if (
            trainer_selection is None
            or trainer_selection.to_dict() != expected_selection.to_dict()
        ):
            return False
    if hpo_selection is not None:
        if not isinstance(trainer_config, Mapping):
            return False
        observed_hpo_selection = trainer_config.get("hpo_selection")
        if not isinstance(observed_hpo_selection, Mapping) or dict(
            observed_hpo_selection
        ) != dict(hpo_selection):
            return False
    if trainer_contract is not None:
        if not isinstance(trainer_config, Mapping):
            return False
        for key, expected_value in trainer_contract.items():
            observed_value = trainer_config.get(key)
            if isinstance(expected_value, Mapping):
                if not isinstance(observed_value, Mapping) or dict(
                    observed_value
                ) != dict(expected_value):
                    return False
            elif observed_value != expected_value:
                return False
    return True


def line_graph_metrics_artifact_matches(
    path: str | Path,
    *,
    backend: str,
    case_ids: Sequence[str],
    modular_selection: Mapping[str, object] | None,
    feature_alignment_spec: Mapping[str, object] | None = None,
    hpo_selection: Mapping[str, object] | None = None,
    trainer_contract: Mapping[str, object] | None = None,
    expected_dagformer_operator_contract: Mapping[str, object] | None = None,
    validate_trainer_config: bool = False,
) -> bool:
    """Return whether a saved metrics file matches the requested settings."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        return False
    try:
        payload = json.loads(artifact_path.read_text())
    except json.JSONDecodeError:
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
        validate_trainer_config=validate_trainer_config,
    )
